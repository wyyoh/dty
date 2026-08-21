"""Step backends for physically grounded surrogate and measured loopback execution."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random
import time
from types import MappingProxyType
from typing import Mapping, Protocol

from sacf_rl.common.hashing import sha256_bytes
from sacf_rl.control_plane.actions import ActionSpec
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.data_plane.keys import KeyContext
from sacf_rl.data_plane.models import ApplicationCryptoProfile, BlockConfig
from sacf_rl.data_plane.pipeline import SuperBlockProcessor
from sacf_rl.rl.network import NetworkProfile
from sacf_rl.rl.protocol_model import (
    TransportContinuation,
    TransportModelConfig,
    simulate_reliable_stream,
)


@dataclass(frozen=True, slots=True)
class StepRequest:
    block_id: int
    total_blocks: int
    plain_bytes: int
    cumulative_plain_bytes: int
    file_size_bytes: int
    start_time_s: float
    action: ActionSpec
    switched: bool
    compressibility: float
    entropy_bits: float
    seed: int


@dataclass(frozen=True, slots=True)
class StepResult:
    duration_s: float
    wire_bytes: int
    compressed_bytes: int
    cpu_time_s: float
    snapshot: TelemetrySnapshot
    transport_state: TransportContinuation | None = None
    simulator_audit_metrics: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Detach and freeze simulator-only evidence carried by a cached result."""

        copied = dict(self.simulator_audit_metrics)
        if any(not isinstance(name, str) or not name for name in copied):
            raise ValueError("simulator audit metric names must be non-empty strings")
        object.__setattr__(
            self,
            "simulator_audit_metrics",
            MappingProxyType(copied),
        )


class StepBackend(Protocol):
    """One real or surrogate superblock transition."""

    name: str

    def reset(self, *, seed: int, file_size_bytes: int, superblock_size: int) -> None: ...

    def execute(self, request: StepRequest) -> StepResult: ...


def _compression_ratio(level: int, compressibility: float) -> float:
    gain = {0: 0.0, 1: 0.42, 2: 0.60, 3: 0.70}[level]
    return max(0.025, 1.0 - gain * compressibility)


def _crypto_mib_s(profile: ApplicationCryptoProfile) -> float:
    return {
        ApplicationCryptoProfile.NONE: math.inf,
        ApplicationCryptoProfile.SM4_CTR: 0.35,
        ApplicationCryptoProfile.SM4_CBC: 0.22,
        ApplicationCryptoProfile.SM4_CBC_HMAC_SM3: 0.20,
        ApplicationCryptoProfile.SM4_GCM: 0.20,
        ApplicationCryptoProfile.AES_256_GCM: 500.0,
        ApplicationCryptoProfile.MOCK_AEAD: 1000.0,
    }[profile]


@dataclass(frozen=True, slots=True)
class FragmentPipelineCalibration:
    """Measured application-framing costs, independent of packet recovery.

    The defaults freeze ``route-b-protocol-calibration-2.0`` evidence under
    ``results/route_b/calibration_protocol_final``: a 0.987854 microsecond
    per-fragment recovery coefficient, a 0.266795 ns/byte copy coefficient, and
    an effective protocol pipeline depth of four.  The serialized metadata size
    is the existing canonical-frame approximation used by this surrogate.
    """

    metadata_bytes: int = 480
    dispatch_s: float = 9.878545119760258e-7
    effective_depth: int = 4
    copy_bytes_per_s: float = 1.0 / 2.667951284744842e-10
    wave_handoff_s: float = 9.878545119760258e-7

    def __post_init__(self) -> None:
        if self.metadata_bytes < 0 or self.dispatch_s < 0 or self.wave_handoff_s < 0:
            raise ValueError("fragment calibration overheads must be non-negative")
        if self.effective_depth < 1 or self.copy_bytes_per_s <= 0:
            raise ValueError("fragment pipeline depth and copy throughput must be positive")


@dataclass(frozen=True, slots=True)
class ComputeCalibration:
    """Episode-level host contention and measured-throughput perturbations."""

    cpu_load_fraction: float = 0.0
    compression_throughput_scale: float = 1.0
    crypto_throughput_scale: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.cpu_load_fraction < 0.95:
            raise ValueError("cpu_load_fraction must be in [0, 0.95)")
        if self.compression_throughput_scale <= 0 or self.crypto_throughput_scale <= 0:
            raise ValueError("compute throughput scales must be positive")


def _fragment_scheduling_s(
    compressed_bytes: int,
    fragment_size: int,
    fragments: int,
    calibration: FragmentPipelineCalibration,
) -> float:
    maximum_payload = min(max(compressed_bytes, 1), fragment_size)
    waves = math.ceil(fragments / calibration.effective_depth)
    fill_and_drain = 2.0 * maximum_payload / calibration.copy_bytes_per_s
    return (
        fragments * calibration.dispatch_s
        + fill_and_drain
        + max(waves - 1, 0) * calibration.wave_handoff_s
    )


def _protected_payload_bytes(
    compressed_bytes: int,
    fragment_size: int,
    profile: ApplicationCryptoProfile,
) -> int:
    if profile not in {ApplicationCryptoProfile.SM4_CBC, ApplicationCryptoProfile.SM4_CBC_HMAC_SM3}:
        return compressed_bytes
    remaining = compressed_bytes
    protected = 0
    while remaining:
        length = min(fragment_size, remaining)
        # PKCS#7 always adds padding, including one full block for aligned input.
        protected += (length // 16 + 1) * 16
        remaining -= length
    return protected


@dataclass(slots=True)
class _TransportCandidate:
    """One same-boundary branch; previews never replace committed state."""

    request: StepRequest
    result: StepResult
    calls: int = 1

    @property
    def end_time_s(self) -> float:
        return self.request.start_time_s + self.result.duration_s


class SurrogateBackend:
    """Deterministic hybrid model with explicit app and transport semantics."""

    name = "surrogate"

    def __init__(
        self,
        network_profile: NetworkProfile,
        *,
        transport_name: str = "simulated_reliable_stream",
        fragment_calibration: FragmentPipelineCalibration | None = None,
        transport_config: TransportModelConfig | None = None,
        compute_calibration: ComputeCalibration | None = None,
    ) -> None:
        if transport_name not in {
            "simulated_reliable_stream", "tcp_tls13", "quic_v1_tls13"
        }:
            raise ValueError("unsupported surrogate target transport")
        self.network_profile = network_profile
        self.transport_name = transport_name
        self.fragment_calibration = fragment_calibration or FragmentPipelineCalibration()
        self.transport_config = transport_config or TransportModelConfig()
        self.compute_calibration = compute_calibration or ComputeCalibration()
        self._seed = 0
        self._committed_transport_state: TransportContinuation | None = None
        self._pending_block_id: int | None = None
        self._transport_candidates: dict[StepRequest, _TransportCandidate] = {}

    def reset(self, *, seed: int, file_size_bytes: int, superblock_size: int) -> None:
        self._seed = seed
        self._committed_transport_state = None
        self._pending_block_id = None
        self._transport_candidates.clear()

    @property
    def transport_state(self) -> TransportContinuation | None:
        """State at the current block boundary; returned objects are immutable."""

        return self._committed_transport_state

    def clone(self) -> "SurrogateBackend":
        """Clone committed and speculative branches for side-effect-free preview."""

        cloned = SurrogateBackend(
            self.network_profile,
            transport_name=self.transport_name,
            fragment_calibration=self.fragment_calibration,
            transport_config=self.transport_config,
            compute_calibration=self.compute_calibration,
        )
        cloned._seed = self._seed
        cloned._committed_transport_state = self._committed_transport_state
        cloned._pending_block_id = self._pending_block_id
        cloned._transport_candidates = {
            request: _TransportCandidate(candidate.request, candidate.result, candidate.calls)
            for request, candidate in self._transport_candidates.items()
        }
        return cloned

    def preview(self, request: StepRequest) -> StepResult:
        """Evaluate on a clone so no committed or speculative branch is changed."""

        return self.clone().execute(request)

    def _advance_transport_boundary(self, request: StepRequest) -> None:
        if self._pending_block_id is None:
            if request.block_id != 0:
                raise ValueError("the first surrogate request must be block 0")
            self._pending_block_id = 0
            return
        if request.block_id == self._pending_block_id:
            return
        if request.block_id != self._pending_block_id + 1:
            raise ValueError("surrogate block requests must be consecutive")
        matches = [
            candidate
            for candidate in self._transport_candidates.values()
            if math.isclose(candidate.end_time_s, request.start_time_s, rel_tol=1e-12, abs_tol=1e-9)
        ]
        if not matches:
            raise RuntimeError("next block start time does not identify an executed prior branch")
        if len(matches) > 1:
            relation_matches = [
                candidate
                for candidate in matches
                if (candidate.request.action == request.action) == (not request.switched)
            ]
            if relation_matches:
                matches = relation_matches
        selected = min(matches, key=lambda candidate: (-candidate.calls, candidate.request.action.action_id))
        if selected.result.transport_state is None:
            raise RuntimeError("surrogate branch omitted its transport continuation")
        self._committed_transport_state = selected.result.transport_state
        self._pending_block_id = request.block_id
        self._transport_candidates.clear()

    def execute(self, request: StepRequest) -> StepResult:
        self._advance_transport_boundary(request)
        cached = self._transport_candidates.get(request)
        if cached is not None:
            cached.calls += 1
            return cached.result
        action = request.action
        ratio = _compression_ratio(action.compression_id, request.compressibility)
        compressed = max(1, math.ceil(request.plain_bytes * ratio)) if request.plain_bytes else 0
        fragments = max(1, math.ceil(compressed / action.fragment_size))
        protected_payload = _protected_payload_bytes(compressed, action.fragment_size, action.crypto_profile)
        tag_bytes = {
            ApplicationCryptoProfile.SM4_CBC_HMAC_SM3: 32,
            ApplicationCryptoProfile.SM4_GCM: 16,
            ApplicationCryptoProfile.AES_256_GCM: 16,
            ApplicationCryptoProfile.MOCK_AEAD: 32,
        }.get(action.crypto_profile, 0)
        wire_bytes = math.ceil(
            protected_payload
            + fragments
            * (
                self.fragment_calibration.metadata_bytes
                + tag_bytes
                + (0 if action.crypto_profile is ApplicationCryptoProfile.NONE else 16)
            )
        )

        comp_mib_s = (
            {0: math.inf, 1: 120.0, 2: 60.0, 3: 25.0}[action.compression_id]
            * self.compute_calibration.compression_throughput_scale
        )
        compression_s = 0.0 if math.isinf(comp_mib_s) else request.plain_bytes / (1024 * 1024) / comp_mib_s
        decompression_s = compression_s * 0.45
        crypto_rate = _crypto_mib_s(action.crypto_profile) * self.compute_calibration.crypto_throughput_scale
        encryption_s = 0.0 if math.isinf(crypto_rate) else compressed / (1024 * 1024) / crypto_rate
        decryption_s = encryption_s
        scheduling_s = _fragment_scheduling_s(
            compressed,
            action.fragment_size,
            fragments,
            self.fragment_calibration,
        )
        contention = 1.0 / max(1.0 - self.compute_calibration.cpu_load_fraction, 0.05)
        sender_cpu_s = (compression_s + encryption_s + scheduling_s / 2) * contention
        receiver_cpu_s = (decompression_s + decryption_s + scheduling_s / 2) * contention
        cpu_s = sender_cpu_s + receiver_cpu_s

        network_start = request.start_time_s + sender_cpu_s
        transport = simulate_reliable_stream(
            self.network_profile,
            wire_bytes=wire_bytes,
            start_s=network_start,
            seed=request.seed,
            block_id=request.block_id,
            config=self.transport_config,
            state=self._committed_transport_state,
        )
        duration = max(sender_cpu_s + transport.duration_s + receiver_cpu_s, 1e-6)
        cpu_percent = min(cpu_s / duration * 100, 100.0)
        goodput = request.plain_bytes * 8 / duration
        bytes_after = request.cumulative_plain_bytes + request.plain_bytes
        live_fragment_bytes = min(fragments, self.fragment_calibration.effective_depth) * min(
            max(compressed, 1), action.fragment_size
        )
        snapshot = TelemetrySnapshot(
            timestamp_s=request.start_time_s + duration,
            backend=self.name,
            transport=self.transport_name,
            # This snapshot is observed after completing request.block_id and
            # is the boundary input for the next decision.
            block_id=request.block_id + 1,
            file_size_bytes=request.file_size_bytes,
            bytes_sent=bytes_after,
            bytes_acked=bytes_after,
            goodput_bps=goodput,
            send_rate_bps=wire_bytes * 8 / duration,
            # The profile capacity is simulator ground truth, not a
            # decision-time bandwidth estimate available to every backend.
            bandwidth_estimate_bps=None,
            srtt_ms=transport.srtt_ms,
            min_rtt_ms=transport.min_rtt_ms,
            rttvar_ms=transport.rttvar_ms,
            loss_rate=transport.observed_loss_rate,
            reorder_rate=transport.reorder_rate,
            duplicate_rate=transport.duplicate_rate,
            retransmissions=transport.retransmissions,
            # The protocol-agnostic reliable-stream model does not establish
            # whether a recovery event was TCP RTO or QUIC PTO.
            timeout_count=None,
            pto_count=None,
            cwnd_bytes=transport.final_cwnd_bytes,
            # The feedback closes only after this reliable block is fully
            # acknowledged, so the decision-boundary in-flight value is zero.
            # Preserve the interval peak as audit evidence under its own name.
            bytes_in_flight=0,
            peak_bytes_in_flight=min(wire_bytes, transport.peak_bytes_in_flight),
            pacing_rate_bps=None,
            delivery_rate_bps=None,
            app_feedback_delay_ms=transport.app_feedback_delay_ms,
            queue_delay_ms=transport.queue_delay_ms,
            cpu_percent=cpu_percent,
            memory_mib=(request.plain_bytes + compressed + live_fragment_bytes) / (1024 * 1024),
            compression_mbps=None if compression_s == 0 else request.plain_bytes * 8 / compression_s / 1_000_000,
            encryption_mbps=None if encryption_s == 0 else compressed * 8 / encryption_s / 1_000_000,
            decryption_mbps=None if decryption_s == 0 else compressed * 8 / decryption_s / 1_000_000,
            content_entropy_bits=request.entropy_bits,
            compressibility=request.compressibility,
            current_compression_id=action.compression_id,
            current_fragment_size=action.fragment_size,
            current_crypto_profile=action.crypto_profile.value,
            config_version=request.block_id + 1,
            key_epoch=0,
            blocks_since_switch=0 if request.switched else request.block_id + 1,
        )
        result = StepResult(
            duration,
            wire_bytes,
            compressed,
            cpu_s,
            snapshot,
            transport.next_state,
            {
                "model_bandwidth_capacity_bps": transport.bandwidth_estimate_bps,
                "model_delivery_rate_bps": transport.delivery_rate_bps,
                "model_timeout_count": transport.timeout_count,
                "model_pto_count": transport.pto_count,
                "model_pacing_proxy_bps": transport.bandwidth_estimate_bps,
                "model_peak_bytes_in_flight": transport.peak_bytes_in_flight,
            },
        )
        self._transport_candidates[request] = _TransportCandidate(request, result)
        return result


class LoopbackMeasuredBackend:
    """Execute actual byte transforms per step; no network-performance claim is made."""

    name = "loopback_measured"

    def __init__(self, compression_levels: dict[int, int]) -> None:
        self.compression_levels = compression_levels

    def reset(self, *, seed: int, file_size_bytes: int, superblock_size: int) -> None:
        self._rng = random.Random(seed)
        self._file_id = f"loopback-env-{seed:016x}"
        self._processor = SuperBlockProcessor(self.compression_levels, KeyContext(b"L" * 32, self._file_id))

    def _content(self, length: int, compressibility: float) -> bytes:
        compressible_length = int(length * compressibility)
        pattern = b"SACF-RL-loopback-content\n"
        prefix = (pattern * (compressible_length // len(pattern) + 1))[:compressible_length]
        return prefix + self._rng.randbytes(length - compressible_length)

    def execute(self, request: StepRequest) -> StepResult:
        plaintext = self._content(request.plain_bytes, request.compressibility)
        config = BlockConfig(
            request.action.compression_id,
            request.action.fragment_size,
            request.action.crypto_profile,
            request.block_id + 1,
        )
        started = time.perf_counter()
        encoded = self._processor.encode(
            plaintext,
            block_id=request.block_id,
            total_blocks=request.total_blocks,
            config=config,
            real_experiment=True,
        )
        recovered, _decode_s = self._processor.decode(encoded, real_experiment=True)
        duration = max(time.perf_counter() - started, 1e-6)
        if sha256_bytes(recovered) != sha256_bytes(plaintext):
            raise RuntimeError("loopback backend block digest mismatch")
        bytes_after = request.cumulative_plain_bytes + request.plain_bytes
        snapshot = TelemetrySnapshot(
            timestamp_s=request.start_time_s + duration,
            backend=self.name,
            transport="loopback_memory",
            # A completed outcome is the boundary for the next block.
            block_id=request.block_id + 1,
            file_size_bytes=request.file_size_bytes,
            bytes_sent=bytes_after,
            bytes_acked=bytes_after,
            goodput_bps=request.plain_bytes * 8 / duration,
            send_rate_bps=encoded.wire_bytes * 8 / duration,
            cpu_percent=min(100.0, encoded.processing_elapsed_s / duration * 100),
            memory_mib=(request.plain_bytes + encoded.header.compressed_length + 3 * request.action.fragment_size) / (1024 * 1024),
            compression_mbps=(request.plain_bytes * 8 / max(encoded.compression_elapsed_s, 1e-9) / 1_000_000),
            content_entropy_bits=request.entropy_bits,
            compressibility=request.compressibility,
            current_compression_id=request.action.compression_id,
            current_fragment_size=request.action.fragment_size,
            current_crypto_profile=request.action.crypto_profile.value,
            config_version=request.block_id + 1,
            blocks_since_switch=0 if request.switched else request.block_id + 1,
        )
        return StepResult(duration, encoded.wire_bytes, encoded.header.compressed_length, duration, snapshot)
