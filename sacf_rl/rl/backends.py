"""Step backends for physically grounded surrogate and measured loopback execution."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Protocol

from sacf_rl.common.hashing import sha256_bytes
from sacf_rl.control_plane.actions import ActionSpec
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.data_plane.keys import KeyContext
from sacf_rl.data_plane.models import ApplicationCryptoProfile, BlockConfig
from sacf_rl.data_plane.pipeline import SuperBlockProcessor
from sacf_rl.rl.network import NetworkProfile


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


class SurrogateBackend:
    """Deterministic capacity/compute model calibrated from named components."""

    name = "surrogate"

    def __init__(self, network_profile: NetworkProfile) -> None:
        self.network_profile = network_profile

    def reset(self, *, seed: int, file_size_bytes: int, superblock_size: int) -> None:
        self._seed = seed

    def execute(self, request: StepRequest) -> StepResult:
        action = request.action
        ratio = _compression_ratio(action.compression_id, request.compressibility)
        compressed = max(1, math.ceil(request.plain_bytes * ratio)) if request.plain_bytes else 0
        fragments = max(1, math.ceil(compressed / action.fragment_size))
        if action.crypto_profile in {ApplicationCryptoProfile.SM4_CBC, ApplicationCryptoProfile.SM4_CBC_HMAC_SM3}:
            protected_payload = fragments * math.ceil((compressed / fragments + 1) / 16) * 16
        else:
            protected_payload = compressed
        tag_bytes = {
            ApplicationCryptoProfile.SM4_CBC_HMAC_SM3: 32,
            ApplicationCryptoProfile.SM4_GCM: 16,
            ApplicationCryptoProfile.AES_256_GCM: 16,
            ApplicationCryptoProfile.MOCK_AEAD: 32,
        }.get(action.crypto_profile, 0)
        wire_bytes = math.ceil(protected_payload + fragments * (480 + tag_bytes + (0 if action.crypto_profile is ApplicationCryptoProfile.NONE else 16)))

        comp_mib_s = {0: math.inf, 1: 120.0, 2: 60.0, 3: 25.0}[action.compression_id]
        compression_s = 0.0 if math.isinf(comp_mib_s) else request.plain_bytes / (1024 * 1024) / comp_mib_s
        decompression_s = compression_s * 0.45
        crypto_rate = _crypto_mib_s(action.crypto_profile)
        encryption_s = 0.0 if math.isinf(crypto_rate) else compressed / (1024 * 1024) / crypto_rate
        decryption_s = encryption_s
        cpu_s = compression_s + decompression_s + encryption_s + decryption_s

        network_start = request.start_time_s + compression_s + encryption_s
        transmission_s = self.network_profile.transmit_duration(wire_bytes * 8, network_start)
        conditions = self.network_profile.conditions_at(network_start)
        deterministic_jitter = conditions.jitter_ms * (0.5 + 0.5 * math.sin(request.seed + request.block_id))
        feedback_s = (2 * conditions.delay_ms + deterministic_jitter) / 1000
        duration = max(cpu_s + transmission_s + feedback_s, 1e-6)
        bandwidth_bps = conditions.bandwidth_mbps * 1_000_000
        offered_bps = wire_bytes * 8 / max(transmission_s, 1e-6)
        queue_delay_ms = max(offered_bps / max(bandwidth_bps, 1.0) - 1.0, 0.0) * conditions.delay_ms
        cpu_percent = min(cpu_s / duration * 100, 100.0)
        goodput = request.plain_bytes * 8 / duration
        bytes_after = request.cumulative_plain_bytes + request.plain_bytes
        snapshot = TelemetrySnapshot(
            timestamp_s=request.start_time_s + duration,
            backend=self.name,
            transport="simulated_reliable_stream",
            block_id=request.block_id,
            file_size_bytes=request.file_size_bytes,
            bytes_sent=bytes_after,
            bytes_acked=bytes_after,
            goodput_bps=goodput,
            send_rate_bps=wire_bytes * 8 / duration,
            bandwidth_estimate_bps=bandwidth_bps,
            srtt_ms=2 * conditions.delay_ms + deterministic_jitter,
            min_rtt_ms=2 * conditions.delay_ms,
            rttvar_ms=conditions.jitter_ms,
            loss_rate=conditions.loss_rate,
            reorder_rate=conditions.reorder_rate,
            duplicate_rate=conditions.duplicate_rate,
            retransmissions=math.ceil(fragments * conditions.loss_rate),
            timeout_count=1 if conditions.loss_rate >= 0.15 else 0,
            pto_count=1 if conditions.loss_rate >= 0.10 else 0,
            cwnd_bytes=max(2 * action.fragment_size, 12000),
            bytes_in_flight=min(wire_bytes, max(2 * action.fragment_size, 12000)),
            pacing_rate_bps=bandwidth_bps,
            delivery_rate_bps=wire_bytes * 8 / max(transmission_s, 1e-6),
            app_feedback_delay_ms=feedback_s * 1000,
            queue_delay_ms=queue_delay_ms,
            cpu_percent=cpu_percent,
            memory_mib=(request.plain_bytes + compressed + 3 * action.fragment_size) / (1024 * 1024),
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
        return StepResult(duration, wire_bytes, compressed, cpu_s, snapshot)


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
            block_id=request.block_id,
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

