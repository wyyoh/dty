"""Route-B analytical delay model for application-layer whole-fragment ARQ.

Packet loss is mapped to an application-fragment attempt failure.  The model
does not represent the packet-level recovery implemented inside reliable TCP
or QUIC streams; those transports require separate full-stack measurements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .encryption import EncryptionResult
from .environment import NetworkEnvironment
from .fragmentation import FragmentationResult


@dataclass(frozen=True)
class TransmissionResult:
    original_size_bytes: int
    compressed_size_bytes: int
    transmitted_size_bytes: int
    fragment_size_bytes: int
    fragment_count: int
    bandwidth_bytes_per_second: float
    rtt_seconds: float
    loss_rate: float
    compression_time_seconds: float
    fragmentation_time_seconds: float
    encryption_time_seconds: float
    decryption_time_seconds: float
    handshake_time_seconds: float
    transmission_time_seconds: float
    retransmission_time_seconds: float
    receiving_time_seconds: float
    total_time_seconds: float
    throughput_mbps: float
    retransmission_overhead_bytes: float
    retransmission_overhead_seconds: float
    expected_retransmission_count: float
    delivery_success_probability: float
    effective_pipeline_depth: float
    network_packet_payload_bytes: int
    packets_per_fragment: int
    effective_fragment_loss_rate: float
    recovery_semantics: str = "application_fragment_arq"
    detail_breakdown: dict[str, float | str] = field(default_factory=dict)

    @property
    def payload_size_bytes(self) -> int:
        return self.compressed_size_bytes

    @property
    def network_time_seconds(self) -> float:
        return self.transmission_time_seconds

    @property
    def protocol_latency_seconds(self) -> float:
        raw = self.transmitted_size_bytes / self.bandwidth_bytes_per_second
        return max(0.0, self.transmission_time_seconds - raw)

    @property
    def total_time(self) -> float:
        return self.total_time_seconds

    @property
    def transmission_time(self) -> float:
        return self.transmission_time_seconds

    @property
    def retransmission_overhead(self) -> float:
        return self.retransmission_overhead_seconds

    @property
    def throughput(self) -> float:
        return self.throughput_mbps


class TransmissionModel:
    """Calculate delay for pipelined application-layer whole-fragment ARQ."""

    def __init__(
        self,
        *,
        effective_pipeline_depth: float = 20.0,
        recovery_cost_per_fragment_seconds: float = 0.00002,
        recovery_fixed_seconds: float = 0.0,
        recovery_cost_per_byte_seconds: float = 0.0,
        max_retries: int | None = None,
        network_packet_payload_bytes: int = 1400,
        recovery_semantics: str = "application_fragment_arq",
        rtt_alpha: float | None = None,
    ) -> None:
        if rtt_alpha is not None:
            if rtt_alpha <= 0:
                raise ValueError("rtt_alpha must be positive when supplied.")
            effective_pipeline_depth = 1.0 / rtt_alpha
        if effective_pipeline_depth <= 0:
            raise ValueError("effective_pipeline_depth must be positive.")
        if recovery_cost_per_fragment_seconds < 0:
            raise ValueError("recovery_cost_per_fragment_seconds must be non-negative.")
        if recovery_fixed_seconds < 0 or recovery_cost_per_byte_seconds < 0:
            raise ValueError("recovery fixed and per-byte costs must be non-negative.")
        if max_retries is not None and max_retries < 0:
            raise ValueError("max_retries must be non-negative or None.")
        if network_packet_payload_bytes <= 0:
            raise ValueError("network_packet_payload_bytes must be positive.")
        if recovery_semantics != "application_fragment_arq":
            raise ValueError(
                "TransmissionModel supports only application_fragment_arq; "
                "use real protocol measurements for reliable TCP/QUIC streams."
            )
        self.effective_pipeline_depth = float(effective_pipeline_depth)
        self.rtt_alpha = 1.0 / self.effective_pipeline_depth
        self.recovery_cost_per_fragment_seconds = recovery_cost_per_fragment_seconds
        self.recovery_fixed_seconds = recovery_fixed_seconds
        self.recovery_cost_per_byte_seconds = recovery_cost_per_byte_seconds
        self.max_retries = max_retries
        self.network_packet_payload_bytes = int(network_packet_payload_bytes)
        self.recovery_semantics = recovery_semantics

    def _retry_factor(self, fragment_loss_rate: float) -> float:
        if fragment_loss_rate == 0:
            return 0.0
        if fragment_loss_rate >= 1.0:
            return math.inf
        if self.max_retries is None:
            return fragment_loss_rate / (1.0 - fragment_loss_rate)
        return sum(
            fragment_loss_rate**attempt for attempt in range(1, self.max_retries + 1)
        )

    def _success_probability(self, fragment_loss_rate: float, fragment_count: int) -> float:
        if self.max_retries is None:
            return 1.0 if fragment_loss_rate < 1.0 else 0.0
        per_fragment = 1.0 - fragment_loss_rate ** (self.max_retries + 1)
        return per_fragment**fragment_count

    def _fragment_loss_rate(
        self, *, application_bytes: int, fragment_count: int, packet_loss_rate: float,
    ) -> tuple[int, float]:
        """Map packet loss to a fragment-attempt failure probability.

        A fragment attempt succeeds only when all network packets carrying the
        average wire-format fragment arrive.  The average approximation is
        explicit because the final fragment can be shorter.
        """

        average_wire_bytes = application_bytes / fragment_count
        packets_per_fragment = max(
            1, math.ceil(average_wire_bytes / self.network_packet_payload_bytes)
        )
        if packet_loss_rate == 0:
            return packets_per_fragment, 0.0
        per_attempt_success = math.exp(
            packets_per_fragment * math.log1p(-packet_loss_rate)
        )
        fragment_loss_rate = 1.0 - per_attempt_success
        return packets_per_fragment, min(1.0, max(0.0, fragment_loss_rate))

    def calculate(
        self,
        *,
        original_size_bytes: int,
        compressed_size_bytes: int,
        fragment_size_bytes: int,
        fragment_count: int,
        bandwidth_bytes_per_second: float,
        rtt_seconds: float,
        loss_rate: float,
        compression_time_seconds: float,
        fragmentation_time_seconds: float,
        encryption_time_seconds: float,
        transmitted_size_bytes: int | None = None,
        decryption_time_seconds: float = 0.0,
        handshake_round_trips: float = 0.0,
        handshake_bytes: int = 0,
    ) -> TransmissionResult:
        if original_size_bytes <= 0 or compressed_size_bytes <= 0:
            raise ValueError("file sizes must be positive.")
        if fragment_size_bytes <= 0 or fragment_count <= 0:
            raise ValueError("fragment size and count must be positive.")
        if bandwidth_bytes_per_second <= 0:
            raise ValueError("bandwidth must be positive.")
        if rtt_seconds < 0 or not 0 <= loss_rate < 1:
            raise ValueError("invalid RTT or loss rate.")
        for value in (
            compression_time_seconds, fragmentation_time_seconds,
            encryption_time_seconds, decryption_time_seconds, handshake_round_trips,
        ):
            if value < 0:
                raise ValueError("time components and handshake rounds must be non-negative.")

        transmitted_size = transmitted_size_bytes or compressed_size_bytes
        if handshake_bytes < 0 or handshake_bytes > transmitted_size:
            raise ValueError("handshake_bytes must be between zero and transmitted_size_bytes.")
        application_bytes = transmitted_size - handshake_bytes
        pipeline_windows = math.ceil(fragment_count / self.effective_pipeline_depth)
        handshake_time = handshake_round_trips * rtt_seconds
        transmission_time = (
            transmitted_size / bandwidth_bytes_per_second
            + pipeline_windows * rtt_seconds
        )
        packets_per_fragment, fragment_loss_rate = self._fragment_loss_rate(
            application_bytes=application_bytes,
            fragment_count=fragment_count,
            packet_loss_rate=loss_rate,
        )
        retry_factor = self._retry_factor(fragment_loss_rate)
        expected_retransmission_count = fragment_count * retry_factor
        retransmission_bytes = application_bytes * retry_factor
        retransmission_time = (
            retransmission_bytes / bandwidth_bytes_per_second
            + expected_retransmission_count * rtt_seconds
        )
        receiving_time = (
            self.recovery_fixed_seconds
            + compressed_size_bytes * self.recovery_cost_per_byte_seconds
            + fragment_count * self.recovery_cost_per_fragment_seconds
        )
        success_probability = self._success_probability(fragment_loss_rate, fragment_count)
        total_time = sum((
            compression_time_seconds,
            fragmentation_time_seconds,
            encryption_time_seconds,
            handshake_time,
            transmission_time,
            retransmission_time,
            decryption_time_seconds,
            receiving_time,
        ))
        throughput = original_size_bytes * 8 / total_time / 1_000_000 if total_time > 0 else 0.0
        detail = {
            "T_comp": compression_time_seconds,
            "T_frag": fragmentation_time_seconds,
            "T_enc": encryption_time_seconds,
            "T_handshake": handshake_time,
            "T_trans": transmission_time,
            "T_retrans": retransmission_time,
            "T_dec_auth": decryption_time_seconds,
            "T_recv": receiving_time,
            "T_total": total_time,
            "packet_loss_rate": loss_rate,
            "fragment_loss_rate": fragment_loss_rate,
            "recovery_semantics": self.recovery_semantics,
        }
        return TransmissionResult(
            original_size_bytes=original_size_bytes,
            compressed_size_bytes=compressed_size_bytes,
            transmitted_size_bytes=transmitted_size,
            fragment_size_bytes=fragment_size_bytes,
            fragment_count=fragment_count,
            bandwidth_bytes_per_second=bandwidth_bytes_per_second,
            rtt_seconds=rtt_seconds,
            loss_rate=loss_rate,
            compression_time_seconds=compression_time_seconds,
            fragmentation_time_seconds=fragmentation_time_seconds,
            encryption_time_seconds=encryption_time_seconds,
            decryption_time_seconds=decryption_time_seconds,
            handshake_time_seconds=handshake_time,
            transmission_time_seconds=transmission_time,
            retransmission_time_seconds=retransmission_time,
            receiving_time_seconds=receiving_time,
            total_time_seconds=total_time,
            throughput_mbps=throughput,
            retransmission_overhead_bytes=retransmission_bytes,
            retransmission_overhead_seconds=retransmission_time,
            expected_retransmission_count=expected_retransmission_count,
            delivery_success_probability=success_probability,
            effective_pipeline_depth=self.effective_pipeline_depth,
            network_packet_payload_bytes=self.network_packet_payload_bytes,
            packets_per_fragment=packets_per_fragment,
            effective_fragment_loss_rate=fragment_loss_rate,
            recovery_semantics=self.recovery_semantics,
            detail_breakdown=detail,
        )

    def estimate(
        self,
        *,
        original_file_size_bytes: int,
        fragmentation_result: FragmentationResult,
        environment: NetworkEnvironment,
        compression_time_seconds: float = 0.0,
        fragmentation_time_seconds: float | None = None,
        encryption_time_seconds: float = 0.0,
        encryption_result: EncryptionResult | None = None,
    ) -> TransmissionResult:
        frag_time = (
            fragmentation_result.fragmentation_time_seconds
            if fragmentation_time_seconds is None else fragmentation_time_seconds
        )
        transmitted_size = fragmentation_result.total_transmitted_size_bytes
        decryption_time = 0.0
        handshake_round_trips = 0.0
        handshake_bytes = 0
        if encryption_result is not None:
            transmitted_size = (
                encryption_result.ciphertext_size_bytes
                + fragmentation_result.fragmentation_overhead_bytes
                + encryption_result.handshake_bytes
            )
            encryption_time_seconds = encryption_result.encryption_time_seconds
            decryption_time = encryption_result.decryption_time_seconds
            handshake_round_trips = encryption_result.handshake_round_trips
            handshake_bytes = encryption_result.handshake_bytes
        return self.calculate(
            original_size_bytes=original_file_size_bytes,
            compressed_size_bytes=fragmentation_result.payload_size_bytes,
            transmitted_size_bytes=transmitted_size,
            fragment_size_bytes=fragmentation_result.fragment_size_bytes,
            fragment_count=fragmentation_result.fragment_count,
            bandwidth_bytes_per_second=environment.bandwidth_bytes_per_second,
            rtt_seconds=environment.rtt_seconds,
            loss_rate=environment.loss_rate,
            compression_time_seconds=compression_time_seconds,
            fragmentation_time_seconds=frag_time,
            encryption_time_seconds=encryption_time_seconds,
            decryption_time_seconds=decryption_time,
            handshake_round_trips=handshake_round_trips,
            handshake_bytes=handshake_bytes,
        )
