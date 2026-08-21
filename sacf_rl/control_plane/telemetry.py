"""Unified read-only telemetry contract for simulation, loopback, TCP, and QUIC."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any


def _finite_nonnegative(value: float | int | None, name: str) -> None:
    if value is not None and (not math.isfinite(float(value)) or float(value) < 0):
        raise ValueError(f"{name} must be finite and non-negative when present")


def _rate(value: float | None, name: str) -> None:
    if value is not None and (not math.isfinite(value) or not 0.0 <= value <= 1.0):
        raise ValueError(f"{name} must be in [0, 1] when present")


@dataclass(frozen=True, slots=True)
class TelemetrySnapshot:
    """One receiver-confirmed decision-boundary telemetry record.

    ``goodput_bps`` and ``send_rate_bps`` describe the just-completed block.
    ``retransmissions`` is the interval delta since the preceding boundary,
    never a connection-lifetime counter.  ``bytes_in_flight`` is an
    instantaneous boundary sample; a measured/modelled interval peak is kept
    separately in ``peak_bytes_in_flight``.  Unavailable values remain
    ``None``.  Only the explicitly enumerated v3 features in ``state.py`` enter
    the learning observation; all other fields are audit/guard evidence.
    """

    timestamp_s: float
    backend: str
    transport: str
    block_id: int
    file_size_bytes: int
    bytes_sent: int
    bytes_acked: int
    goodput_bps: float | None = None
    send_rate_bps: float | None = None
    bandwidth_estimate_bps: float | None = None
    srtt_ms: float | None = None
    min_rtt_ms: float | None = None
    rttvar_ms: float | None = None
    loss_rate: float | None = None
    reorder_rate: float | None = None
    duplicate_rate: float | None = None
    retransmissions: int | None = None
    timeout_count: int | None = None
    pto_count: int | None = None
    cwnd_bytes: int | None = None
    bytes_in_flight: int | None = None
    peak_bytes_in_flight: int | None = None
    pacing_rate_bps: float | None = None
    delivery_rate_bps: float | None = None
    app_feedback_delay_ms: float | None = None
    queue_delay_ms: float | None = None
    cpu_percent: float | None = None
    memory_mib: float | None = None
    compression_mbps: float | None = None
    encryption_mbps: float | None = None
    decryption_mbps: float | None = None
    content_entropy_bits: float | None = None
    compressibility: float | None = None
    current_compression_id: int = 0
    current_fragment_size: int = 65536
    current_crypto_profile: str = "NONE"
    config_version: int = 1
    key_epoch: int = 0
    blocks_since_switch: int = 0
    authentication_failures: int = 0
    decryption_failures: int = 0
    decompression_failures: int = 0

    def __post_init__(self) -> None:
        _finite_nonnegative(self.timestamp_s, "timestamp_s")
        if not self.backend or not self.transport:
            raise ValueError("backend and transport must be non-empty")
        for name in (
            "block_id", "file_size_bytes", "bytes_sent", "bytes_acked", "current_compression_id",
            "current_fragment_size", "config_version", "key_epoch", "blocks_since_switch",
            "authentication_failures", "decryption_failures", "decompression_failures",
        ):
            _finite_nonnegative(getattr(self, name), name)
        for name in (
            "goodput_bps", "send_rate_bps", "bandwidth_estimate_bps", "srtt_ms", "min_rtt_ms",
            "rttvar_ms", "retransmissions", "timeout_count", "pto_count", "cwnd_bytes",
            "bytes_in_flight", "peak_bytes_in_flight", "pacing_rate_bps", "delivery_rate_bps", "app_feedback_delay_ms",
            "queue_delay_ms", "cpu_percent", "memory_mib", "compression_mbps", "encryption_mbps",
            "decryption_mbps", "content_entropy_bits",
        ):
            _finite_nonnegative(getattr(self, name), name)
        for name in ("loss_rate", "reorder_rate", "duplicate_rate", "compressibility"):
            _rate(getattr(self, name), name)
        if self.cpu_percent is not None and self.cpu_percent > 100:
            raise ValueError("cpu_percent must be <= 100")
        if self.content_entropy_bits is not None and self.content_entropy_bits > 8:
            raise ValueError("content_entropy_bits must be <= 8")
        if self.bytes_acked > self.bytes_sent:
            raise ValueError("bytes_acked cannot exceed bytes_sent")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable mapping without inventing missing values."""

        return asdict(self)
