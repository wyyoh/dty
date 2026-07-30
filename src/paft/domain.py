"""Shared, serializable domain objects for protocol-aware control."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class NetworkObservation:
    """A point-in-time view of transport and application telemetry.

    Missing protocol-specific fields remain ``None``.  Consumers must not turn
    missing measurements into zero because that would assert evidence that was
    never observed.
    """

    monotonic_ns: int
    protocol: str
    source: str
    remaining_bytes: int = 0
    app_feedback_delay_ms: float | None = None
    app_feedback_jitter_ms: float | None = None
    srtt_ms: float | None = None
    rttvar_ms: float | None = None
    delivery_rate_mbps: float | None = None
    loss_event_rate_hz: float | None = None
    burst_score: float | None = None
    cwnd_bytes: int | None = None
    bytes_in_flight: int | None = None
    retransmissions: int | None = None
    metadata: dict[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.monotonic_ns < 0:
            raise ValueError("monotonic_ns must be non-negative")
        if not self.protocol.strip() or not self.source.strip():
            raise ValueError("protocol and source must be non-empty")
        if self.remaining_bytes < 0:
            raise ValueError("remaining_bytes must be non-negative")
        for name in (
            "app_feedback_delay_ms",
            "app_feedback_jitter_ms",
            "srtt_ms",
            "rttvar_ms",
            "delivery_rate_mbps",
            "loss_event_rate_hz",
            "burst_score",
        ):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and non-negative")
        if self.burst_score is not None and self.burst_score > 1:
            raise ValueError("burst_score must be between zero and one")
        for name in ("cwnd_bytes", "bytes_in_flight", "retransmissions"):
            value = getattr(self, name)
            if value is not None and value < 0:
                raise ValueError(f"{name} must be non-negative")

    def to_record(self) -> dict[str, Any]:
        return asdict(self)
