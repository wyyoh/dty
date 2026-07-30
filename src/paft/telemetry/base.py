"""Telemetry provider contract."""

from __future__ import annotations

from typing import Protocol

from ..domain import NetworkObservation


class TelemetryUnavailableError(RuntimeError):
    """Raised when a platform or protocol cannot expose requested telemetry."""


class TelemetryProvider(Protocol):
    def snapshot(self, *, remaining_bytes: int = 0) -> NetworkObservation:
        """Return the most recent observation."""

