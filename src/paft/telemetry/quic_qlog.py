"""QUIC recovery telemetry accumulator and qlog reader."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Iterable

from ..domain import NetworkObservation


def _event_parts(event: Any) -> tuple[float, str, dict[str, Any]]:
    if isinstance(event, dict):
        return (
            float(event.get("time", 0.0)),
            str(event.get("name", "")),
            dict(event.get("data") or {}),
        )
    if isinstance(event, list) and len(event) >= 4:
        return float(event[0]), f"{event[1]}:{event[2]}", dict(event[3] or {})
    raise ValueError(f"unsupported qlog event shape: {event!r}")


def iter_qlog_events(payload: dict[str, Any]) -> Iterable[tuple[float, str, dict[str, Any]]]:
    traces = payload.get("traces")
    if isinstance(traces, list):
        for trace in traces:
            for event in trace.get("events", []):
                yield _event_parts(event)
        return
    for event in payload.get("events", []):
        yield _event_parts(event)


class QuicQlogTelemetry:
    """Build a common observation from aioquic/qlog recovery events."""

    def __init__(self) -> None:
        self._first_time_ms: float | None = None
        self._last_time_ms: float | None = None
        self._srtt_ms: float | None = None
        self._rttvar_ms: float | None = None
        self._cwnd_bytes: int | None = None
        self._bytes_in_flight: int | None = None
        self._delivery_rate_mbps: float | None = None
        self._packet_losses = 0
        self._consecutive_losses = 0
        self._max_consecutive_losses = 0
        self._event_count = 0

    @staticmethod
    def _metric_ms(value: Any) -> float | None:
        if value is None:
            return None
        number = float(value)
        return number / 1000 if number > 10000 else number

    def ingest(self, timestamp_ms: float, name: str, data: dict[str, Any]) -> None:
        self._first_time_ms = timestamp_ms if self._first_time_ms is None else min(self._first_time_ms, timestamp_ms)
        self._last_time_ms = timestamp_ms if self._last_time_ms is None else max(self._last_time_ms, timestamp_ms)
        self._event_count += 1
        if name == "recovery:metrics_updated":
            self._srtt_ms = self._metric_ms(data.get("smoothed_rtt")) or self._srtt_ms
            self._rttvar_ms = self._metric_ms(data.get("rtt_variance")) or self._rttvar_ms
            congestion_window = data.get("cwnd", data.get("congestion_window"))
            if congestion_window is not None:
                self._cwnd_bytes = int(congestion_window)
            if data.get("bytes_in_flight") is not None:
                self._bytes_in_flight = int(data["bytes_in_flight"])
            if data.get("delivery_rate") is not None:
                rate = float(data["delivery_rate"])
                self._delivery_rate_mbps = rate * 8 / 1e6
            self._consecutive_losses = 0
        elif name == "recovery:packet_lost":
            self._packet_losses += 1
            self._consecutive_losses += 1
            self._max_consecutive_losses = max(
                self._max_consecutive_losses, self._consecutive_losses
            )
        elif name in {"recovery:packet_acked", "transport:packet_received"}:
            self._consecutive_losses = 0

    def snapshot(
        self,
        *,
        remaining_bytes: int = 0,
        timestamp_ns: int | None = None,
    ) -> NetworkObservation:
        now_ns = time.monotonic_ns() if timestamp_ns is None else timestamp_ns
        elapsed_s = 0.0
        if self._first_time_ms is not None and self._last_time_ms is not None:
            elapsed_s = max(0.0, (self._last_time_ms - self._first_time_ms) / 1000)
        loss_rate_hz = self._packet_losses / elapsed_s if elapsed_s > 0 else 0.0
        burst_score = min(
            1.0,
            self._max_consecutive_losses / max(1, self._event_count),
        )
        return NetworkObservation(
            monotonic_ns=now_ns,
            protocol="quic_v1_tls13",
            source="quic_qlog",
            remaining_bytes=remaining_bytes,
            srtt_ms=self._srtt_ms,
            rttvar_ms=self._rttvar_ms,
            delivery_rate_mbps=self._delivery_rate_mbps,
            loss_event_rate_hz=loss_rate_hz,
            burst_score=burst_score,
            cwnd_bytes=self._cwnd_bytes,
            bytes_in_flight=self._bytes_in_flight,
            retransmissions=self._packet_losses,
            metadata={
                "qlog_events": self._event_count,
                "packet_loss_events": self._packet_losses,
                "elapsed_qlog_seconds": elapsed_s,
            },
        )

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "QuicQlogTelemetry":
        telemetry = cls()
        for timestamp_ms, name, data in iter_qlog_events(payload):
            telemetry.ingest(timestamp_ms, name, data)
        if telemetry._event_count == 0:
            raise ValueError("qlog contains no events")
        return telemetry

    @classmethod
    def from_file(cls, path: Path) -> "QuicQlogTelemetry":
        return cls.from_payload(json.loads(path.read_text(encoding="utf-8")))
