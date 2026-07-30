"""Protocol-neutral telemetry derived from application send/ACK events."""

from __future__ import annotations

import csv
import time
from collections import deque
from pathlib import Path
from typing import Any, Iterable

from ..domain import NetworkObservation


class AppAckTelemetry:
    """Estimate RTT, delivery rate, inflight bytes, and burstiness.

    The estimator is intentionally protocol-neutral, providing a common
    fallback when TCP_INFO or live QUIC recovery metrics are unavailable.
    """

    def __init__(
        self,
        *,
        protocol: str,
        window_seconds: float = 10.0,
        srtt_alpha: float = 0.125,
        rttvar_beta: float = 0.25,
    ) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        if not 0 < srtt_alpha <= 1 or not 0 < rttvar_beta <= 1:
            raise ValueError("EWMA coefficients must be in (0, 1]")
        self.protocol = protocol
        self.window_ns = int(window_seconds * 1e9)
        self.srtt_alpha = srtt_alpha
        self.rttvar_beta = rttvar_beta
        self._sent: dict[int, tuple[int, int]] = {}
        self._acked: deque[tuple[int, int]] = deque()
        self._outcomes: deque[tuple[int, bool]] = deque()
        self._srtt_ms: float | None = None
        self._rttvar_ms: float | None = None
        self._loss_events = 0
        self._latest_event_ns: int | None = None

    @property
    def latest_event_ns(self) -> int | None:
        """Return the latest event timestamp, useful for deterministic replay."""

        return self._latest_event_ns

    def _record_event_time(self, timestamp_ns: int) -> None:
        self._latest_event_ns = (
            timestamp_ns
            if self._latest_event_ns is None
            else max(self._latest_event_ns, timestamp_ns)
        )

    def _prune(self, now_ns: int) -> None:
        cutoff = now_ns - self.window_ns
        while self._acked and self._acked[0][0] < cutoff:
            self._acked.popleft()
        while self._outcomes and self._outcomes[0][0] < cutoff:
            self._outcomes.popleft()

    def record_send(self, sequence: int, payload_bytes: int, *, timestamp_ns: int | None = None) -> None:
        if sequence in self._sent:
            raise ValueError(f"sequence {sequence} is already in flight")
        if payload_bytes < 0:
            raise ValueError("payload_bytes must be non-negative")
        now_ns = time.monotonic_ns() if timestamp_ns is None else timestamp_ns
        self._record_event_time(now_ns)
        self._sent[sequence] = (now_ns, payload_bytes)
        self._prune(now_ns)

    def record_ack(self, sequence: int, *, timestamp_ns: int | None = None) -> float:
        if sequence not in self._sent:
            raise KeyError(f"sequence {sequence} has no matching send event")
        now_ns = time.monotonic_ns() if timestamp_ns is None else timestamp_ns
        self._record_event_time(now_ns)
        sent_ns, payload_bytes = self._sent.pop(sequence)
        if now_ns < sent_ns:
            raise ValueError("ACK timestamp precedes send timestamp")
        rtt_ms = (now_ns - sent_ns) / 1e6
        if self._srtt_ms is None:
            self._srtt_ms = rtt_ms
            self._rttvar_ms = rtt_ms / 2
        else:
            assert self._rttvar_ms is not None
            deviation = abs(self._srtt_ms - rtt_ms)
            self._rttvar_ms = (
                (1 - self.rttvar_beta) * self._rttvar_ms
                + self.rttvar_beta * deviation
            )
            self._srtt_ms = (
                (1 - self.srtt_alpha) * self._srtt_ms
                + self.srtt_alpha * rtt_ms
            )
        self._acked.append((now_ns, payload_bytes))
        self._outcomes.append((now_ns, True))
        self._prune(now_ns)
        return rtt_ms

    def record_loss(self, *, timestamp_ns: int | None = None) -> None:
        now_ns = time.monotonic_ns() if timestamp_ns is None else timestamp_ns
        self._record_event_time(now_ns)
        self._loss_events += 1
        self._outcomes.append((now_ns, False))
        self._prune(now_ns)

    def _delivery_rate_mbps(self) -> float | None:
        if len(self._acked) < 2:
            return None
        acked = list(self._acked)
        elapsed_ns = acked[-1][0] - acked[0][0]
        if elapsed_ns <= 0:
            return None
        delivered_bytes = sum(item[1] for item in acked[1:])
        return delivered_bytes * 8 * 1e3 / elapsed_ns

    def _loss_rate_hz(self) -> float:
        if len(self._outcomes) < 2:
            return 0.0
        elapsed_s = (self._outcomes[-1][0] - self._outcomes[0][0]) / 1e9
        if elapsed_s <= 0:
            return 0.0
        losses = sum(not success for _, success in self._outcomes)
        return losses / elapsed_s

    def _burst_score(self) -> float:
        if not self._outcomes:
            return 0.0
        longest = current = 0
        for _, success in self._outcomes:
            if success:
                current = 0
            else:
                current += 1
                longest = max(longest, current)
        return min(1.0, longest / max(1, len(self._outcomes)))

    def snapshot(
        self,
        *,
        remaining_bytes: int = 0,
        timestamp_ns: int | None = None,
    ) -> NetworkObservation:
        now_ns = time.monotonic_ns() if timestamp_ns is None else timestamp_ns
        self._prune(now_ns)
        return NetworkObservation(
            monotonic_ns=now_ns,
            protocol=self.protocol,
            source="application_ack",
            remaining_bytes=remaining_bytes,
            app_feedback_delay_ms=self._srtt_ms,
            app_feedback_jitter_ms=self._rttvar_ms,
            delivery_rate_mbps=self._delivery_rate_mbps(),
            loss_event_rate_hz=self._loss_rate_hz(),
            burst_score=self._burst_score(),
            bytes_in_flight=sum(payload_bytes for _, payload_bytes in self._sent.values()),
            retransmissions=self._loss_events,
            metadata={
                "acked_events_in_window": len(self._acked),
                "outcomes_in_window": len(self._outcomes),
                "inflight_fragments": len(self._sent),
                "delay_semantics": "application_send_to_application_ack",
            },
        )

    @classmethod
    def from_trace_rows(
        cls,
        rows: Iterable[dict[str, Any]],
        *,
        protocol: str,
    ) -> "AppAckTelemetry":
        materialized = list(rows)
        if not materialized:
            raise ValueError("trace contains no rows")
        events: list[tuple[int, int, str, int]] = []
        for row in materialized:
            sequence = int(row["sequence"])
            payload_bytes = int(row["payload_bytes"])
            events.append((int(row["send_ns"]), sequence, "send", payload_bytes))
            events.append((int(row["ack_ns"]), sequence, "ack", payload_bytes))
        events.sort(key=lambda item: (item[0], 0 if item[2] == "send" else 1))
        duration_ns = max(1, events[-1][0] - events[0][0])
        estimator = cls(protocol=protocol, window_seconds=duration_ns / 1e9 + 1)
        for timestamp_ns, sequence, event, payload_bytes in events:
            if event == "send":
                estimator.record_send(sequence, payload_bytes, timestamp_ns=timestamp_ns)
            else:
                estimator.record_ack(sequence, timestamp_ns=timestamp_ns)
        return estimator

    @classmethod
    def from_trace_csv(cls, path: Path, *, protocol: str | None = None) -> "AppAckTelemetry":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
        inferred_protocol = protocol or (rows[0].get("protocol") if rows else None)
        return cls.from_trace_rows(rows, protocol=inferred_protocol or "unknown")
