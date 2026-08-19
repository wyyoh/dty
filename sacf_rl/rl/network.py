"""Validated deterministic weak-network timelines and capacity integration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


@dataclass(frozen=True, slots=True)
class NetworkConditions:
    bandwidth_mbps: float
    delay_ms: float
    loss_rate: float
    jitter_ms: float
    reorder_rate: float
    duplicate_rate: float

    @property
    def effective_bps(self) -> float:
        usable = self.bandwidth_mbps * 1_000_000 * max(1.0 - self.loss_rate, 0.01)
        return usable / (1.0 + self.duplicate_rate + 0.1 * self.reorder_rate)


@dataclass(frozen=True, slots=True)
class WeightedNetworkConditions:
    """Time-weighted conditions over an actual simulated interval."""

    duration_s: float
    bandwidth_mbps: float
    delay_ms: float
    loss_rate: float
    jitter_ms: float
    reorder_rate: float
    duplicate_rate: float


@dataclass(frozen=True, slots=True)
class NetworkSegment:
    start_s: float
    end_s: float
    conditions: NetworkConditions


@dataclass(frozen=True, slots=True)
class NetworkProfile:
    """A piecewise-constant capacity/delay/loss trace."""

    name: str
    segments: tuple[NetworkSegment, ...]

    @property
    def duration_s(self) -> float:
        return self.segments[-1].end_s

    def conditions_at(self, elapsed_s: float) -> NetworkConditions:
        if elapsed_s < 0:
            raise ValueError("elapsed_s must be non-negative")
        for segment in self.segments:
            if elapsed_s < segment.end_s:
                return segment.conditions
        return self.segments[-1].conditions

    def transmit_duration(self, bits: float, start_s: float) -> float:
        """Integrate bytes across timeline transitions; hold final state after trace end."""

        if bits < 0 or start_s < 0:
            raise ValueError("bits and start_s must be non-negative")
        remaining = float(bits)
        cursor = float(start_s)
        while remaining > 1e-9:
            conditions = self.conditions_at(cursor)
            segment_end = next((segment.end_s for segment in self.segments if cursor < segment.end_s), None)
            if segment_end is None:
                return cursor - start_s + remaining / conditions.effective_bps
            available_time = max(segment_end - cursor, 0.0)
            capacity = conditions.effective_bps * available_time
            if remaining <= capacity or available_time == 0:
                return cursor - start_s + remaining / conditions.effective_bps
            remaining -= capacity
            cursor = segment_end
        return cursor - start_s

    def serialization_duration(self, bits: float, start_s: float) -> float:
        """Integrate raw link serialization without folding loss into capacity.

        Packet loss, duplication, congestion-window limits, and recovery are
        modeled by the protocol layer.  Keeping raw link capacity separate avoids
        counting loss once as reduced bandwidth and again as retransmitted packets.
        """

        if bits < 0 or start_s < 0:
            raise ValueError("bits and start_s must be non-negative")
        remaining = float(bits)
        cursor = float(start_s)
        while remaining > 1e-9:
            conditions = self.conditions_at(cursor)
            raw_bps = conditions.bandwidth_mbps * 1_000_000
            segment_end = next((segment.end_s for segment in self.segments if cursor < segment.end_s), None)
            if segment_end is None:
                return cursor - start_s + remaining / raw_bps
            available_time = max(segment_end - cursor, 0.0)
            capacity = raw_bps * available_time
            if remaining <= capacity or available_time == 0:
                return cursor - start_s + remaining / raw_bps
            remaining -= capacity
            cursor = segment_end
        return cursor - start_s

    def average_conditions(self, start_s: float, end_s: float) -> WeightedNetworkConditions:
        """Return time-weighted telemetry, including intervals past trace end."""

        if start_s < 0 or end_s <= start_s:
            raise ValueError("condition interval must satisfy 0 <= start_s < end_s")
        cursor = float(start_s)
        totals = [0.0] * 6
        while cursor < end_s - 1e-12:
            conditions = self.conditions_at(cursor)
            segment_end = next((segment.end_s for segment in self.segments if cursor < segment.end_s), end_s)
            chunk_end = min(float(segment_end), end_s)
            if chunk_end <= cursor:
                chunk_end = end_s
            weight = chunk_end - cursor
            values = (
                conditions.bandwidth_mbps,
                conditions.delay_ms,
                conditions.loss_rate,
                conditions.jitter_ms,
                conditions.reorder_rate,
                conditions.duplicate_rate,
            )
            for index, value in enumerate(values):
                totals[index] += value * weight
            cursor = chunk_end
        duration = end_s - start_s
        averages = [value / duration for value in totals]
        return WeightedNetworkConditions(duration, *averages)


def _number(raw: Mapping[str, Any], key: str, minimum: float, maximum: float | None = None) -> float:
    value = raw.get(key)
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{key} must be numeric")
    number = float(value)
    if number < minimum or (maximum is not None and number > maximum):
        raise ValueError(f"{key} outside [{minimum}, {maximum}]")
    return number


def load_network_profiles(path: str | Path) -> dict[str, NetworkProfile]:
    """Load named profiles and reject incomplete or unphysical segments."""

    with Path(path).open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict) or raw.get("schema_version") != 1 or not isinstance(raw.get("profiles"), dict):
        raise ValueError("unsupported network-profile schema")
    profiles: dict[str, NetworkProfile] = {}
    for name, timeline in raw["profiles"].items():
        if not isinstance(name, str) or not name or not isinstance(timeline, list) or not timeline:
            raise ValueError("profile names and timelines must be non-empty")
        segments: list[NetworkSegment] = []
        cursor = 0.0
        for item in timeline:
            if not isinstance(item, Mapping):
                raise ValueError(f"profile {name} contains a non-mapping segment")
            duration = _number(item, "duration_s", 1e-6)
            conditions = NetworkConditions(
                bandwidth_mbps=_number(item, "bandwidth_mbps", 1e-6),
                delay_ms=_number(item, "delay_ms", 0),
                loss_rate=_number(item, "loss_rate", 0, 1),
                jitter_ms=_number(item, "jitter_ms", 0),
                reorder_rate=_number(item, "reorder_rate", 0, 1),
                duplicate_rate=_number(item, "duplicate_rate", 0, 1),
            )
            segments.append(NetworkSegment(cursor, cursor + duration, conditions))
            cursor += duration
        profiles[name] = NetworkProfile(name, tuple(segments))
    required = {"stable_good", "stable_weak", "bandwidth_drop", "rtt_spike", "burst_loss", "recovery", "mixed_mobile"}
    missing = required - profiles.keys()
    if missing:
        raise ValueError(f"required network profiles missing: {sorted(missing)}")
    return profiles
