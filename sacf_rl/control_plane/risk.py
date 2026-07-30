"""Runtime degradation guard with deterministic fallback triggers."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.telemetry import TelemetrySnapshot


@dataclass(frozen=True, slots=True)
class RiskConfig:
    inference_timeout_ms: float = 20.0
    low_goodput_ratio: float = 0.70
    low_goodput_windows: int = 2
    srtt_multiplier: float = 3.0
    cpu_percent_limit: float = 90.0
    queue_growth_limit_ms: float = 100.0
    ood_threshold: float = 4.0
    max_switches_per_8_blocks: int = 4


@dataclass(frozen=True, slots=True)
class GuardAssessment:
    """Whether a candidate must be replaced and the observable reasons."""

    fallback: bool
    reasons: tuple[str, ...]


class RiskGuard:
    """Track window deltas without treating cumulative counters as repeated events."""

    REASON_ORDER = (
        "inference_timeout",
        "illegal_action_or_schema",
        "sustained_goodput_degradation",
        "srtt_inflation",
        "transport_timeout_or_pto",
        "cpu_pressure",
        "queue_growth",
        "processing_or_auth_failure",
        "out_of_distribution",
        "excessive_switching",
    )

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        self.reset()

    def reset(self) -> None:
        self._low_goodput_windows = 0
        self._minimum_srtt_ms: float | None = None
        self._last_timeout_count = 0
        self._last_pto_count = 0
        self._last_failure_count = 0
        self._last_queue_delay_ms: float | None = None

    def assess(
        self,
        snapshot: TelemetrySnapshot,
        *,
        candidate_action_id: int,
        action_mask: np.ndarray,
        codec: ActionCodec,
        schema_valid: bool,
        inference_ms: float,
        baseline_goodput_bps: float | None,
        ood_score: float | None,
        switches_last_8_blocks: int,
    ) -> GuardAssessment:
        reasons: set[str] = set()
        if not math.isfinite(inference_ms) or inference_ms > self.config.inference_timeout_ms:
            reasons.add("inference_timeout")
        mask = np.asarray(action_mask, dtype=np.bool_)
        action_valid = (
            schema_valid
            and codec.validate(candidate_action_id)
            and mask.shape == (len(codec),)
            and bool(mask[candidate_action_id])
        )
        if not action_valid:
            reasons.add("illegal_action_or_schema")

        if baseline_goodput_bps and snapshot.goodput_bps is not None:
            if snapshot.goodput_bps < self.config.low_goodput_ratio * baseline_goodput_bps:
                self._low_goodput_windows += 1
            else:
                self._low_goodput_windows = 0
            if self._low_goodput_windows >= self.config.low_goodput_windows:
                reasons.add("sustained_goodput_degradation")
        else:
            self._low_goodput_windows = 0

        if snapshot.srtt_ms is not None:
            previous_min = self._minimum_srtt_ms
            if previous_min is not None and snapshot.srtt_ms > self.config.srtt_multiplier * previous_min:
                reasons.add("srtt_inflation")
            self._minimum_srtt_ms = snapshot.srtt_ms if previous_min is None else min(previous_min, snapshot.srtt_ms)

        timeouts = snapshot.timeout_count or 0
        ptos = snapshot.pto_count or 0
        if timeouts > self._last_timeout_count or ptos > self._last_pto_count:
            reasons.add("transport_timeout_or_pto")
        self._last_timeout_count = timeouts
        self._last_pto_count = ptos

        if snapshot.cpu_percent is not None and snapshot.cpu_percent > self.config.cpu_percent_limit:
            reasons.add("cpu_pressure")
        if snapshot.queue_delay_ms is not None:
            if (
                self._last_queue_delay_ms is not None
                and snapshot.queue_delay_ms - self._last_queue_delay_ms > self.config.queue_growth_limit_ms
            ):
                reasons.add("queue_growth")
            self._last_queue_delay_ms = snapshot.queue_delay_ms

        failures = snapshot.authentication_failures + snapshot.decryption_failures + snapshot.decompression_failures
        if failures > self._last_failure_count:
            reasons.add("processing_or_auth_failure")
        self._last_failure_count = failures

        if ood_score is not None and (not math.isfinite(ood_score) or ood_score > self.config.ood_threshold):
            reasons.add("out_of_distribution")
        if switches_last_8_blocks > self.config.max_switches_per_8_blocks:
            reasons.add("excessive_switching")
        ordered = tuple(reason for reason in self.REASON_ORDER if reason in reasons)
        return GuardAssessment(bool(ordered), ordered)

