"""Runtime degradation guard with deterministic fallback triggers."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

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
    baseline_reference_max_age_blocks: int = 16
    baseline_reference_min_samples: int = 2


@dataclass(frozen=True, slots=True)
class GuardAssessment:
    """Whether a candidate must be replaced and the observable reasons."""

    fallback: bool
    reasons: tuple[str, ...]


@dataclass(slots=True)
class _BaselineEstimate:
    mean_bps: float
    variance: float
    samples: int
    last_block_id: int


class BaselineReferenceTracker:
    """Context-matched EWMA updated only by an action that was a baseline."""

    def __init__(
        self,
        *,
        alpha: float = 0.25,
        max_age_blocks: int = 16,
        min_samples: int = 2,
    ) -> None:
        if not 0 < alpha <= 1 or max_age_blocks < 1 or min_samples < 2:
            raise ValueError("invalid baseline reference tracker settings")
        self.alpha = alpha
        self.max_age_blocks = max_age_blocks
        self.min_samples = min_samples
        self._estimates: dict[tuple[object, ...], _BaselineEstimate] = {}

    @staticmethod
    def context_key(snapshot: TelemetrySnapshot, baseline_action_id: int) -> tuple[object, ...]:
        rtt_bucket = None if snapshot.srtt_ms is None else int(snapshot.srtt_ms // 25)
        bandwidth_bucket = (
            None
            if snapshot.bandwidth_estimate_bps is None
            else int(math.log2(max(snapshot.bandwidth_estimate_bps, 1.0)))
        )
        loss_bucket = None if snapshot.loss_rate is None else int(snapshot.loss_rate * 100 // 2)
        return (snapshot.backend, snapshot.transport, baseline_action_id, rtt_bucket, bandwidth_bucket, loss_bucket)

    def reset(self) -> None:
        self._estimates.clear()

    def update(
        self,
        snapshot: TelemetrySnapshot,
        *,
        baseline_action_id: int,
        executed_action_id: int,
    ) -> bool:
        value = snapshot.goodput_bps
        if executed_action_id != baseline_action_id or value is None or not math.isfinite(value) or value <= 0:
            return False
        key = self.context_key(snapshot, baseline_action_id)
        previous = self._estimates.get(key)
        if previous is None:
            self._estimates[key] = _BaselineEstimate(float(value), 0.0, 1, snapshot.block_id)
            return True
        delta = float(value) - previous.mean_bps
        mean = previous.mean_bps + self.alpha * delta
        variance = (1 - self.alpha) * (previous.variance + self.alpha * delta * delta)
        self._estimates[key] = _BaselineEstimate(mean, variance, previous.samples + 1, snapshot.block_id)
        return True

    def predict(self, snapshot: TelemetrySnapshot, baseline_action_id: int) -> float | None:
        estimate = self._estimates.get(self.context_key(snapshot, baseline_action_id))
        if (
            estimate is None
            or estimate.samples < self.min_samples
            or snapshot.block_id - estimate.last_block_id > self.max_age_blocks
        ):
            return None
        return estimate.mean_bps

    def describe(self, snapshot: TelemetrySnapshot, baseline_action_id: int) -> dict[str, float | int] | None:
        estimate = self._estimates.get(self.context_key(snapshot, baseline_action_id))
        if estimate is None:
            return None
        return {
            "mean_bps": estimate.mean_bps,
            "variance": estimate.variance,
            "samples": estimate.samples,
            "last_block_id": estimate.last_block_id,
        }


class OODDetector:
    """Schema-bound diagonal Mahalanobis detector fitted on training states."""

    FORMAT_VERSION = 1

    def __init__(
        self,
        mean: np.ndarray,
        scale: np.ndarray,
        *,
        threshold: float,
        action_schema_hash: str | None = None,
        state_schema_hash: str,
        state_stats_hash: str,
        split_manifest_hash: str | None = None,
        candidate_model_hash: str | None = None,
        reward_schema_hash: str | None = None,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float64)
        self.scale = np.asarray(scale, dtype=np.float64)
        if (
            self.mean.ndim != 1
            or self.scale.shape != self.mean.shape
            or not np.all(np.isfinite(self.mean))
            or not np.all(np.isfinite(self.scale))
            or np.any(self.scale <= 0)
        ):
            raise ValueError("invalid OOD detector statistics")
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("OOD threshold must be positive and finite")
        self.threshold = float(threshold)
        self.state_schema_hash = state_schema_hash
        self.state_stats_hash = state_stats_hash
        bindings = {
            "action_schema_hash": action_schema_hash,
            "state_schema_hash": state_schema_hash,
            "state_stats_hash": state_stats_hash,
            "split_manifest_hash": split_manifest_hash,
            "candidate_model_hash": candidate_model_hash,
            "reward_schema_hash": reward_schema_hash,
        }
        if any(
            value is not None
            and (
                not isinstance(value, str)
                or len(value) != 64
                or any(character not in "0123456789abcdef" for character in value.lower())
            )
            for value in bindings.values()
        ):
            raise ValueError("OOD detector bindings must be SHA-256 hexadecimal digests")
        self.split_manifest_hash = split_manifest_hash
        self.candidate_model_hash = candidate_model_hash
        self.reward_schema_hash = reward_schema_hash
        self.action_schema_hash = action_schema_hash

    @classmethod
    def fit(
        cls,
        observations: np.ndarray,
        *,
        state_schema_hash: str,
        state_stats_hash: str,
        action_schema_hash: str | None = None,
        quantile: float = 0.995,
        split_manifest_hash: str | None = None,
        candidate_model_hash: str | None = None,
        reward_schema_hash: str | None = None,
    ) -> "OODDetector":
        matrix = np.asarray(observations, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] < 4 or not np.all(np.isfinite(matrix)):
            raise ValueError("OOD fitting requires at least four finite observation rows")
        if not 0.5 < quantile < 1:
            raise ValueError("OOD calibration quantile must be in (0.5, 1)")
        mean = matrix.mean(axis=0)
        scale = matrix.std(axis=0)
        scale[scale < 1e-6] = 1.0
        scores = np.sqrt(np.mean(((matrix - mean) / scale) ** 2, axis=1))
        threshold = max(float(np.quantile(scores, quantile)), 1.0)
        return cls(
            mean,
            scale,
            threshold=threshold,
            action_schema_hash=action_schema_hash,
            state_schema_hash=state_schema_hash,
            state_stats_hash=state_stats_hash,
            split_manifest_hash=split_manifest_hash,
            candidate_model_hash=candidate_model_hash,
            reward_schema_hash=reward_schema_hash,
        )

    def score(self, observation: np.ndarray) -> float:
        value = np.asarray(observation, dtype=np.float64)
        if value.shape != self.mean.shape or not np.all(np.isfinite(value)):
            return math.inf
        return float(np.sqrt(np.mean(((value - self.mean) / self.scale) ** 2)))

    @property
    def detector_hash(self) -> str:
        payload = json.dumps(self.to_dict(include_hash=False), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def to_dict(self, *, include_hash: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "format_version": self.FORMAT_VERSION,
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "threshold": self.threshold,
            "state_schema_hash": self.state_schema_hash,
            "state_stats_hash": self.state_stats_hash,
        }
        optional_bindings = {
            "action_schema_hash": self.action_schema_hash,
            "split_manifest_hash": self.split_manifest_hash,
            "candidate_model_hash": self.candidate_model_hash,
            "reward_schema_hash": self.reward_schema_hash,
        }
        payload.update({key: value for key, value in optional_bindings.items() if value is not None})
        if include_hash:
            payload["detector_hash"] = self.detector_hash
        return payload

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        state_schema_hash: str,
        state_stats_hash: str,
        action_schema_hash: str | None = None,
        split_manifest_hash: str | None = None,
        candidate_model_hash: str | None = None,
        reward_schema_hash: str | None = None,
        require_candidate_binding: bool = False,
    ) -> "OODDetector":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("OOD detector root must be an object")
        required = {
            "mean",
            "scale",
            "threshold",
            "state_schema_hash",
            "state_stats_hash",
            "format_version",
            "detector_hash",
        }
        if not required.issubset(raw):
            raise ValueError("OOD detector artifact is incomplete")
        detector = cls(
            raw["mean"],
            raw["scale"],
            threshold=float(raw["threshold"]),
            action_schema_hash=(
                None if raw.get("action_schema_hash") is None else str(raw["action_schema_hash"])
            ),
            state_schema_hash=str(raw["state_schema_hash"]),
            state_stats_hash=str(raw["state_stats_hash"]),
            split_manifest_hash=(
                None if raw.get("split_manifest_hash") is None else str(raw["split_manifest_hash"])
            ),
            candidate_model_hash=(
                None if raw.get("candidate_model_hash") is None else str(raw["candidate_model_hash"])
            ),
            reward_schema_hash=(
                None if raw.get("reward_schema_hash") is None else str(raw["reward_schema_hash"])
            ),
        )
        if raw.get("format_version") != cls.FORMAT_VERSION or raw.get("detector_hash") != detector.detector_hash:
            raise ValueError("OOD detector format or hash mismatch")
        if detector.state_schema_hash != state_schema_hash or detector.state_stats_hash != state_stats_hash:
            raise ValueError("OOD detector state schema or normalization mismatch")
        candidate_bindings = {
            "action_schema_hash": (detector.action_schema_hash, action_schema_hash),
            "split_manifest_hash": (detector.split_manifest_hash, split_manifest_hash),
            "candidate_model_hash": (detector.candidate_model_hash, candidate_model_hash),
            "reward_schema_hash": (detector.reward_schema_hash, reward_schema_hash),
        }
        if require_candidate_binding and any(actual is None for actual, _expected in candidate_bindings.values()):
            raise ValueError("OOD detector is missing candidate binding")
        if any(
            expected is not None and actual != expected
            for actual, expected in candidate_bindings.values()
        ):
            raise ValueError("OOD detector candidate binding mismatch")
        return detector


class RiskGuard:
    """Track window deltas without treating cumulative counters as repeated events."""

    REASON_ORDER = (
        "inference_timeout",
        "illegal_action_or_schema",
        "baseline_reference_unavailable",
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
        require_baseline_reference: bool = False,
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

        if require_baseline_reference and baseline_goodput_bps is None:
            reasons.add("baseline_reference_unavailable")
            self._low_goodput_windows = 0
        elif baseline_goodput_bps and snapshot.goodput_bps is not None:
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
