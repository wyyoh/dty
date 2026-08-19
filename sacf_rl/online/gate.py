"""Standard safety and non-inferiority gate for paired raw evidence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
import statistics

from sacf_rl.online.evidence import (
    EvaluationBundle,
    EvaluationRow,
    MINIMUM_EVALUATION_ROWS,
    canonical_json_bytes,
    is_sha256,
)


def _strict_non_negative_int(value: object, name: str, *, positive: bool = False) -> int:
    if type(value) is not int or value < (1 if positive else 0):
        qualifier = "positive" if positive else "non-negative"
        raise ValueError(f"{name} must be a {qualifier} integer")
    return value


def _strict_finite_number(value: object, name: str, *, non_negative: bool = True) -> float:
    if type(value) not in (int, float) or isinstance(value, bool):
        raise ValueError(f"{name} must be numeric")
    result = float(value)
    if not math.isfinite(result) or (non_negative and result < 0):
        raise ValueError(f"{name} must be finite and non-negative")
    return result


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    """Metrics derived by the gate from raw rows, never accepted as authority."""

    transfers: int
    completion_rate: float
    median_completion_s: float
    p95_completion_s: float
    security_violations: int
    invalid_actions: int
    hash_failures: int
    authentication_failures: int

    def __post_init__(self) -> None:
        _strict_non_negative_int(self.transfers, "transfers", positive=True)
        completion_rate = _strict_finite_number(self.completion_rate, "completion_rate")
        if completion_rate > 1:
            raise ValueError("completion_rate must be in [0, 1]")
        median = _strict_finite_number(self.median_completion_s, "median_completion_s")
        p95 = _strict_finite_number(self.p95_completion_s, "p95_completion_s")
        if p95 < median:
            raise ValueError("p95_completion_s must be greater than or equal to median_completion_s")
        for name in (
            "security_violations",
            "invalid_actions",
            "hash_failures",
            "authentication_failures",
        ):
            _strict_non_negative_int(getattr(self, name), name)
        object.__setattr__(self, "completion_rate", completion_rate)
        object.__setattr__(self, "median_completion_s", median)
        object.__setattr__(self, "p95_completion_s", p95)


def metrics_from_rows(rows: tuple[EvaluationRow, ...]) -> EvaluationMetrics:
    """Derive deterministic aggregate metrics from raw transfer outcomes."""

    if not rows:
        raise ValueError("cannot aggregate an empty evaluation")
    durations = sorted(row.completion_s for row in rows)
    p95_index = max(0, math.ceil(0.95 * len(durations)) - 1)
    return EvaluationMetrics(
        transfers=len(rows),
        completion_rate=sum(row.completed for row in rows) / len(rows),
        median_completion_s=float(statistics.median(durations)),
        p95_completion_s=durations[p95_index],
        security_violations=sum(row.security_violations for row in rows),
        invalid_actions=sum(row.invalid_actions for row in rows),
        hash_failures=sum(row.hash_failures for row in rows),
        authentication_failures=sum(row.authentication_failures for row in rows),
    )


@dataclass(frozen=True, slots=True)
class GateDecision:
    passed: bool
    reasons: tuple[str, ...]
    candidate: EvaluationMetrics
    baseline: EvaluationMetrics
    evidence_hash: str
    gate_config_hash: str

    def __post_init__(self) -> None:
        if not is_sha256(self.evidence_hash) or not is_sha256(self.gate_config_hash):
            raise ValueError("gate decision hashes must be SHA-256 digests")
        if self.passed != (not self.reasons):
            raise ValueError("gate decision passed flag disagrees with reasons")

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "reasons": list(self.reasons),
            "candidate": asdict(self.candidate),
            "baseline": asdict(self.baseline),
            "evidence_hash": self.evidence_hash,
            "gate_config_hash": self.gate_config_hash,
        }


class EvaluationGate:
    """Recompute a single joint bundle under one canonical gate configuration."""

    CONFIG_FORMAT_VERSION = 2
    REASON_ORDER = (
        "insufficient_samples",
        "evidence_hash_mismatch",
        "candidate_id_mismatch",
        "candidate_artifact_mismatch",
        "training_split_mismatch",
        "baseline_artifact_mismatch",
        "invalid_baseline_evidence",
        "baseline_completion_below_minimum",
        "security_violation",
        "candidate_completion_below_minimum",
        "completion_rate_degradation",
        "median_completion_degradation",
        "p95_completion_degradation",
        "invalid_action",
        "hash_failure",
        "authentication_failure",
    )

    def __init__(
        self,
        *,
        max_median_degradation: float = 0.02,
        max_p95_degradation: float = 0.05,
        minimum_transfers: int = MINIMUM_EVALUATION_ROWS,
        minimum_completion_rate: float = 1.0,
    ) -> None:
        median = _strict_finite_number(max_median_degradation, "max_median_degradation")
        p95 = _strict_finite_number(max_p95_degradation, "max_p95_degradation")
        minimum = _strict_non_negative_int(minimum_transfers, "minimum_transfers", positive=True)
        if minimum < MINIMUM_EVALUATION_ROWS:
            raise ValueError(
                f"gate minimum_transfers must be at least {MINIMUM_EVALUATION_ROWS}"
            )
        completion = _strict_finite_number(
            minimum_completion_rate,
            "minimum_completion_rate",
        )
        if completion <= 0 or completion > 1:
            raise ValueError("minimum_completion_rate must be in (0, 1]")
        self.max_median_degradation = median
        self.max_p95_degradation = p95
        self.minimum_transfers = minimum
        self.minimum_completion_rate = completion

    @property
    def config(self) -> dict[str, object]:
        return {
            "format_version": self.CONFIG_FORMAT_VERSION,
            "max_median_degradation": self.max_median_degradation,
            "max_p95_degradation": self.max_p95_degradation,
            "minimum_transfers": self.minimum_transfers,
            "minimum_completion_rate": self.minimum_completion_rate,
            "p95_method": "nearest_rank",
            "duration_population": "all_attempted_transfers",
        }

    @property
    def config_hash(self) -> str:
        return hashlib.sha256(canonical_json_bytes(self.config)).hexdigest()

    def evaluate(
        self,
        bundle: EvaluationBundle,
        *,
        evidence_hash: str,
        expected_candidate_id: str,
        expected_candidate_model_hash: str,
        expected_training_split_manifest_hash: str,
        expected_baseline_artifact_hash: str,
    ) -> GateDecision:
        """Evaluate only raw paired evidence with registry-provided bindings."""

        if not isinstance(bundle, EvaluationBundle):
            raise TypeError("EvaluationGate accepts only an EvaluationBundle")
        for name, value in (
            ("evidence_hash", evidence_hash),
            ("expected_candidate_model_hash", expected_candidate_model_hash),
            ("expected_training_split_manifest_hash", expected_training_split_manifest_hash),
            ("expected_baseline_artifact_hash", expected_baseline_artifact_hash),
        ):
            if not is_sha256(value):
                raise ValueError(f"{name} must be a SHA-256 digest")

        candidate = metrics_from_rows(bundle.candidate_rows)
        baseline = metrics_from_rows(bundle.baseline_rows)
        reasons: set[str] = set()
        if candidate.transfers < self.minimum_transfers:
            reasons.add("insufficient_samples")
        if evidence_hash != bundle.evidence_hash:
            reasons.add("evidence_hash_mismatch")
        if bundle.candidate_id != expected_candidate_id:
            reasons.add("candidate_id_mismatch")
        if bundle.candidate_model_hash != expected_candidate_model_hash:
            reasons.add("candidate_artifact_mismatch")
        if bundle.candidate_split_manifest_hash != expected_training_split_manifest_hash:
            reasons.add("training_split_mismatch")
        if bundle.baseline_artifact_hash != expected_baseline_artifact_hash:
            reasons.add("baseline_artifact_mismatch")
        if any((
            baseline.security_violations,
            baseline.invalid_actions,
            baseline.hash_failures,
            baseline.authentication_failures,
        )):
            reasons.add("invalid_baseline_evidence")
        if baseline.completion_rate < self.minimum_completion_rate:
            reasons.add("baseline_completion_below_minimum")
        if candidate.security_violations:
            reasons.add("security_violation")
        if candidate.completion_rate < self.minimum_completion_rate:
            reasons.add("candidate_completion_below_minimum")
        if candidate.completion_rate < baseline.completion_rate:
            reasons.add("completion_rate_degradation")
        if candidate.median_completion_s > baseline.median_completion_s * (1 + self.max_median_degradation):
            reasons.add("median_completion_degradation")
        if candidate.p95_completion_s > baseline.p95_completion_s * (1 + self.max_p95_degradation):
            reasons.add("p95_completion_degradation")
        if candidate.invalid_actions:
            reasons.add("invalid_action")
        if candidate.hash_failures:
            reasons.add("hash_failure")
        if candidate.authentication_failures:
            reasons.add("authentication_failure")
        ordered = tuple(reason for reason in self.REASON_ORDER if reason in reasons)
        return GateDecision(
            passed=not ordered,
            reasons=ordered,
            candidate=candidate,
            baseline=baseline,
            evidence_hash=evidence_hash,
            gate_config_hash=self.config_hash,
        )
