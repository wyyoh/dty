"""Safety and non-inferiority gate for shadow candidates."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True, slots=True)
class EvaluationMetrics:
    transfers: int
    completion_rate: float
    median_completion_s: float
    p95_completion_s: float
    security_violations: int
    invalid_actions: int
    hash_failures: int
    authentication_failures: int

    def __post_init__(self) -> None:
        if self.transfers < 1:
            raise ValueError("evaluation requires at least one transfer")
        if not 0 <= self.completion_rate <= 1:
            raise ValueError("completion_rate must be in [0, 1]")
        if min(
            self.median_completion_s,
            self.p95_completion_s,
            self.security_violations,
            self.invalid_actions,
            self.hash_failures,
            self.authentication_failures,
        ) < 0:
            raise ValueError("evaluation metrics must be non-negative")


@dataclass(frozen=True, slots=True)
class GateDecision:
    passed: bool
    reasons: tuple[str, ...]
    candidate: EvaluationMetrics
    baseline: EvaluationMetrics

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "reasons": list(self.reasons),
            "candidate": asdict(self.candidate),
            "baseline": asdict(self.baseline),
        }


class EvaluationGate:
    """Require zero safety failures and configurable median/p95 non-inferiority."""

    REASON_ORDER = (
        "security_violation",
        "completion_rate_degradation",
        "median_completion_degradation",
        "p95_completion_degradation",
        "invalid_action",
        "hash_failure",
        "authentication_failure",
    )

    def __init__(self, *, max_median_degradation: float = 0.02, max_p95_degradation: float = 0.05) -> None:
        if min(max_median_degradation, max_p95_degradation) < 0:
            raise ValueError("gate degradation tolerances must be non-negative")
        self.max_median_degradation = max_median_degradation
        self.max_p95_degradation = max_p95_degradation

    def evaluate(self, candidate: EvaluationMetrics, baseline: EvaluationMetrics) -> GateDecision:
        reasons: set[str] = set()
        if candidate.security_violations != 0:
            reasons.add("security_violation")
        if candidate.completion_rate < baseline.completion_rate:
            reasons.add("completion_rate_degradation")
        if candidate.median_completion_s > baseline.median_completion_s * (1 + self.max_median_degradation):
            reasons.add("median_completion_degradation")
        if candidate.p95_completion_s > baseline.p95_completion_s * (1 + self.max_p95_degradation):
            reasons.add("p95_completion_degradation")
        if candidate.invalid_actions != 0:
            reasons.add("invalid_action")
        if candidate.hash_failures != 0:
            reasons.add("hash_failure")
        if candidate.authentication_failures != 0:
            reasons.add("authentication_failure")
        ordered = tuple(reason for reason in self.REASON_ORDER if reason in reasons)
        return GateDecision(not ordered, ordered, candidate, baseline)

