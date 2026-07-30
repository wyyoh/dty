"""Evaluation, manual promotion, and automatic rollback coordination."""

from __future__ import annotations

from dataclasses import dataclass

from sacf_rl.online.gate import EvaluationGate, EvaluationMetrics, GateDecision
from sacf_rl.online.registry import CandidateRecord, CandidateRegistry


@dataclass(frozen=True, slots=True)
class RollbackDecision:
    rolled_back: bool
    previous_active_id: str | None
    reasons: tuple[str, ...]


class ShadowLifecycle:
    """Keep candidate training separate from activation authority."""

    ROLLBACK_TRIGGERS = frozenset(
        {
            "sustained_goodput_degradation",
            "transport_timeout_or_pto",
            "processing_or_auth_failure",
            "illegal_action_or_schema",
            "out_of_distribution",
        }
    )

    def __init__(self, registry: CandidateRegistry, gate: EvaluationGate | None = None) -> None:
        self.registry = registry
        self.gate = gate or EvaluationGate()

    def evaluate_candidate(
        self,
        candidate_id: str,
        candidate: EvaluationMetrics,
        baseline: EvaluationMetrics,
    ) -> GateDecision:
        decision = self.gate.evaluate(candidate, baseline)
        self.registry.record_gate(candidate_id, decision)
        return decision

    def promote(self, candidate_id: str, *, manual_approval: bool = False) -> CandidateRecord:
        return self.registry.promote(candidate_id, manual_approval=manual_approval)

    def handle_guard(self, reasons: tuple[str, ...]) -> RollbackDecision:
        triggers = tuple(reason for reason in reasons if reason in self.ROLLBACK_TRIGGERS)
        if not triggers or self.registry.active_id is None:
            return RollbackDecision(False, self.registry.active_id, triggers)
        previous = self.registry.rollback(";".join(triggers))
        return RollbackDecision(True, previous, triggers)

