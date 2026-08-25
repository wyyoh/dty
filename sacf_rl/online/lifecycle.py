"""Evaluation, manual promotion, and opt-in guard-triggered rollback coordination."""

from __future__ import annotations

from dataclasses import dataclass

from pathlib import Path

from sacf_rl.online.evidence import EvidenceReference, EvaluationBundle
from sacf_rl.online.gate import GateDecision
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

    def __init__(self, registry: CandidateRegistry) -> None:
        self.registry = registry

    def import_evaluation_bundle(
        self,
        candidate_id: str,
        source: str | Path | EvaluationBundle,
    ) -> EvidenceReference:
        """Copy a canonical joint bundle into registry-owned evidence storage."""

        return self.registry.import_evaluation_bundle(candidate_id, source)

    def evaluate_candidate(
        self,
        candidate_id: str,
        evidence: str | EvidenceReference,
    ) -> GateDecision:
        """Delegate the only gate evaluation to the transactional registry."""

        return self.registry.record_gate(candidate_id, evidence)

    def promote(self, candidate_id: str, *, manual_approval: bool = False) -> CandidateRecord:
        return self.registry.promote(candidate_id, manual_approval=manual_approval)

    def handle_guard(
        self,
        reasons: tuple[str, ...],
        *,
        expected_active_id: str | None = None,
    ) -> RollbackDecision:
        triggers = tuple(reason for reason in reasons if reason in self.ROLLBACK_TRIGGERS)
        active_id = self.registry.active_id
        if not triggers or active_id is None:
            return RollbackDecision(False, active_id, triggers)
        expected = active_id if expected_active_id is None else expected_active_id
        if active_id != expected:
            return RollbackDecision(
                False,
                active_id,
                (*triggers, "active_candidate_changed"),
            )
        try:
            previous = self.registry.rollback(
                ";".join(triggers),
                expected_active_id=expected,
            )
        except RuntimeError:
            return RollbackDecision(
                False,
                self.registry.active_id,
                (*triggers, "active_candidate_changed"),
            )
        return RollbackDecision(True, previous, triggers)
