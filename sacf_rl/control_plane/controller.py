"""Baseline, shadow, guarded-RL, and test-only RL execution modes."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import time

import numpy as np

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import DecisionPolicy
from sacf_rl.control_plane.risk import GuardAssessment, RiskGuard
from sacf_rl.control_plane.safety import SafetyContext, SafetyShield
from sacf_rl.control_plane.telemetry import TelemetrySnapshot


class ControllerMode(str, Enum):
    BASELINE = "baseline"
    SHADOW = "shadow"
    GUARDED_RL = "guarded_rl"
    RL_ONLY = "rl_only"


@dataclass(frozen=True, slots=True)
class ControllerDecision:
    """Auditable proposed/baseline/executed action relationship."""

    mode: ControllerMode
    proposed_action_id: int
    baseline_action_id: int
    executed_action_id: int
    inference_ms: float
    fallback_used: bool
    reasons: tuple[str, ...]
    action_mask: np.ndarray


class SafeController:
    """Ensure learned output never bypasses the shield or runtime guard."""

    def __init__(
        self,
        codec: ActionCodec,
        shield: SafetyShield,
        baseline: DecisionPolicy,
        *,
        mode: ControllerMode,
        risk_guard: RiskGuard | None = None,
        test_only: bool = False,
    ) -> None:
        self.codec = codec
        self.shield = shield
        self.baseline = baseline
        self.mode = ControllerMode(mode)
        self.risk_guard = risk_guard or RiskGuard()
        if self.mode is ControllerMode.RL_ONLY and not test_only:
            raise ValueError("rl_only mode is restricted to explicit test-only runs")

    def reset(self, policy: DecisionPolicy | None = None) -> None:
        """Clear all session-scoped guard and policy history."""

        self.risk_guard.reset()
        reset = getattr(policy, "reset", None)
        if callable(reset):
            reset()

    def decide(
        self,
        snapshot: TelemetrySnapshot,
        safety_context: SafetyContext,
        policy: DecisionPolicy | None,
        *,
        schema_valid: bool = True,
        baseline_goodput_bps: float | None = None,
        ood_score: float | None = None,
        switches_last_8_blocks: int = 0,
    ) -> ControllerDecision:
        mask_result = self.shield.legal_mask(safety_context)
        mask = mask_result.mask
        baseline_action = self.baseline.decide(snapshot, mask, self.codec)
        if not mask[baseline_action]:
            raise RuntimeError("baseline violated the resolved safety mask")
        if self.mode is ControllerMode.BASELINE:
            return ControllerDecision(
                self.mode,
                baseline_action,
                baseline_action,
                baseline_action,
                0.0,
                mask_result.used_emergency_fallback,
                ("emergency_safe_fallback",) if mask_result.used_emergency_fallback else (),
                mask.copy(),
            )

        proposed = baseline_action
        policy_error = False
        started = time.perf_counter()
        if policy is None:
            policy_error = True
        else:
            try:
                proposed = int(policy.decide(snapshot, mask.copy(), self.codec))
            except (ArithmeticError, IndexError, RuntimeError, TypeError, ValueError):
                proposed = baseline_action
                policy_error = True
        inference_ms = (time.perf_counter() - started) * 1000

        guard: GuardAssessment = self.risk_guard.assess(
            snapshot,
            candidate_action_id=proposed,
            action_mask=mask,
            codec=self.codec,
            schema_valid=schema_valid and not policy_error,
            inference_ms=inference_ms,
            baseline_goodput_bps=baseline_goodput_bps,
            ood_score=ood_score,
            switches_last_8_blocks=switches_last_8_blocks,
        )
        reasons = list(guard.reasons)
        if policy_error and "illegal_action_or_schema" not in reasons:
            reasons.append("illegal_action_or_schema")

        if self.mode is ControllerMode.SHADOW:
            executed = baseline_action
            fallback = True
            reasons.append("shadow_executes_baseline")
        elif self.mode is ControllerMode.GUARDED_RL:
            fallback = guard.fallback or policy_error
            executed = baseline_action if fallback else proposed
        else:
            fallback = guard.fallback or policy_error
            executed = baseline_action if fallback else proposed

        if not self.codec.validate(executed) or not mask[executed]:
            raise RuntimeError("controller attempted to execute an action outside the safety mask")
        if mask_result.used_emergency_fallback:
            fallback = True
            reasons.append("emergency_safe_fallback")
        return ControllerDecision(
            self.mode,
            proposed,
            baseline_action,
            executed,
            inference_ms,
            fallback,
            tuple(dict.fromkeys(reasons)),
            mask.copy(),
        )
