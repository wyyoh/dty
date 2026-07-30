"""Action selection adapters for every experiment method."""

from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
import torch
from sb3_contrib import MaskablePPO

from sacf_rl.control_plane.baselines import DecisionPolicy
from sacf_rl.control_plane.risk import RiskGuard
from sacf_rl.rl.behavior_cloning import MaskedBehaviorCloningNetwork
from sacf_rl.rl.env import SafeACFEnv


class MethodUnavailable(RuntimeError):
    """Raised when an explicitly requested learned model was not supplied."""


@dataclass(frozen=True, slots=True)
class MethodDecision:
    proposed_action_id: int
    baseline_action_id: int
    executed_action_id: int
    inference_ms: float
    fallback_used: bool
    reasons: tuple[str, ...]


class ExperimentMethodSelector:
    """Select actions while preserving proposed/baseline/executed distinctions."""

    def __init__(
        self,
        method: str,
        env: SafeACFEnv,
        baselines: dict[str, DecisionPolicy],
        *,
        ppo_model: MaskablePPO | None,
        bc_model: MaskedBehaviorCloningNetwork | None,
    ) -> None:
        self.method = method
        self.env = env
        self.baselines = baselines
        self.ppo_model = ppo_model
        self.bc_model = bc_model
        self.guard = RiskGuard()
        self.baseline_goodput_bps: float | None = None
        self.switch_history: list[int] = []

    def _ppo(self, observation: np.ndarray, mask: np.ndarray) -> int:
        if self.ppo_model is None:
            raise MethodUnavailable("OfflinePPO model directory was not supplied")
        action, _state = self.ppo_model.predict(observation, deterministic=True, action_masks=mask)
        return int(np.asarray(action).item())

    def _bc(self, observation: np.ndarray, mask: np.ndarray) -> int:
        if self.bc_model is None:
            raise MethodUnavailable("BC model path was not supplied")
        with torch.no_grad():
            logits = self.bc_model(
                torch.from_numpy(observation).unsqueeze(0),
                torch.from_numpy(mask).unsqueeze(0),
            )
            return int(logits.argmax(dim=1).item())

    def choose(self, observation: np.ndarray) -> MethodDecision:
        mask = self.env.action_masks()
        snapshot = self.env.latest_snapshot
        baseline = int(self.baselines["FCST"].decide(snapshot, mask, self.env.codec))
        started = time.perf_counter()
        reasons: tuple[str, ...] = ()
        fallback = False
        if self.method in {"FCST", "TTT", "Sequential", "ACFE", "BDP"}:
            proposed = int(self.baselines[self.method].decide(snapshot, mask, self.env.codec))
        elif self.method == "BC":
            proposed = self._bc(observation, mask)
        elif self.method in {"OfflinePPO", "Shadow", "Guarded"}:
            proposed = self._ppo(observation, mask)
        elif self.method == "Oracle":
            legal = [int(value) for value in np.flatnonzero(mask)]
            proposed = min(legal, key=lambda action_id: (self.env.preview_action(action_id).duration_s, action_id))
        else:
            raise ValueError(f"unsupported experiment method: {self.method}")
        inference_ms = (time.perf_counter() - started) * 1000
        if not self.env.codec.validate(proposed) or not mask[proposed]:
            proposed = baseline
            fallback = True
            reasons = ("illegal_action_or_schema",)

        if self.method == "Shadow":
            executed = baseline
            fallback = True
            reasons = (*reasons, "shadow_executes_baseline")
        elif self.method == "Guarded":
            assessment = self.guard.assess(
                snapshot,
                candidate_action_id=proposed,
                action_mask=mask,
                codec=self.env.codec,
                schema_valid=True,
                inference_ms=inference_ms,
                baseline_goodput_bps=self.baseline_goodput_bps,
                ood_score=None,
                switches_last_8_blocks=sum(self.switch_history[-8:]),
            )
            fallback = fallback or assessment.fallback
            reasons = (*reasons, *assessment.reasons)
            executed = baseline if fallback else proposed
        else:
            executed = proposed
        if not mask[executed]:
            raise RuntimeError("experiment selector attempted an action outside the hard mask")
        return MethodDecision(proposed, baseline, executed, inference_ms, fallback, tuple(dict.fromkeys(reasons)))

    def observe(self, previous_action: int | None, decision: MethodDecision) -> None:
        switched = previous_action is not None and previous_action != decision.executed_action_id
        self.switch_history.append(int(switched))
        current_goodput = self.env.latest_snapshot.goodput_bps
        if self.baseline_goodput_bps is None and current_goodput is not None:
            self.baseline_goodput_bps = current_goodput

