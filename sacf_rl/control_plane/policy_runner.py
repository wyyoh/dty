"""Closed-loop policy execution at confirmed superblock boundaries."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
import hashlib
import time
from typing import Mapping

import numpy as np

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import DecisionPolicy
from sacf_rl.control_plane.risk import BaselineReferenceTracker, OODDetector, RiskConfig, RiskGuard
from sacf_rl.control_plane.safety import SafetyContext, SafetyShield
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.data_plane.models import ApplicationCryptoProfile, BlockConfig
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH, RLTransition, TrajectoryBuffer
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence


CandidateSelector = Callable[[np.ndarray, np.ndarray], int]
ObservationTransform = Callable[[np.ndarray], np.ndarray]
ActionMaskTransform = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, slots=True)
class PolicyDecisionRecord:
    block_id: int
    proposed_action_id: int
    baseline_action_id: int
    executed_action_id: int
    inference_ms: float
    fallback_used: bool
    fallback_reasons: tuple[str, ...]
    action_mask_hash: str
    legal_action_count: int
    baseline_reference_bps: float | None
    ood_score: float | None
    config: BlockConfig
    base_action_mask_hash: str | None = None
    effective_action_mask_hash: str | None = None
    ablation_spec_hash: str | None = None
    ablation_variant: str | None = None
    ablation_reference: str | None = None


@dataclass(slots=True)
class _PendingDecision:
    record: PolicyDecisionRecord
    observation: np.ndarray
    action_mask: np.ndarray


class PolicyRunner:
    """Execute a policy, shield and risk guard against measured protocol state.

    One call to :meth:`decide` is followed by exactly one :meth:`observe`.  The
    resulting transition assigns the measured reward to ``executed_action_id``.
    Candidate actions in Shadow mode remain counterfactual labels only.
    """

    LEARNED_METHODS = frozenset({"BC", "OfflinePPO", "OfflineQ", "Shadow", "Guarded"})

    def __init__(
        self,
        *,
        method: str,
        initial_snapshot: TelemetrySnapshot,
        codec: ActionCodec,
        state_builder: StateBuilder,
        shield: SafetyShield,
        security_policy: SecurityPolicy,
        transport_evidence: TransportSecurityEvidence,
        baselines: Mapping[str, DecisionPolicy],
        superblock_size: int,
        max_memory_mib: float,
        episode_id: str,
        scenario_id: str,
        network_profile: str,
        seed: int,
        candidate_selector: CandidateSelector | None = None,
        ood_detector: OODDetector | None = None,
        trajectory_buffer: TrajectoryBuffer | None = None,
        policy_version: str = "unversioned",
        reward_schema_hash: str = DURATION_REWARD_SCHEMA_HASH,
        risk_config: RiskConfig | None = None,
        cooldown_blocks: int = 1,
        observation_transform: ObservationTransform | None = None,
        action_mask_transform: ActionMaskTransform | None = None,
        ablation_metadata: Mapping[str, object] | None = None,
    ) -> None:
        if method not in {*baselines.keys(), *self.LEARNED_METHODS}:
            raise ValueError(f"unsupported runtime method: {method}")
        if method in self.LEARNED_METHODS and candidate_selector is None:
            raise ValueError(f"{method} requires a learned candidate selector")
        if method == "Guarded" and ood_detector is None:
            raise ValueError("Guarded requires a schema-bound OOD detector")
        if "FCST" not in baselines or "fallback" not in baselines:
            raise ValueError("baselines must include FCST and fallback")
        if not episode_id or not scenario_id or not network_profile:
            raise ValueError("runtime trajectory identity fields must be non-empty")
        if len(reward_schema_hash) != 64 or any(
            character not in "0123456789abcdef" for character in reward_schema_hash.lower()
        ):
            raise ValueError("reward_schema_hash must be a SHA-256 hexadecimal digest")
        self.method = method
        self.codec = codec
        self.state_builder = state_builder
        self.shield = shield
        self.security_policy = security_policy
        self.transport_evidence = transport_evidence
        self.baselines = baselines
        self.superblock_size = superblock_size
        self.max_memory_mib = max_memory_mib
        self.episode_id = episode_id
        self.scenario_id = scenario_id
        self.network_profile = network_profile
        self.seed = seed
        self.candidate_selector = candidate_selector
        self.ood_detector = ood_detector
        self.trajectory_buffer = trajectory_buffer
        self.policy_version = policy_version
        self.reward_schema_hash = reward_schema_hash
        self.cooldown_blocks = cooldown_blocks
        self.observation_transform = observation_transform
        self.action_mask_transform = action_mask_transform
        self.ablation_metadata = dict(ablation_metadata or {})
        if self.ablation_metadata:
            required = {
                "ablation_spec_hash", "ablation_variant", "ablation_reference",
            }
            if set(self.ablation_metadata) != required or not all(
                isinstance(self.ablation_metadata[name], str)
                and bool(self.ablation_metadata[name])
                for name in required
            ):
                raise ValueError("ablation metadata must contain three non-empty canonical fields")
            spec_hash = str(self.ablation_metadata["ablation_spec_hash"])
            if (
                len(spec_hash) != 64
                or spec_hash != spec_hash.lower()
                or any(character not in "0123456789abcdef" for character in spec_hash)
            ):
                raise ValueError("ablation specification hash must be lowercase SHA-256")
        configured_risk = risk_config or RiskConfig(
            ood_threshold=ood_detector.threshold if ood_detector is not None else RiskConfig().ood_threshold
        )
        if ood_detector is not None and configured_risk.ood_threshold != ood_detector.threshold:
            configured_risk = replace(configured_risk, ood_threshold=ood_detector.threshold)
        self.guard = RiskGuard(configured_risk)
        self.baseline_tracker = BaselineReferenceTracker(
            max_age_blocks=configured_risk.baseline_reference_max_age_blocks,
            min_samples=configured_risk.baseline_reference_min_samples,
        )
        self.history: list[TelemetrySnapshot] = [initial_snapshot]
        self.decisions: list[PolicyDecisionRecord] = []
        self.transitions: list[RLTransition] = []
        self._pending: _PendingDecision | None = None
        self._current_action_id: int | None = None
        self._blocks_since_switch = cooldown_blocks
        self._switches: list[int] = []
        self._baseline_latch_reason: str | None = None

    def _effective_mask(self, base_mask: np.ndarray) -> np.ndarray:
        base = np.asarray(base_mask, dtype=np.bool_)
        if base.shape != (len(self.codec),) or not np.any(base):
            raise RuntimeError("hard safety shield emitted an invalid action mask")
        if self.action_mask_transform is None:
            return base.copy()
        effective = np.asarray(self.action_mask_transform(base.copy()), dtype=np.bool_)
        if effective.shape != base.shape or not np.any(effective):
            raise RuntimeError("deployment action clamp emitted an invalid mask")
        if np.any(effective & ~base):
            raise RuntimeError("deployment action clamp attempted to bypass hard safety")
        return effective.copy()

    def _effective_observation(self, base_observation: np.ndarray) -> np.ndarray:
        base = np.asarray(base_observation)
        if self.observation_transform is None:
            return base.copy()
        effective = np.asarray(self.observation_transform(base.copy()))
        if effective.shape != base.shape or effective.dtype != base.dtype:
            raise RuntimeError("deployment input occlusion changed the frozen state schema")
        if not np.all(np.isfinite(effective)):
            raise RuntimeError("deployment input occlusion emitted non-finite state")
        return effective.copy()

    @property
    def latest_snapshot(self) -> TelemetrySnapshot:
        return self.history[-1]

    def _safety_context(self, fallback_action_id: int) -> SafetyContext:
        return SafetyContext(
            security_policy=self.security_policy,
            transport_evidence=self.transport_evidence,
            allowed_compression_ids=frozenset({0, 1, 2, 3}),
            at_superblock_boundary=True,
            proposed_key_epoch=0,
            current_key_epoch=0,
            nonce_state_ok=True,
            cooldown_blocks=self.cooldown_blocks,
            blocks_since_switch=self._blocks_since_switch,
            max_memory_mib=self.max_memory_mib,
            superblock_size=self.superblock_size,
            current_action_id=self._current_action_id,
            fallback_action_id=fallback_action_id,
            real_experiment=True,
            transport_profile_locked=True,
        )

    def _initial_fallback_id(self) -> int:
        preferred = (
            ApplicationCryptoProfile.AES_256_GCM,
            ApplicationCryptoProfile.SM4_CBC_HMAC_SM3,
            ApplicationCryptoProfile.SM4_GCM,
        )
        for profile in preferred:
            try:
                return self.codec.encode(0, 65536, profile)
            except ValueError:
                continue
        raise RuntimeError("action schema contains no authenticated fallback profile")

    def latch_guarded_baseline(self, reason: str = "active_candidate_rolled_back") -> None:
        """Permanently disable the learned candidate for this Guarded session."""

        if self.method != "Guarded":
            raise RuntimeError("only a Guarded policy session can latch its baseline")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("baseline latch reason must be non-empty")
        self._baseline_latch_reason = reason.strip()

    def decide(self, block_id: int, _plaintext: bytes) -> BlockConfig:
        if self._pending is not None:
            raise RuntimeError("previous superblock has no receiver-confirmed outcome")
        snapshot = self.latest_snapshot
        if snapshot.block_id != block_id:
            raise RuntimeError(
                f"decision boundary mismatch: telemetry block {snapshot.block_id}, requested {block_id}"
            )
        provisional_fallback = self._initial_fallback_id()
        mask_result = self.shield.legal_mask(self._safety_context(provisional_fallback))
        base_mask = mask_result.mask
        mask = self._effective_mask(base_mask)
        baseline = int(self.baselines["FCST"].decide(snapshot, mask, self.codec))
        observation = self._effective_observation(self.state_builder.build(self.history))
        started = time.perf_counter()
        reasons: list[str] = []
        candidate_latched = self.method == "Guarded" and self._baseline_latch_reason is not None
        if candidate_latched:
            proposed = baseline
            reasons.append(self._baseline_latch_reason or "active_candidate_rolled_back")
        elif self.method in self.LEARNED_METHODS:
            assert self.candidate_selector is not None
            proposed = int(self.candidate_selector(observation.copy(), mask.copy()))
        else:
            proposed = int(self.baselines[self.method].decide(snapshot, mask, self.codec))
        inference_ms = (time.perf_counter() - started) * 1000
        proposal_valid = self.codec.validate(proposed) and bool(mask[proposed])
        if not proposal_valid:
            reasons.append("illegal_action_or_schema")
        baseline_reference = self.baseline_tracker.predict(snapshot, baseline)
        ood_score = None if self.ood_detector is None else self.ood_detector.score(observation)
        executed = proposed if proposal_valid else baseline
        if self.method == "Shadow":
            executed = baseline
            reasons.append("shadow_executes_baseline")
        elif self.method == "Guarded" and not candidate_latched:
            assessment = self.guard.assess(
                snapshot,
                candidate_action_id=proposed,
                action_mask=mask,
                codec=self.codec,
                schema_valid=proposal_valid,
                inference_ms=inference_ms,
                baseline_goodput_bps=baseline_reference,
                ood_score=ood_score,
                switches_last_8_blocks=sum(self._switches[-8:]),
                require_baseline_reference=True,
            )
            reasons.extend(assessment.reasons)
            if assessment.fallback:
                executed = baseline
        elif candidate_latched:
            executed = baseline
        if not mask[executed]:
            raise RuntimeError("runtime policy selected an action outside the hard safety mask")
        action = self.codec.decode(executed)
        config = BlockConfig(
            action.compression_id,
            action.fragment_size,
            action.crypto_profile,
            block_id + 1,
            0,
        )
        record = PolicyDecisionRecord(
            block_id=block_id,
            proposed_action_id=proposed,
            baseline_action_id=baseline,
            executed_action_id=executed,
            inference_ms=inference_ms,
            fallback_used=executed != proposed or bool(reasons),
            fallback_reasons=tuple(dict.fromkeys(reasons)),
            action_mask_hash=hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest(),
            legal_action_count=int(mask.sum()),
            baseline_reference_bps=baseline_reference,
            ood_score=ood_score,
            config=config,
            base_action_mask_hash=hashlib.sha256(
                base_mask.astype(np.uint8).tobytes()
            ).hexdigest(),
            effective_action_mask_hash=hashlib.sha256(
                mask.astype(np.uint8).tobytes()
            ).hexdigest(),
            ablation_spec_hash=self.ablation_metadata.get("ablation_spec_hash"),  # type: ignore[arg-type]
            ablation_variant=self.ablation_metadata.get("ablation_variant"),  # type: ignore[arg-type]
            ablation_reference=self.ablation_metadata.get("ablation_reference"),  # type: ignore[arg-type]
        )
        self._pending = _PendingDecision(record, observation.copy(), mask.copy())
        return config

    def observe(
        self,
        snapshot: TelemetrySnapshot,
        *,
        duration_s: float,
        terminated: bool,
        counters: Mapping[str, int | float | str | None] | None = None,
    ) -> RLTransition:
        pending = self._pending
        if pending is None:
            raise RuntimeError("received a block outcome without a pending decision")
        if duration_s < 0 or not np.isfinite(duration_s):
            raise ValueError("duration_s must be finite and non-negative")
        if snapshot.block_id != pending.record.block_id + 1:
            raise RuntimeError("next telemetry does not follow the pending superblock")
        self.history.append(snapshot)
        next_observation = self._effective_observation(self.state_builder.build(self.history))
        previous = self._current_action_id
        current = pending.record.executed_action_id
        switched = previous is not None and previous != current
        self._switches.append(int(switched))
        self._blocks_since_switch = 0 if switched else self._blocks_since_switch + 1
        self._current_action_id = current
        # ``next_action_mask`` belongs to s' and must use the same executed
        # action/cooldown state as the following decision boundary.
        next_mask = np.zeros(len(self.codec), dtype=np.bool_)
        if not terminated:
            fallback = self._initial_fallback_id()
            next_base_mask = self.shield.legal_mask(self._safety_context(fallback)).mask
            next_mask = self._effective_mask(next_base_mask)
        reward = -float(duration_s)
        observed = dict(counters or {})
        transition = RLTransition(
            episode_id=self.episode_id,
            transition_id=pending.record.block_id,
            scenario_id=self.scenario_id,
            timestamp_s=snapshot.timestamp_s,
            observation=tuple(float(value) for value in pending.observation),
            action_mask=tuple(bool(value) for value in pending.action_mask),
            proposed_action_id=pending.record.proposed_action_id,
            baseline_action_id=pending.record.baseline_action_id,
            executed_action_id=pending.record.executed_action_id,
            behavior_policy_id=self.method,
            policy_version=self.policy_version,
            reward=reward,
            next_observation=tuple(float(value) for value in next_observation),
            next_action_mask=tuple(bool(value) for value in next_mask),
            terminated=terminated,
            truncated=False,
            duration_s=float(duration_s),
            network_profile=self.network_profile,
            seed=self.seed,
            action_schema_hash=self.codec.schema_hash,
            state_schema_hash=self.state_builder.schema_hash,
            state_stats_hash=self.state_builder.stats_hash,
            reward_schema_hash=self.reward_schema_hash,
            behavior_log_probability=None,
            value_estimate=None,
            guard_intervened=self.method == "Guarded" and bool(pending.record.fallback_reasons),
            fallback_reasons=pending.record.fallback_reasons,
            security_violations=int(observed.get("security_violations") or 0),
            invalid_actions=(
                int(observed.get("invalid_actions") or 0)
                + int("illegal_action_or_schema" in pending.record.fallback_reasons)
            ),
            hash_failures=int(observed.get("hash_failures") or 0),
            authentication_failures=int(observed.get("authentication_failures") or 0),
        )
        self.baseline_tracker.update(
            snapshot,
            baseline_action_id=pending.record.baseline_action_id,
            executed_action_id=current,
        )
        self.decisions.append(pending.record)
        self.transitions.append(transition)
        if self.trajectory_buffer is not None:
            self.trajectory_buffer.append(transition)
        self._pending = None
        return transition
