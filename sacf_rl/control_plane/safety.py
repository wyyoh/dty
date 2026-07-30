"""Hard action masking independent of reward and learned policy output."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from sacf_rl.control_plane.actions import ActionCodec, ActionSpec
from sacf_rl.data_plane.crypto import profile_availability
from sacf_rl.data_plane.models import ApplicationCryptoProfile, TransportSecurityProfile


class NoLegalActionError(RuntimeError):
    """Raised when neither the action space nor the safe baseline is feasible."""


@dataclass(frozen=True, slots=True)
class SafetyContext:
    """All non-learned facts required to prove one action feasible."""

    required_security_level: int
    minimum_tag_bits: int
    allowed_compression_ids: frozenset[int]
    at_superblock_boundary: bool
    proposed_key_epoch: int
    current_key_epoch: int
    nonce_state_ok: bool
    cooldown_blocks: int
    blocks_since_switch: int
    max_memory_mib: float
    superblock_size: int
    current_action_id: int | None
    fallback_action_id: int
    real_experiment: bool
    transport_profile: TransportSecurityProfile
    transport_profile_locked: bool = True
    unavailable_profiles: frozenset[ApplicationCryptoProfile] = frozenset()

    def __post_init__(self) -> None:
        if self.required_security_level not in (0, 1, 2, 3):
            raise ValueError("required_security_level must be 0..3")
        if self.minimum_tag_bits < 0:
            raise ValueError("minimum_tag_bits must be non-negative")
        if not self.allowed_compression_ids or not self.allowed_compression_ids <= {0, 1, 2, 3}:
            raise ValueError("allowed_compression_ids must be a non-empty subset of 0..3")
        if min(self.proposed_key_epoch, self.current_key_epoch, self.cooldown_blocks, self.blocks_since_switch) < 0:
            raise ValueError("epoch and cooldown values must be non-negative")
        if self.max_memory_mib <= 0 or self.superblock_size <= 0:
            raise ValueError("memory and superblock size must be positive")
        TransportSecurityProfile(self.transport_profile)


@dataclass(frozen=True, slots=True)
class ActionSafety:
    """Per-action legality and exact failed hard conditions."""

    action_id: int
    legal: bool
    failed_conditions: tuple[str, ...]
    estimated_memory_mib: float


@dataclass(frozen=True, slots=True)
class MaskResult:
    """Resolved mask, explanations, and emergency fallback status."""

    mask: np.ndarray
    evaluations: Mapping[int, ActionSafety]
    used_emergency_fallback: bool


def _security_rank(profile: ApplicationCryptoProfile) -> int:
    if profile is ApplicationCryptoProfile.NONE:
        return 0
    status = profile_availability(profile)
    return 3 if status.authenticated else 1


class SafetyShield:
    """Apply twelve explicit conditions before every policy decision."""

    CONDITIONS = (
        "security_capability",
        "minimum_tag_bits",
        "runtime_backend",
        "compression_policy",
        "superblock_boundary",
        "key_epoch_monotonic",
        "nonce_state",
        "switch_cooldown",
        "memory_budget",
        "mock_exclusion",
        "transport_scope",
        "action_schema",
    )

    def __init__(self, codec: ActionCodec) -> None:
        self.codec = codec

    @staticmethod
    def estimate_memory_mib(action: ActionSpec, superblock_size: int) -> float:
        """Conservative live-buffer upper bound for feasibility pruning."""

        compression_factor = 2.25 if action.compression_id else 1.25
        bytes_required = superblock_size * compression_factor + action.fragment_size * 3 + 1024 * 1024
        return bytes_required / (1024 * 1024)

    def evaluate(
        self,
        action_id: int,
        context: SafetyContext,
        *,
        ignore_cooldown: bool = False,
    ) -> ActionSafety:
        """Evaluate every condition without relying on policy logits or reward."""

        if not self.codec.validate(action_id):
            return ActionSafety(action_id, False, ("action_schema",), float("inf"))
        action = self.codec.decode(action_id)
        status = profile_availability(action.crypto_profile)
        memory = self.estimate_memory_mib(action, context.superblock_size)
        failed: list[str] = []

        required_rank = 0 if context.required_security_level == 0 else 1 if context.required_security_level == 1 else 3
        if _security_rank(action.crypto_profile) < required_rank:
            failed.append("security_capability")
        if status.tag_bits < context.minimum_tag_bits:
            failed.append("minimum_tag_bits")
        if not status.available or action.crypto_profile in context.unavailable_profiles:
            failed.append("runtime_backend")
        if action.compression_id not in context.allowed_compression_ids:
            failed.append("compression_policy")
        if not context.at_superblock_boundary:
            failed.append("superblock_boundary")
        if context.proposed_key_epoch < context.current_key_epoch:
            failed.append("key_epoch_monotonic")
        if not context.nonce_state_ok:
            failed.append("nonce_state")
        is_switch = context.current_action_id is not None and action_id != context.current_action_id
        if is_switch and context.blocks_since_switch < context.cooldown_blocks and not ignore_cooldown:
            failed.append("switch_cooldown")
        if memory > context.max_memory_mib:
            failed.append("memory_budget")
        if action.crypto_profile is ApplicationCryptoProfile.MOCK_AEAD and context.real_experiment:
            failed.append("mock_exclusion")
        if not context.transport_profile_locked:
            failed.append("transport_scope")
        if not self.codec.validate(action_id):
            failed.append("action_schema")

        ordered = tuple(condition for condition in self.CONDITIONS if condition in failed)
        return ActionSafety(action_id, not ordered, ordered, memory)

    def legal_mask(self, context: SafetyContext) -> MaskResult:
        """Build the mask; permit only a hard-safe fallback when cooldown alone empties it."""

        evaluations = {action_id: self.evaluate(action_id, context) for action_id in self.codec.iter_ids()}
        mask = np.fromiter((evaluations[index].legal for index in self.codec.iter_ids()), dtype=np.bool_)
        if np.any(mask):
            return MaskResult(mask, evaluations, False)

        fallback = self.evaluate(context.fallback_action_id, context, ignore_cooldown=True)
        if fallback.legal:
            mask[context.fallback_action_id] = True
            evaluations[context.fallback_action_id] = fallback
            return MaskResult(mask, evaluations, True)
        reasons = ",".join(fallback.failed_conditions) or "unknown"
        raise NoLegalActionError(f"no legal action; safe fallback failed: {reasons}")

    def require_legal(self, action_id: int, context: SafetyContext) -> ActionSpec:
        """Decode only after a direct hard-safety check succeeds."""

        evaluation = self.evaluate(action_id, context)
        if not evaluation.legal:
            raise ValueError(f"unsafe action {action_id}: {','.join(evaluation.failed_conditions)}")
        return self.codec.decode(action_id)

