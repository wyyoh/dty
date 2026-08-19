"""Bounded transition collection, offline RL, model gates, and rollback."""

from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH, RLTransition, ShadowTrajectory, TrajectoryBuffer
from sacf_rl.online.evidence import (
    EvidenceReference,
    EvaluationBundle,
    EvaluationRow,
    canonical_group_id,
    canonical_split_manifest_hash,
)
from sacf_rl.online.gate import EvaluationGate, EvaluationMetrics
from sacf_rl.online.registry import CandidateRegistry, trusted_fcst_baseline_artifact_hash

__all__ = [
    "CandidateRegistry",
    "DURATION_REWARD_SCHEMA_HASH",
    "EvidenceReference",
    "EvaluationBundle",
    "EvaluationGate",
    "EvaluationMetrics",
    "EvaluationRow",
    "RLTransition",
    "ShadowTrajectory",
    "TrajectoryBuffer",
    "canonical_group_id",
    "canonical_split_manifest_hash",
    "trusted_fcst_baseline_artifact_hash",
]
