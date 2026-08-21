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
from sacf_rl.online.evaluation_builder import (
    build_evaluation_bundle,
    build_evaluation_bundle_from_runs,
    write_evaluation_bundle,
)
from sacf_rl.online.registry import (
    CandidateEvaluationAuthorization,
    CandidateRegistry,
    trusted_fcst_baseline_artifact_hash,
)

__all__ = [
    "CandidateRegistry",
    "CandidateEvaluationAuthorization",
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
    "build_evaluation_bundle",
    "build_evaluation_bundle_from_runs",
    "trusted_fcst_baseline_artifact_hash",
    "write_evaluation_bundle",
]
