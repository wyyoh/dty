"""Auditable analysis-only Oracle over the calibrated deterministic surrogate.

This module deliberately has no dependency on real-protocol attempt artifacts.
It consumes only a frozen Linux matrix plan, its source configurations, and
explicit calibration evidence.  Every planned Oracle condition is replayed in
the deterministic surrogate.  At each superblock boundary every legal action
is previewed, the lowest-duration preview is selected with a stable action-ID
tie break, and only that branch is committed.

The resulting rows are model outputs.  They are never real TCP/TLS or QUIC
measurements and are intentionally kept outside ``matrix_statistics.py``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import sys
from typing import Iterable, Mapping, Sequence
import uuid

import numpy as np
import yaml

from sacf_rl.common.config import ProjectConfig, load_project_config, validate_project_config
from sacf_rl.common.hashing import sha256_file
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.data_plane.crypto import profile_availability
from sacf_rl.data_plane.models import ApplicationCryptoProfile, TransportSecurityProfile
from sacf_rl.experiments.experiment_config import CONTENT_PARAMETERS, load_experiment_config
from sacf_rl.experiments.matrix_artifacts import (
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    environment_metadata,
    git_state,
)
from sacf_rl.experiments.matrix_plan import (
    ANALYSIS_HASH_DOMAIN,
    PLAN_HASH_DOMAIN,
    canonical_json_bytes,
    domain_hash,
)
from sacf_rl.rl.backends import (
    ComputeCalibration,
    FragmentPipelineCalibration,
    StepRequest,
    SurrogateBackend,
)
from sacf_rl.rl.env import SafeACFEnv
from sacf_rl.rl.network import NetworkProfile, load_network_profiles
from sacf_rl.rl.protocol_model import TransportModelConfig
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence


ORACLE_SCHEMA_VERSION = 1
ORACLE_RESULT_CLASS = "analysis_only_surrogate_oracle"
ORACLE_KIND = "surrogate_oracle"
ORACLE_SEMANTICS = "per_superblock_all_legal_action_preview_v1"
ORACLE_CALIBRATION_HASH_DOMAIN = "sacf-surrogate-oracle-calibration-v1"
ORACLE_PROFILE_HASH_DOMAIN = "sacf-surrogate-oracle-profile-v1"
ORACLE_CANDIDATE_SET_HASH_DOMAIN = "sacf-surrogate-oracle-candidate-set-v1"
ORACLE_ARTIFACT_HASH_DOMAIN = "sacf-surrogate-oracle-artifact-tree-v1"
ORACLE_IMPLEMENTATION_HASH_DOMAIN = "sacf-surrogate-oracle-implementation-v1"
PROJECT_CONFIG_HASH_DOMAIN = "sacf-project-config-snapshot-v1"
SECURITY_POLICY_HASH_DOMAIN = "sacf-security-policy-v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _strict_sha256(value: object, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest")
    return value


def _strict_mapping(raw: object, name: str) -> dict[str, object]:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return {str(key): value for key, value in raw.items()}


def _strict_positive_int(raw: object, name: str) -> int:
    if not isinstance(raw, int) or isinstance(raw, bool) or raw < 1:
        raise ValueError(f"{name} must be a positive integer")
    return raw


def _strict_nonnegative_float(raw: object, name: str) -> float:
    if not isinstance(raw, (int, float)) or isinstance(raw, bool):
        raise ValueError(f"{name} must be numeric")
    value = float(raw)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and non-negative")
    return value


@dataclass(frozen=True, slots=True)
class CalibrationEvidence:
    """One immutable source file that anchors a surrogate calibration claim."""

    path: str
    canonical_sha256: str
    role: str

    def __post_init__(self) -> None:
        if not self.path or Path(self.path).is_absolute() or ".." in Path(self.path).parts:
            raise ValueError("calibration evidence path must be repository-relative")
        _strict_sha256(self.canonical_sha256, "calibration evidence canonical_sha256")
        if not self.role:
            raise ValueError("calibration evidence role must be non-empty")


@dataclass(frozen=True, slots=True)
class SurrogateOracleConfig:
    """Frozen coefficients, evidence, and reporting semantics for the Oracle."""

    schema_version: int
    oracle_semantics: str
    calibration_class: str
    transport_model_scope: str
    expected_legal_application_profiles: tuple[ApplicationCryptoProfile, ...]
    fragment_common: Mapping[str, int | float]
    effective_depth_by_transport: Mapping[str, int]
    compute: ComputeCalibration
    transport: TransportModelConfig
    model_assumptions: Mapping[str, object]
    evidence: tuple[CalibrationEvidence, ...]
    bootstrap_samples: int
    confidence_level: float
    bootstrap_seed: int

    @property
    def calibration_payload(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "oracle_semantics": self.oracle_semantics,
            "calibration_class": self.calibration_class,
            "transport_model_scope": self.transport_model_scope,
            "expected_legal_application_profiles": [
                profile.value for profile in self.expected_legal_application_profiles
            ],
            "fragment_pipeline": {
                **dict(self.fragment_common),
                "effective_depth_by_transport": dict(self.effective_depth_by_transport),
            },
            "compute_calibration": asdict(self.compute),
            "transport_model": asdict(self.transport),
            "model_assumptions": dict(self.model_assumptions),
            "calibration_evidence": [asdict(item) for item in self.evidence],
            "statistics": {
                "bootstrap_samples": self.bootstrap_samples,
                "confidence_level": self.confidence_level,
                "bootstrap_seed": self.bootstrap_seed,
            },
        }

    @property
    def calibration_hash(self) -> str:
        return domain_hash(ORACLE_CALIBRATION_HASH_DOMAIN, self.calibration_payload)

    def fragment_calibration(self, transport: str) -> FragmentPipelineCalibration:
        if transport not in self.effective_depth_by_transport:
            raise ValueError(f"surrogate calibration has no effective depth for {transport}")
        return FragmentPipelineCalibration(
            metadata_bytes=int(self.fragment_common["metadata_bytes"]),
            dispatch_s=float(self.fragment_common["dispatch_s"]),
            effective_depth=int(self.effective_depth_by_transport[transport]),
            copy_bytes_per_s=float(self.fragment_common["copy_bytes_per_s"]),
            wave_handoff_s=float(self.fragment_common["wave_handoff_s"]),
        )


def load_surrogate_oracle_config(path: str | Path) -> SurrogateOracleConfig:
    """Load a strict config; unknown or implicit scientific choices are rejected."""

    config_path = Path(path)
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    root = _strict_mapping(raw, "surrogate Oracle configuration")
    expected_root = {
        "schema_version",
        "oracle_semantics",
        "analysis_only",
        "future_real_network_access",
        "calibration_class",
        "transport_model_scope",
        "expected_legal_application_profiles",
        "fragment_pipeline",
        "compute_calibration",
        "transport_model",
        "model_assumptions",
        "calibration_evidence",
        "statistics",
    }
    if set(root) != expected_root:
        raise ValueError(
            "surrogate Oracle configuration fields differ: "
            f"missing={sorted(expected_root - set(root))} unknown={sorted(set(root) - expected_root)}"
        )
    if root["schema_version"] != ORACLE_SCHEMA_VERSION:
        raise ValueError("unsupported surrogate Oracle configuration schema")
    if root["oracle_semantics"] != ORACLE_SEMANTICS:
        raise ValueError("surrogate Oracle semantics are not the audited implementation")
    if root["analysis_only"] is not True or root["future_real_network_access"] is not False:
        raise ValueError("Oracle must be analysis-only and forbidden from future real-network access")
    calibration_class = root["calibration_class"]
    transport_scope = root["transport_model_scope"]
    if not isinstance(calibration_class, str) or not calibration_class:
        raise ValueError("calibration_class must be non-empty")
    if not isinstance(transport_scope, str) or not transport_scope:
        raise ValueError("transport_model_scope must be non-empty")

    profile_raw = root["expected_legal_application_profiles"]
    if not isinstance(profile_raw, list) or not profile_raw or not all(
        isinstance(value, str) for value in profile_raw
    ):
        raise ValueError("expected_legal_application_profiles must be a non-empty string list")
    profiles = tuple(ApplicationCryptoProfile(value) for value in profile_raw)
    if len(set(profiles)) != len(profiles) or ApplicationCryptoProfile.MOCK_AEAD in profiles:
        raise ValueError("expected legal application profiles must be unique and exclude MOCK_AEAD")

    fragment = _strict_mapping(root["fragment_pipeline"], "fragment_pipeline")
    fragment_fields = {
        "metadata_bytes", "dispatch_s", "copy_bytes_per_s", "wave_handoff_s",
        "effective_depth_by_transport",
    }
    if set(fragment) != fragment_fields:
        raise ValueError("fragment_pipeline fields differ from the audited schema")
    metadata_bytes = fragment["metadata_bytes"]
    if not isinstance(metadata_bytes, int) or isinstance(metadata_bytes, bool) or metadata_bytes < 0:
        raise ValueError("fragment_pipeline.metadata_bytes must be a non-negative integer")
    fragment_common: dict[str, int | float] = {
        "metadata_bytes": metadata_bytes,
        "dispatch_s": _strict_nonnegative_float(fragment["dispatch_s"], "fragment_pipeline.dispatch_s"),
        "copy_bytes_per_s": _strict_nonnegative_float(
            fragment["copy_bytes_per_s"], "fragment_pipeline.copy_bytes_per_s"
        ),
        "wave_handoff_s": _strict_nonnegative_float(
            fragment["wave_handoff_s"], "fragment_pipeline.wave_handoff_s"
        ),
    }
    if float(fragment_common["copy_bytes_per_s"]) <= 0:
        raise ValueError("fragment_pipeline.copy_bytes_per_s must be positive")
    depth_raw = _strict_mapping(
        fragment["effective_depth_by_transport"], "fragment_pipeline.effective_depth_by_transport"
    )
    if set(depth_raw) != {"tls", "quic"}:
        raise ValueError("effective_depth_by_transport must define tls and quic exactly")
    depths = {
        name: _strict_positive_int(value, f"effective_depth_by_transport.{name}")
        for name, value in depth_raw.items()
    }

    compute_raw = _strict_mapping(root["compute_calibration"], "compute_calibration")
    if set(compute_raw) != {
        "cpu_load_fraction", "compression_throughput_scale", "crypto_throughput_scale"
    }:
        raise ValueError("compute_calibration fields differ from the audited schema")
    cpu_load = _strict_nonnegative_float(
        compute_raw["cpu_load_fraction"], "compute_calibration.cpu_load_fraction"
    )
    compression_scale = _strict_nonnegative_float(
        compute_raw["compression_throughput_scale"],
        "compute_calibration.compression_throughput_scale",
    )
    crypto_scale = _strict_nonnegative_float(
        compute_raw["crypto_throughput_scale"],
        "compute_calibration.crypto_throughput_scale",
    )
    compute = ComputeCalibration(
        cpu_load_fraction=cpu_load,
        compression_throughput_scale=compression_scale,
        crypto_throughput_scale=crypto_scale,
    )

    transport_raw = _strict_mapping(root["transport_model"], "transport_model")
    transport_fields = set(asdict(TransportModelConfig()))
    if set(transport_raw) != transport_fields:
        raise ValueError("transport_model fields differ from TransportModelConfig")
    integer_transport_fields = {
        "mss_bytes",
        "initial_cwnd_packets",
        "maximum_cwnd_packets",
        "slow_start_threshold_packets",
        "maximum_rounds",
    }
    transport_values: dict[str, int | float] = {}
    for key, value in transport_raw.items():
        if key in integer_transport_fields:
            transport_values[key] = _strict_positive_int(value, f"transport_model.{key}")
        else:
            parsed = _strict_nonnegative_float(value, f"transport_model.{key}")
            if parsed <= 0:
                raise ValueError(f"transport_model.{key} must be positive")
            transport_values[key] = parsed
    transport = TransportModelConfig(**transport_values)

    assumptions = _strict_mapping(root["model_assumptions"], "model_assumptions")
    if not assumptions:
        raise ValueError("model_assumptions must explicitly document non-empirical coefficients")

    evidence_raw = root["calibration_evidence"]
    if not isinstance(evidence_raw, list) or not evidence_raw:
        raise ValueError("calibration_evidence must be a non-empty list")
    evidence: list[CalibrationEvidence] = []
    for index, item in enumerate(evidence_raw):
        value = _strict_mapping(item, f"calibration_evidence[{index}]")
        if set(value) != {"path", "canonical_sha256", "role"}:
            raise ValueError(
                "calibration evidence fields must be path, canonical_sha256, and role"
            )
        if not all(
            isinstance(value[field], str) for field in ("path", "canonical_sha256", "role")
        ):
            raise ValueError(
                "calibration evidence path, canonical_sha256, and role must be strings"
            )
        evidence.append(
            CalibrationEvidence(value["path"], value["canonical_sha256"], value["role"])
        )
    if len({item.path for item in evidence}) != len(evidence):
        raise ValueError("calibration evidence paths must be unique")

    stats = _strict_mapping(root["statistics"], "statistics")
    if set(stats) != {"bootstrap_samples", "confidence_level", "bootstrap_seed"}:
        raise ValueError("statistics fields differ from the audited schema")
    confidence = float(stats["confidence_level"])
    if not 0 < confidence < 1:
        raise ValueError("statistics.confidence_level must be in (0, 1)")
    return SurrogateOracleConfig(
        schema_version=ORACLE_SCHEMA_VERSION,
        oracle_semantics=ORACLE_SEMANTICS,
        calibration_class=calibration_class,
        transport_model_scope=transport_scope,
        expected_legal_application_profiles=profiles,
        fragment_common=fragment_common,
        effective_depth_by_transport=depths,
        compute=compute,
        transport=transport,
        model_assumptions=assumptions,
        evidence=tuple(evidence),
        bootstrap_samples=_strict_positive_int(stats["bootstrap_samples"], "statistics.bootstrap_samples"),
        confidence_level=confidence,
        bootstrap_seed=_strict_positive_int(stats["bootstrap_seed"], "statistics.bootstrap_seed"),
    )


def _project_application_policy(project: ProjectConfig) -> SecurityPolicy:
    """Use the real configuration's application requirements without fake TLS evidence."""

    required = project.security_policy.required_application
    return SecurityPolicy(
        name=f"{project.security_policy.name}:analysis-only-surrogate-application-projection",
        required_combined=required,
        required_application=required,
        allowed_application_profiles=project.security_policy.allowed_application_profiles,
        allowed_transport_profiles=frozenset({TransportSecurityProfile.NONE}),
        allow_test_crypto=False,
    )


def _profile_payload(profile: NetworkProfile) -> dict[str, object]:
    return {
        "name": profile.name,
        "segments": [
            {
                "start_s": segment.start_s,
                "end_s": segment.end_s,
                "conditions": asdict(segment.conditions),
            }
            for segment in profile.segments
        ],
    }


def _profile_hash(profile: NetworkProfile) -> str:
    return domain_hash(ORACLE_PROFILE_HASH_DOMAIN, _profile_payload(profile))


def _implementation_binding() -> dict[str, object]:
    package_root = Path(__file__).resolve().parents[1]
    relative_files = (
        "experiments/surrogate_oracle.py",
        "rl/backends.py",
        "rl/protocol_model.py",
        "rl/env.py",
        "control_plane/actions.py",
        "control_plane/safety.py",
        "control_plane/state.py",
    )
    files = {
        relative: sha256_file(package_root / relative)
        for relative in relative_files
    }
    return {
        "hash_domain": ORACLE_IMPLEMENTATION_HASH_DOMAIN,
        "hash": domain_hash(ORACLE_IMPLEMENTATION_HASH_DOMAIN, files),
        "files": files,
    }


def _canonical_text_sha256(path: Path) -> str:
    """Hash UTF-8 evidence with LF newlines so Git checkout policy cannot change it."""

    text = path.read_text(encoding="utf-8")
    canonical = text.replace("\r\n", "\n").replace("\r", "\n").encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _verify_evidence(repository_root: Path, config: SurrogateOracleConfig) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for item in config.evidence:
        source = (repository_root / item.path).resolve()
        if not source.is_relative_to(repository_root):
            raise ValueError(f"calibration evidence escapes repository: {item.path}")
        if not source.is_file():
            raise FileNotFoundError(f"calibration evidence is missing: {item.path}")
        actual_raw = sha256_file(source)
        actual_canonical = _canonical_text_sha256(source)
        if actual_canonical != item.canonical_sha256:
            raise ValueError(f"calibration evidence hash mismatch: {item.path}")
        rows.append({
            "path": item.path,
            "sha256": actual_raw,
            "canonical_text_sha256": actual_canonical,
            "canonicalization": "utf8_lf_newlines",
            "bytes": source.stat().st_size,
            "role": item.role,
        })
    return rows


def _frozen_project_binding(
    *,
    plan_path: Path,
    plan: Mapping[str, object],
    project_config_path: Path,
) -> tuple[ProjectConfig, dict[str, object]]:
    """Load the real runner's registered project snapshot and match its source."""

    run_root = plan_path.parent.resolve()
    manifest_path = run_root / "manifest.json"
    snapshot_path = run_root / "project_config_snapshot.json"
    if not manifest_path.is_file() or not snapshot_path.is_file():
        raise FileNotFoundError(
            "Oracle requires manifest.json and project_config_snapshot.json beside the frozen plan"
        )
    manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest_raw, dict) or manifest_raw.get("schema_version") != 1:
        raise ValueError("Oracle source run manifest is invalid")
    if manifest_raw.get("plan_hash") != plan.get("plan_hash"):
        raise ValueError("Oracle source run manifest is not bound to the frozen plan")
    files = manifest_raw.get("files")
    if not isinstance(files, dict):
        raise ValueError("Oracle source run manifest has no file mapping")
    for relative, path in (
        ("full_matrix_plan.json", plan_path),
        ("project_config_snapshot.json", snapshot_path),
    ):
        binding = files.get(relative)
        if not isinstance(binding, dict):
            raise ValueError(f"Oracle source run does not register {relative}")
        if binding.get("bytes") != path.stat().st_size or binding.get("sha256") != sha256_file(path):
            raise ValueError(f"Oracle source run binding differs for {relative}")

    snapshot_raw = json.loads(snapshot_path.read_text(encoding="utf-8"))
    if not isinstance(snapshot_raw, dict) or snapshot_raw.get("schema_version") != 1:
        raise ValueError("Oracle project config snapshot is invalid")
    normalized = snapshot_raw.get("project_config")
    if not isinstance(normalized, dict):
        raise ValueError("Oracle project config snapshot omits normalized configuration")
    project = validate_project_config(normalized)
    canonical = json.loads(canonical_json_bytes(project.to_dict()).decode("utf-8"))
    if canonical != normalized:
        raise ValueError("Oracle project config snapshot is not canonically normalized")
    project_hash = domain_hash(PROJECT_CONFIG_HASH_DOMAIN, normalized)
    security_policy = normalized.get("security_policy")
    if not isinstance(security_policy, dict):
        raise ValueError("Oracle project config snapshot omits security policy")
    security_hash = domain_hash(SECURITY_POLICY_HASH_DOMAIN, security_policy)
    if (
        snapshot_raw.get("project_config_hash_domain") != PROJECT_CONFIG_HASH_DOMAIN
        or snapshot_raw.get("project_config_hash") != project_hash
        or snapshot_raw.get("security_policy_hash_domain") != SECURITY_POLICY_HASH_DOMAIN
        or snapshot_raw.get("security_policy_hash") != security_hash
    ):
        raise ValueError("Oracle project/security snapshot hashes are invalid")
    if (
        plan.get("project_config_hash_domain") != PROJECT_CONFIG_HASH_DOMAIN
        or plan.get("project_config_hash") != project_hash
        or plan.get("security_policy_hash_domain") != SECURITY_POLICY_HASH_DOMAIN
        or plan.get("security_policy_hash") != security_hash
    ):
        raise ValueError("Oracle project/security policy differs from the frozen plan")

    supplied = load_project_config(project_config_path)
    supplied_normalized = json.loads(canonical_json_bytes(supplied.to_dict()).decode("utf-8"))
    if supplied_normalized != normalized:
        raise ValueError("Oracle project config input differs from the frozen run snapshot")
    source = snapshot_raw.get("source")
    if not isinstance(source, dict) or source.get("file_sha256") != sha256_file(project_config_path):
        raise ValueError("Oracle project config file differs from the runner's frozen source")
    return project, {
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "snapshot_path": str(snapshot_path),
        "snapshot_sha256": sha256_file(snapshot_path),
        "project_config_hash_domain": PROJECT_CONFIG_HASH_DOMAIN,
        "project_config_hash": project_hash,
        "project_config_file_sha256": sha256_file(project_config_path),
        "security_policy_hash_domain": SECURITY_POLICY_HASH_DOMAIN,
        "security_policy_hash": security_hash,
    }


def _verify_plan(plan: dict[str, object]) -> None:
    if plan.get("schema_version") != 1:
        raise ValueError("unsupported matrix plan schema")
    claimed = _strict_sha256(plan.get("plan_hash"), "plan_hash")
    payload = dict(plan)
    payload.pop("plan_hash", None)
    if domain_hash(PLAN_HASH_DOMAIN, payload) != claimed:
        raise ValueError("matrix plan hash mismatch")
    if plan.get("execution_scope") != "linux_three_namespace_netem":
        raise ValueError("Oracle source plan is not a Linux three-namespace matrix")
    if plan.get("network_execution") != "linux_netns_veth_tc_netem":
        raise ValueError("Oracle source plan has the wrong network execution identity")
    git_commit = plan.get("git_commit")
    if not isinstance(git_commit, str) or len(git_commit) != 40 or any(
        character not in "0123456789abcdef" for character in git_commit
    ):
        raise ValueError("matrix plan git_commit must be a lowercase SHA-1")
    tasks_raw = plan.get("tasks")
    analysis_raw = plan.get("analysis_only")
    if not isinstance(tasks_raw, list) or not tasks_raw or not all(
        isinstance(row, Mapping) for row in tasks_raw
    ):
        raise ValueError("matrix plan deployable tasks are missing")
    if not isinstance(analysis_raw, list) or not all(isinstance(row, Mapping) for row in analysis_raw):
        raise ValueError("matrix plan analysis-only rows are missing")
    if plan.get("deployable_transfer_count") != len(tasks_raw) or plan.get("analysis_only_count") != len(analysis_raw):
        raise ValueError("matrix plan declared counts differ from its rows")
    condition_fields = (
        "scenario_id",
        "condition_hash",
        "network_profile",
        "transport",
        "file_size_mib",
        "data_type",
        "repetition",
        "comparison_seed",
        "domain_label",
    )
    task_conditions: dict[str, dict[str, object]] = {}
    for raw in tasks_raw:
        row = dict(raw)
        scenario_id = str(row.get("scenario_id"))
        condition = {field: row.get(field) for field in condition_fields}
        previous = task_conditions.setdefault(scenario_id, condition)
        if previous != condition:
            raise ValueError("deployable tasks disagree about a planned condition")
    if plan.get("scenario_count") != len(task_conditions) or len(analysis_raw) != len(task_conditions):
        raise ValueError("matrix plan must contain one Oracle row per real planned condition")
    analysis_scenarios: set[str] = set()
    for raw in analysis_raw:
        row = dict(raw)
        scenario_id = str(row.get("scenario_id"))
        if scenario_id in analysis_scenarios:
            raise ValueError("matrix plan contains duplicate Oracle conditions")
        analysis_scenarios.add(scenario_id)
        condition = {field: row.get(field) for field in condition_fields}
        if task_conditions.get(scenario_id) != condition:
            raise ValueError("Oracle condition does not match a deployable real-plan condition")
        analysis_payload = {
            "git_commit": plan["git_commit"],
            "config_hash": plan["config_hash"],
            "project_config_hash": plan.get("project_config_hash"),
            "security_policy_hash": plan.get("security_policy_hash"),
            "scenario_id": row.get("scenario_id"),
            "condition_hash": row.get("condition_hash"),
            "method": "Oracle",
            "execution": "analysis_only",
            "action_schema_hash": plan["action_schema_hash"],
            "state_schema_hash": plan["state_schema_hash"],
            "state_stats_hash": plan["state_stats_hash"],
        }
        if row.get("analysis_id") != domain_hash(ANALYSIS_HASH_DOMAIN, analysis_payload):
            raise ValueError("Oracle analysis ID differs from its frozen plan binding")


def _load_selected_analysis_rows(
    plan: dict[str, object],
    analysis_plan_path: Path | None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    full_raw = plan.get("analysis_only")
    if not isinstance(full_raw, list) or not all(isinstance(row, Mapping) for row in full_raw):
        raise ValueError("matrix plan analysis_only rows are missing")
    full = [dict(row) for row in full_raw]
    indexed = {str(row.get("analysis_id")): row for row in full}
    if len(indexed) != len(full):
        raise ValueError("matrix plan contains duplicate Oracle analysis IDs")
    if analysis_plan_path is None:
        selected = full
        selection_source = {"kind": "full_matrix_plan.analysis_only", "sha256": None, "path": None}
    else:
        raw = json.loads(analysis_plan_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not all(isinstance(row, Mapping) for row in raw):
            raise ValueError("analysis-only Oracle selection must be a JSON list")
        selected = [dict(row) for row in raw]
        selection_source = {
            "kind": "analysis_only_oracle_plan",
            "path": str(analysis_plan_path),
            "sha256": sha256_file(analysis_plan_path),
        }
    seen: set[str] = set()
    for row in selected:
        analysis_id = str(row.get("analysis_id"))
        if analysis_id in seen or indexed.get(analysis_id) != row:
            raise ValueError("selected Oracle row is duplicated or differs from the frozen full plan")
        seen.add(analysis_id)
        allowed_semantics = row.get("allowed_semantics")
        if (
            row.get("method") != "Oracle"
            or row.get("execution") != "analysis_only"
            or row.get("status") != "planned_not_executed"
            or not isinstance(allowed_semantics, list)
            or "calibrated_surrogate_oracle" not in allowed_semantics
        ):
            raise ValueError("selected Oracle row does not authorize calibrated-surrogate analysis")
    if not selected:
        raise ValueError("Oracle selection contains zero conditions")
    return selected, selection_source


def _recompute_condition(
    row: Mapping[str, object],
    *,
    profile: NetworkProfile,
    superblock_size: int,
) -> None:
    """Recompute the real-plan condition without reading any observed attempt."""

    # Reuse the one canonical condition constructor used by the Linux matrix.
    # It consumes only the frozen profile and planned scalar fields.
    from sacf_rl.experiments.linux_netem_runner import _scenario_evidence

    evidence = _scenario_evidence(
        profile=profile,
        file_size_mib=int(row["file_size_mib"]),
        data_type=str(row["data_type"]),
        transport=str(row["transport"]),
        repetition=int(row["repetition"]),
        comparison_seed=int(row["comparison_seed"]),
        domain_label=str(row["domain_label"]),
        superblock_size=superblock_size,
    )
    if evidence["scenario_id"] != row.get("scenario_id") or evidence["condition_hash"] != row.get("condition_hash"):
        raise ValueError("Oracle condition differs from the frozen real-protocol plan identity")


def _request_for_action(env: SafeACFEnv, action_id: int) -> StepRequest:
    """Construct the exact request that ``env.step`` would commit at this boundary."""

    plain_bytes = min(env.superblock_size, env.file_size_bytes - env._bytes_complete)
    return StepRequest(
        block_id=env._block_id,
        total_blocks=env.total_blocks,
        plain_bytes=plain_bytes,
        cumulative_plain_bytes=env._bytes_complete,
        file_size_bytes=env.file_size_bytes,
        start_time_s=env._profile_offset_s + env._elapsed_s,
        action=env.codec.decode(action_id),
        switched=env._current_action_id is not None and action_id != env._current_action_id,
        compressibility=env.compressibility,
        entropy_bits=env.entropy_bits,
        seed=env._episode_seed,
    )


def _common_row_fields(
    condition: Mapping[str, object],
    *,
    plan: Mapping[str, object],
    profile_hash: str,
    network_profile_config_hash: str,
    project_config_hash: str,
    security_policy_hash: str,
    oracle_config_hash: str,
    calibration_hash: str,
    implementation_hash: str,
) -> dict[str, object]:
    return {
        "analysis_id": condition["analysis_id"],
        "scenario_id": condition["scenario_id"],
        "condition_hash": condition["condition_hash"],
        "network_profile": condition["network_profile"],
        "network_profile_hash": profile_hash,
        "network_profile_config_hash": network_profile_config_hash,
        "project_config_hash": project_config_hash,
        "project_config_hash_domain": PROJECT_CONFIG_HASH_DOMAIN,
        "security_policy_hash": security_policy_hash,
        "security_policy_hash_domain": SECURITY_POLICY_HASH_DOMAIN,
        "transport_stratum": condition["transport"],
        "file_size_mib": condition["file_size_mib"],
        "data_type": condition["data_type"],
        "repetition": condition["repetition"],
        "comparison_seed": condition["comparison_seed"],
        "content_seed": condition["comparison_seed"],
        "domain_label": condition["domain_label"],
        "method": "Oracle",
        "execution": "analysis_only",
        "analysis_only": True,
        "oracle_kind": ORACLE_KIND,
        "oracle_semantics": ORACLE_SEMANTICS,
        "analysis_role": "surrogate_model_upper_bound_reference",
        "surrogate_upper_bound_scope": "per_boundary_legal_action_set",
        "global_sequence_optimality_proven": False,
        "real_protocol_upper_bound_claim": False,
        "result_class": ORACLE_RESULT_CLASS,
        "measurement_class": "surrogate_model_output",
        "network_execution": "not_executed",
        "backend": "calibrated_deterministic_surrogate",
        "real_protocol_executed": False,
        "future_real_network_observed": False,
        "offline_frozen_profile_schedule_used": True,
        "deployable_online_method": False,
        "git_commit": plan["git_commit"],
        "experiment_config_hash": plan["config_hash"],
        "plan_hash": plan["plan_hash"],
        "action_schema_hash": plan["action_schema_hash"],
        "state_schema_hash": plan["state_schema_hash"],
        "state_stats_hash": plan["state_stats_hash"],
        "oracle_config_hash": oracle_config_hash,
        "surrogate_calibration_hash": calibration_hash,
        "surrogate_implementation_hash": implementation_hash,
    }


def _run_condition(
    condition: Mapping[str, object],
    *,
    plan: Mapping[str, object],
    project: ProjectConfig,
    profile: NetworkProfile,
    oracle_config: SurrogateOracleConfig,
    network_profile_config_hash: str,
    project_config_hash: str,
    security_policy_hash: str,
    oracle_config_hash: str,
    implementation_hash: str,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    transport = str(condition["transport"])
    content = str(condition["data_type"])
    compressibility, entropy = CONTENT_PARAMETERS[content]
    backend = SurrogateBackend(
        profile,
        transport_name={"tls": "tcp_tls13", "quic": "quic_v1_tls13"}[transport],
        fragment_calibration=oracle_config.fragment_calibration(transport),
        transport_config=oracle_config.transport,
        compute_calibration=oracle_config.compute,
    )
    state_builder = StateBuilder()
    env = SafeACFEnv(
        network_profile=profile,
        file_size_bytes=int(condition["file_size_mib"]) * 1024 * 1024,
        superblock_size=project.superblock_size,
        compressibility=compressibility,
        entropy_bits=entropy,
        seed=int(condition["comparison_seed"]),
        backend=backend,
        state_builder=state_builder,
        max_memory_mib=float(project.max_memory_mib),
        security_policy=_project_application_policy(project),
        transport_evidence=TransportSecurityEvidence.none("analysis-only-surrogate-no-live-channel"),
    )
    observation, reset_info = env.reset(seed=int(condition["comparison_seed"]))
    if (
        reset_info["action_schema_hash"] != plan["action_schema_hash"]
        or reset_info["state_schema_hash"] != plan["state_schema_hash"]
        or env.state_builder.stats_hash != plan["state_stats_hash"]
    ):
        raise ValueError("Oracle runtime action/state binding differs from the matrix plan")
    common = _common_row_fields(
        condition,
        plan=plan,
        profile_hash=_profile_hash(profile),
        network_profile_config_hash=network_profile_config_hash,
        project_config_hash=project_config_hash,
        security_policy_hash=security_policy_hash,
        oracle_config_hash=oracle_config_hash,
        calibration_hash=oracle_config.calibration_hash,
        implementation_hash=implementation_hash,
    )
    block_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    total_wire_bytes = 0
    total_cpu_s = 0.0
    selected_actions: list[int] = []
    terminated = False
    while not terminated:
        block_id = env._block_id
        mask = env.action_masks()
        legal_ids = [int(value) for value in np.flatnonzero(mask)]
        if not legal_ids:
            raise RuntimeError("Oracle reached a boundary with no legal actions")
        actual_profiles = {env.codec.decode(action_id).crypto_profile for action_id in legal_ids}
        expected_profiles = set(oracle_config.expected_legal_application_profiles)
        if actual_profiles != expected_profiles:
            raise RuntimeError(
                "Oracle legal crypto set differs from frozen expectation: "
                f"actual={sorted(value.value for value in actual_profiles)} "
                f"expected={sorted(value.value for value in expected_profiles)}"
            )
        mask_hash = hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()
        state_hash = hashlib.sha256(np.asarray(observation, dtype="<f4").tobytes()).hexdigest()
        previews: list[tuple[int, object]] = []
        rows_for_hash: list[dict[str, object]] = []
        for action_id in legal_ids:
            request = _request_for_action(env, action_id)
            preview = backend.preview(request)
            previews.append((action_id, preview))
            action = env.codec.decode(action_id)
            preview_audit_metrics = json.dumps(
                dict(preview.simulator_audit_metrics),
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            candidate_payload = {
                "action_id": action_id,
                "duration_s": preview.duration_s,
                "wire_bytes": preview.wire_bytes,
                "compressed_bytes": preview.compressed_bytes,
                "cpu_time_s": preview.cpu_time_s,
            }
            rows_for_hash.append(candidate_payload)
            candidate_rows.append({
                **common,
                "block_id": block_id,
                "preview_boundary_block_id": preview.snapshot.block_id,
                "state_hash": state_hash,
                "action_mask_hash": mask_hash,
                "legal_action_count": len(legal_ids),
                **action.to_dict(),
                "preview_duration_s": preview.duration_s,
                "preview_wire_bytes": preview.wire_bytes,
                "preview_compressed_bytes": preview.compressed_bytes,
                "preview_cpu_time_s": preview.cpu_time_s,
                "preview_goodput_bps": preview.snapshot.goodput_bps,
                "preview_srtt_ms": preview.snapshot.srtt_ms,
                "preview_loss_rate": preview.snapshot.loss_rate,
                "preview_retransmissions": preview.snapshot.retransmissions,
                "preview_timeout_count": preview.snapshot.timeout_count,
                "simulator_audit_metrics": preview_audit_metrics,
                "selected": False,
            })
        selected_id, selected_preview = min(
            previews,
            key=lambda item: (float(item[1].duration_s), item[0]),
        )
        candidate_set_hash = domain_hash(
            ORACLE_CANDIDATE_SET_HASH_DOMAIN,
            {
                "condition_hash": condition["condition_hash"],
                "block_id": block_id,
                "state_hash": state_hash,
                "mask_hash": mask_hash,
                "candidates": rows_for_hash,
            },
        )
        for candidate in candidate_rows[-len(legal_ids):]:
            candidate["candidate_set_hash"] = candidate_set_hash
            candidate["selected"] = int(candidate["action_id"]) == selected_id
        next_observation, reward, terminated, truncated, info = env.step(selected_id)
        if truncated:
            raise RuntimeError("surrogate Oracle episode was unexpectedly truncated")
        if not math.isclose(float(info["duration_s"]), float(selected_preview.duration_s), rel_tol=1e-12, abs_tol=1e-12):
            raise RuntimeError("Oracle preview and committed surrogate branch differ")
        action = env.codec.decode(selected_id)
        snapshot = info["snapshot"]
        boundary_block_id = int(snapshot["block_id"])
        if boundary_block_id != block_id + 1:
            raise RuntimeError("Oracle outcome snapshot violated the block-boundary contract")
        simulator_audit_metrics = dict(info["simulator_audit_metrics"])
        if simulator_audit_metrics != dict(selected_preview.simulator_audit_metrics):
            raise RuntimeError("Oracle preview and committed simulator audit evidence differ")
        block_rows.append({
            **common,
            "block_id": block_id,
            "boundary_block_id": boundary_block_id,
            "state_hash": state_hash,
            "action_mask_hash": mask_hash,
            "candidate_set_hash": candidate_set_hash,
            "legal_action_count": len(legal_ids),
            "enumerated_legal_action_count": len(previews),
            "selected_action_id": selected_id,
            "compression_id": action.compression_id,
            "fragment_size": action.fragment_size,
            "crypto_profile": action.crypto_profile.value,
            "selection_objective": "minimum_preview_duration_s_then_action_id",
            "preview_duration_s": selected_preview.duration_s,
            "committed_duration_s": info["duration_s"],
            "elapsed_s": info["elapsed_s"],
            "wire_bytes": info["wire_bytes"],
            "compressed_bytes": info["compressed_bytes"],
            "cpu_time_s": selected_preview.cpu_time_s,
            "reward": reward,
            "goodput_bps": snapshot["goodput_bps"],
            "srtt_ms": snapshot["srtt_ms"],
            "loss_rate": snapshot["loss_rate"],
            "retransmissions": snapshot["retransmissions"],
            "timeout_count": snapshot["timeout_count"],
            "simulator_audit_metrics": json.dumps(
                simulator_audit_metrics,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
            "profile_time_s": float(info["elapsed_s"]),
        })
        total_wire_bytes += int(info["wire_bytes"])
        total_cpu_s += float(selected_preview.cpu_time_s)
        selected_actions.append(selected_id)
        observation = next_observation

    elapsed_s = float(block_rows[-1]["elapsed_s"])
    file_size_mib = int(condition["file_size_mib"])
    transfer = {
        **common,
        "status": "model_output_complete",
        "completed": True,
        "elapsed_s": elapsed_s,
        "goodput_mbps": file_size_mib * 8 / max(elapsed_s, 1e-12),
        "blocks": len(block_rows),
        "candidate_previews": len(candidate_rows),
        "all_legal_actions_enumerated": all(
            int(row["legal_action_count"]) == int(row["enumerated_legal_action_count"])
            for row in block_rows
        ),
        "total_wire_bytes": total_wire_bytes,
        "total_cpu_time_s": total_cpu_s,
        "switch_count": sum(
            left != right for left, right in zip(selected_actions, selected_actions[1:])
        ),
        "security_violations": 0,
        "illegal_actions": 0,
        "hash_failures": 0,
        "authentication_failures": 0,
        "integrity_check": "not_applicable_surrogate_model_output",
    }
    env.close()
    return transfer, block_rows, candidate_rows


def _nearest_rank(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("percentile requires at least one value")
    rank = max(1, math.ceil(percentile / 100.0 * len(ordered)))
    return float(ordered[min(rank, len(ordered)) - 1])


def _bootstrap_median_interval(
    values: Sequence[float],
    *,
    samples: int,
    confidence: float,
    seed: int,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("bootstrap requires at least one value")
    if array.size == 1:
        return float(array[0]), float(array[0])
    rng = np.random.default_rng(seed)
    medians = np.median(rng.choice(array, size=(samples, array.size), replace=True), axis=1)
    tail = (1.0 - confidence) / 2.0
    return float(np.quantile(medians, tail)), float(np.quantile(medians, 1.0 - tail))


def summarize_oracle_transfers(
    rows: Iterable[Mapping[str, object]],
    *,
    config: SurrogateOracleConfig,
) -> list[dict[str, object]]:
    """Compute a standalone surrogate-only summary; no real rows are accepted."""

    groups: dict[tuple[object, ...], list[Mapping[str, object]]] = defaultdict(list)
    keys = ("network_profile", "transport_stratum", "file_size_mib", "data_type")
    for row in rows:
        if (
            row.get("result_class") != ORACLE_RESULT_CLASS
            or row.get("analysis_only") is not True
            or row.get("real_protocol_executed") is not False
        ):
            raise ValueError("standalone Oracle statistics reject non-surrogate or real-protocol rows")
        groups[tuple(row[key] for key in keys)].append(row)
    summaries: list[dict[str, object]] = []
    for group, values in sorted(groups.items(), key=lambda item: tuple(str(value) for value in item[0])):
        completed = [row for row in values if row.get("completed") is True]
        elapsed = [float(row["elapsed_s"]) for row in completed]
        goodput = [float(row["goodput_mbps"]) for row in completed]
        group_seed = int(
            domain_hash(
                "sacf-surrogate-oracle-bootstrap-group-v1",
                {"group": list(group), "seed": config.bootstrap_seed},
            )[:16],
            16,
        )
        low, high = _bootstrap_median_interval(
            elapsed,
            samples=config.bootstrap_samples,
            confidence=config.confidence_level,
            seed=group_seed,
        )
        summaries.append({
            **dict(zip(keys, group, strict=True)),
            "method": "Oracle",
            "analysis_only": True,
            "oracle_kind": ORACLE_KIND,
            "analysis_role": "surrogate_model_upper_bound_reference",
            "surrogate_upper_bound_scope": "per_boundary_legal_action_set",
            "global_sequence_optimality_proven": False,
            "real_protocol_upper_bound_claim": False,
            "result_class": ORACLE_RESULT_CLASS,
            "measurement_class": "surrogate_model_output",
            "real_protocol_executed": False,
            "runs": len(values),
            "completed_runs": len(completed),
            "completion_rate": len(completed) / len(values),
            "median_elapsed_s": statistics.median(elapsed),
            "q1_elapsed_s": float(np.quantile(elapsed, 0.25)),
            "q3_elapsed_s": float(np.quantile(elapsed, 0.75)),
            "p95_elapsed_s": _nearest_rank(elapsed, 95),
            "mean_elapsed_s": statistics.fmean(elapsed),
            "sample_stdev_elapsed_s": statistics.stdev(elapsed) if len(elapsed) >= 2 else 0.0,
            "bootstrap_median_ci_low_s": low,
            "bootstrap_median_ci_high_s": high,
            "bootstrap_confidence_level": config.confidence_level,
            "bootstrap_samples": config.bootstrap_samples,
            "mean_goodput_mbps": statistics.fmean(goodput),
            "security_violations": sum(int(row["security_violations"]) for row in values),
            "illegal_actions": sum(int(row["illegal_actions"]) for row in values),
        })
    return summaries


def _report(*, conditions: int, blocks: int, candidates: int) -> str:
    return "\n".join([
        "# Analysis-only calibrated-surrogate Oracle",
        "",
        "This artifact contains deterministic surrogate model outputs for planned real-protocol conditions.",
        "It contains no TCP/TLS or QUIC transfer measurement, does not read real attempt results, and is not a deployable online policy.",
        "",
        f"- Conditions: {conditions}",
        f"- Superblock decisions: {blocks}",
        f"- Legal-action previews: {candidates}",
        f"- Semantics: `{ORACLE_SEMANTICS}`",
        "- Selection: minimum one-step surrogate duration at each boundary, with action ID as the deterministic tie break",
        "- Analysis role: surrogate-model upper-bound reference over the legal candidates at each observed boundary",
        "- Scope limit: no global action-sequence optimality or real-protocol upper-bound claim",
        "- Transport column: planned analysis stratum; the surrogate is a calibrated reliable-stream model, not a live TLS/QUIC stack",
        "- Safety/action legality: project configuration and security policy must match the source run's registered snapshot and plan hashes",
        "",
        "`oracle_summary.csv` is computed only from `oracle_per_transfer.csv`. It must remain separate from real-protocol statistics.",
        "The calibration manifest distinguishes empirical anchors from explicit model assumptions.",
        "",
    ])


def run_surrogate_oracle(
    *,
    matrix_plan_path: str | Path,
    experiment_config_path: str | Path,
    network_profiles_path: str | Path,
    oracle_config_path: str | Path,
    output_path: str | Path,
    repository_root: str | Path,
    project_config_path: str | Path | None = None,
    analysis_plan_path: str | Path | None = None,
) -> dict[str, object]:
    """Execute an atomic, plan-bound, analysis-only surrogate Oracle run."""

    repository = Path(repository_root).resolve()
    if not repository.is_dir():
        raise FileNotFoundError(repository)
    paths = {
        "matrix_plan": Path(matrix_plan_path).resolve(),
        "experiment_config": Path(experiment_config_path).resolve(),
        "network_profiles": Path(network_profiles_path).resolve(),
        "oracle_config": Path(oracle_config_path).resolve(),
        "project_config": (
            (repository / "sacf_rl/configs/default.yaml").resolve()
            if project_config_path is None
            else Path(project_config_path).resolve()
        ),
    }
    for name, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(f"{name} is missing: {path}")
    selected_path = None if analysis_plan_path is None else Path(analysis_plan_path).resolve()
    if selected_path is not None and not selected_path.is_file():
        raise FileNotFoundError(selected_path)

    plan_raw = json.loads(paths["matrix_plan"].read_text(encoding="utf-8"))
    if not isinstance(plan_raw, dict):
        raise ValueError("matrix plan must be a JSON object")
    plan: dict[str, object] = plan_raw
    _verify_plan(plan)
    project, project_binding = _frozen_project_binding(
        plan_path=paths["matrix_plan"],
        plan=plan,
        project_config_path=paths["project_config"],
    )
    selected, selection_source = _load_selected_analysis_rows(plan, selected_path)
    git = git_state(repository)
    if git["dirty"]:
        raise RuntimeError("surrogate Oracle requires a clean Git workspace")
    if git["commit"] != plan["git_commit"]:
        raise RuntimeError("surrogate Oracle Git commit differs from the frozen matrix plan")

    config_hash = sha256_file(paths["experiment_config"])
    if config_hash != plan["config_hash"]:
        raise ValueError("source experiment config hash differs from the matrix plan")
    experiment = load_experiment_config(paths["experiment_config"])
    raw_experiment = yaml.safe_load(paths["experiment_config"].read_text(encoding="utf-8"))
    analysis_extension = raw_experiment.get("analysis_only", {}) if isinstance(raw_experiment, dict) else {}
    if not isinstance(analysis_extension, dict) or analysis_extension.get("methods") != ["Oracle"]:
        raise ValueError("source experiment config does not authorize an analysis-only Oracle")
    if project.superblock_size != experiment.superblock_size:
        raise ValueError("project and experiment superblock sizes differ")
    for row in selected:
        if str(row["network_profile"]) not in experiment.network_profiles:
            raise ValueError("planned Oracle profile is outside the source experiment config")
        if (
            str(row["transport"]) not in experiment.real_protocols.transports
            or int(row["file_size_mib"]) not in experiment.real_protocols.file_sizes_mib
            or str(row["data_type"]) not in experiment.real_protocols.data_types
            or not 0 <= int(row["repetition"]) < experiment.repetitions
        ):
            raise ValueError("planned Oracle condition is outside the source real-protocol matrix")

    codec = ActionCodec()
    state = StateBuilder()
    if (
        plan["action_schema_hash"] != codec.schema_hash
        or plan["state_schema_hash"] != state.schema_hash
        or plan["state_stats_hash"] != state.stats_hash
    ):
        raise ValueError("current action/state schema differs from the frozen matrix plan")

    oracle_config = load_surrogate_oracle_config(paths["oracle_config"])
    evidence = _verify_evidence(repository, oracle_config)
    for profile in oracle_config.expected_legal_application_profiles:
        availability = profile_availability(profile)
        if not availability.available:
            raise RuntimeError(f"frozen legal crypto profile is unavailable: {profile.value}")
    network_profiles = load_network_profiles(paths["network_profiles"])
    network_profile_config_hash = sha256_file(paths["network_profiles"])
    implementation = _implementation_binding()
    implementation_hash = str(implementation["hash"])
    oracle_config_hash = sha256_file(paths["oracle_config"])
    project_config_hash = str(project_binding["project_config_hash"])
    security_policy_hash = str(project_binding["security_policy_hash"])

    for row in selected:
        profile_name = str(row["network_profile"])
        if profile_name not in network_profiles:
            raise ValueError(f"planned Oracle profile is missing from frozen catalog: {profile_name}")
        _recompute_condition(
            row,
            profile=network_profiles[profile_name],
            superblock_size=experiment.superblock_size,
        )

    output = Path(output_path).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.parent / f".{output.name}.tmp-{uuid.uuid4().hex}"
    if staging.exists():
        raise FileExistsError(staging)
    staging.mkdir(parents=False)
    try:
        transfers: list[dict[str, object]] = []
        blocks: list[dict[str, object]] = []
        candidates: list[dict[str, object]] = []
        for row in selected:
            transfer, condition_blocks, condition_candidates = _run_condition(
                row,
                plan=plan,
                project=project,
                profile=network_profiles[str(row["network_profile"])],
                oracle_config=oracle_config,
                network_profile_config_hash=network_profile_config_hash,
                project_config_hash=project_config_hash,
                security_policy_hash=security_policy_hash,
                oracle_config_hash=oracle_config_hash,
                implementation_hash=implementation_hash,
            )
            transfers.append(transfer)
            blocks.extend(condition_blocks)
            candidates.extend(condition_candidates)
        summaries = summarize_oracle_transfers(transfers, config=oracle_config)

        atomic_write_csv(staging / "oracle_per_transfer.csv", transfers)
        atomic_write_csv(staging / "oracle_per_block.csv", blocks)
        atomic_write_csv(staging / "oracle_candidates.csv", candidates)
        atomic_write_csv(staging / "oracle_summary.csv", summaries)
        atomic_write_text(
            staging / "oracle_report.md",
            _report(conditions=len(transfers), blocks=len(blocks), candidates=len(candidates)),
        )
        environment = environment_metadata()
        environment.update({
            "network_execution": "not_executed",
            "measurement_class": "surrogate_model_output",
            "result_class": ORACLE_RESULT_CLASS,
            "real_protocol_executed": False,
        })
        atomic_write_json(staging / "oracle_environment.json", environment)
        provenance = {
            "schema_version": ORACLE_SCHEMA_VERSION,
            "created_utc": _utc_now(),
            "analysis_only": True,
            "oracle_kind": ORACLE_KIND,
            "oracle_semantics": ORACLE_SEMANTICS,
            "analysis_role": "surrogate_model_upper_bound_reference",
            "surrogate_upper_bound_scope": "per_boundary_legal_action_set",
            "global_sequence_optimality_proven": False,
            "real_protocol_upper_bound_claim": False,
            "result_class": ORACLE_RESULT_CLASS,
            "measurement_class": "surrogate_model_output",
            "network_execution": "not_executed",
            "real_protocol_executed": False,
            "future_real_network_observed": False,
            "offline_frozen_profile_schedule_used": True,
            "deployable_online_method": False,
            "git": git,
            "plan_hash": plan["plan_hash"],
            "git_commit": plan["git_commit"],
            "experiment_config_hash": config_hash,
            "project_config_hash": project_config_hash,
            "project_config_hash_domain": PROJECT_CONFIG_HASH_DOMAIN,
            "project_config_file_sha256": project_binding["project_config_file_sha256"],
            "security_policy_hash": security_policy_hash,
            "security_policy_hash_domain": SECURITY_POLICY_HASH_DOMAIN,
            "frozen_project_binding": project_binding,
            "action_schema_hash": codec.schema_hash,
            "state_schema_hash": state.schema_hash,
            "state_stats_hash": state.stats_hash,
            "network_profile_config_hash": network_profile_config_hash,
            "oracle_config_hash": oracle_config_hash,
            "surrogate_calibration_hash": oracle_config.calibration_hash,
            "surrogate_implementation": implementation,
            "calibration": oracle_config.calibration_payload,
            "verified_calibration_evidence": evidence,
            "selection_source": selection_source,
            "source_inputs": {
                **{
                    name: {"path": str(path), "sha256": sha256_file(path)}
                    for name, path in paths.items()
                },
                "source_run_manifest": {
                    "path": str(project_binding["manifest_path"]),
                    "sha256": project_binding["manifest_sha256"],
                },
                "project_config_snapshot": {
                    "path": str(project_binding["snapshot_path"]),
                    "sha256": project_binding["snapshot_sha256"],
                },
            },
            "input_boundary": {
                "read_classes": [
                    "full_matrix_plan",
                    "analysis_only_oracle_plan",
                    "experiment_config",
                    "project_config",
                    "registered_project_config_snapshot",
                    "source_run_manifest",
                    "network_profile_catalog",
                    "calibration_config_and_evidence",
                ],
                "forbidden_classes": [
                    "real_protocol_attempts",
                    "per_transfer_real_results",
                    "per_block_real_results",
                    "qdisc_observations",
                    "future_network_telemetry",
                ],
                "real_measurement_inputs": [],
            },
            "counts": {
                "conditions": len(transfers),
                "blocks": len(blocks),
                "candidate_previews": len(candidates),
                "summary_groups": len(summaries),
            },
        }
        atomic_write_json(staging / "oracle_provenance.json", provenance)

        files: dict[str, dict[str, object]] = {}
        for path in sorted(staging.rglob("*")):
            if path.is_file() and path.name != "oracle_manifest.json":
                files[path.relative_to(staging).as_posix()] = {
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
        manifest = {
            "schema_version": ORACLE_SCHEMA_VERSION,
            "created_utc": _utc_now(),
            "analysis_only": True,
            "oracle_kind": ORACLE_KIND,
            "oracle_semantics": ORACLE_SEMANTICS,
            "analysis_role": "surrogate_model_upper_bound_reference",
            "surrogate_upper_bound_scope": "per_boundary_legal_action_set",
            "global_sequence_optimality_proven": False,
            "real_protocol_upper_bound_claim": False,
            "result_class": ORACLE_RESULT_CLASS,
            "measurement_class": "surrogate_model_output",
            "network_execution": "not_executed",
            "real_protocol_executed": False,
            "future_real_network_observed": False,
            "offline_frozen_profile_schedule_used": True,
            "deployable_online_method": False,
            "plan_hash": plan["plan_hash"],
            "git_commit": plan["git_commit"],
            "experiment_config_hash": config_hash,
            "project_config_hash": project_config_hash,
            "project_config_hash_domain": PROJECT_CONFIG_HASH_DOMAIN,
            "project_config_file_sha256": project_binding["project_config_file_sha256"],
            "security_policy_hash": security_policy_hash,
            "security_policy_hash_domain": SECURITY_POLICY_HASH_DOMAIN,
            "network_profile_config_hash": network_profile_config_hash,
            "oracle_config_hash": oracle_config_hash,
            "action_schema_hash": codec.schema_hash,
            "state_schema_hash": state.schema_hash,
            "state_stats_hash": state.stats_hash,
            "surrogate_calibration_hash": oracle_config.calibration_hash,
            "surrogate_implementation_hash": implementation_hash,
            "conditions": len(transfers),
            "blocks": len(blocks),
            "candidate_previews": len(candidates),
            "files": files,
            "artifact_tree_hash_domain": ORACLE_ARTIFACT_HASH_DOMAIN,
            "artifact_tree_hash": domain_hash(ORACLE_ARTIFACT_HASH_DOMAIN, files),
        }
        atomic_write_json(staging / "oracle_manifest.json", manifest)
        os.replace(staging, output)
    except BaseException:
        resolved_staging = staging.resolve()
        if resolved_staging.parent == output.parent.resolve() and resolved_staging.name.startswith(f".{output.name}.tmp-"):
            shutil.rmtree(resolved_staging, ignore_errors=True)
        raise
    return {
        "status": "complete",
        "output": str(output),
        "result_class": ORACLE_RESULT_CLASS,
        "analysis_only": True,
        "real_protocol_executed": False,
        "conditions": len(transfers),
        "blocks": len(blocks),
        "candidate_previews": len(candidates),
        "manifest": str(output / "oracle_manifest.json"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the plan-bound analysis-only calibrated-surrogate Oracle"
    )
    parser.add_argument("--matrix-plan", required=True, help="full_matrix_plan.json")
    parser.add_argument("--analysis-plan", help="optional selected analysis_only_oracle_plan.json")
    parser.add_argument("--experiment-config", required=True)
    parser.add_argument("--network-profiles", required=True)
    parser.add_argument("--oracle-config", required=True)
    parser.add_argument("--project-config")
    parser.add_argument("--repository-root", default=".")
    parser.add_argument("--output", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = run_surrogate_oracle(
        matrix_plan_path=args.matrix_plan,
        analysis_plan_path=args.analysis_plan,
        experiment_config_path=args.experiment_config,
        network_profiles_path=args.network_profiles,
        oracle_config_path=args.oracle_config,
        project_config_path=args.project_config,
        repository_root=args.repository_root,
        output_path=args.output,
    )
    json.dump(result, sys.stdout, ensure_ascii=False, indent=2, sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":  # pragma: no cover - script boundary
    raise SystemExit(main())
