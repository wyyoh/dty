"""Linux three-namespace runner for dynamic TLS/QUIC policy experiments."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from sacf_rl.ablations.runtime import (
    ABLATION_INVOCATION_HASH_DOMAIN,
    DEPLOYABLE_ABLATION_ENV,
    ablation_invocation_hash,
)
from sacf_rl.ablations.spec import AblationSpec, write_spec
from sacf_rl.common.config import (
    ProjectConfig,
    default_config_path,
    load_project_config,
    validate_project_config,
)
from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.optional_dependencies import require_optional
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.data_plane.key_provider import experiment_key_provider
from sacf_rl.experiments.certificates import generate_localhost_certificate
from sacf_rl.experiments.experiment_config import CONTENT_PARAMETERS, load_experiment_config
from sacf_rl.experiments.matrix_artifacts import (
    AttemptJournal,
    RunLock,
    WSL_ENVIRONMENT_BINDING_DOMAIN,
    assert_wsl_application_provenance_unchanged,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    enforce_free_space,
    environment_binding as _environment_binding,
    environment_metadata,
    git_state,
    hash_path,
)
from sacf_rl.experiments.matrix_plan import (
    ANALYSIS_HASH_DOMAIN,
    PLAN_HASH_DOMAIN,
    ConditionSpec,
    build_matrix_plan,
    canonical_json_bytes,
    domain_hash,
    select_plan_tasks,
    stable_task_key,
    validate_timeout_s,
)
from sacf_rl.experiments.matrix_statistics import write_matrix_statistics
from sacf_rl.experiments.netem import LinuxNetemTopology
from sacf_rl.experiments.real_policy import (
    REAL_LEARNING_STATE_EXCLUSIONS,
    REAL_LEARNING_TELEMETRY_SEMANTICS,
)
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH
from sacf_rl.rl.network import NetworkProfile, load_network_profiles


NETEM_SCHEDULE_HASH_DOMAIN = "sacf-linux-netem-schedule-v1"
CONDITION_HASH_DOMAIN = "sacf-real-protocol-condition-v1"
PROJECT_CONFIG_HASH_DOMAIN = "sacf-project-config-snapshot-v1"
SECURITY_POLICY_HASH_DOMAIN = "sacf-security-policy-v1"
_SCENARIO_REFERENCE_FIELDS = (
    "scenario_id",
    "condition_hash",
    "condition_hash_domain",
    "netem_schedule_hash",
    "netem_schedule_hash_domain",
    "domain_label",
    "comparison_seed",
)
_TASK_RESULT_BINDING_FIELDS = (
    "git_commit",
    "config_hash",
    "project_config_hash",
    "security_policy_hash",
    "model_binding_hash",
    "action_schema_hash",
    "state_schema_hash",
    "state_stats_hash",
)


def _task_result_bindings(task: Mapping[str, object]) -> dict[str, object]:
    """Copy every frozen task binding required by result consumers."""

    return {field: task[field] for field in _TASK_RESULT_BINDING_FIELDS}


def _remote_endpoint_command() -> list[str]:
    """Build an absolute endpoint command without dereferencing a venv symlink.

    On POSIX virtual environments, ``sys.executable`` commonly names a symlink
    whose lexical path selects the virtual environment.  ``Path.resolve()`` (or
    ``realpath``) would replace it with the base interpreter and silently drop
    the environment's site-packages.  ``abspath`` removes any dependence on the
    child process's PATH/current directory while preserving that symlink.
    """

    if not sys.executable:
        raise RuntimeError("the active Python interpreter path is unavailable")
    python = os.path.abspath(sys.executable)
    return [python, "-m", "sacf_rl.experiments.remote_endpoint"]


def _project_config_snapshot(
    project: ProjectConfig,
    *,
    source_path: Path,
    explicit: bool,
) -> dict[str, object]:
    """Return a normalized, secret-free binding of the effective config."""

    normalized = json.loads(canonical_json_bytes(project.to_dict()).decode("utf-8"))
    security_policy = normalized["security_policy"]
    snapshot: dict[str, object] = {
        "schema_version": 1,
        "normalization": "validated ProjectConfig.to_dict",
        "project_config": normalized,
        "project_config_hash_domain": PROJECT_CONFIG_HASH_DOMAIN,
        "project_config_hash": domain_hash(PROJECT_CONFIG_HASH_DOMAIN, normalized),
        "security_policy_hash_domain": SECURITY_POLICY_HASH_DOMAIN,
        "security_policy_hash": domain_hash(
            SECURITY_POLICY_HASH_DOMAIN,
            security_policy,
        ),
        "source": {
            "kind": "explicit" if explicit else "packaged_default",
            "file_name": source_path.name,
            "file_sha256": sha256_file(source_path),
        },
        "secret_material_included": False,
    }
    _validate_project_config_snapshot(snapshot)
    return snapshot


def _validate_project_config_snapshot(
    snapshot: Mapping[str, object],
) -> dict[str, object]:
    """Validate the normalized hashes without consulting mutable source files."""

    if snapshot.get("schema_version") != 1:
        raise RuntimeError("unsupported project config snapshot schema")
    normalized = snapshot.get("project_config")
    if not isinstance(normalized, dict):
        raise RuntimeError("project config snapshot omits normalized project_config")
    canonical = json.loads(
        canonical_json_bytes(validate_project_config(normalized).to_dict()).decode("utf-8")
    )
    if canonical != normalized:
        raise RuntimeError("project config snapshot is not canonically normalized")
    if snapshot.get("secret_material_included") is not False:
        raise RuntimeError("project config snapshot may contain secret material")
    expected_config_hash = domain_hash(PROJECT_CONFIG_HASH_DOMAIN, normalized)
    if (
        snapshot.get("project_config_hash_domain") != PROJECT_CONFIG_HASH_DOMAIN
        or snapshot.get("project_config_hash") != expected_config_hash
    ):
        raise RuntimeError("project config snapshot hash mismatch")
    security_policy = normalized.get("security_policy")
    if not isinstance(security_policy, dict):
        raise RuntimeError("project config snapshot omits security_policy")
    expected_policy_hash = domain_hash(
        SECURITY_POLICY_HASH_DOMAIN,
        security_policy,
    )
    if (
        snapshot.get("security_policy_hash_domain") != SECURITY_POLICY_HASH_DOMAIN
        or snapshot.get("security_policy_hash") != expected_policy_hash
    ):
        raise RuntimeError("project config security policy hash mismatch")
    return dict(snapshot)


def _frozen_plan_timeout_s(plan: Mapping[str, object]) -> float:
    """Validate and return the timeout carried by every deployable identity."""

    timeout_s = validate_timeout_s(
        plan.get("timeout_s"),
        label="full matrix plan timeout_s",
    )
    tasks = plan.get("tasks")
    if not isinstance(tasks, list):
        raise RuntimeError("full matrix plan tasks are malformed")
    for raw in tasks:
        if not isinstance(raw, Mapping):
            raise RuntimeError("full matrix plan task is malformed")
        if validate_timeout_s(
            raw.get("timeout_s"),
            label="deployable task timeout_s",
        ) != timeout_s:
            raise RuntimeError("deployable task timeout_s differs from the frozen plan")
    return timeout_s


def _bind_project_snapshot_to_plan(
    plan: Mapping[str, object],
    snapshot: Mapping[str, object],
) -> dict[str, object]:
    """Make the effective project/security policy part of the frozen plan hash."""

    project_hash = snapshot["project_config_hash"]
    security_hash = snapshot["security_policy_hash"]
    timeout_s = _frozen_plan_timeout_s(plan)
    payload = dict(plan)
    payload.pop("plan_hash", None)
    tasks: list[dict[str, object]] = []
    for raw in plan.get("tasks", []):  # type: ignore[union-attr]
        task = dict(raw)
        task.update({
            "project_config_hash": project_hash,
            "security_policy_hash": security_hash,
        })
        task["task_key"] = stable_task_key(task)
        tasks.append(task)
    analysis_only: list[dict[str, object]] = []
    for raw in plan.get("analysis_only", []):  # type: ignore[union-attr]
        row = dict(raw)
        row.update({
            "project_config_hash": project_hash,
            "security_policy_hash": security_hash,
        })
        row["analysis_id"] = domain_hash(
            ANALYSIS_HASH_DOMAIN,
            {
                "git_commit": plan["git_commit"],
                "config_hash": plan["config_hash"],
                "project_config_hash": project_hash,
                "security_policy_hash": security_hash,
                "scenario_id": row["scenario_id"],
                "condition_hash": row["condition_hash"],
                "method": "Oracle",
                "execution": "analysis_only",
                "action_schema_hash": plan["action_schema_hash"],
                "state_schema_hash": plan["state_schema_hash"],
                "state_stats_hash": plan["state_stats_hash"],
            },
        )
        analysis_only.append(row)
    payload["tasks"] = tasks
    payload["analysis_only"] = analysis_only
    payload.update({
        "project_config_hash_domain": PROJECT_CONFIG_HASH_DOMAIN,
        "project_config_hash": project_hash,
        "security_policy_hash_domain": SECURITY_POLICY_HASH_DOMAIN,
        "security_policy_hash": security_hash,
    })
    payload["plan_hash"] = domain_hash(PLAN_HASH_DOMAIN, payload)
    return payload


def _validate_registered_project_snapshot(
    output: Path,
    snapshot_path: Path,
    snapshot: Mapping[str, object],
) -> None:
    """Require an applied run's root manifest to retain the frozen snapshot."""

    manifest_path = output / "manifest.json"
    if not manifest_path.is_file():
        return
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("resume run manifest is invalid") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise RuntimeError("resume run manifest schema is invalid")
    files = manifest.get("files")
    binding = (
        files.get("project_config_snapshot.json")
        if isinstance(files, dict)
        else None
    )
    if not isinstance(binding, dict):
        raise RuntimeError("run manifest omits project_config_snapshot.json")
    if (
        binding.get("bytes") != snapshot_path.stat().st_size
        or binding.get("sha256") != sha256_file(snapshot_path)
        or manifest.get("project_config_hash")
        != snapshot.get("project_config_hash")
        or manifest.get("security_policy_hash")
        != snapshot.get("security_policy_hash")
    ):
        raise RuntimeError("registered project config snapshot binding changed")


def _strict_json_object(path: Path, *, artifact: str) -> tuple[dict[str, object], bytes]:
    """Read a resume-bound JSON object without accepting ambiguous encodings."""

    if path.is_symlink() or not path.is_file():
        raise RuntimeError(f"{artifact} is missing or is not a regular file")
    try:
        raw = path.read_bytes()

        def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
            result: dict[str, object] = {}
            for key, value in pairs:
                if key in result:
                    raise RuntimeError(f"{artifact} contains duplicate JSON key: {key}")
                result[key] = value
            return result

        def reject_nonfinite(value: str) -> object:
            raise RuntimeError(f"{artifact} contains non-finite JSON value: {value}")

        value = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_nonfinite,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"{artifact} is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"{artifact} root is not an object")
    return value, raw


def _validate_resume_environment(
    output: Path,
    fresh_environment: Mapping[str, object],
) -> None:
    """Fail closed before a resume can extend an old or re-signed environment."""

    existing, environment_bytes = _strict_json_object(
        output / "environment.json",
        artifact="resume environment.json",
    )
    fresh_hash = fresh_environment.get("environment_binding_hash")
    if (
        set(existing) != set(fresh_environment)
        or type(existing.get("environment_schema_version")) is not int
        or existing.get("environment_schema_version") != 2
        or existing.get("environment_binding_domain") != WSL_ENVIRONMENT_BINDING_DOMAIN
        or type(fresh_environment.get("environment_schema_version")) is not int
        or fresh_environment.get("environment_schema_version") != 2
        or fresh_environment.get("environment_binding_domain")
        != WSL_ENVIRONMENT_BINDING_DOMAIN
        or existing.get("environment_binding_hash") != _environment_binding(existing)
        or fresh_hash != _environment_binding(fresh_environment)
        or existing.get("environment_binding_hash") != fresh_hash
    ):
        raise RuntimeError(
            "resume environment differs from the exact schema-v2 dependency/platform binding"
        )

    manifest, _manifest_bytes = _strict_json_object(
        output / "manifest.json",
        artifact="resume manifest.json",
    )
    files = manifest.get("files")
    environment_record = files.get("environment.json") if isinstance(files, dict) else None
    if (
        type(manifest.get("schema_version")) is not int
        or manifest.get("schema_version") != 1
        or manifest.get("platform_class") != existing.get("platform_class")
        or type(manifest.get("environment_schema_version")) is not int
        or manifest.get("environment_schema_version") != 2
        or manifest.get("environment_binding_domain") != WSL_ENVIRONMENT_BINDING_DOMAIN
        or manifest.get("environment_binding_hash") != fresh_hash
        or not isinstance(environment_record, dict)
        or set(environment_record) != {"bytes", "sha256"}
        or environment_record.get("bytes") != len(environment_bytes)
        or environment_record.get("sha256")
        != hashlib.sha256(environment_bytes).hexdigest()
    ):
        raise RuntimeError("resume manifest and environment bindings differ")


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _generate_content(path: Path, size_bytes: int, kind: str, seed: int) -> str:
    rng = random.Random(seed)
    pattern = f"SACF-LINUX-NETEM:{kind}:{seed}\n".encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    remaining = size_bytes
    with path.open("wb") as stream:
        while remaining:
            length = min(1024 * 1024, remaining)
            if kind == "compressible":
                data = (pattern * (length // len(pattern) + 1))[:length]
            elif kind == "incompressible":
                data = rng.randbytes(length)
            else:
                split = length // 2
                data = (pattern * (split // len(pattern) + 1))[:split] + rng.randbytes(length - split)
            stream.write(data)
            remaining -= length
        stream.flush()
        os.fsync(stream.fileno())
    return sha256_file(path)


def _paired_condition_seed(
    base_seed: int,
    *,
    profile_name: str,
    transport: str,
    file_size_mib: int,
    data_type: str,
    repetition: int,
) -> int:
    """Use one deterministic content/netem seed for every compared method."""

    canonical = json.dumps(
        {
            "profile": profile_name,
            "transport": transport,
            "file_size_mib": file_size_mib,
            "data_type": data_type,
            "repetition": repetition,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    offset = int.from_bytes(hashlib.sha256(canonical).digest()[:4], "big")
    return (base_seed + offset) % 2_147_483_647 or 1


def _domain_hash(domain: str, payload: object) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(domain.encode("ascii") + b"\x00" + canonical).hexdigest()


def _segment_netem_seed(comparison_seed: int, segment_index: int) -> int:
    if not 1 <= comparison_seed <= 2_147_483_647:
        raise ValueError("comparison_seed must be in 1..2147483647")
    if segment_index < 0:
        raise ValueError("segment_index must be non-negative")
    return ((comparison_seed + segment_index) % 2_147_483_647) + 1


def _netem_schedule_evidence(
    profile: NetworkProfile,
    *,
    comparison_seed: int,
) -> dict[str, object]:
    """Canonical intended schedule, including the exact per-segment tc seeds."""

    descriptor: dict[str, object] = {
        "profile": profile.name,
        "comparison_seed": comparison_seed,
        "segments": [
            {
                "segment": index,
                "start_s": segment.start_s,
                "end_s": segment.end_s,
                "netem_seed": _segment_netem_seed(comparison_seed, index),
                "conditions": {
                    "bandwidth_mbps": segment.conditions.bandwidth_mbps,
                    "delay_ms": segment.conditions.delay_ms,
                    "loss_rate": segment.conditions.loss_rate,
                    "jitter_ms": segment.conditions.jitter_ms,
                    "reorder_rate": segment.conditions.reorder_rate,
                    "duplicate_rate": segment.conditions.duplicate_rate,
                },
            }
            for index, segment in enumerate(profile.segments)
        ],
    }
    return {
        "hash_domain": NETEM_SCHEDULE_HASH_DOMAIN,
        "hash": _domain_hash(NETEM_SCHEDULE_HASH_DOMAIN, descriptor),
        "descriptor": descriptor,
    }


def _scenario_evidence(
    *,
    profile: NetworkProfile,
    file_size_mib: int,
    data_type: str,
    transport: str,
    repetition: int,
    comparison_seed: int,
    domain_label: str,
    superblock_size: int,
) -> dict[str, object]:
    """Build a method-independent identity for one paired real-protocol condition."""

    if file_size_mib <= 0 or repetition < 0 or superblock_size <= 0:
        raise ValueError("scenario sizes and repetition are outside their valid ranges")
    if data_type not in CONTENT_PARAMETERS:
        raise ValueError(f"unknown scenario data_type: {data_type}")
    if transport not in {"tls", "quic"}:
        raise ValueError(f"unknown scenario transport: {transport}")
    if not domain_label:
        raise ValueError("scenario domain_label must be non-empty")
    schedule = _netem_schedule_evidence(profile, comparison_seed=comparison_seed)
    condition: dict[str, object] = {
        "execution_scope": "linux_three_namespace_netem",
        "domain_label": domain_label,
        "network_profile": profile.name,
        "file_size_mib": file_size_mib,
        "file_size_bytes": file_size_mib * 1024 * 1024,
        "data_type": data_type,
        "compressibility": CONTENT_PARAMETERS[data_type][0],
        "entropy_bits": CONTENT_PARAMETERS[data_type][1],
        "transport": transport,
        "repetition": repetition,
        "comparison_seed": comparison_seed,
        "superblock_size": superblock_size,
        "netem_schedule_hash": schedule["hash"],
        "netem_schedule_hash_domain": schedule["hash_domain"],
    }
    condition_hash = _domain_hash(CONDITION_HASH_DOMAIN, condition)
    return {
        "scenario_id": f"linux-netem-{condition_hash}",
        "condition_hash": condition_hash,
        "condition_hash_domain": CONDITION_HASH_DOMAIN,
        "netem_schedule_hash": schedule["hash"],
        "netem_schedule_hash_domain": schedule["hash_domain"],
        "domain_label": domain_label,
        "comparison_seed": comparison_seed,
        "condition": condition,
        "netem_schedule": schedule["descriptor"],
    }


def _scenario_reference(evidence: dict[str, object]) -> dict[str, object]:
    reference = {field: evidence[field] for field in _SCENARIO_REFERENCE_FIELDS}
    if not isinstance(reference["scenario_id"], str) or not reference["scenario_id"]:
        raise ValueError("scenario evidence omitted scenario_id")
    return reference


def _append_scenario_args(command: list[str], evidence: dict[str, object]) -> None:
    reference = _scenario_reference(evidence)
    for field in _SCENARIO_REFERENCE_FIELDS:
        command.extend([f"--{field.replace('_', '-')}", str(reference[field])])


def _write_json_atomic(path: Path, payload: object) -> None:
    """Publish a coordination/result JSON only after it is complete."""

    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _create_key_memfd(payload: bytes, run_id: str) -> int:
    """Keep the shared transfer key in an anonymous inherited Linux file."""

    if not hasattr(os, "memfd_create") or not hasattr(os, "pwrite"):
        raise RuntimeError("Linux netem execution requires memfd_create and pwrite")
    descriptor = os.memfd_create(f"sacf-{run_id}", flags=0)
    try:
        if os.pwrite(descriptor, payload, 0) != len(payload):
            raise OSError("short write while creating anonymous transfer key")
        os.fchmod(descriptor, 0o600)
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _wait_for_server_ready(path: Path, process: subprocess.Popen[str], timeout_s: float) -> dict[str, object]:
    deadline = time.monotonic() + timeout_s
    while not path.is_file():
        return_code = process.poll()
        if return_code is not None:
            raise RuntimeError(f"server exited before listening (exit code {return_code})")
        if time.monotonic() >= deadline:
            raise TimeoutError("server did not reach its listening barrier")
        time.sleep(0.01)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("invalid server-ready barrier")
    return payload


class _ProfileScheduler:
    def __init__(
        self,
        topology: LinuxNetemTopology,
        profile: NetworkProfile,
        *,
        ready_file: Path | None = None,
        start_file: Path | None = None,
        transfer_ready_file: Path | None = None,
        transfer_start_file: Path | None = None,
        random_seed: int,
        ready_timeout_s: float = 300.0,
    ) -> None:
        self.topology = topology
        self.profile = profile
        self.ready_file = ready_file
        self.start_file = start_file
        self.transfer_ready_file = transfer_ready_file
        self.transfer_start_file = transfer_start_file
        self.random_seed = random_seed
        if (transfer_ready_file is None) != (transfer_start_file is None):
            raise ValueError("transfer ready/start barriers must be supplied together")
        self.ready_timeout_s = ready_timeout_s
        self.stop_event = threading.Event()
        self.events: list[dict[str, object]] = []
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="sacf-netem-profile", daemon=True)

    def _run(self) -> None:
        try:
            if self.ready_file is not None:
                deadline = time.monotonic() + self.ready_timeout_s
                while not self.ready_file.is_file():
                    if self.stop_event.wait(0.01):
                        return
                    if time.monotonic() >= deadline:
                        raise TimeoutError("remote client did not reach the transfer-start barrier")
            first = self.profile.segments[0]
            first_seed = _segment_netem_seed(self.random_seed, 0)
            self.topology.apply_conditions(first.conditions, random_seed=first_seed)
            first_attestation = self.topology.condition_attestation()
            conditioned_monotonic_ns = time.perf_counter_ns()
            conditioned_wall_time_ns = time.time_ns()
            if self.start_file is not None:
                _write_json_atomic(
                    self.start_file,
                    {
                        "profile_conditioned_monotonic_ns": conditioned_monotonic_ns,
                        "profile_conditioned_wall_time_ns": conditioned_wall_time_ns,
                    },
                )
            if self.transfer_ready_file is not None:
                deadline = time.monotonic() + self.ready_timeout_s
                while not self.transfer_ready_file.is_file():
                    if self.stop_event.wait(0.01):
                        return
                    if time.monotonic() >= deadline:
                        raise TimeoutError("remote client did not reach the file-transfer barrier")
                self.topology.apply_conditions(first.conditions, random_seed=first_seed)
                first_attestation = self.topology.condition_attestation()
            started_ns = time.perf_counter_ns()
            started_wall_ns = time.time_ns()
            self.events.append({
                "segment": 0,
                "scheduled_start_s": first.start_s,
                "applied_elapsed_s": 0.0,
                "applied_monotonic_ns": started_ns,
                "applied_wall_time_ns": started_wall_ns,
                "conditions": {
                    "bandwidth_mbps": first.conditions.bandwidth_mbps,
                    "delay_ms": first.conditions.delay_ms,
                    "loss_rate": first.conditions.loss_rate,
                    "jitter_ms": first.conditions.jitter_ms,
                    "reorder_rate": first.conditions.reorder_rate,
                    "duplicate_rate": first.conditions.duplicate_rate,
                },
                "netem_seed": first_seed,
                "condition_attestation": first_attestation,
            })
            if self.transfer_start_file is not None:
                _write_json_atomic(
                    self.transfer_start_file,
                    {
                        "profile_start_monotonic_ns": started_ns,
                        "profile_start_wall_time_ns": started_wall_ns,
                    },
                )
            elif self.start_file is not None:
                _write_json_atomic(
                    self.start_file,
                    {
                        "profile_conditioned_monotonic_ns": conditioned_monotonic_ns,
                        "profile_conditioned_wall_time_ns": conditioned_wall_time_ns,
                        "profile_start_monotonic_ns": started_ns,
                        "profile_start_wall_time_ns": started_wall_ns,
                    },
                )
            for index, segment in enumerate(self.profile.segments[1:], start=1):
                elapsed = (time.perf_counter_ns() - started_ns) / 1_000_000_000
                if self.stop_event.wait(max(segment.start_s - elapsed, 0.0)):
                    return
                segment_seed = _segment_netem_seed(self.random_seed, index)
                self.topology.apply_conditions(segment.conditions, random_seed=segment_seed)
                segment_attestation = self.topology.condition_attestation()
                applied_monotonic_ns = time.perf_counter_ns()
                applied_wall_time_ns = time.time_ns()
                self.events.append({
                    "segment": index,
                    "scheduled_start_s": segment.start_s,
                    "applied_elapsed_s": (applied_monotonic_ns - started_ns) / 1_000_000_000,
                    "applied_monotonic_ns": applied_monotonic_ns,
                    "applied_wall_time_ns": applied_wall_time_ns,
                    "conditions": {
                        "bandwidth_mbps": segment.conditions.bandwidth_mbps,
                        "delay_ms": segment.conditions.delay_ms,
                        "loss_rate": segment.conditions.loss_rate,
                        "jitter_ms": segment.conditions.jitter_ms,
                        "reorder_rate": segment.conditions.reorder_rate,
                        "duplicate_rate": segment.conditions.duplicate_rate,
                    },
                    "netem_seed": segment_seed,
                    "condition_attestation": segment_attestation,
                })
        except BaseException as exc:
            self.error = exc
            for path in (self.start_file, self.transfer_start_file):
                if path is not None:
                    _write_json_atomic(path, {"error": f"{type(exc).__name__}: {exc}"})
            self.stop_event.set()

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise TimeoutError("netem profile scheduler did not stop")
        if self.error is not None:
            raise RuntimeError("netem profile scheduler failed") from self.error


def _registry_candidate_for_method(
    args: argparse.Namespace,
    method: str,
) -> tuple[Path, str] | None:
    registry_root = getattr(args, "candidate_registry_root", None)
    candidate_id = getattr(args, "candidate_id", None)
    if (registry_root is None) != (candidate_id is None):
        raise ValueError(
            "--candidate-registry-root and --candidate-id must be supplied together"
        )
    if registry_root is None or method not in {"OfflineQ", "Shadow", "Guarded"}:
        return None
    return Path(registry_root).resolve(), str(candidate_id)


def _append_model_args(
    command: list[str],
    args: argparse.Namespace,
    *,
    method: str,
) -> None:
    # Baselines must not load unrelated learned artifacts. Besides avoiding
    # needless startup work, this prevents an incompatible BC/PPO directory
    # from invalidating a baseline transfer that never uses that model.
    if method == "OfflinePPO" and args.ppo_model_dir is not None:
        command.extend(["--ppo-model-dir", str(args.ppo_model_dir.resolve())])
    if method == "BC" and args.bc_model_path is not None:
        command.extend(["--bc-model-path", str(args.bc_model_path.resolve())])
    registry_candidate = _registry_candidate_for_method(args, method)
    if registry_candidate is not None:
        registry_root, candidate_id = registry_candidate
        command.extend([
            "--candidate-registry-root", str(registry_root),
            "--candidate-id", candidate_id,
        ])
        authorization_hash = getattr(args, "candidate_evaluation_authorization_hash", None)
        if authorization_hash is not None:
            command.append("--candidate-evaluation")
            command.extend([
                "--candidate-evaluation-authorization-hash",
                str(authorization_hash).lower(),
            ])
    if (
        method in {"Shadow", "Guarded"}
        and registry_candidate is None
        and args.ppo_model_dir is not None
    ):
        command.extend(["--ppo-model-dir", str(args.ppo_model_dir.resolve())])
    if method == "Guarded" and args.ood_detector_path is not None:
        command.extend(["--ood-detector-path", str(args.ood_detector_path.resolve())])
    if (
        method == "Guarded"
        and getattr(args, "auto_rollback_active_candidate", False)
    ):
        if registry_candidate is None:
            raise ValueError("automatic rollback requires an active candidate registry")
        command.append("--auto-rollback-active-candidate")


def _guarded_detector_available(
    args: argparse.Namespace,
    registry_root: Path | None,
) -> bool:
    """A CQL registry candidate carries its own hash-bound OOD detector."""

    return bool(
        registry_root is not None
        or args.ood_detector_path is not None
        or (
            args.ppo_model_dir is not None
            and (args.ppo_model_dir / "ood_detector.json").is_file()
        )
    )


def _schedule_overlap(
    schedule: list[dict[str, object]],
    block_start_ns: int,
    block_end_ns: int,
) -> tuple[int | str, dict[str, float], list[dict[str, object]]]:
    """Return exact per-segment overlap and time-weighted conditions."""

    if block_end_ns <= block_start_ns:
        raise ValueError("block monotonic interval must be positive")
    events = sorted(
        schedule,
        key=lambda event: int(event.get("applied_monotonic_ns", -1)),
    )
    if not events or not all(isinstance(event.get("applied_monotonic_ns"), int) for event in events):
        raise RuntimeError("netem schedule lacks applied monotonic timestamps")
    overlaps: list[dict[str, object]] = []
    weighted_totals: dict[str, float] = {}
    covered_ns = 0
    for index, event in enumerate(events):
        event_start = int(event["applied_monotonic_ns"])
        event_end = (
            int(events[index + 1]["applied_monotonic_ns"])
            if index + 1 < len(events)
            else block_end_ns
        )
        overlap_start = max(block_start_ns, event_start)
        overlap_end = min(block_end_ns, event_end)
        overlap_ns = max(overlap_end - overlap_start, 0)
        if not overlap_ns:
            continue
        conditions = event.get("conditions")
        if not isinstance(conditions, dict):
            raise RuntimeError("netem schedule event lacks conditions")
        covered_ns += overlap_ns
        for name, value in conditions.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise RuntimeError("netem condition is not numeric")
            weighted_totals[str(name)] = weighted_totals.get(str(name), 0.0) + float(value) * overlap_ns
        overlaps.append({
            "segment": event["segment"],
            "overlap_ns": overlap_ns,
            "overlap_s": overlap_ns / 1_000_000_000,
            "fraction": overlap_ns / (block_end_ns - block_start_ns),
            "conditions": conditions,
        })
    expected_ns = block_end_ns - block_start_ns
    if covered_ns != expected_ns:
        raise RuntimeError("netem schedule does not cover the complete block interval")
    weighted = {name: total / covered_ns for name, total in weighted_totals.items()}
    segment: int | str = int(overlaps[0]["segment"]) if len(overlaps) == 1 else "mixed"
    return segment, weighted, overlaps


def _flatten_blocks(
    payload: dict[str, Any],
    metadata: dict[str, object],
    schedule: list[dict[str, object]],
) -> list[dict[str, object]]:
    records = payload.get("block_records", [])
    decisions = payload.get("decisions", [])
    transitions = payload.get("transitions", [])
    snapshots = payload.get("outcome_snapshots", [])
    runtime_audit = payload.get("runtime_audit_metrics", [])
    if payload.get("learning_state_telemetry_semantics") != REAL_LEARNING_TELEMETRY_SEMANTICS:
        raise RuntimeError("remote client returned incompatible learning-state telemetry semantics")
    if not (
        isinstance(runtime_audit, list)
        and len(records) == len(decisions) == len(transitions) == len(snapshots) == len(runtime_audit)
        and all(isinstance(row, dict) for row in runtime_audit)
    ):
        raise RuntimeError("remote client returned incomplete block evidence")
    rows: list[dict[str, object]] = []
    timing = payload.get("timing", {})
    transfer_start_ns = timing.get("client_transfer_start_monotonic_ns") if isinstance(timing, dict) else None
    transfer_start_wall_ns = timing.get("client_transfer_start_wall_time_ns") if isinstance(timing, dict) else None
    if not isinstance(transfer_start_ns, int):
        raise RuntimeError("remote client omitted the transfer monotonic origin")
    for record, decision, transition, snapshot, audit in zip(
        records,
        decisions,
        transitions,
        snapshots,
        runtime_audit,
        strict=True,
    ):
        block_start_ns = record.get("started_monotonic_ns")
        block_end_ns = record.get("completed_monotonic_ns")
        if not isinstance(block_start_ns, int) or not isinstance(block_end_ns, int):
            raise RuntimeError("remote block omitted exact monotonic boundaries")
        if block_start_ns < transfer_start_ns or block_end_ns <= block_start_ns:
            raise RuntimeError("remote block monotonic boundaries are inconsistent")
        exact_duration = (block_end_ns - block_start_ns) / 1_000_000_000
        if abs(float(record["duration_s"]) - exact_duration) > 1e-9:
            raise RuntimeError("remote block duration differs from its monotonic boundaries")
        audit_duration = audit.get("receiver_confirmed_block_duration_s")
        host_cpu_percent = audit.get("host_cpu_percent")
        process_rss_mib = audit.get("process_rss_mib")
        if (
            audit.get("block_id") != record.get("block_id")
            or not isinstance(audit_duration, (int, float))
            or abs(float(audit_duration) - exact_duration) > 1e-9
            or not isinstance(host_cpu_percent, (int, float))
            or not math.isfinite(float(host_cpu_percent))
            or not 0 <= float(host_cpu_percent) <= 100
            or not isinstance(process_rss_mib, (int, float))
            or not math.isfinite(float(process_rss_mib))
            or float(process_rss_mib) <= 0
            or audit.get("learning_state_exclusions") != list(REAL_LEARNING_STATE_EXCLUSIONS)
        ):
            raise RuntimeError("remote runtime-audit metrics are invalid or misaligned")
        if any(
            snapshot.get(name) is not None for name in REAL_LEARNING_STATE_EXCLUSIONS
        ):
            raise RuntimeError("audit-only telemetry leaked into the learning state")
        block_start_elapsed = (block_start_ns - transfer_start_ns) / 1_000_000_000
        elapsed = (block_end_ns - transfer_start_ns) / 1_000_000_000
        block_start_wall_ns = (
            int(transfer_start_wall_ns) + block_start_ns - transfer_start_ns
            if isinstance(transfer_start_wall_ns, int)
            else None
        )
        block_end_wall_ns = (
            int(transfer_start_wall_ns) + block_end_ns - transfer_start_ns
            if isinstance(transfer_start_wall_ns, int)
            else None
        )
        active_segment, weighted_conditions, overlaps = _schedule_overlap(
            schedule,
            block_start_ns,
            block_end_ns,
        )
        config = record["config"]
        receipt = record["receipt"]
        rows.append({
            **metadata,
            "block_id": record["block_id"],
            "proposed_action_id": decision["proposed_action_id"],
            "baseline_action_id": decision["baseline_action_id"],
            "executed_action_id": decision["executed_action_id"],
            "inference_ms": decision["inference_ms"],
            "policy_inference_ms": decision["inference_ms"],
            "fallback_used": decision["fallback_used"],
            "fallback_reasons": json.dumps(decision["fallback_reasons"], separators=(",", ":")),
            "action_mask_hash": decision.get("action_mask_hash"),
            "base_action_mask_hash": decision.get("base_action_mask_hash"),
            "effective_action_mask_hash": decision.get("effective_action_mask_hash"),
            "ablation_spec_hash": decision.get("ablation_spec_hash"),
            "ablation_variant": decision.get("ablation_variant"),
            "ablation_reference": decision.get("ablation_reference"),
            "action_mask": json.dumps(
                transition.get("action_mask", []), separators=(",", ":")
            ),
            "next_action_mask": json.dumps(
                transition.get("next_action_mask", []), separators=(",", ":")
            ),
            "legal_action_count": decision.get("legal_action_count"),
            "baseline_reference_bps": decision.get("baseline_reference_bps"),
            "ood_score": decision.get("ood_score"),
            "compression_id": config["compression_id"],
            "fragment_size": config["fragment_size"],
            "crypto_profile": config["crypto_profile"],
            "duration_s": record["duration_s"],
            "block_start_elapsed_s": block_start_elapsed,
            "elapsed_s": elapsed,
            "block_start_monotonic_ns": block_start_ns,
            "block_end_monotonic_ns": block_end_ns,
            "block_start_wall_time_ns": block_start_wall_ns,
            "block_end_wall_time_ns": block_end_wall_ns,
            "netem_segment": active_segment,
            "netem_conditions": json.dumps(weighted_conditions, sort_keys=True, separators=(",", ":")),
            "netem_segment_overlap": json.dumps(overlaps, sort_keys=True, separators=(",", ":")),
            "bandwidth_setting_mbps": weighted_conditions.get("bandwidth_mbps"),
            "delay_setting_ms": weighted_conditions.get("delay_ms"),
            "loss_setting": weighted_conditions.get("loss_rate"),
            "jitter_setting_ms": weighted_conditions.get("jitter_ms"),
            "reorder_setting": weighted_conditions.get("reorder_rate"),
            "duplicate_setting": weighted_conditions.get("duplicate_rate"),
            "wire_bytes": record["bytes_framed"],
            "plain_bytes": receipt["plain_bytes"],
            "compressed_bytes": record.get("compressed_bytes"),
            "compression_ms": record.get("compression_ms"),
            "crypto_ms": record.get("crypto_ms"),
            "receipt_accepted": receipt["accepted"],
            "receipt_version": receipt["version"],
            "receipt_file_id": receipt["file_id"],
            "receipt_block_id": receipt["block_id"],
            "receipt_config_version": receipt["config_version"],
            "receipt_block_sha256": receipt["block_sha256"],
            "receipt_reason": receipt["reason"],
            "receipt_plain_bytes": receipt["plain_bytes"],
            "receipt_processing_ns": receipt["processing_ns"],
            "receiver_processing_s": int(receipt["processing_ns"]) / 1_000_000_000,
            "reward": transition["reward"],
            "reward_action_id": transition["reward_action_id"],
            "reward_components": json.dumps(
                {"receiver_confirmed_duration": transition["reward"]},
                sort_keys=True,
                separators=(",", ":"),
            ),
            "observation_hash": hashlib.sha256(
                canonical_json_bytes(transition.get("observation", []))
            ).hexdigest(),
            "next_observation_hash": hashlib.sha256(
                canonical_json_bytes(transition.get("next_observation", []))
            ).hexdigest(),
            "action_schema_hash": transition.get("action_schema_hash"),
            "state_schema_hash": transition.get("state_schema_hash"),
            "state_stats_hash": transition.get("state_stats_hash"),
            "reward_schema_hash": transition.get("reward_schema_hash"),
            "goodput_bps": snapshot.get("goodput_bps"),
            "srtt_ms": snapshot.get("srtt_ms"),
            "rttvar_ms": snapshot.get("rttvar_ms"),
            "min_rtt_ms": snapshot.get("min_rtt_ms"),
            "loss_rate": snapshot.get("loss_rate"),
            "retransmissions": snapshot.get("retransmissions"),
            "timeout_count": snapshot.get("timeout_count"),
            "pto_count": snapshot.get("pto_count"),
            "cwnd_bytes": snapshot.get("cwnd_bytes"),
            "bytes_in_flight": snapshot.get("bytes_in_flight"),
            "delivery_rate_bps": snapshot.get("delivery_rate_bps"),
            "learning_state_app_feedback_delay_ms": snapshot.get("app_feedback_delay_ms"),
            "learning_state_cpu_percent": snapshot.get("cpu_percent"),
            "learning_state_memory_mib": snapshot.get("memory_mib"),
            "receiver_confirmed_block_duration_s": audit.get(
                "receiver_confirmed_block_duration_s"
            ),
            "host_cpu_percent": audit.get("host_cpu_percent"),
            "process_rss_mib": audit.get("process_rss_mib"),
            "learning_state_exclusions": json.dumps(
                audit.get("learning_state_exclusions", []), separators=(",", ":")
            ),
            "security_violations": transition.get("security_violations"),
            "illegal_actions": transition.get("invalid_actions"),
            "authentication_failures": transition.get("authentication_failures"),
            "hash_failures": transition.get("hash_failures"),
            "transport_metrics": json.dumps(record["transport_metrics"], sort_keys=True, separators=(",", ":")),
            "granularity": "receiver_confirmed_superblock_closed_loop",
        })
    return rows


def _security_evidence_complete(
    client: object,
    server: object,
    *,
    transport: str,
) -> bool:
    """Validate the exact endpoint evidence emitted by the real protocol path.

    The server endpoint does not request a client certificate, so peer identity
    authentication is required on the client evidence that verifies the server.
    Both endpoints must still prove channel confidentiality, integrity, data
    authentication and forward secrecy from their completed handshake.
    """

    if transport == "tls":
        expected_profile = "TLS13"
        expected_protocol = "TLSv1.3"
        source_prefix = "python-ssl"
    elif transport == "quic":
        expected_profile = "QUIC_TLS13"
        expected_protocol = "QUICv1/TLS1.3"
        source_prefix = "aioquic"
    else:
        return False
    for role, evidence in (("client", client), ("server", server)):
        if not isinstance(evidence, dict):
            return False
        capabilities = evidence.get("capabilities")
        if (
            evidence.get("profile") != expected_profile
            or evidence.get("negotiated_protocol") != expected_protocol
            or evidence.get("endpoint_role") != role
            or evidence.get("evidence_source")
            != f"{source_prefix}-{role}-verified-handshake"
            or evidence.get("test_only") is not False
            or evidence.get("forward_secrecy_verified") is not True
            or not isinstance(capabilities, dict)
            or capabilities.get("confidentiality") is not True
            or capabilities.get("data_integrity") is not True
            or capabilities.get("data_authentication") is not True
            or capabilities.get("forward_secrecy") is not True
        ):
            return False
        if transport == "quic":
            quic_version = evidence.get("negotiated_quic_version")
            if (
                not isinstance(quic_version, int)
                or isinstance(quic_version, bool)
                or quic_version != 1
            ):
                return False
        if role == "client" and (
            evidence.get("peer_identity_verified") is not True
            or capabilities.get("peer_authentication") is not True
        ):
            return False
    return True


def _observed_netem_segments(
    block_rows: Sequence[Mapping[str, object]],
) -> set[int]:
    """Extract segments with a positive, measured overlap from block evidence."""

    observed: set[int] = set()
    for row in block_rows:
        raw_overlaps = row.get("netem_segment_overlap")
        if isinstance(raw_overlaps, str):
            try:
                raw_overlaps = json.loads(raw_overlaps)
            except json.JSONDecodeError as exc:
                raise RuntimeError("block netem overlap is not valid JSON") from exc
        if not isinstance(raw_overlaps, list) or not raw_overlaps:
            raise RuntimeError("block netem overlap evidence is missing")
        for overlap in raw_overlaps:
            if not isinstance(overlap, dict):
                raise RuntimeError("block netem overlap entry is invalid")
            segment = overlap.get("segment")
            overlap_ns = overlap.get("overlap_ns")
            if (
                not isinstance(segment, int)
                or isinstance(segment, bool)
                or segment < 0
                or not isinstance(overlap_ns, int)
                or isinstance(overlap_ns, bool)
                or overlap_ns <= 0
            ):
                raise RuntimeError("block netem overlap lacks a positive segment interval")
            observed.add(segment)
    return observed


def _profile_exposure_evidence(
    profile: NetworkProfile,
    schedule: Sequence[Mapping[str, object]],
    block_rows: Sequence[Mapping[str, object]],
) -> dict[str, object]:
    """Bind claim eligibility to schedule application and actual block exposure."""

    expected = set(range(len(profile.segments)))
    applied_values = [event.get("segment") for event in schedule]
    applied_valid = all(
        isinstance(segment, int) and not isinstance(segment, bool) and segment >= 0
        for segment in applied_values
    )
    applied = {int(segment) for segment in applied_values} if applied_valid else set()
    observed = _observed_netem_segments(block_rows)
    exposure_complete = bool(
        expected
        and applied_valid
        and len(applied_values) == len(expected)
        and applied == expected
        and observed == expected
    )
    return {
        "netem_segments_expected": len(expected),
        "netem_segments_applied": len(applied_values),
        "netem_segments_observed": len(observed),
        "netem_segment_indices_expected": json.dumps(sorted(expected), separators=(",", ":")),
        "netem_segment_indices_applied": json.dumps(sorted(applied), separators=(",", ":")),
        "netem_segment_indices_observed": json.dumps(sorted(observed), separators=(",", ":")),
        "profile_exposure_complete": exposure_complete,
        "dynamic_claim_eligible": exposure_complete,
    }


def _arg(args: argparse.Namespace, name: str, default: Any = None) -> Any:
    return getattr(args, name, default)


def _sha256_argument(value: object, *, label: str) -> str | None:
    if value is None:
        return None
    normalized = str(value).lower()
    if len(normalized) != 64 or any(
        character not in "0123456789abcdef" for character in normalized
    ):
        raise ValueError(f"{label} must be a SHA-256 hex digest")
    return normalized


def _config_extensions(path: Path) -> dict[str, object]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("experiment configuration must be a mapping")
    return raw


def _deployable_ablation_from_config(
    raw_config: Mapping[str, object],
) -> AblationSpec | None:
    """Use only the canonical spec frozen inside the experiment config."""

    raw = raw_config.get("ablation_binding")
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("ablation_binding must be a canonical AblationSpec mapping")
    spec = AblationSpec.from_dict(raw)
    if spec.execution_class != "linux_real_deployable" or spec.safety_mask_mode != "hard":
        raise PermissionError("test-only ablations cannot enter the Linux real runner")
    return spec


def _endpoint_environments(
    ablation_spec_path: Path | None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Clear ambient ablation state; authorize only the explicit client spec."""

    base = dict(os.environ)
    base.pop(DEPLOYABLE_ABLATION_ENV, None)
    server = dict(base)
    client = dict(base)
    if ablation_spec_path is not None:
        resolved = ablation_spec_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(resolved)
        client[DEPLOYABLE_ABLATION_ENV] = str(resolved)
    return server, client


def _scenario_domain_label(
    raw_config: dict[str, object],
    *,
    profile_name: str,
    file_size_mib: int,
    fallback: str,
) -> str:
    mapping = raw_config.get("scenario_domains")
    if not isinstance(mapping, dict):
        return fallback
    profile_labels = mapping.get("profile_labels", {})
    size_labels = mapping.get("file_size_labels", {})
    if not isinstance(profile_labels, dict) or not isinstance(size_labels, dict):
        raise ValueError("scenario_domains profile/file labels must be mappings")
    labels = {
        str(profile_labels.get(profile_name, fallback)),
        str(size_labels.get(file_size_mib, size_labels.get(str(file_size_mib), fallback))),
    }
    allowed = {"in_domain", "held_out", "extrapolation", "mixed", "protocol_validation", "unspecified"}
    if not labels <= allowed:
        raise ValueError(f"unsupported scenario domain labels: {sorted(labels - allowed)}")
    if "extrapolation" in labels:
        return "extrapolation"
    if "held_out" in labels:
        return "held_out"
    if labels == {"in_domain"}:
        return "in_domain"
    return fallback


def _binding_hash(label: str, paths: Sequence[Path]) -> str:
    artifacts: list[dict[str, object]] = []
    for slot, path in enumerate(paths):
        resolved = path.resolve()
        kind = "directory" if resolved.is_dir() else "file" if resolved.is_file() else "missing"
        content_hash = (
            hash_path(resolved)
            if kind != "missing"
            else domain_hash(
                "sacf-linux-netem-missing-artifact-v1",
                {"label": label, "slot": slot, "leaf_name": resolved.name},
            )
        )
        artifacts.append({
            "slot": slot,
            "leaf_name": resolved.name,
            "kind": kind,
            "hash": content_hash,
        })
    return domain_hash(
        "sacf-linux-netem-model-binding-v1",
        {
            "label": label,
            # Absolute host paths are provenance, not identity.  Omitting them
            # keeps task keys stable when the frozen bundle moves into WSL2.
            "artifacts": artifacts,
        },
    )


def _state_identity(path: Path | None, fallback: StateBuilder) -> tuple[str, str]:
    if path is None or not path.is_file():
        return fallback.schema_hash, fallback.stats_hash
    raw = json.loads(path.read_text(encoding="utf-8"))
    schema_hash = raw.get("schema_hash")
    stats_hash = raw.get("stats_hash")
    if not (
        isinstance(schema_hash, str)
        and len(schema_hash) == 64
        and all(character in "0123456789abcdef" for character in schema_hash.lower())
        and isinstance(stats_hash, str)
        and len(stats_hash) == 64
        and all(character in "0123456789abcdef" for character in stats_hash.lower())
    ):
        raise ValueError(f"state schema artifact lacks hash bindings: {path}")
    return schema_hash, stats_hash


def _model_and_schema_bindings(
    args: argparse.Namespace,
    methods: Sequence[str],
    *,
    package_root: Path,
) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, object]]:
    identity = StateBuilder()
    from sacf_rl.online.registry import trusted_fcst_baseline_artifact_hash

    baseline_hash = trusted_fcst_baseline_artifact_hash()
    ppo_dir = None if _arg(args, "ppo_model_dir") is None else Path(args.ppo_model_dir).resolve()
    bc_path = None if _arg(args, "bc_model_path") is None else Path(args.bc_model_path).resolve()
    ood_path = None if _arg(args, "ood_detector_path") is None else Path(args.ood_detector_path).resolve()
    registry_root = _arg(args, "candidate_registry_root")
    candidate_id = _arg(args, "candidate_id")
    authorization_hash = _arg(args, "candidate_evaluation_authorization_hash")
    candidate_dir: Path | None = None
    candidate_authorization: dict[str, object] | None = None
    candidate_error: str | None = None
    if registry_root is not None and candidate_id is not None:
        try:
            from sacf_rl.online.registry import CandidateRegistry

            registry = CandidateRegistry(registry_root)
            if authorization_hash is None:
                candidate_dir = registry.model_directory(
                    str(candidate_id),
                    require_active=True,
                )
            else:
                authorization = registry.load_candidate_evaluation_authorization(
                    str(authorization_hash).lower()
                )
                if authorization.candidate_id != str(candidate_id):
                    raise PermissionError(
                        "candidate evaluation authorization belongs to another candidate"
                    )
                candidate_dir = registry.candidate_evaluation_model_directory(
                    authorization,
                    execution_scope=authorization.execution_scope,
                    domain_label=authorization.domain_label,
                    transport=authorization.transport,
                )
                candidate_authorization = authorization.to_dict()
        except (KeyError, OSError, RuntimeError, ValueError) as exc:
            candidate_error = f"{type(exc).__name__}: {exc}"
            if authorization_hash is not None or _arg(args, "apply", False):
                raise
    ppo_hash = _binding_hash("ppo", (ppo_dir,)) if ppo_dir is not None else domain_hash(
        "sacf-linux-netem-model-binding-v1", {"label": "ppo", "status": "missing"}
    )
    bc_hash = _binding_hash("bc", (bc_path.parent,)) if bc_path is not None else domain_hash(
        "sacf-linux-netem-model-binding-v1", {"label": "bc", "status": "missing"}
    )
    if candidate_dir is not None:
        candidate_artifact_hash = _binding_hash("cql-candidate", (candidate_dir,))
        cql_hash = domain_hash(
            "sacf-linux-netem-cql-access-binding-v1",
            {
                "artifact_binding_hash": candidate_artifact_hash,
                "access": "candidate_evaluation" if candidate_authorization is not None else "active_deployment",
                "authorization_hash": (
                    None
                    if candidate_authorization is None
                    else candidate_authorization["authorization_hash"]
                ),
            },
        )
    else:
        cql_hash = domain_hash(
            "sacf-linux-netem-model-binding-v1",
            {"label": "cql-candidate", "status": "missing", "candidate_id": candidate_id},
        )
    ood_hash = _binding_hash("explicit-ood", (ood_path,)) if ood_path is not None else domain_hash(
        "sacf-linux-netem-model-binding-v1", {"label": "explicit-ood", "status": "implicit_or_missing"}
    )

    ppo_state = _state_identity(None if ppo_dir is None else ppo_dir / "state_schema.json", identity)
    bc_state = _state_identity(None if bc_path is None else bc_path.parent / "state_schema.json", identity)
    cql_state = _state_identity(None if candidate_dir is None else candidate_dir / "state_schema.json", identity)
    model_hashes: dict[str, str] = {}
    schema_hashes: dict[str, str] = {}
    stats_hashes: dict[str, str] = {}
    for method in methods:
        if method == "BC":
            binding, state = bc_hash, bc_state
        elif method == "OfflinePPO":
            binding, state = ppo_hash, ppo_state
        elif method == "OfflineQ":
            binding, state = cql_hash, cql_state
        elif method in {"Shadow", "Guarded"}:
            if candidate_dir is not None:
                binding, state = cql_hash, cql_state
            else:
                binding, state = ppo_hash, ppo_state
            if method == "Guarded":
                binding = domain_hash(
                    "sacf-linux-netem-guarded-binding-v1",
                    {"policy": binding, "ood": ood_hash},
                )
        else:
            binding, state = baseline_hash, (identity.schema_hash, identity.stats_hash)
        model_hashes[method] = binding
        schema_hashes[method], stats_hashes[method] = state
    details: dict[str, object] = {
        "baseline_hash": baseline_hash,
        "ppo": {"path": None if ppo_dir is None else str(ppo_dir), "hash": ppo_hash, "state": ppo_state},
        "bc": {"path": None if bc_path is None else str(bc_path), "hash": bc_hash, "state": bc_state},
        "cql": {
            "registry_root": None if registry_root is None else str(Path(registry_root).resolve()),
            "candidate_id": candidate_id,
            "path": None if candidate_dir is None else str(candidate_dir),
            "hash": cql_hash,
            "state": cql_state,
            "load_error": candidate_error,
            "candidate_evaluation_authorization": candidate_authorization,
        },
        "ood_hash": ood_hash,
        "method_binding_hashes": model_hashes,
        "method_state_schema_hashes": schema_hashes,
        "method_state_stats_hashes": stats_hashes,
    }
    return model_hashes, schema_hashes, stats_hashes, details


def _method_skip_reason(
    args: argparse.Namespace,
    method: str,
    registry_root: Path | None,
) -> str | None:
    if method == "OfflinePPO" and _arg(args, "ppo_model_dir") is None:
        return "missing PPO model"
    if method == "OfflineQ" and registry_root is None:
        return "missing active candidate registry"
    if method in {"Shadow", "Guarded"} and _arg(args, "ppo_model_dir") is None and registry_root is None:
        return "missing PPO or CQL candidate"
    if method == "BC" and _arg(args, "bc_model_path") is None:
        return "missing BC model"
    if method == "Guarded" and not _guarded_detector_available(args, registry_root):
        return "missing OOD detector"
    return None


def _storage_estimate(
    tasks: Sequence[dict[str, object]],
    *,
    journal: AttemptJournal | None,
    superblock_size: int,
    qlog_reserve_ratio: float,
    structured_bytes_per_block: int,
    safety_factor: float,
    timeout_s: float,
) -> dict[str, object]:
    if (
        qlog_reserve_ratio < 0
        or structured_bytes_per_block < 0
        or safety_factor < 1
        or not math.isfinite(timeout_s)
        or timeout_s <= 0
    ):
        raise ValueError("storage estimate parameters are outside their valid range")
    scenarios: dict[str, int] = {}
    for task in tasks:
        scenario_id = str(task["scenario_id"])
        source_path = None if journal is None else journal.source_root / f"{scenario_id}.bin"
        if source_path is None or not source_path.is_file():
            scenarios[scenario_id] = int(task["file_size_mib"]) * 1024 * 1024
    source_bytes = sum(scenarios.values())
    planned_transfer_payload_bytes = sum(
        int(task["file_size_mib"]) * 1024 * 1024 for task in tasks
    )
    quic_wire_reserve = sum(
        int(task["file_size_mib"]) * 1024 * 1024
        for task in tasks
        if task["transport"] == "quic"
    )
    block_rows = sum(
        math.ceil(int(task["file_size_mib"]) * 1024 * 1024 / superblock_size)
        for task in tasks
    )
    temporary_received = max(
        (int(task["file_size_mib"]) * 1024 * 1024 for task in tasks),
        default=0,
    )
    subtotal = (
        source_bytes
        + int(quic_wire_reserve * qlog_reserve_ratio)
        + block_rows * structured_bytes_per_block
        + temporary_received
    )
    return {
        "remaining_tasks": len(tasks),
        "planned_transfer_payload_bytes": planned_transfer_payload_bytes,
        "new_source_bytes": source_bytes,
        "quic_qlog_reserve_bytes": int(quic_wire_reserve * qlog_reserve_ratio),
        "structured_reserve_bytes": block_rows * structured_bytes_per_block,
        "temporary_received_bytes": temporary_received,
        "qlog_reserve_ratio": qlog_reserve_ratio,
        "structured_bytes_per_block": structured_bytes_per_block,
        "safety_factor": safety_factor,
        "required_free_bytes": math.ceil(subtotal * safety_factor),
        "serial_timeout_upper_bound_seconds": len(tasks) * timeout_s,
        "serial_timeout_upper_bound_hours": len(tasks) * timeout_s / 3600,
        "serial_timeout_upper_bound_days": len(tasks) * timeout_s / 86400,
        "runtime_bound_note": "timeout caps only; topology setup, analysis and explicit retries are additional",
    }


def _namespace_topology_evidence(topology: LinuxNetemTopology) -> dict[str, object]:
    """Capture the actual namespace addresses, links and routes used by the run."""

    snapshots: dict[str, dict[str, object]] = {}
    for role, namespace in (
        ("client", topology.client),
        ("router", topology.router),
        ("server", topology.server),
    ):
        commands = {
            "addresses": ("ip", "-details", "addr", "show"),
            "links": ("ip", "-details", "link", "show"),
            "routes": ("ip", "route", "show", "table", "all"),
        }
        snapshots[role] = {
            "namespace": namespace,
            **{
                label: topology.execute(namespace, command, timeout=30).stdout
                for label, command in commands.items()
            },
        }
    forwarding = topology.execute(
        topology.router,
        ("sysctl", "net.ipv4.ip_forward"),
        timeout=30,
    ).stdout
    return {
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "data_path": [topology.client, topology.router, topology.server],
        "client_ip": topology.client_ip,
        "server_ip": topology.server_ip,
        "uses_loopback_data_path": False,
        "uses_wsl_eth0_data_path": False,
        "router_ipv4_forwarding": forwarding,
        "namespaces": snapshots,
        "offloads": topology.offload_evidence,
    }


def _ensure_source(
    journal: AttemptJournal,
    task: dict[str, object],
    cache: dict[str, tuple[Path, str]],
) -> tuple[Path, str]:
    scenario_id = str(task["scenario_id"])
    if scenario_id in cache:
        return cache[scenario_id]
    source = journal.source_root / f"{scenario_id}.bin"
    expected_size = int(task["file_size_mib"]) * 1024 * 1024
    registered = journal.source_record(scenario_id)
    if source.is_file() and registered is not None:
        if source.stat().st_size != expected_size:
            raise RuntimeError(f"cached source size mismatch: {source}")
        source_hash = sha256_file(source)
        if (
            registered.get("path") != source.relative_to(journal.output).as_posix()
            or registered.get("bytes") != expected_size
            or registered.get("sha256") != source_hash
        ):
            raise RuntimeError(f"cached source differs from its immutable registration: {source}")
    else:
        temporary = source.with_name(f".{source.name}.{os.getpid()}.tmp")
        source_hash = _generate_content(
            temporary,
            expected_size,
            str(task["data_type"]),
            int(task["comparison_seed"]),
        )
        os.replace(temporary, source)
    journal.register_source(scenario_id, source, source_hash)
    cache[scenario_id] = (source, source_hash)
    return source, source_hash


def _percentile(values: Sequence[float], percentile: float) -> float | None:
    return float(np.percentile(np.asarray(values), percentile)) if values else None


def _execute_task(
    args: argparse.Namespace,
    *,
    topology: LinuxNetemTopology,
    profile: NetworkProfile,
    scenario: dict[str, object],
    task: dict[str, object],
    attempt_number: int,
    attempt_dir: Path,
    source: Path,
    source_hash: str,
    certificates: Any,
    platform_metadata: Mapping[str, object],
    ablation_spec: AblationSpec | None,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Execute one immutable attempt and return normalized evidence rows."""

    method = str(task["method"])
    transport = str(task["transport"])
    profile_name = str(task["network_profile"])
    timeout_s = validate_timeout_s(
        task.get("timeout_s"),
        label="deployable task timeout_s",
    )
    scenario_reference = _scenario_reference(scenario)
    if ablation_spec is not None and ablation_spec.runtime_method != method:
        raise ValueError(
            f"{ablation_spec.variant} requires {ablation_spec.runtime_method}, received {method}"
        )
    run_id = (
        f"n{int(task['global_index']):07d}-{transport}-{method.lower()}-"
        f"{str(task['task_key'])[:8]}-a{attempt_number:04d}"
    )
    destination = attempt_dir / "received.bin"
    platform_class = str(platform_metadata.get("platform_class", "unknown"))
    result_class = (
        "wsl2_netns_netem_real_protocol"
        if platform_class == "WSL2"
        else "native_linux_netns_netem_real_protocol"
        if platform_class == "native_linux"
        else "unsupported_platform_netns_attempt"
    )
    metadata: dict[str, object] = {
        "transfer_id": run_id,
        "task_key": task["task_key"],
        "global_index": task["global_index"],
        "attempt_number": attempt_number,
        **scenario_reference,
        "scenario_path": "scenario.json",
        "method": method,
        "method_order_index": task["method_order_index"],
        "method_order": json.dumps(task["method_order"], separators=(",", ":")),
        "transport": transport,
        "backend": f"{transport}_linux_netem",
        "network_profile": profile_name,
        "domain_label": task["domain_label"],
        "file_size_mib": task["file_size_mib"],
        "data_type": task["data_type"],
        "seed": task["comparison_seed"],
        "comparison_seed": task["comparison_seed"],
        "repetition": task["repetition"],
        "execution_scope": "linux_three_namespace_netem",
        "platform_class_required": "WSL2_or_native_linux",
        "platform_class": platform_class,
        "result_class": result_class,
        "environment_binding_hash": platform_metadata.get("environment_binding_hash"),
        "network_execution": "linux_netns_veth_tc_netem",
        "measurement_class": "controlled_emulation",
        **_task_result_bindings(task),
        "reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
        "timeout_s": timeout_s,
        "source_cache_path": str(source),
        "candidate_id": (
            _arg(args, "candidate_id")
            if _registry_candidate_for_method(args, method) is not None
            else None
        ),
        "candidate_evaluation_authorization_hash": (
            task.get("candidate_evaluation_authorization_hash")
            if _registry_candidate_for_method(args, method) is not None
            else None
        ),
    }
    started = time.perf_counter()

    def failed(error: str) -> tuple[dict[str, object], list[dict[str, object]]]:
        timed_out = "timed out" in error.lower() or "timeout" in error.lower()
        return ({
            **metadata,
            "status": "timed_out" if timed_out else "failed",
            "completed": False,
            "completion_rate": 0.0,
            "timed_out": timed_out,
            "error": error,
            "attempt_wall_elapsed_s": time.perf_counter() - started,
            "security_claim_eligible": False,
            "profile_exposure_complete": False,
            "dynamic_claim_eligible": False,
            "security_evidence_complete": False,
            "netem_segments_expected": len(profile.segments),
            "netem_segments_observed": 0,
            "netem_segment_indices_expected": json.dumps(
                list(range(len(profile.segments))), separators=(",", ":")
            ),
            "netem_segment_indices_observed": "[]",
        }, [])

    _write_json_atomic(attempt_dir / "scenario.json", scenario)
    ablation_spec_path: Path | None = None
    expected_ablation: dict[str, object] | None = None
    if ablation_spec is not None:
        ablation_spec_path = attempt_dir / "ablation_spec.json"
        write_spec(ablation_spec_path, ablation_spec)
        invocation_hash = ablation_invocation_hash(
            ablation_spec,
            task_key=str(task["task_key"]),
            scenario_reference=scenario_reference,
        )
        expected_ablation = {
            "ablation_spec_hash": ablation_spec.canonical_hash,
            "ablation_variant": ablation_spec.variant,
            "ablation_reference": ablation_spec.reference,
            "ablation_invocation_hash_domain": ABLATION_INVOCATION_HASH_DOMAIN,
            "ablation_invocation_hash": invocation_hash,
            "task_key": task["task_key"],
            "scenario_id": scenario_reference["scenario_id"],
            "condition_hash": scenario_reference["condition_hash"],
        }
        metadata.update(expected_ablation)
    intended_commands = []
    for index, segment in enumerate(profile.segments):
        seed = _segment_netem_seed(int(task["comparison_seed"]), index)
        intended_commands.append({
            "segment": index,
            "netem_seed": seed,
            "commands": [
                shlex.join(command)
                for command in topology.condition_commands(segment.conditions, random_seed=seed)
            ],
        })
    atomic_write_json(attempt_dir / "netem_commands.json", intended_commands)
    key_material = experiment_key_provider(
        load_experiment_config(args.config).key_mode,
        seed=int(task["comparison_seed"]),
    ).provide(transfer_id=run_id)
    server_result = attempt_dir / "server.json"
    client_result = attempt_dir / "client.json"
    server_ready_file = attempt_dir / ".server-ready"
    ready_file = attempt_dir / ".client-ready"
    start_file = attempt_dir / ".profile-conditioned"
    transfer_ready_file = attempt_dir / ".transfer-ready"
    transfer_start_file = attempt_dir / ".profile-start"
    endpoint = _remote_endpoint_command()
    server_command = [
        *endpoint,
        f"{transport}-server",
        "--bind", topology.server_ip,
        "--destination", str(destination),
        "--certificate", str(certificates.certificate),
        "--private-key", str(certificates.private_key),
        "--result-json", str(server_result),
        "--server-ready-file", str(server_ready_file),
        "--timeout-s", str(timeout_s),
        "--execution-scope", "linux_three_namespace_netem",
    ]
    client_command = [
        *endpoint,
        f"{transport}-client",
        "--host", topology.server_ip,
        "--source", str(source),
        "--certificate", str(certificates.certificate),
        "--result-json", str(client_result),
        "--trajectory-jsonl", str(attempt_dir / "transitions.jsonl"),
        "--method", method,
        "--run-id", run_id,
        "--task-key", str(task["task_key"]),
        "--seed", str(task["comparison_seed"]),
        "--superblock-size", str(load_experiment_config(args.config).superblock_size),
        "--compressibility", str(CONTENT_PARAMETERS[str(task["data_type"])][0]),
        "--entropy-bits", str(CONTENT_PARAMETERS[str(task["data_type"])][1]),
        "--timeout-s", str(timeout_s),
        "--execution-scope", "linux_three_namespace_netem",
        "--network-profile", profile_name,
        "--ready-file", str(ready_file),
        "--start-file", str(start_file),
        "--transfer-ready-file", str(transfer_ready_file),
        "--transfer-start-file", str(transfer_start_file),
    ]
    _append_scenario_args(server_command, scenario)
    _append_scenario_args(client_command, scenario)
    if expected_ablation is not None:
        client_command.extend([
            "--ablation-spec-hash", str(expected_ablation["ablation_spec_hash"]),
            "--ablation-variant", str(expected_ablation["ablation_variant"]),
            "--ablation-reference", str(expected_ablation["ablation_reference"]),
            "--ablation-invocation-hash", str(expected_ablation["ablation_invocation_hash"]),
        ])
    if args.project_config is not None:
        project_config = str(args.project_config.resolve())
        server_command.extend(["--config", project_config])
        client_command.extend(["--config", project_config])
    if transport == "quic":
        client_command.extend(["--qlog", str(attempt_dir / "client.qlog.json")])
    _append_model_args(client_command, args, method=method)
    scheduler = _ProfileScheduler(
        topology,
        profile,
        ready_file=ready_file,
        start_file=start_file,
        transfer_ready_file=transfer_ready_file,
        transfer_start_file=transfer_start_file,
        random_seed=int(task["comparison_seed"]),
        ready_timeout_s=timeout_s,
    )
    server: subprocess.Popen[str] | None = None
    client: subprocess.Popen[str] | None = None
    server_log = None
    client_log = None
    key_descriptor: int | None = None
    error: str | None = None
    server_environment, client_environment = _endpoint_environments(ablation_spec_path)
    try:
        key_descriptor = _create_key_memfd(key_material.key, run_id)
        server_launch = [*server_command, "--key-fd", str(key_descriptor)]
        client_launch = [*client_command, "--key-fd", str(key_descriptor)]
        server_log = (attempt_dir / "server.log").open("w", encoding="utf-8")
        client_log = (attempt_dir / "client.stdout.log").open("w", encoding="utf-8")
        server = subprocess.Popen(
            topology.namespace_command(topology.server, server_launch),
            stdout=server_log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            pass_fds=(key_descriptor,),
            env=server_environment,
        )
        _wait_for_server_ready(server_ready_file, server, timeout_s)
        scheduler.start()
        client = subprocess.Popen(
            topology.namespace_command(topology.client, client_launch),
            stdout=client_log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            pass_fds=(key_descriptor,),
            env=client_environment,
        )
        os.close(key_descriptor)
        key_descriptor = None
        deadline = time.monotonic() + timeout_s
        while client.poll() is None:
            if scheduler.error is not None:
                error = f"netem scheduler failed: {type(scheduler.error).__name__}: {scheduler.error}"
                client.terminate()
                break
            if time.monotonic() >= deadline:
                error = "client timed out"
                client.terminate()
                break
            time.sleep(0.05)
        try:
            client.wait(timeout=3)
        except subprocess.TimeoutExpired:
            client.kill()
            client.wait(timeout=3)
        if client.returncode != 0 and error is None:
            error = f"client exit code {client.returncode}"
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            error = error or "server did not terminate"
        if server.returncode not in (None, 0) and error is None:
            error = f"server exit code {server.returncode}"
        if not server_result.is_file() and error is None:
            error = "missing server result"
    except (OSError, subprocess.SubprocessError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        try:
            scheduler.stop()
        except (RuntimeError, TimeoutError) as exc:
            error = error or f"{type(exc).__name__}: {exc}"
        if client is not None and client.poll() is None:
            client.terminate()
            try:
                client.wait(timeout=3)
            except subprocess.TimeoutExpired:
                client.kill()
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=3)
            except subprocess.TimeoutExpired:
                server.kill()
        if client_log is not None:
            client_log.close()
        if server_log is not None:
            server_log.close()
        if key_descriptor is not None:
            os.close(key_descriptor)
        for barrier in (
            server_ready_file,
            ready_file,
            start_file,
            transfer_ready_file,
            transfer_start_file,
        ):
            barrier.unlink(missing_ok=True)
    _write_json_atomic(attempt_dir / "netem_schedule.json", scheduler.events)
    if error is not None or not client_result.is_file() or not server_result.is_file():
        return failed(error or "missing client/server result")
    try:
        payload = json.loads(client_result.read_text(encoding="utf-8"))
        server_payload = json.loads(server_result.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return failed(f"invalid endpoint result: {type(exc).__name__}: {exc}")
    if payload.get("scenario") != scenario_reference or server_payload.get("scenario") != scenario_reference:
        return failed("client/server scenario evidence differs from the planned condition")
    if payload.get("ablation") != expected_ablation:
        return failed("client ablation evidence differs from the task-bound canonical spec")
    client_transfer_result = payload.get("result")
    server_transfer_result = server_payload.get("result")
    client_security = payload.get("security_evidence")
    server_security = server_payload.get("security_evidence")
    security_evidence_complete = _security_evidence_complete(
        client_security,
        server_security,
        transport=transport,
    )
    if (
        payload.get("status") != "ok"
        or server_payload.get("status") != "ok"
        or not isinstance(client_transfer_result, dict)
        or not isinstance(server_transfer_result, dict)
        or not client_transfer_result.get("completed")
        or not server_transfer_result.get("completed")
        or not security_evidence_complete
    ):
        return failed("endpoint completion or verified security evidence is invalid")
    if (
        payload.get("execution_scope") != "linux_three_namespace_netem"
        or server_payload.get("execution_scope") != "linux_three_namespace_netem"
        or payload.get("network_profile") != profile_name
        or payload.get("candidate_id") != metadata["candidate_id"]
        or payload.get("candidate_evaluation_authorization_hash")
        != metadata["candidate_evaluation_authorization_hash"]
    ):
        return failed("remote scope, profile, candidate, or evaluation authorization mismatch")
    timing = payload.get("timing")
    timing_fields = (
        "profile_conditioned_monotonic_ns",
        "client_handshake_start_monotonic_ns",
        "client_handshake_end_monotonic_ns",
        "profile_start_monotonic_ns",
        "client_transfer_start_monotonic_ns",
    )
    if (
        not isinstance(timing, dict)
        or not all(isinstance(timing.get(field), int) for field in timing_fields)
        or [int(timing[field]) for field in timing_fields]
        != sorted(int(timing[field]) for field in timing_fields)
    ):
        return failed("profile/handshake/transfer barrier ordering is invalid")
    pre_telemetry = payload.get("pre_telemetry")
    if not isinstance(pre_telemetry, dict):
        return failed("missing pre-transfer telemetry")
    atomic_write_json(attempt_dir / "pre_telemetry.json", pre_telemetry)
    destination_hash = sha256_file(destination) if destination.is_file() else ""
    endpoint_hashes = {
        str(client_transfer_result.get("source_sha256", "")),
        str(client_transfer_result.get("destination_sha256", "")),
        str(server_transfer_result.get("source_sha256", "")),
        str(server_transfer_result.get("destination_sha256", "")),
        source_hash,
        destination_hash,
    }
    if len(endpoint_hashes) != 1 or "" in endpoint_hashes:
        return failed("source, destination, client and server hashes differ")
    if transport == "quic" and not (attempt_dir / "client.qlog.json").is_file():
        return failed("missing QUIC qlog")
    block_records = payload.get("block_records", [])
    decisions = payload.get("decisions", [])
    transitions = payload.get("transitions", [])
    expected_blocks = int(payload.get("blocks", -1))
    if not (
        len(block_records)
        == len(decisions)
        == len(transitions)
        == expected_blocks
        == int(server_transfer_result.get("blocks_completed", -2))
        and all(
            isinstance(transition, dict) and transition.get("scenario_id") == task["scenario_id"]
            for transition in transitions
        )
    ):
        return failed("endpoint block/decision/transition evidence is incomplete")
    elapsed_s = float(payload["elapsed_s"])
    if not math.isfinite(elapsed_s) or elapsed_s <= 0:
        return failed("endpoint elapsed time is invalid")
    block_rows = _flatten_blocks(payload, metadata, scheduler.events)
    exposure_evidence = _profile_exposure_evidence(profile, scheduler.events, block_rows)
    executed = [int(decision["executed_action_id"]) for decision in decisions]
    inference = [float(decision["inference_ms"]) for decision in decisions]
    action_mask_trace = [
        {
            "block_id": decision.get("block_id"),
            "base_action_mask_hash": decision.get("base_action_mask_hash"),
            "effective_action_mask_hash": decision.get("effective_action_mask_hash"),
        }
        for decision in decisions
    ]
    action_mask_trace_bytes = json.dumps(
        action_mask_trace, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    final_metrics = payload.get("final_transport_metrics", {})
    if not isinstance(final_metrics, dict):
        final_metrics = {}
    outcomes = payload.get("outcome_snapshots", [])
    runtime_audit = payload.get("runtime_audit_metrics", [])
    cpu_values = [
        float(snapshot["cpu_percent"])
        for snapshot in outcomes
        if isinstance(snapshot, dict) and isinstance(snapshot.get("cpu_percent"), (int, float))
    ]
    host_cpu_values = [
        float(row["host_cpu_percent"])
        for row in runtime_audit
        if isinstance(row, dict) and isinstance(row.get("host_cpu_percent"), (int, float))
    ]
    process_rss_values = [
        float(row["process_rss_mib"])
        for row in runtime_audit
        if isinstance(row, dict) and isinstance(row.get("process_rss_mib"), (int, float))
    ]
    transfer: dict[str, object] = {
        **metadata,
        "status": "ok",
        "completed": True,
        "completion_rate": 1.0,
        "timed_out": False,
        "elapsed_s": elapsed_s,
        "attempt_wall_elapsed_s": time.perf_counter() - started,
        "handshake_s": payload.get("handshake_s"),
        "blocks": payload.get("blocks"),
        "dynamic_policy_decisions": len(decisions),
        "receiver_confirmed_blocks": len(block_records),
        "source_sha256": source_hash,
        "destination_sha256": destination_hash,
        "hash_match": True,
        "goodput_bps": int(task["file_size_mib"]) * 1024 * 1024 * 8 / elapsed_s,
        "goodput_mbps": int(task["file_size_mib"]) * 1024 * 1024 * 8 / elapsed_s / 1_000_000,
        "wire_bytes": int(payload.get("bytes_framed", 0)),
        "fallback_count": sum(bool(decision.get("fallback_used")) for decision in decisions),
        "switch_count": sum(left != right for left, right in zip(executed, executed[1:])),
        "policy_inference_p50_ms": _percentile(inference, 50),
        "policy_inference_p95_ms": _percentile(inference, 95),
        "cpu_percent_peak": max(cpu_values) if cpu_values else None,
        "host_cpu_percent_peak": max(host_cpu_values) if host_cpu_values else None,
        "process_rss_mib_peak": max(process_rss_values) if process_rss_values else None,
        "retransmissions": final_metrics.get("retransmissions"),
        "pto_count": final_metrics.get("pto_count"),
        "cwnd_bytes": final_metrics.get("cwnd_bytes"),
        "bytes_in_flight": final_metrics.get("bytes_in_flight"),
        "key_mode": key_material.provenance.mode,
        "predictable_test_key": key_material.provenance.predictable,
        "security_claim_eligible": (
            key_material.provenance.security_claim_eligible
            and security_evidence_complete
        ),
        "security_evidence_complete": security_evidence_complete,
        **exposure_evidence,
        "policy_version": payload.get("policy_version"),
        "candidate_model_hash": payload.get("candidate_model_hash"),
        "reward_schema_hash": payload.get("reward_schema_hash"),
        "ablation_spec_hash": (
            payload.get("ablation", {}).get("ablation_spec_hash")
            if isinstance(payload.get("ablation"), dict)
            else None
        ),
        "ablation_variant": (
            payload.get("ablation", {}).get("ablation_variant")
            if isinstance(payload.get("ablation"), dict)
            else None
        ),
        "ablation_reference": (
            payload.get("ablation", {}).get("ablation_reference")
            if isinstance(payload.get("ablation"), dict)
            else None
        ),
        "ablation_invocation_hash": (
            payload.get("ablation", {}).get("ablation_invocation_hash")
            if isinstance(payload.get("ablation"), dict)
            else None
        ),
        "ablation_invocation_hash_domain": (
            payload.get("ablation", {}).get("ablation_invocation_hash_domain")
            if isinstance(payload.get("ablation"), dict)
            else None
        ),
        "base_action_mask_hashes": json.dumps(
            sorted({
                str(decision.get("base_action_mask_hash"))
                for decision in decisions
                if decision.get("base_action_mask_hash") is not None
            }),
            separators=(",", ":"),
        ),
        "effective_action_mask_hashes": json.dumps(
            sorted({
                str(decision.get("effective_action_mask_hash"))
                for decision in decisions
                if decision.get("effective_action_mask_hash") is not None
            }),
            separators=(",", ":"),
        ),
        "action_mask_trace_hash": hashlib.sha256(action_mask_trace_bytes).hexdigest(),
        "guard_registry_events": json.dumps(payload.get("guard_registry_events", []), sort_keys=True, separators=(",", ":")),
        "timing": json.dumps(timing, sort_keys=True, separators=(",", ":")),
        "client_security_evidence": json.dumps(client_security, sort_keys=True, separators=(",", ":")),
        "server_security_evidence": json.dumps(server_security, sort_keys=True, separators=(",", ":")),
        "pre_telemetry_path": "pre_telemetry.json",
        "security_violations": sum(int(item.get("security_violations", 0)) for item in transitions),
        "illegal_actions": sum(int(item.get("invalid_actions", 0)) for item in transitions),
        "hash_failures": sum(int(item.get("hash_failures", 0)) for item in transitions),
        "authentication_failures": sum(int(item.get("authentication_failures", 0)) for item in transitions),
    }
    cleanup = {
        "path": destination.name,
        "bytes": destination.stat().st_size,
        "sha256": destination_hash,
        "hash_verified": True,
        "deleted": False,
    }
    try:
        destination.unlink()
        cleanup["deleted"] = True
        transfer["received_payload_retained"] = False
    except OSError as exc:
        cleanup["error"] = f"{type(exc).__name__}: {exc}"
        transfer["received_payload_retained"] = True
    atomic_write_json(attempt_dir / "received_cleanup.json", cleanup)
    return transfer, block_rows


def _failure_from_exception(
    args: argparse.Namespace,
    task: dict[str, object],
    *,
    attempt_number: int,
    exc: BaseException,
    platform_metadata: Mapping[str, object],
    ablation_spec: AblationSpec | None = None,
) -> dict[str, object]:
    error = f"{type(exc).__name__}: {exc}"
    timed_out = isinstance(exc, TimeoutError) or "timeout" in error.lower()
    platform_class = str(platform_metadata.get("platform_class", "unknown"))
    result_class = (
        "wsl2_netns_netem_real_protocol"
        if platform_class == "WSL2"
        else "native_linux_netns_netem_real_protocol"
        if platform_class == "native_linux"
        else "unsupported_platform_netns_attempt"
    )
    method = str(task["method"])
    ablation_binding = (
        {}
        if ablation_spec is None
        else {
            "ablation_spec_hash": ablation_spec.canonical_hash,
            "ablation_variant": ablation_spec.variant,
            "ablation_reference": ablation_spec.reference,
        }
    )
    return {
        **task,
        **ablation_binding,
        "reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
        "method_order": json.dumps(task["method_order"], separators=(",", ":")),
        "transfer_id": (
            f"n{int(task['global_index']):07d}-{task['transport']}-{str(task['method']).lower()}-"
            f"{str(task['task_key'])[:8]}-a{attempt_number:04d}"
        ),
        "attempt_number": attempt_number,
        "backend": f"{task['transport']}_linux_netem",
        "execution_scope": "linux_three_namespace_netem",
        "platform_class_required": "WSL2_or_native_linux",
        "platform_class": platform_class,
        "result_class": result_class,
        "environment_binding_hash": platform_metadata.get("environment_binding_hash"),
        "candidate_id": (
            _arg(args, "candidate_id")
            if _registry_candidate_for_method(args, method) is not None
            else None
        ),
        "network_execution": "linux_netns_veth_tc_netem",
        "measurement_class": "controlled_emulation",
        "status": "timed_out" if timed_out else "failed",
        "completed": False,
        "completion_rate": 0.0,
        "timed_out": timed_out,
        "error": error,
        "security_claim_eligible": False,
        "profile_exposure_complete": False,
        "dynamic_claim_eligible": False,
        "security_evidence_complete": False,
        "netem_segments_observed": 0,
        "netem_segment_indices_observed": "[]",
    }


def _merge_skips(output: Path, new_rows: Sequence[dict[str, object]]) -> list[dict[str, object]]:
    path = output / "skipped.json"
    existing: list[dict[str, object]] = []
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise RuntimeError("skipped.json must contain a list")
        existing = [dict(row) for row in raw if isinstance(row, dict)]
    by_task = {str(row.get("task_key")): row for row in existing + list(new_rows)}
    merged = sorted(by_task.values(), key=lambda row: int(row.get("global_index", -1)))
    atomic_write_json(path, merged)
    return merged


def _rebuild_from_attempts(
    output: Path,
    journal: AttemptJournal,
    *,
    plan: dict[str, object],
    result_class: str,
    expected_tasks: int,
    analysis_only_count: int,
    skipped: list[dict[str, object]],
    bootstrap_replicates: int,
    seed: int,
    environment: Mapping[str, object],
) -> dict[str, object]:
    frozen_timeout_s = _frozen_plan_timeout_s(plan)
    records = journal.records()
    for record in records:
        task = dict(record["task"])
        transfer = dict(record["transfer"])
        try:
            task_timeout_s = validate_timeout_s(
                task.get("timeout_s"),
                label="attempt task timeout_s",
            )
            transfer_timeout_s = validate_timeout_s(
                transfer.get("timeout_s"),
                label="attempt transfer timeout_s",
            )
        except ValueError as exc:
            raise RuntimeError("attempt is missing its frozen timeout_s binding") from exc
        if task_timeout_s != frozen_timeout_s or transfer_timeout_s != frozen_timeout_s:
            raise RuntimeError("attempt timeout_s differs from the frozen matrix plan")
    effective = journal.effective_by_task()
    effective_records = sorted(
        effective.values(),
        key=lambda row: int(dict(row["task"])["global_index"]),
    )
    transfers = [dict(record["transfer"]) for record in effective_records]
    blocks = [dict(block) for record in effective_records for block in list(record["blocks"])]
    attempts = [
        {
            **dict(record["transfer"]),
            "attempt_number": record["attempt_number"],
            "attempt_record_hash": record["record_hash"],
        }
        for record in records
    ]
    netem_command_rows: list[dict[str, object]] = []
    qdisc_snapshot_rows: list[dict[str, object]] = []
    for record in records:
        task = dict(record["task"])
        attempt_number = int(record["attempt_number"])
        attempt_dir = (
            journal.attempt_root
            / str(task["task_key"])
            / f"attempt-{attempt_number:04d}"
        )
        command_path = attempt_dir / "netem_commands.json"
        schedule_path = attempt_dir / "netem_schedule.json"
        command_payload = (
            json.loads(command_path.read_text(encoding="utf-8"))
            if command_path.is_file()
            else None
        )
        schedule_payload = (
            json.loads(schedule_path.read_text(encoding="utf-8"))
            if schedule_path.is_file()
            else None
        )
        reference = {
            "task_key": task["task_key"],
            "global_index": task["global_index"],
            "attempt_number": attempt_number,
        }
        netem_command_rows.append({
            **reference,
            "available": command_payload is not None,
            "commands": command_payload,
        })
        qdisc_snapshot_rows.append({
            **reference,
            "available": schedule_payload is not None,
            "segment_attestations": schedule_payload,
        })
    transfer_path = output / "per_transfer.csv"
    block_path = output / "per_block.csv"
    attempts_path = output / "attempts.csv"
    netem_commands_path = output / "netem_commands.jsonl"
    qdisc_snapshots_path = output / "qdisc_snapshots.jsonl"
    atomic_write_csv(
        transfer_path,
        transfers,
        fieldnames=None if transfers else (
            "task_key", "global_index", "transfer_id", "method", "transport",
            "network_profile", "file_size_mib", "data_type", "repetition",
            "timeout_s", "status", "completed", "timed_out", "elapsed_s", "error",
        ),
    )
    atomic_write_text(
        netem_commands_path,
        "".join(
            canonical_json_bytes(row).decode("utf-8") + "\n"
            for row in netem_command_rows
        ),
    )
    atomic_write_text(
        qdisc_snapshots_path,
        "".join(
            canonical_json_bytes(row).decode("utf-8") + "\n"
            for row in qdisc_snapshot_rows
        ),
    )
    atomic_write_csv(
        block_path,
        blocks,
        fieldnames=None if blocks else (
            "task_key", "transfer_id", "block_id", "method", "transport",
            "network_profile", "netem_segment", "proposed_action_id",
            "baseline_action_id", "executed_action_id", "fallback_used",
            "policy_inference_ms", "duration_s", "reward",
        ),
    )
    atomic_write_csv(
        attempts_path,
        attempts,
        fieldnames=None if attempts else (
            "task_key", "global_index", "transfer_id", "attempt_number",
            "attempt_record_hash", "timeout_s", "status", "completed", "timed_out", "error",
        ),
    )
    derived = write_matrix_statistics(
        output,
        transfers=transfers,
        blocks=blocks,
        timeout_cap_s=frozen_timeout_s,
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
        expected_tasks=expected_tasks,
        analysis_only_count=analysis_only_count,
    )
    skipped_path = output / "skipped.json"
    if not skipped_path.is_file():
        atomic_write_json(skipped_path, skipped)
    core = [
        transfer_path,
        block_path,
        attempts_path,
        netem_commands_path,
        qdisc_snapshots_path,
        skipped_path,
        output / "failures.json",
        *derived,
    ]
    assert_wsl_application_provenance_unchanged(environment)
    journal.publish_attempt_history()
    journal.register_files(
        core,
        plan_hash=plan["plan_hash"],
        planning_only=False,
        execution_scope="linux_three_namespace_netem",
        network_execution="linux_netns_veth_tc_netem",
        measurement_class="controlled_emulation",
        result_class=result_class,
        timeout_s=frozen_timeout_s,
        planned_deployable_transfers=plan["deployable_transfer_count"],
        planned_analysis_only=plan["analysis_only_count"],
        selected_deployable_transfers=expected_tasks,
        selected_analysis_only=analysis_only_count,
        effective_transfer_count=len(transfers),
        completed_transfer_count=sum(
            row.get("status") == "ok" and row.get("completed") is True for row in transfers
        ),
        skipped_task_count=len(skipped),
    )
    return {
        "transfers": transfers,
        "blocks": blocks,
        "attempts": attempts,
        "successful": sum(
            row.get("status") == "ok" and row.get("completed") is True for row in transfers
        ),
    }


def _legacy_run(args: argparse.Namespace, certificate_directory: Path) -> dict[str, object]:
    config = load_experiment_config(args.config)
    real = config.real_protocols
    if not real.enabled:
        raise ValueError("experiment config has real_protocols.enabled=false")
    if args.apply and "quic" in real.transports:
        require_optional("aioquic", feature="QUIC netem experiments", extra="quic")
    learned_methods = {"BC", "OfflinePPO", "OfflineQ", "Shadow", "Guarded"}
    if args.apply and learned_methods.intersection(real.methods):
        require_optional("torch", feature="learned-policy netem experiments", extra="rl")
    if args.apply and args.ppo_model_dir is not None and {
        "OfflinePPO", "Shadow", "Guarded"
    }.intersection(real.methods):
        require_optional("sb3_contrib", feature="PPO netem experiments", extra="rl")
    registry_root = getattr(args, "candidate_registry_root", None)
    candidate_id = getattr(args, "candidate_id", None)
    if (registry_root is None) != (candidate_id is None):
        raise ValueError(
            "--candidate-registry-root and --candidate-id must be supplied together"
        )
    legacy_cql_path = getattr(args, "cql_model_dir", None)
    legacy_cql_hash = getattr(args, "expected_candidate_model_hash", None)
    if registry_root is None and (legacy_cql_path is not None or legacy_cql_hash is not None):
        raise ValueError(
            "direct CQL path/hash execution is disabled; use an active candidate registry"
        )
    cql_required = "OfflineQ" in real.methods or (
        bool({"Shadow", "Guarded"}.intersection(real.methods))
        and args.ppo_model_dir is None
    )
    if args.apply and cql_required and registry_root is None:
        raise ValueError(
            "applied real-protocol methods require --candidate-registry-root and --candidate-id"
        )
    if getattr(args, "auto_rollback_active_candidate", False) and registry_root is None:
        raise ValueError("automatic rollback requires an active candidate registry")
    package_root = Path(__file__).resolve().parents[1]
    profiles = load_network_profiles(package_root / "configs" / "network_profiles.yaml")
    selected_profiles = args.profiles or list(config.network_profiles)
    missing = set(selected_profiles) - profiles.keys()
    if missing:
        raise ValueError(f"unknown netem profiles: {sorted(missing)}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan_topology = LinuxNetemTopology(args.topology_prefix, apply=False)
    plan = plan_topology.printable_plan(profiles[selected_profiles[0]].segments[0].conditions)
    (output / "netem_plan.txt").write_text(plan + "\n", encoding="utf-8")
    resolved = config.to_dict()
    resolved["linux_netem_profiles"] = selected_profiles
    resolved["execution_scope"] = "linux_three_namespace_netem"
    resolved["apply_requested"] = args.apply
    (output / "resolved_config.json").write_text(json.dumps(resolved, indent=2, sort_keys=True), encoding="utf-8")
    if not args.apply:
        return {
            "status": "dry_run",
            "output": str(output),
            "plan": str(output / "netem_plan.txt"),
            "performance_results_created": False,
        }

    topology = LinuxNetemTopology(args.topology_prefix, apply=True)
    if not topology.capability.supported:
        raise RuntimeError(f"Linux netem execution unavailable: {topology.capability.reason}")
    certificates = generate_localhost_certificate(certificate_directory)
    transfers: list[dict[str, object]] = []
    blocks: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    scenario_index: dict[str, dict[str, object]] = {}
    endpoint = _remote_endpoint_command()
    run_index = 0
    with topology:
        initial_comparison_seed = _paired_condition_seed(
            config.seed,
            profile_name=selected_profiles[0],
            transport=real.transports[0],
            file_size_mib=real.file_sizes_mib[0],
            data_type=real.data_types[0],
            repetition=0,
        )
        topology.apply_conditions(
            profiles[selected_profiles[0]].segments[0].conditions,
            random_seed=_segment_netem_seed(initial_comparison_seed, 0),
        )
        validation = topology.validation()
        (output / "netem_ping_validation.txt").write_text(validation["ping"], encoding="utf-8")
        (output / "netem_qdisc_validation.txt").write_text(validation["qdisc"], encoding="utf-8")
        (output / "netem_initial_validation.json").write_text(
            json.dumps(validation, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        for profile_name in selected_profiles:
            profile = profiles[profile_name]
            for method in real.methods:
                if method == "OfflinePPO" and args.ppo_model_dir is None:
                    skipped.append({"profile": profile_name, "method": method, "reason": "missing PPO model"})
                    continue
                if method == "OfflineQ" and registry_root is None:
                    skipped.append({
                        "profile": profile_name,
                        "method": method,
                        "reason": "missing active candidate registry",
                    })
                    continue
                if method in {"Shadow", "Guarded"} and args.ppo_model_dir is None and registry_root is None:
                    skipped.append({
                        "profile": profile_name,
                        "method": method,
                        "reason": "missing PPO or CQL candidate",
                    })
                    continue
                if method == "BC" and args.bc_model_path is None:
                    skipped.append({"profile": profile_name, "method": method, "reason": "missing BC model"})
                    continue
                if method == "Guarded" and not _guarded_detector_available(args, registry_root):
                    skipped.append({"profile": profile_name, "method": method, "reason": "missing OOD detector"})
                    continue
                for transport in real.transports:
                    for file_size_mib in real.file_sizes_mib:
                        for data_type in real.data_types:
                            for repetition in range(config.repetitions):
                                seed = _paired_condition_seed(
                                    config.seed,
                                    profile_name=profile_name,
                                    transport=transport,
                                    file_size_mib=file_size_mib,
                                    data_type=data_type,
                                    repetition=repetition,
                                )
                                scenario = _scenario_evidence(
                                    profile=profile,
                                    file_size_mib=file_size_mib,
                                    data_type=data_type,
                                    transport=transport,
                                    repetition=repetition,
                                    comparison_seed=seed,
                                    domain_label=config.domain_label,
                                    superblock_size=config.superblock_size,
                                )
                                scenario_reference = _scenario_reference(scenario)
                                scenario_id = str(scenario_reference["scenario_id"])
                                previous_scenario = scenario_index.setdefault(scenario_id, scenario)
                                if previous_scenario != scenario:
                                    raise RuntimeError("scenario ID collision across different conditions")
                                run_id = f"n{run_index:07d}-{transport}-{method.lower()}"
                                run_index += 1
                                run_dir = output / "runs" / run_id
                                run_dir.mkdir(parents=True)
                                source = run_dir / "source.bin"
                                destination = run_dir / "received.bin"
                                source_hash = _generate_content(
                                    source,
                                    file_size_mib * 1024 * 1024,
                                    data_type,
                                    seed,
                                )
                                key_material = experiment_key_provider(config.key_mode, seed=seed).provide(
                                    transfer_id=run_id
                                )
                                server_result = run_dir / "server.json"
                                client_result = run_dir / "client.json"
                                server_ready_file = run_dir / ".server-ready"
                                ready_file = run_dir / ".client-ready"
                                start_file = run_dir / ".profile-conditioned"
                                transfer_ready_file = run_dir / ".transfer-ready"
                                transfer_start_file = run_dir / ".profile-start"
                                scenario_path = run_dir / "scenario.json"
                                _write_json_atomic(scenario_path, scenario)
                                server_command = [
                                    *endpoint,
                                    f"{transport}-server",
                                    "--bind", topology.server_ip,
                                    "--destination", str(destination),
                                    "--certificate", str(certificates.certificate),
                                    "--private-key", str(certificates.private_key),
                                    "--result-json", str(server_result),
                                    "--server-ready-file", str(server_ready_file),
                                    "--timeout-s", str(args.timeout_s),
                                    "--execution-scope", "linux_three_namespace_netem",
                                ]
                                client_command = [
                                    *endpoint,
                                    f"{transport}-client",
                                    "--host", topology.server_ip,
                                    "--source", str(source),
                                    "--certificate", str(certificates.certificate),
                                    "--result-json", str(client_result),
                                    "--trajectory-jsonl", str(run_dir / "transitions.jsonl"),
                                    "--method", method,
                                    "--run-id", run_id,
                                    "--seed", str(seed),
                                    "--superblock-size", str(config.superblock_size),
                                    "--compressibility", str(CONTENT_PARAMETERS[data_type][0]),
                                    "--entropy-bits", str(CONTENT_PARAMETERS[data_type][1]),
                                    "--timeout-s", str(args.timeout_s),
                                    "--execution-scope", "linux_three_namespace_netem",
                                    "--network-profile", profile_name,
                                    "--ready-file", str(ready_file),
                                    "--start-file", str(start_file),
                                    "--transfer-ready-file", str(transfer_ready_file),
                                    "--transfer-start-file", str(transfer_start_file),
                                ]
                                _append_scenario_args(server_command, scenario)
                                _append_scenario_args(client_command, scenario)
                                if args.project_config is not None:
                                    project_config = str(args.project_config.resolve())
                                    server_command.extend(["--config", project_config])
                                    client_command.extend(["--config", project_config])
                                if transport == "quic":
                                    client_command.extend(["--qlog", str(run_dir / "client.qlog.json")])
                                _append_model_args(client_command, args, method=method)
                                scheduler = _ProfileScheduler(
                                    topology,
                                    profile,
                                    ready_file=ready_file,
                                    start_file=start_file,
                                    transfer_ready_file=transfer_ready_file,
                                    transfer_start_file=transfer_start_file,
                                    random_seed=seed,
                                    ready_timeout_s=args.timeout_s,
                                )
                                server: subprocess.Popen[str] | None = None
                                client: subprocess.Popen[str] | None = None
                                server_log = None
                                client_log = None
                                key_descriptor: int | None = None
                                error: str | None = None
                                try:
                                    key_descriptor = _create_key_memfd(key_material.key, run_id)
                                    server_launch = [*server_command, "--key-fd", str(key_descriptor)]
                                    client_launch = [*client_command, "--key-fd", str(key_descriptor)]
                                    server_log = (run_dir / "server.log").open("w", encoding="utf-8")
                                    client_log = (run_dir / "client.stdout.log").open("w", encoding="utf-8")
                                    server = subprocess.Popen(
                                        topology.namespace_command(topology.server, server_launch),
                                        stdout=server_log,
                                        stderr=subprocess.STDOUT,
                                        text=True,
                                        start_new_session=True,
                                        pass_fds=(key_descriptor,),
                                    )
                                    _wait_for_server_ready(server_ready_file, server, args.timeout_s)
                                    scheduler.start()
                                    client = subprocess.Popen(
                                        topology.namespace_command(topology.client, client_launch),
                                        stdout=client_log,
                                        stderr=subprocess.STDOUT,
                                        text=True,
                                        start_new_session=True,
                                        pass_fds=(key_descriptor,),
                                    )
                                    os.close(key_descriptor)
                                    key_descriptor = None
                                    deadline = time.monotonic() + args.timeout_s
                                    while client.poll() is None:
                                        if scheduler.error is not None:
                                            error = (
                                                "netem scheduler failed: "
                                                f"{type(scheduler.error).__name__}: {scheduler.error}"
                                            )
                                            client.terminate()
                                            break
                                        if time.monotonic() >= deadline:
                                            error = "client timed out"
                                            client.terminate()
                                            break
                                        time.sleep(0.05)
                                    try:
                                        client.wait(timeout=3)
                                    except subprocess.TimeoutExpired:
                                        client.kill()
                                        client.wait(timeout=3)
                                    if client.returncode != 0 and error is None:
                                        error = f"client exit code {client.returncode}"
                                    try:
                                        server.wait(timeout=10)
                                    except subprocess.TimeoutExpired:
                                        error = error or "server did not terminate"
                                    if server.returncode not in (None, 0) and error is None:
                                        error = f"server exit code {server.returncode}"
                                    if not server_result.is_file() and error is None:
                                        error = "missing server result"
                                except (OSError, subprocess.SubprocessError) as exc:
                                    error = f"{type(exc).__name__}: {exc}"
                                finally:
                                    try:
                                        scheduler.stop()
                                    except (RuntimeError, TimeoutError) as exc:
                                        error = error or f"{type(exc).__name__}: {exc}"
                                    if client is not None and client.poll() is None:
                                        client.terminate()
                                        try:
                                            client.wait(timeout=3)
                                        except subprocess.TimeoutExpired:
                                            client.kill()
                                    if server is not None and server.poll() is None:
                                        server.terminate()
                                        try:
                                            server.wait(timeout=3)
                                        except subprocess.TimeoutExpired:
                                            server.kill()
                                    if client_log is not None:
                                        client_log.close()
                                    if server_log is not None:
                                        server_log.close()
                                    if key_descriptor is not None:
                                        os.close(key_descriptor)
                                    server_ready_file.unlink(missing_ok=True)
                                    ready_file.unlink(missing_ok=True)
                                    start_file.unlink(missing_ok=True)
                                    transfer_ready_file.unlink(missing_ok=True)
                                    transfer_start_file.unlink(missing_ok=True)
                                _write_json_atomic(
                                    run_dir / "netem_schedule.json",
                                    scheduler.events,
                                )
                                metadata = {
                                    "transfer_id": run_id,
                                    **scenario_reference,
                                    "scenario_path": f"runs/{run_id}/scenario.json",
                                    "method": method,
                                    "transport": transport,
                                    "backend": f"{transport}_linux_netem",
                                    "network_profile": profile_name,
                                    "domain_label": config.domain_label,
                                    "file_size_mib": file_size_mib,
                                    "data_type": data_type,
                                    "seed": seed,
                                    "comparison_seed": seed,
                                    "repetition": repetition,
                                    "execution_scope": "linux_three_namespace_netem",
                                    "candidate_id": (
                                        candidate_id
                                        if _registry_candidate_for_method(args, method) is not None
                                        else None
                                    ),
                                }
                                if error is not None or not client_result.is_file() or not server_result.is_file():
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": error or "missing client/server result",
                                    })
                                    continue
                                try:
                                    payload = json.loads(client_result.read_text(encoding="utf-8"))
                                    server_payload = json.loads(server_result.read_text(encoding="utf-8"))
                                except (json.JSONDecodeError, OSError) as exc:
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": f"invalid endpoint result: {type(exc).__name__}: {exc}",
                                    })
                                    continue
                                if (
                                    payload.get("scenario") != scenario_reference
                                    or server_payload.get("scenario") != scenario_reference
                                ):
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "client/server scenario evidence differs from the planned condition",
                                    })
                                    continue
                                client_transfer_result = payload.get("result")
                                server_transfer_result = server_payload.get("result")
                                client_security = payload.get("security_evidence")
                                server_security = server_payload.get("security_evidence")
                                security_evidence_complete = _security_evidence_complete(
                                    client_security,
                                    server_security,
                                    transport=transport,
                                )
                                if (
                                    payload.get("status") != "ok"
                                    or server_payload.get("status") != "ok"
                                    or not isinstance(client_transfer_result, dict)
                                    or not isinstance(server_transfer_result, dict)
                                    or not client_transfer_result.get("completed")
                                    or not server_transfer_result.get("completed")
                                    or not security_evidence_complete
                                ):
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "endpoint completion or verified security evidence is invalid",
                                    })
                                    continue
                                if (
                                    payload.get("execution_scope") != "linux_three_namespace_netem"
                                    or payload.get("network_profile") != profile_name
                                    or payload.get("candidate_id") != metadata["candidate_id"]
                                ):
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "remote scope, profile, or candidate identity mismatch",
                                    })
                                    continue
                                timing = payload.get("timing")
                                timing_fields = (
                                    "profile_conditioned_monotonic_ns",
                                    "client_handshake_start_monotonic_ns",
                                    "client_handshake_end_monotonic_ns",
                                    "profile_start_monotonic_ns",
                                    "client_transfer_start_monotonic_ns",
                                )
                                if (
                                    not isinstance(timing, dict)
                                    or not all(isinstance(timing.get(field), int) for field in timing_fields)
                                    or list(map(lambda field: int(timing[field]), timing_fields))
                                    != sorted(int(timing[field]) for field in timing_fields)
                                ):
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "profile/handshake/transfer barrier ordering is invalid",
                                    })
                                    continue
                                pre_telemetry = payload.get("pre_telemetry")
                                if not isinstance(pre_telemetry, dict):
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "missing pre-transfer telemetry",
                                    })
                                    continue
                                (run_dir / "pre_telemetry.json").write_text(
                                    json.dumps(pre_telemetry, indent=2, sort_keys=True),
                                    encoding="utf-8",
                                )
                                destination_hash = sha256_file(destination) if destination.is_file() else ""
                                endpoint_hashes = {
                                    str(client_transfer_result.get("source_sha256", "")),
                                    str(client_transfer_result.get("destination_sha256", "")),
                                    str(server_transfer_result.get("source_sha256", "")),
                                    str(server_transfer_result.get("destination_sha256", "")),
                                    source_hash,
                                    destination_hash,
                                }
                                if len(endpoint_hashes) != 1 or "" in endpoint_hashes:
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "source, destination, client and server hashes differ",
                                    })
                                    continue
                                if transport == "quic" and not (run_dir / "client.qlog.json").is_file():
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "missing QUIC qlog",
                                    })
                                    continue
                                block_records = payload.get("block_records", [])
                                decisions = payload.get("decisions", [])
                                transitions = payload.get("transitions", [])
                                expected_blocks = int(payload.get("blocks", -1))
                                if not (
                                    len(block_records)
                                    == len(decisions)
                                    == len(transitions)
                                    == expected_blocks
                                    == int(server_transfer_result.get("blocks_completed", -2))
                                    and all(
                                        isinstance(transition, dict)
                                        and transition.get("scenario_id") == scenario_id
                                        for transition in transitions
                                    )
                                ):
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "endpoint block/decision/transition evidence is incomplete",
                                    })
                                    continue
                                block_rows = _flatten_blocks(
                                    payload,
                                    metadata,
                                    scheduler.events,
                                )
                                exposure_evidence = _profile_exposure_evidence(
                                    profile,
                                    scheduler.events,
                                    block_rows,
                                )
                                transfer = {
                                    **metadata,
                                    "status": "ok",
                                    "completed": True,
                                    "elapsed_s": payload.get("elapsed_s"),
                                    "handshake_s": payload.get("handshake_s"),
                                    "blocks": payload.get("blocks"),
                                    "dynamic_policy_decisions": len(payload.get("decisions", [])),
                                    "receiver_confirmed_blocks": len(payload.get("block_records", [])),
                                    "source_sha256": source_hash,
                                    "destination_sha256": destination_hash,
                                    "hash_match": True,
                                    "key_mode": key_material.provenance.mode,
                                    "predictable_test_key": key_material.provenance.predictable,
                                    "security_claim_eligible": (
                                        key_material.provenance.security_claim_eligible
                                        and security_evidence_complete
                                    ),
                                    "security_evidence_complete": security_evidence_complete,
                                    **exposure_evidence,
                                    "policy_version": payload.get("policy_version"),
                                    "candidate_model_hash": payload.get("candidate_model_hash"),
                                    "reward_schema_hash": payload.get("reward_schema_hash"),
                                    "guard_registry_events": json.dumps(
                                        payload.get("guard_registry_events", []),
                                        sort_keys=True,
                                        separators=(",", ":"),
                                    ),
                                    "timing": json.dumps(timing, sort_keys=True, separators=(",", ":")),
                                    "client_security_evidence": json.dumps(client_security, sort_keys=True, separators=(",", ":")),
                                    "server_security_evidence": json.dumps(server_security, sort_keys=True, separators=(",", ":")),
                                    "pre_telemetry_path": "pre_telemetry.json",
                                }
                                transfers.append(transfer)
                                blocks.extend(block_rows)
    _write_csv(output / "per_transfer.csv", transfers)
    _write_csv(output / "per_block.csv", blocks)
    (output / "skipped.json").write_text(json.dumps(skipped, indent=2, sort_keys=True), encoding="utf-8")
    forbidden_credentials = [
        path for path in output.rglob("*")
        if path.is_file() and path.name in {".transfer-key", "localhost-key.pem"}
    ]
    if forbidden_credentials:
        raise RuntimeError("credential material remained in the experiment artifact tree")
    manifest: dict[str, object] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "execution_scope": "linux_three_namespace_netem",
        "condition_hash_domain": CONDITION_HASH_DOMAIN,
        "netem_schedule_hash_domain": NETEM_SCHEDULE_HASH_DOMAIN,
        "scenario_count": len(scenario_index),
        "scenarios": {
            scenario_id: {
                **_scenario_reference(evidence),
                "condition": evidence["condition"],
                "netem_schedule": evidence["netem_schedule"],
            }
            for scenario_id, evidence in sorted(scenario_index.items())
        },
        "files": {},
    }
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest["files"][path.relative_to(output).as_posix()] = {  # type: ignore[index]
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    _write_json_atomic(output / "manifest.json", manifest)
    return {
        "status": "complete",
        "output": str(output),
        "transfers": len(transfers),
        "successful": sum(row.get("status") == "ok" for row in transfers),
        "block_rows": len(blocks),
        "scenarios": len(scenario_index),
        "skipped": len(skipped),
        "performance_results_created": True,
    }


def _run(args: argparse.Namespace, certificate_directory: Path) -> dict[str, object]:
    """Plan or resume a crash-safe, scenario-outer Linux protocol matrix."""

    config_path = Path(args.config).resolve()
    config = load_experiment_config(config_path)
    raw_config = _config_extensions(config_path)
    ablation_spec = _deployable_ablation_from_config(raw_config)
    project_config_argument = _arg(args, "project_config")
    project_config_path = (
        default_config_path().resolve()
        if project_config_argument is None
        else Path(project_config_argument).resolve()
    )
    project = load_project_config(project_config_path)
    project_snapshot = _project_config_snapshot(
        project,
        source_path=project_config_path,
        explicit=project_config_argument is not None,
    )
    real = config.real_protocols
    if not real.enabled:
        raise ValueError("experiment config has real_protocols.enabled=false")
    if ablation_spec is not None and tuple(real.methods) != (ablation_spec.runtime_method,):
        raise ValueError(
            "an ablation-bound experiment must contain exactly its canonical runtime method"
        )
    if _arg(args, "retry_failed", False) and not _arg(args, "resume", False):
        raise ValueError("--retry-failed requires --resume")
    requested_timeout_s = validate_timeout_s(args.timeout_s, label="--timeout-s")

    registry_root_raw = _arg(args, "candidate_registry_root")
    candidate_id = _arg(args, "candidate_id")
    candidate_evaluation_authorization_hash = _sha256_argument(
        _arg(args, "candidate_evaluation_authorization_hash"),
        label="candidate evaluation authorization hash",
    )
    args.candidate_evaluation_authorization_hash = candidate_evaluation_authorization_hash
    if (registry_root_raw is None) != (candidate_id is None):
        raise ValueError("--candidate-registry-root and --candidate-id must be supplied together")
    if candidate_evaluation_authorization_hash is not None and registry_root_raw is None:
        raise ValueError(
            "candidate evaluation authorization requires --candidate-registry-root and --candidate-id"
        )
    legacy_cql_path = _arg(args, "cql_model_dir")
    legacy_cql_hash = _arg(args, "expected_candidate_model_hash")
    if registry_root_raw is None and (legacy_cql_path is not None or legacy_cql_hash is not None):
        raise ValueError("direct CQL path/hash execution is disabled; use an active candidate registry")

    package_root = Path(__file__).resolve().parents[1]
    project_root = package_root.parent
    profile_catalog = load_network_profiles(package_root / "configs" / "network_profiles.yaml")
    selected_profiles = list(_arg(args, "profiles") or config.network_profiles)
    missing_profiles = set(selected_profiles) - profile_catalog.keys()
    if missing_profiles:
        raise ValueError(f"unknown netem profiles: {sorted(missing_profiles)}")

    only_profiles = None if not _arg(args, "only_profile") else set(args.only_profile)
    only_transports = None if not _arg(args, "only_transport") else set(args.only_transport)
    only_methods = None if not _arg(args, "only_method") else set(args.only_method)
    only_sizes = None if not _arg(args, "only_size") else {int(value) for value in args.only_size}
    only_contents = None if not _arg(args, "only_content") else set(args.only_content)
    only_repetitions = (
        None
        if not _arg(args, "only_repetition")
        else {int(value) for value in args.only_repetition}
    )
    for supplied, allowed, label in (
        (only_profiles, set(selected_profiles), "profile"),
        (only_transports, set(real.transports), "transport"),
        (only_methods, set(real.methods), "method"),
        (only_sizes, set(real.file_sizes_mib), "size"),
        (only_contents, set(real.data_types), "content"),
        (only_repetitions, set(range(config.repetitions)), "repetition"),
    ):
        if supplied is not None and not supplied <= allowed:
            raise ValueError(f"--only-{label} contains values outside the configured matrix: {sorted(supplied - allowed)}")
    selected_method_names = set(real.methods) if only_methods is None else only_methods
    selected_transport_names = set(real.transports) if only_transports is None else only_transports
    registry_root = None if registry_root_raw is None else Path(registry_root_raw).resolve()
    cql_required = "OfflineQ" in selected_method_names or (
        bool({"Shadow", "Guarded"}.intersection(selected_method_names))
        and _arg(args, "ppo_model_dir") is None
    )
    if args.apply and cql_required and registry_root is None:
        raise ValueError("applied real-protocol methods require --candidate-registry-root and --candidate-id")
    if _arg(args, "auto_rollback_active_candidate", False) and registry_root is None:
        raise ValueError("automatic rollback requires an active candidate registry")
    if (
        candidate_evaluation_authorization_hash is not None
        and _arg(args, "auto_rollback_active_candidate", False)
    ):
        raise ValueError("candidate evaluation authorization cannot enable deployment rollback")
    if args.apply and "quic" in selected_transport_names:
        require_optional("aioquic", feature="QUIC netem experiments", extra="quic")
    learned_methods = {"BC", "OfflinePPO", "OfflineQ", "Shadow", "Guarded"}
    if args.apply and learned_methods.intersection(selected_method_names):
        require_optional("torch", feature="learned-policy netem experiments", extra="rl")
    if args.apply and _arg(args, "ppo_model_dir") is not None and {
        "OfflinePPO", "Shadow", "Guarded"
    }.intersection(selected_method_names):
        require_optional("sb3_contrib", feature="PPO netem experiments", extra="rl")

    repository = git_state(project_root)
    run_environment = environment_metadata(
        require_wsl_application_provenance=True,
    )
    run_environment["environment_binding_hash"] = _environment_binding(run_environment)
    output = Path(args.output).resolve()
    if args.apply and repository["dirty"]:
        if not _arg(args, "resume", False):
            raise RuntimeError("formal --apply requires a clean git workspace")
        tracked = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=project_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
        if tracked:
            raise RuntimeError("resume refuses tracked workspace modifications")
        untracked_outside_output = []
        for status_line in repository.get("porcelain", []):
            if not str(status_line).startswith("?? "):
                continue
            relative = str(status_line)[3:].strip().strip('"')
            candidate = (project_root / relative).resolve()
            if not candidate.is_relative_to(output):
                untracked_outside_output.append(relative)
        if untracked_outside_output:
            raise RuntimeError(
                "resume refuses untracked files outside its output tree: "
                + ", ".join(sorted(untracked_outside_output))
            )

    config_hash = sha256_file(config_path)
    model_hashes, method_schemas, method_stats, model_details = _model_and_schema_bindings(
        args,
        real.methods,
        package_root=package_root,
    )
    scenario_index: dict[str, dict[str, object]] = {}
    conditions: list[ConditionSpec] = []
    for profile_name in selected_profiles:
        profile = profile_catalog[profile_name]
        for transport in real.transports:
            for file_size_mib in real.file_sizes_mib:
                for data_type in real.data_types:
                    for repetition in range(config.repetitions):
                        comparison_seed = _paired_condition_seed(
                            config.seed,
                            profile_name=profile_name,
                            transport=transport,
                            file_size_mib=file_size_mib,
                            data_type=data_type,
                            repetition=repetition,
                        )
                        domain_label = _scenario_domain_label(
                            raw_config,
                            profile_name=profile_name,
                            file_size_mib=file_size_mib,
                            fallback=config.domain_label,
                        )
                        scenario = _scenario_evidence(
                            profile=profile,
                            file_size_mib=file_size_mib,
                            data_type=data_type,
                            transport=transport,
                            repetition=repetition,
                            comparison_seed=comparison_seed,
                            domain_label=domain_label,
                            superblock_size=config.superblock_size,
                        )
                        scenario_id = str(scenario["scenario_id"])
                        previous = scenario_index.setdefault(scenario_id, scenario)
                        if previous != scenario:
                            raise RuntimeError("scenario ID collision across different conditions")
                        conditions.append(ConditionSpec(
                            scenario_id=scenario_id,
                            condition_hash=str(scenario["condition_hash"]),
                            network_profile=profile_name,
                            transport=transport,
                            file_size_mib=file_size_mib,
                            data_type=data_type,
                            repetition=repetition,
                            comparison_seed=comparison_seed,
                            domain_label=domain_label,
                        ))
    identity = StateBuilder()
    plan = build_matrix_plan(
        conditions,
        methods=real.methods,
        base_seed=config.seed,
        git_commit=str(repository["commit"]),
        config_hash=config_hash,
        model_binding_hashes=model_hashes,
        action_schema_hash=ActionCodec().schema_hash,
        state_schema_hash=identity.schema_hash,
        state_stats_hash=identity.stats_hash,
        method_state_schema_hashes=method_schemas,
        method_state_stats_hashes=method_stats,
        method_authorization_hashes={
            method: (
                candidate_evaluation_authorization_hash
                if method in {"OfflineQ", "Shadow", "Guarded"}
                else None
            )
            for method in real.methods
        },
        timeout_s=requested_timeout_s,
    )
    plan = _bind_project_snapshot_to_plan(plan, project_snapshot)
    frozen_timeout_s = _frozen_plan_timeout_s(plan)
    selected_tasks = select_plan_tasks(
        plan["tasks"],  # type: ignore[arg-type]
        only_profiles=only_profiles,
        only_transports=only_transports,
        only_methods=only_methods,
        only_sizes=only_sizes,
        only_contents=only_contents,
        only_repetitions=only_repetitions,
        start_index=int(_arg(args, "start_index", 0)),
    )
    if not selected_tasks:
        raise ValueError("matrix filters selected zero deployable tasks")
    selected_scenarios = {str(task["scenario_id"]) for task in selected_tasks}
    selected_analysis = [
        row for row in plan["analysis_only"]  # type: ignore[union-attr]
        if str(row["scenario_id"]) in selected_scenarios
    ]
    if candidate_evaluation_authorization_hash is not None:
        registry_bound_methods = {"OfflineQ", "Shadow", "Guarded"}
        selected_registry_tasks = [
            task for task in selected_tasks
            if str(task["method"]) in registry_bound_methods
        ]
        if not selected_registry_tasks:
            raise ValueError(
                "candidate evaluation authorization was supplied but no registry-bound method was selected"
            )
        cql_details = model_details.get("cql")
        authorization = (
            cql_details.get("candidate_evaluation_authorization")
            if isinstance(cql_details, dict)
            else None
        )
        if not isinstance(authorization, dict):
            raise RuntimeError("candidate evaluation authorization was not resolved into the model binding")
        authorization_transport = str(authorization["transport"])
        invalid = [
            task for task in selected_registry_tasks
            if task["domain_label"] != "held_out"
            or task["transport"] != authorization_transport
        ]
        if invalid:
            first = invalid[0]
            raise PermissionError(
                "candidate evaluation tasks require held_out domain and the authorization transport; "
                f"first invalid task={first['global_index']} domain={first['domain_label']} "
                f"transport={first['transport']} authorized_transport={authorization_transport}"
            )
    selection = {
        "plan_hash": plan["plan_hash"],
        "selected_task_count": len(selected_tasks),
        "selected_analysis_only_count": len(selected_analysis),
        "start_index": int(_arg(args, "start_index", 0)),
        "only_profile": sorted(only_profiles or []),
        "only_transport": sorted(only_transports or []),
        "only_method": sorted(only_methods or []),
        "only_size": sorted(only_sizes or []),
        "only_content": sorted(only_contents or []),
        "only_repetition": sorted(only_repetitions or []),
        "candidate_evaluation_authorization_hash": candidate_evaluation_authorization_hash,
        "timeout_s": frozen_timeout_s,
    }

    resume = bool(_arg(args, "resume", False))
    if resume and not output.is_dir():
        raise FileNotFoundError(f"resume output does not exist: {output}")
    if not resume and output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    with RunLock(output):
        existing_plan_path = output / "full_matrix_plan.json"
        if resume:
            if not existing_plan_path.is_file():
                raise RuntimeError("resume output is missing full_matrix_plan.json")
            existing_plan = json.loads(existing_plan_path.read_text(encoding="utf-8"))
            existing_unsigned_plan = dict(existing_plan)
            existing_unsigned_plan.pop("plan_hash", None)
            if existing_plan.get("plan_hash") != domain_hash(
                PLAN_HASH_DOMAIN,
                existing_unsigned_plan,
            ):
                raise RuntimeError("resume full_matrix_plan.json hash is invalid")
            if existing_plan.get("plan_hash") != plan["plan_hash"]:
                raise RuntimeError(
                    "resume plan hash differs from current git/config/model/schema/timeout bindings"
                )
            if _frozen_plan_timeout_s(existing_plan) != frozen_timeout_s:
                raise RuntimeError("resume timeout_s differs from the frozen matrix plan")
            _validate_resume_environment(output, run_environment)
            project_snapshot_path = output / "project_config_snapshot.json"
            if not project_snapshot_path.is_file():
                raise RuntimeError("resume output is missing project_config_snapshot.json")
            existing_project_snapshot_raw = json.loads(
                project_snapshot_path.read_text(encoding="utf-8")
            )
            if not isinstance(existing_project_snapshot_raw, dict):
                raise RuntimeError("resume project config snapshot root is not an object")
            existing_project_snapshot = _validate_project_config_snapshot(
                existing_project_snapshot_raw
            )
            _validate_registered_project_snapshot(
                output,
                project_snapshot_path,
                existing_project_snapshot,
            )
            if (
                existing_project_snapshot.get("project_config_hash")
                != project_snapshot["project_config_hash"]
                or existing_project_snapshot.get("security_policy_hash")
                != project_snapshot["security_policy_hash"]
                or existing_project_snapshot.get("project_config")
                != project_snapshot["project_config"]
            ):
                raise RuntimeError(
                    "resume project configuration differs from the frozen effective "
                    "ProjectConfig"
                )
        else:
            atomic_write_json(existing_plan_path, plan)
            atomic_write_json(output / "environment.json", run_environment)
            atomic_write_json(output / "git_state.json", repository)
            atomic_write_json(
                output / "project_config_snapshot.json",
                project_snapshot,
            )
            atomic_write_json(output / "model_freeze_manifest.json", {
                "git_commit": repository["commit"],
                "config_hash": config_hash,
                "project_config_hash": project_snapshot["project_config_hash"],
                "security_policy_hash": project_snapshot["security_policy_hash"],
                "action_schema_hash": ActionCodec().schema_hash,
                "timeout_s": frozen_timeout_s,
                "model_bindings": model_details,
            })
            atomic_write_json(output / "model_metadata.json", model_details)
        scope_path = output / "selection_scope.json"
        if scope_path.is_file():
            scope = json.loads(scope_path.read_text(encoding="utf-8"))
            if scope.get("plan_hash") != plan["plan_hash"]:
                raise RuntimeError("selection scope belongs to another matrix plan")
            if validate_timeout_s(
                scope.get("timeout_s"),
                label="selection scope timeout_s",
            ) != frozen_timeout_s:
                raise RuntimeError("selection scope timeout_s differs from the frozen plan")
            cumulative_task_keys = set(scope.get("selected_task_keys", []))
            cumulative_analysis_ids = set(scope.get("selected_analysis_ids", []))
        else:
            if resume and any((output / "attempts").glob("*/attempt-*/attempt.json")):
                raise RuntimeError("resume attempts exist but selection_scope.json is missing")
            cumulative_task_keys = set()
            cumulative_analysis_ids = set()
        cumulative_task_keys.update(str(task["task_key"]) for task in selected_tasks)
        cumulative_analysis_ids.update(str(row["analysis_id"]) for row in selected_analysis)
        scope = {
            "schema_version": 1,
            "plan_hash": plan["plan_hash"],
            "timeout_s": frozen_timeout_s,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "selected_task_count": len(cumulative_task_keys),
            "selected_analysis_only_count": len(cumulative_analysis_ids),
            "selected_task_keys": sorted(cumulative_task_keys),
            "selected_analysis_ids": sorted(cumulative_analysis_ids),
        }
        atomic_write_json(scope_path, scope)
        cumulative_analysis = [
            row for row in plan["analysis_only"]  # type: ignore[union-attr]
            if str(row["analysis_id"]) in cumulative_analysis_ids
        ]
        # This is the cumulative Oracle view for every selector invocation
        # accepted into this output journal.
        atomic_write_json(output / "analysis_only_oracle_plan.json", cumulative_analysis)
        atomic_write_json(output / "selection.json", selection)
        plan_topology = LinuxNetemTopology(args.topology_prefix, apply=False)
        atomic_write_text(
            output / "netem_plan.txt",
            plan_topology.printable_plan(profile_catalog[selected_profiles[0]].segments[0].conditions) + "\n",
        )
        resolved = config.to_dict()
        resolved["linux_netem_profiles"] = selected_profiles
        resolved["scenario_domains"] = raw_config.get("scenario_domains", {})
        if "formal_transition_export" in raw_config:
            formal_transition_export = raw_config["formal_transition_export"]
            if not isinstance(formal_transition_export, dict):
                raise ValueError("formal_transition_export must be a mapping")
            # Preserve the raw, config-hashed contract in the registered
            # resolved snapshot consumed by the formal trajectory exporter.
            resolved["formal_transition_export"] = formal_transition_export
        resolved["execution_scope"] = "linux_three_namespace_netem"
        resolved["apply_requested"] = args.apply
        resolved["plan_hash"] = plan["plan_hash"]
        resolved["timeout_s"] = frozen_timeout_s
        resolved["project_config_snapshot"] = "project_config_snapshot.json"
        resolved["project_config_hash"] = project_snapshot["project_config_hash"]
        resolved["security_policy_hash"] = project_snapshot["security_policy_hash"]
        if ablation_spec is not None:
            resolved["ablation_binding"] = ablation_spec.to_dict()
        atomic_write_json(output / "resolved_config.json", resolved)
        atomic_write_text(
            output / "resolved_config.yaml",
            yaml.safe_dump(resolved, allow_unicode=True, sort_keys=True),
        )

        artifact_policy = raw_config.get("artifact_policy", {})
        if not isinstance(artifact_policy, dict):
            raise ValueError("artifact_policy must be a mapping")
        qlog_ratio = float(
            _arg(args, "qlog_reserve_ratio")
            if _arg(args, "qlog_reserve_ratio") is not None
            else artifact_policy.get("qlog_reserve_ratio", 2.0)
        )
        structured_bytes = int(
            _arg(args, "structured_bytes_per_block")
            if _arg(args, "structured_bytes_per_block") is not None
            else artifact_policy.get("structured_bytes_per_block", 65536)
        )
        safety_factor = float(
            _arg(args, "disk_safety_factor")
            if _arg(args, "disk_safety_factor") is not None
            else artifact_policy.get("disk_safety_factor", 1.25)
        )
        dry_estimate = _storage_estimate(
            selected_tasks,
            journal=None,
            superblock_size=config.superblock_size,
            qlog_reserve_ratio=qlog_ratio,
            structured_bytes_per_block=structured_bytes,
            safety_factor=safety_factor,
            timeout_s=frozen_timeout_s,
        )
        atomic_write_json(output / "storage_plan.json", dry_estimate)
        journal = AttemptJournal(output)
        applied_result_class = (
            "wsl2_netns_netem_real_protocol"
            if run_environment["platform_class"] == "WSL2"
            else "native_linux_netns_netem_real_protocol"
            if run_environment["platform_class"] == "native_linux"
            else "unsupported_platform_netns_attempt"
        )
        manifest_execution_identity: dict[str, object] = {
            "planning_only": not bool(args.apply),
        }
        if args.apply:
            manifest_execution_identity.update({
                "execution_scope": "linux_three_namespace_netem",
                "network_execution": "linux_netns_veth_tc_netem",
                "measurement_class": "controlled_emulation",
                "result_class": applied_result_class,
            })
        if not args.apply:
            assert_wsl_application_provenance_unchanged(run_environment)
        journal.register_files(
            [
                output / "full_matrix_plan.json",
                output / "analysis_only_oracle_plan.json",
                output / "environment.json",
                output / "git_state.json",
                output / "model_freeze_manifest.json",
                output / "model_metadata.json",
                output / "project_config_snapshot.json",
                output / "selection.json",
                output / "selection_scope.json",
                output / "netem_plan.txt",
                output / "resolved_config.json",
                output / "resolved_config.yaml",
                output / "storage_plan.json",
            ],
            plan_hash=plan["plan_hash"],
            platform_class=run_environment["platform_class"],
            environment_schema_version=run_environment["environment_schema_version"],
            environment_binding_domain=run_environment["environment_binding_domain"],
            environment_binding_hash=run_environment["environment_binding_hash"],
            project_config_hash=project_snapshot["project_config_hash"],
            security_policy_hash=project_snapshot["security_policy_hash"],
            timeout_s=frozen_timeout_s,
            **manifest_execution_identity,
        )
        if not args.apply:
            return {
                "status": "dry_run",
                "output": str(output),
                "plan": str(output / "netem_plan.txt"),
                "plan_hash": plan["plan_hash"],
                "planned_deployable": plan["deployable_transfer_count"],
                "planned_analysis_only": plan["analysis_only_count"],
                "selected_deployable": len(selected_tasks),
                "selected_analysis_only": len(selected_analysis),
                "cumulative_selected_deployable": len(cumulative_task_keys),
                "cumulative_selected_analysis_only": len(cumulative_analysis_ids),
                "estimated_required_free_bytes": dry_estimate["required_free_bytes"],
                "performance_results_created": False,
            }

        topology = LinuxNetemTopology(args.topology_prefix, apply=True)
        if not topology.capability.supported:
            raise RuntimeError(f"Linux netem execution unavailable: {topology.capability.reason}")
        existing_effective = journal.effective_by_task()
        skip_rows: list[dict[str, object]] = []
        runnable: list[dict[str, object]] = []
        for task in selected_tasks:
            reason = _method_skip_reason(args, str(task["method"]), registry_root)
            if reason is not None:
                skip_rows.append({**task, "reason": reason, "unexpected": True})
                continue
            current = existing_effective.get(str(task["task_key"]))
            if current is None:
                runnable.append(task)
                continue
            current_transfer = dict(current["transfer"])
            if current_transfer.get("status") == "ok" and current_transfer.get("completed") is True:
                continue
            if _arg(args, "retry_failed", False):
                runnable.append(task)
        skipped = _merge_skips(output, skip_rows)
        remaining_estimate = _storage_estimate(
            runnable,
            journal=journal,
            superblock_size=config.superblock_size,
            qlog_reserve_ratio=qlog_ratio,
            structured_bytes_per_block=structured_bytes,
            safety_factor=safety_factor,
            timeout_s=frozen_timeout_s,
        )
        minimum_free = int(float(_arg(args, "minimum_free_gib", 0.0)) * 1024**3)
        required_free = max(int(remaining_estimate["required_free_bytes"]), minimum_free)
        remaining_estimate["minimum_free_override_bytes"] = minimum_free
        remaining_estimate["enforced_required_free_bytes"] = required_free
        remaining_estimate["disk"] = enforce_free_space(output, required_free)
        atomic_write_json(output / "storage_plan.json", remaining_estimate)
        journal.register_files([
            output / "full_matrix_plan.json",
            output / "analysis_only_oracle_plan.json",
            output / "environment.json",
            output / "git_state.json",
            output / "model_freeze_manifest.json",
            output / "model_metadata.json",
            output / "project_config_snapshot.json",
            output / "selection.json",
            output / "selection_scope.json",
            output / "netem_plan.txt",
            output / "resolved_config.json",
            output / "resolved_config.yaml",
            output / "storage_plan.json",
            output / "skipped.json",
        ],
            plan_hash=plan["plan_hash"],
            platform_class=run_environment["platform_class"],
            environment_schema_version=run_environment["environment_schema_version"],
            environment_binding_domain=run_environment["environment_binding_domain"],
            environment_binding_hash=run_environment["environment_binding_hash"],
            project_config_hash=project_snapshot["project_config_hash"],
            security_policy_hash=project_snapshot["security_policy_hash"],
            timeout_s=frozen_timeout_s,
            **manifest_execution_identity,
        )

        if not runnable:
            aggregate = _rebuild_from_attempts(
                output,
                journal,
                plan=plan,
                result_class=applied_result_class,
                expected_tasks=len(cumulative_task_keys),
                analysis_only_count=len(cumulative_analysis_ids),
                skipped=skipped,
                bootstrap_replicates=int(_arg(args, "bootstrap_replicates", 2000)),
                seed=config.seed,
                environment=run_environment,
            )
            return {
                "status": "complete",
                "output": str(output),
                "plan_hash": plan["plan_hash"],
                "selected": len(selected_tasks),
                "transfers": len(aggregate["transfers"]),
                "successful": aggregate["successful"],
                "block_rows": len(aggregate["blocks"]),
                "skipped": len(skipped),
                "analysis_only_planned": len(selected_analysis),
                "cumulative_analysis_only_planned": len(cumulative_analysis_ids),
                "performance_results_created": bool(aggregate["transfers"]),
            }

        certificates = generate_localhost_certificate(certificate_directory)
        source_cache: dict[str, tuple[Path, str]] = {}
        interrupted: BaseException | None = None
        with topology:
            first_profile = profile_catalog[str(runnable[0]["network_profile"])]
            topology.apply_conditions(
                first_profile.segments[0].conditions,
                random_seed=_segment_netem_seed(int(runnable[0]["comparison_seed"]), 0),
            )
            validation = topology.validation()
            atomic_write_text(output / "netem_ping_validation.txt", validation["ping"])
            atomic_write_text(output / "netem_qdisc_validation.txt", validation["qdisc"])
            atomic_write_json(output / "netem_initial_validation.json", validation)
            atomic_write_json(
                output / "namespace_topology.json",
                _namespace_topology_evidence(topology),
            )
            journal.register_files([
                output / "netem_ping_validation.txt",
                output / "netem_qdisc_validation.txt",
                output / "netem_initial_validation.json",
                output / "namespace_topology.json",
            ], **manifest_execution_identity)
            for task in runnable:
                attempt_number, attempt_dir = journal.allocate(task)
                try:
                    source, source_hash = _ensure_source(journal, task, source_cache)
                    transfer, blocks = _execute_task(
                        args,
                        topology=topology,
                        profile=profile_catalog[str(task["network_profile"])],
                        scenario=scenario_index[str(task["scenario_id"])],
                        task=task,
                        attempt_number=attempt_number,
                        attempt_dir=attempt_dir,
                        source=source,
                        source_hash=source_hash,
                        certificates=certificates,
                        platform_metadata=run_environment,
                        ablation_spec=ablation_spec,
                    )
                except BaseException as exc:
                    transfer = _failure_from_exception(
                        args,
                        task,
                        attempt_number=attempt_number,
                        exc=exc,
                        platform_metadata=run_environment,
                        ablation_spec=ablation_spec,
                    )
                    blocks = []
                    if not isinstance(exc, Exception):
                        interrupted = exc
                journal.commit(
                    task,
                    attempt_number=attempt_number,
                    attempt_dir=attempt_dir,
                    transfer=transfer,
                    blocks=blocks,
                )
                if interrupted is not None:
                    break
        atomic_write_json(output / "netem_cleanup.json", topology.cleanup_evidence)
        journal.register_files(
            [output / "netem_cleanup.json"],
            **manifest_execution_identity,
        )
        aggregate = _rebuild_from_attempts(
            output,
            journal,
            plan=plan,
            result_class=applied_result_class,
            expected_tasks=len(cumulative_task_keys),
            analysis_only_count=len(cumulative_analysis_ids),
            skipped=skipped,
            bootstrap_replicates=int(_arg(args, "bootstrap_replicates", 2000)),
            seed=config.seed,
            environment=run_environment,
        )
        if interrupted is not None:
            raise interrupted
        forbidden_credentials = [
            path for path in output.rglob("*")
            if path.is_file() and path.name in {".transfer-key", "localhost-key.pem"}
        ]
        if forbidden_credentials:
            raise RuntimeError("credential material remained in the experiment artifact tree")
        return {
            "status": "complete",
            "output": str(output),
            "plan_hash": plan["plan_hash"],
            "selected": len(selected_tasks),
            "transfers": len(aggregate["transfers"]),
            "successful": aggregate["successful"],
            "block_rows": len(aggregate["blocks"]),
            "scenarios": len(selected_scenarios),
            "skipped": len(skipped),
            "analysis_only_planned": len(selected_analysis),
            "cumulative_analysis_only_planned": len(cumulative_analysis_ids),
            "performance_results_created": True,
        }


def run(args: argparse.Namespace) -> dict[str, object]:
    """Execute with certificate material scoped to this call."""

    with tempfile.TemporaryDirectory(prefix="sacf-netem-cert-") as certificate_directory:
        return _run(args, Path(certificate_directory))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m sacf_rl.experiments.linux_netem_runner")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="create namespaces and execute the matrix")
    parser.add_argument("--topology-prefix", default="sacf")
    parser.add_argument("--profiles", nargs="*")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--only-profile", nargs="+")
    parser.add_argument("--only-transport", nargs="+")
    parser.add_argument("--only-method", nargs="+")
    parser.add_argument("--only-size", nargs="+", type=int)
    parser.add_argument("--only-content", nargs="+")
    parser.add_argument("--only-repetition", nargs="+", type=int)
    parser.add_argument("--ppo-model-dir", type=Path)
    parser.add_argument("--bc-model-path", type=Path)
    parser.add_argument("--candidate-registry-root", type=Path)
    parser.add_argument("--candidate-id")
    parser.add_argument("--candidate-evaluation-authorization-hash")
    parser.add_argument("--ood-detector-path", type=Path)
    parser.add_argument(
        "--auto-rollback-active-candidate",
        action="store_true",
        help="allow Guarded risk triggers to CAS-rollback the selected active candidate",
    )
    parser.add_argument("--timeout-s", type=float, default=300.0)
    parser.add_argument("--minimum-free-gib", type=float, default=0.0)
    parser.add_argument("--qlog-reserve-ratio", type=float)
    parser.add_argument("--structured-bytes-per-block", type=int)
    parser.add_argument("--disk-safety-factor", type=float)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(build_parser().parse_args(argv))
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
