#!/usr/bin/env python3
"""Build a validated offline-RL dataset from immutable matrix attempts."""

from __future__ import annotations

import argparse
from itertools import product
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Iterable, Mapping, Sequence

from sacf_rl.common.hashing import sha256_file
from sacf_rl.experiments.matrix_plan import (
    PLAN_HASH_DOMAIN,
    domain_hash,
    stable_task_key,
)
from sacf_rl.online.buffer import RLTransition
from sacf_rl.online.trajectory_lineage import (
    FORMAL_DYNAMIC_CONTRACT_HASH_DOMAIN,
    FORMAL_EXPORT_HASH_DOMAIN,
    FORMAL_EXPORT_MODE,
    FORMAL_EXPORT_SCHEMA_VERSION,
    FORMAL_METHODS,
    FORMAL_TASK_SET_HASH_DOMAIN,
    SCHEMA_BINDING_FIELDS,
    SOURCE_ARTIFACTS,
    formal_export_manifest_hash,
    normalize_dynamic_exposure_contract,
    validate_formal_export_manifest,
)


def _json(path: Path) -> dict[str, object]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RuntimeError(f"JSON root is not an object: {path}")
    return raw


def _valid_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _verify_file(root: Path, relative: str, entry: Mapping[str, object]) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise RuntimeError(f"manifest path escapes the run root: {relative}") from exc
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"manifest file is missing or unsafe: {relative}")
    expected = entry.get("sha256")
    if not _valid_sha256(expected) or sha256_file(path) != expected:
        raise RuntimeError(f"manifest hash mismatch: {relative}")
    if entry.get("bytes") != path.stat().st_size:
        raise RuntimeError(f"manifest size mismatch: {relative}")
    return path


def _effective_attempt(entries: object) -> dict[str, object] | None:
    if not isinstance(entries, list):
        raise RuntimeError("run manifest attempt history is not a list")
    candidates: list[dict[str, object]] = []
    numbers: set[int] = set()
    for raw in entries:
        if not isinstance(raw, dict) or type(raw.get("attempt_number")) is not int:
            raise RuntimeError("run manifest attempt history entry is malformed")
        number = int(raw["attempt_number"])
        if number < 0 or number in numbers:
            raise RuntimeError("run manifest attempt history has duplicate or invalid numbers")
        numbers.add(number)
        candidates.append(dict(raw))
    completed = [
        entry
        for entry in candidates
        if entry.get("status") == "ok" and entry.get("completed") is True
    ]
    return min(completed, key=lambda row: int(row["attempt_number"])) if completed else None


def _atomic_lines(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            for line in lines:
                stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _validate_plan(plan: Mapping[str, object]) -> list[dict[str, object]]:
    unsigned = dict(plan)
    claimed_hash = unsigned.pop("plan_hash", None)
    if claimed_hash != domain_hash(PLAN_HASH_DOMAIN, unsigned):
        raise RuntimeError("full matrix plan hash is invalid")
    tasks_raw = plan.get("tasks")
    if (
        plan.get("execution_scope") != "linux_three_namespace_netem"
        or plan.get("network_execution") != "linux_netns_veth_tc_netem"
        or not isinstance(tasks_raw, list)
        or plan.get("deployable_transfer_count") != len(tasks_raw)
    ):
        raise RuntimeError("full matrix plan execution identity or task count is invalid")
    project_config_hash = plan.get("project_config_hash")
    security_policy_hash = plan.get("security_policy_hash")
    if not _valid_sha256(project_config_hash) or not _valid_sha256(security_policy_hash):
        raise RuntimeError("full matrix plan project/security bindings are invalid")
    model_bindings = plan.get("model_binding_hashes")
    method_schemas = plan.get("method_state_schema_hashes")
    method_stats = plan.get("method_state_stats_hashes")
    method_authorizations = plan.get("method_authorization_hashes")
    if not all(
        isinstance(value, Mapping)
        for value in (
            model_bindings,
            method_schemas,
            method_stats,
            method_authorizations,
        )
    ):
        raise RuntimeError("full matrix plan method bindings are malformed")
    tasks: list[dict[str, object]] = []
    task_keys: set[str] = set()
    for expected_index, raw in enumerate(tasks_raw):
        if not isinstance(raw, dict):
            raise RuntimeError("full matrix plan task is not an object")
        task = dict(raw)
        if task.get("global_index") != expected_index:
            raise RuntimeError("full matrix plan global indexes are not contiguous")
        task_key = task.get("task_key")
        try:
            expected_task_key = stable_task_key(task)
        except ValueError as exc:
            raise RuntimeError(
                "full matrix plan task identity is invalid or duplicated"
            ) from exc
        if task_key != expected_task_key or task_key in task_keys:
            raise RuntimeError("full matrix plan task identity is invalid or duplicated")
        if (
            task.get("git_commit") != plan.get("git_commit")
            or task.get("config_hash") != plan.get("config_hash")
            or task.get("project_config_hash") != project_config_hash
            or task.get("security_policy_hash") != security_policy_hash
            or task.get("action_schema_hash") != plan.get("action_schema_hash")
            or task.get("timeout_s") != plan.get("timeout_s")
            or task.get("model_binding_hash") != model_bindings.get(task.get("method"))
            or task.get("state_schema_hash") != method_schemas.get(task.get("method"))
            or task.get("state_stats_hash") != method_stats.get(task.get("method"))
            or task.get("candidate_evaluation_authorization_hash")
            != method_authorizations.get(task.get("method"))
        ):
            raise RuntimeError("full matrix plan task differs from global bindings")
        task_keys.add(str(task_key))
        tasks.append(task)
    methods = {str(task.get("method")) for task in tasks}
    if any(set(binding) != methods for binding in (
        model_bindings,
        method_schemas,
        method_stats,
        method_authorizations,
    )):
        raise RuntimeError("full matrix plan method bindings do not cover every task method")
    return tasks


def _resolved_labels(
    value: object,
    *,
    label: str,
    allowed: set[str] | None = None,
) -> list[str]:
    if (
        not isinstance(value, list)
        or not value
        or any(not isinstance(item, str) or not item for item in value)
        or len(value) != len(set(value))
    ):
        raise RuntimeError(f"resolved_config {label} is not a non-empty unique string list")
    normalized = sorted(value)
    if allowed is not None and not set(normalized).issubset(allowed):
        raise RuntimeError(f"resolved_config {label} contains unsupported values")
    return normalized


def _resolved_sizes(value: object, *, label: str) -> list[int]:
    if (
        not isinstance(value, list)
        or not value
        or any(type(item) is not int or item <= 0 for item in value)
        or len(value) != len(set(value))
    ):
        raise RuntimeError(f"resolved_config {label} is not a non-empty unique positive-integer list")
    return sorted(value)


def _resolved_matrix_contract(resolved: Mapping[str, object]) -> dict[str, object]:
    """Derive the exact formal production matrix from the registered snapshot."""

    project_config_hash = resolved.get("project_config_hash")
    security_policy_hash = resolved.get("security_policy_hash")
    if not _valid_sha256(project_config_hash) or not _valid_sha256(security_policy_hash):
        raise RuntimeError("resolved_config project/security bindings are invalid")
    real = resolved.get("real_protocols")
    if not isinstance(real, Mapping):
        raise RuntimeError("resolved_config has no real_protocols matrix")
    if real.get("enabled") is not True or real.get("execution_scope") != "linux_netem":
        raise RuntimeError("resolved_config is not an enabled Linux real-protocol matrix")
    profiles = _resolved_labels(
        resolved.get("linux_netem_profiles"),
        label="linux_netem_profiles",
    )
    configured_profiles = _resolved_labels(
        resolved.get("network_profiles"),
        label="network_profiles",
    )
    if profiles != configured_profiles:
        raise RuntimeError(
            "formal export requires every configured network profile; "
            "linux_netem_profiles is a filtered subset"
        )
    methods = _resolved_labels(real.get("methods"), label="real_protocols.methods")
    configured_methods = _resolved_labels(resolved.get("methods"), label="methods")
    if methods != configured_methods or set(methods) != set(FORMAL_METHODS):
        raise RuntimeError(
            "formal resolved methods must be exactly BC, OfflinePPO, and Shadow"
        )
    transports = _resolved_labels(
        real.get("transports"),
        label="real_protocols.transports",
        allowed={"tls", "quic"},
    )
    if set(transports) != {"tls", "quic"}:
        raise RuntimeError("formal resolved matrix must contain both TLS and QUIC")
    file_sizes_mib = _resolved_sizes(
        real.get("file_sizes_mib"),
        label="real_protocols.file_sizes_mib",
    )
    configured_sizes = _resolved_sizes(
        resolved.get("file_sizes_mib"),
        label="file_sizes_mib",
    )
    if file_sizes_mib != configured_sizes:
        raise RuntimeError("formal real-protocol file sizes differ from the configured matrix")
    data_types = _resolved_labels(
        real.get("data_types"),
        label="real_protocols.data_types",
    )
    configured_data_types = _resolved_labels(
        resolved.get("data_types"),
        label="data_types",
    )
    if data_types != configured_data_types:
        raise RuntimeError("formal real-protocol data types differ from the configured matrix")
    repetitions = resolved.get("repetitions")
    superblock_size = resolved.get("superblock_size")
    if type(repetitions) is not int or repetitions < 1:
        raise RuntimeError("resolved_config repetitions is invalid")
    if type(superblock_size) is not int or superblock_size <= 0:
        raise RuntimeError("resolved_config superblock_size is invalid")
    repetition_ids = list(range(repetitions))
    condition_count = (
        len(profiles)
        * len(transports)
        * len(file_sizes_mib)
        * len(data_types)
        * repetitions
    )
    task_count = condition_count * len(methods)
    transition_count = (
        len(profiles)
        * len(transports)
        * len(data_types)
        * repetitions
        * len(methods)
        * sum(
            math.ceil(size * 1024 * 1024 / superblock_size)
            for size in file_sizes_mib
        )
    )
    return {
        "profiles": profiles,
        "transports": transports,
        "file_sizes_mib": file_sizes_mib,
        "data_types": data_types,
        "methods": methods,
        "repetitions": repetition_ids,
        "superblock_size": superblock_size,
        "condition_count": condition_count,
        "task_count": task_count,
        "transition_count": transition_count,
        "project_config_hash": project_config_hash,
        "security_policy_hash": security_policy_hash,
    }


def _validate_plan_against_resolved(
    plan: Mapping[str, object],
    tasks: Sequence[Mapping[str, object]],
    contract: Mapping[str, object],
) -> None:
    if any(
        resolved_value != plan.get(field)
        for field, resolved_value in (
            ("project_config_hash", contract.get("project_config_hash")),
            ("security_policy_hash", contract.get("security_policy_hash")),
        )
    ):
        raise RuntimeError("resolved-config project/security bindings differ from the plan")
    expected_combinations = set(product(
        contract["profiles"],
        contract["transports"],
        contract["file_sizes_mib"],
        contract["data_types"],
        contract["repetitions"],
        contract["methods"],
    ))
    actual_combinations: set[tuple[object, ...]] = set()
    condition_groups: dict[tuple[object, ...], list[Mapping[str, object]]] = {}
    for task in tasks:
        if (
            not isinstance(task.get("network_profile"), str)
            or not isinstance(task.get("transport"), str)
            or type(task.get("file_size_mib")) is not int
            or not isinstance(task.get("data_type"), str)
            or type(task.get("repetition")) is not int
            or type(task.get("comparison_seed")) is not int
            or int(task["comparison_seed"]) <= 0
            or task.get("domain_label") != "in_domain"
        ):
            raise RuntimeError("formal plan task has an invalid resolved-matrix dimension")
        condition = (
            task["network_profile"],
            task["transport"],
            task["file_size_mib"],
            task["data_type"],
            task["repetition"],
        )
        combination = (*condition, task.get("method"))
        actual_combinations.add(combination)
        condition_groups.setdefault(condition, []).append(task)
    if (
        len(tasks) != contract["task_count"]
        or len(actual_combinations) != len(tasks)
        or actual_combinations != expected_combinations
    ):
        raise RuntimeError(
            "full matrix plan differs from the exact resolved-config Cartesian contract"
        )
    if (
        plan.get("scenario_count") != contract["condition_count"]
        or plan.get("deployable_transfer_count") != contract["task_count"]
    ):
        raise RuntimeError("full matrix plan counts differ from the resolved-config contract")

    method_set = set(contract["methods"])  # type: ignore[arg-type]
    for group in condition_groups.values():
        scenario_ids = {task.get("scenario_id") for task in group}
        condition_hashes = {task.get("condition_hash") for task in group}
        comparison_seeds = {task.get("comparison_seed") for task in group}
        orders = {
            tuple(task.get("method_order", ()))
            if isinstance(task.get("method_order"), list)
            else ()
            for task in group
        }
        if (
            len(group) != len(method_set)
            or {task.get("method") for task in group} != method_set
            or len(scenario_ids) != 1
            or len(condition_hashes) != 1
            or len(comparison_seeds) != 1
            or len(orders) != 1
        ):
            raise RuntimeError("formal plan methods do not share one paired condition identity")
        order = next(iter(orders))
        if len(order) != len(method_set) or set(order) != method_set:
            raise RuntimeError("formal plan method order is not a complete permutation")
        if any(
            task.get("method_order_index") != order.index(str(task.get("method")))
            for task in group
        ):
            raise RuntimeError("formal plan method order indexes are inconsistent")

    analysis = plan.get("analysis_only")
    if (
        not isinstance(analysis, list)
        or plan.get("analysis_only_count") != contract["condition_count"]
        or len(analysis) != contract["condition_count"]
    ):
        raise RuntimeError("formal plan Oracle analysis count differs from the resolved matrix")


def _formal_context(
    root: Path,
    run_manifest: Mapping[str, object],
) -> dict[str, object]:
    files = run_manifest.get("files")
    if not isinstance(files, dict):
        raise RuntimeError("run manifest has no registered root artifacts")
    source_artifacts: dict[str, dict[str, object]] = {}
    paths: dict[str, Path] = {}
    for relative in SOURCE_ARTIFACTS:
        entry = files.get(relative)
        if not isinstance(entry, dict):
            raise RuntimeError(f"run manifest does not register {relative}")
        paths[relative] = _verify_file(root, relative, entry)
        source_artifacts[relative] = {
            "bytes": int(entry["bytes"]),
            "sha256": str(entry["sha256"]),
        }
    plan = _json(paths["full_matrix_plan.json"])
    tasks = _validate_plan(plan)
    scope = _json(paths["selection_scope.json"])
    resolved = _json(paths["resolved_config.json"])
    resolved_contract = _resolved_matrix_contract(resolved)
    _validate_plan_against_resolved(plan, tasks, resolved_contract)
    skipped = json.loads(paths["skipped.json"].read_text(encoding="utf-8"))
    if not isinstance(skipped, list) or skipped:
        raise RuntimeError("formal complete-matrix export requires an empty skipped.json")
    expected_keys = sorted(str(task["task_key"]) for task in tasks)
    selected_keys = scope.get("selected_task_keys")
    if (
        not isinstance(selected_keys, list)
        or scope.get("plan_hash") != plan.get("plan_hash")
        or scope.get("selected_task_count") != len(expected_keys)
        or sorted(selected_keys) != expected_keys
    ):
        raise RuntimeError("selection_scope does not cover the complete registered plan")
    if (
        resolved.get("plan_hash") != plan.get("plan_hash")
        or resolved.get("execution_scope") != "linux_three_namespace_netem"
        or resolved.get("apply_requested") is not True
    ):
        raise RuntimeError("resolved_config is not a real execution of the registered plan")
    if set(str(task.get("method")) for task in tasks) != set(FORMAL_METHODS):
        raise RuntimeError("formal matrix methods must be exactly BC, OfflinePPO, and Shadow")
    task_config_hashes = {task.get("config_hash") for task in tasks}
    if task_config_hashes != {plan.get("config_hash")}:
        raise RuntimeError("formal plan config binding is inconsistent")

    dimensions = {
        "profiles": resolved_contract["profiles"],
        "transports": resolved_contract["transports"],
        "file_sizes_mib": resolved_contract["file_sizes_mib"],
        "data_types": resolved_contract["data_types"],
        "methods": resolved_contract["methods"],
        "repetitions": resolved_contract["repetitions"],
    }
    actual_combinations = {
        (
            str(task["network_profile"]),
            str(task["transport"]),
            int(task["file_size_mib"]),
            str(task["data_type"]),
            int(task["repetition"]),
            str(task["method"]),
        )
        for task in tasks
    }
    expected_combinations = set(product(
        dimensions["profiles"],
        dimensions["transports"],
        dimensions["file_sizes_mib"],
        dimensions["data_types"],
        dimensions["repetitions"],
        dimensions["methods"],
    ))
    if len(actual_combinations) != len(tasks) or actual_combinations != expected_combinations:
        raise RuntimeError("registered plan is not an exact complete Cartesian matrix")

    formal_extension = resolved.get("formal_transition_export")
    if formal_extension is None:
        contract = None
    else:
        if not isinstance(formal_extension, dict) or set(formal_extension) != {
            "dynamic_exposure_contract"
        }:
            raise RuntimeError("resolved formal_transition_export mapping is not canonical")
        try:
            contract = normalize_dynamic_exposure_contract(
                formal_extension.get("dynamic_exposure_contract")
            )
        except ValueError as exc:
            raise RuntimeError(str(exc)) from exc
        if contract is None:
            raise RuntimeError("formal_transition_export omits its dynamic exposure contract")
        for contract_name, dimension_name in (
            ("profiles", "profiles"),
            ("transports", "transports"),
            ("file_sizes_mib", "file_sizes_mib"),
            ("data_types", "data_types"),
            ("methods", "methods"),
        ):
            if not set(contract[contract_name]).issubset(dimensions[dimension_name]):
                raise RuntimeError(
                    f"dynamic exposure contract {contract_name} falls outside the complete plan"
                )
    return {
        "plan": plan,
        "tasks": tasks,
        "task_index": {str(task["task_key"]): task for task in tasks},
        "expected_task_keys": expected_keys,
        "resolved": resolved,
        "source_artifacts": source_artifacts,
        "dimensions": dimensions,
        "expected_transition_count": resolved_contract["transition_count"],
        "contract": contract,
    }


def _parse_segment_set(value: object, *, label: str) -> list[int]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"{label} is not valid JSON") from exc
    if (
        not isinstance(value, list)
        or any(type(item) is not int or item < 0 for item in value)
        or len(value) != len(set(value))
    ):
        raise RuntimeError(f"{label} is not a canonical segment set")
    return sorted(value)


def _observed_segments(blocks: Sequence[Mapping[str, object]]) -> list[int]:
    observed: set[int] = set()
    for block in blocks:
        raw = block.get("netem_segment_overlap")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise RuntimeError("block netem segment overlap is invalid JSON") from exc
        if not isinstance(raw, list) or not raw:
            raise RuntimeError("block netem segment overlap evidence is missing")
        for overlap in raw:
            if (
                not isinstance(overlap, dict)
                or type(overlap.get("segment")) is not int
                or overlap["segment"] < 0
                or type(overlap.get("overlap_ns")) is not int
                or overlap["overlap_ns"] <= 0
            ):
                raise RuntimeError("block netem segment overlap evidence is malformed")
            observed.add(int(overlap["segment"]))
    return sorted(observed)


def _dynamic_exposure(
    attempt_dir: Path,
    files: Mapping[str, object],
    transfer: Mapping[str, object],
    blocks: Sequence[Mapping[str, object]],
    contract: Mapping[str, object],
) -> dict[str, object]:
    command_entry = files.get("netem_commands.json")
    schedule_entry = files.get("netem_schedule.json")
    if not isinstance(command_entry, dict) or not isinstance(schedule_entry, dict):
        raise RuntimeError("dynamic exposure lacks bound netem command/schedule evidence")
    commands = json.loads(
        _verify_file(attempt_dir, "netem_commands.json", command_entry).read_text(encoding="utf-8")
    )
    schedule = json.loads(
        _verify_file(attempt_dir, "netem_schedule.json", schedule_entry).read_text(encoding="utf-8")
    )
    if not isinstance(commands, list) or not isinstance(schedule, list):
        raise RuntimeError("dynamic exposure command/schedule evidence is malformed")
    command_segments = _parse_segment_set(
        [entry.get("segment") for entry in commands if isinstance(entry, dict)],
        label="netem command segments",
    )
    schedule_segments = _parse_segment_set(
        [entry.get("segment") for entry in schedule if isinstance(entry, dict)],
        label="netem schedule segments",
    )
    observed_segments = _observed_segments(blocks)
    expected_segments = _parse_segment_set(
        transfer.get("netem_segment_indices_expected"),
        label="transfer expected segments",
    )
    applied_segments = _parse_segment_set(
        transfer.get("netem_segment_indices_applied"),
        label="transfer applied segments",
    )
    claimed_observed = _parse_segment_set(
        transfer.get("netem_segment_indices_observed"),
        label="transfer observed segments",
    )
    if expected_segments != command_segments or applied_segments != schedule_segments:
        raise RuntimeError("transfer segment summary differs from bound netem evidence")
    if claimed_observed != observed_segments:
        raise RuntimeError("transfer observed segments differ from bound block evidence")
    if contract["require_exact_segment_sets"] is True and not (
        expected_segments == applied_segments == observed_segments
    ):
        raise RuntimeError("dynamic profile was not exposed to every exact planned segment")
    exposure_complete = transfer.get("profile_exposure_complete") is True
    if contract["require_profile_exposure_complete"] is True and (
        not exposure_complete or transfer.get("dynamic_claim_eligible") is not True
    ):
        raise RuntimeError("dynamic profile exposure is not claim-eligible")
    return {
        "netem_segment_indices_expected": expected_segments,
        "netem_segment_indices_applied": applied_segments,
        "netem_segment_indices_observed": observed_segments,
        "profile_exposure_complete": exposure_complete,
    }


def _task_matches_dynamic_contract(
    task: Mapping[str, object],
    contract: Mapping[str, object],
) -> bool:
    return bool(
        task.get("network_profile") in contract["profiles"]
        and task.get("transport") in contract["transports"]
        and task.get("file_size_mib") in contract["file_sizes_mib"]
        and task.get("data_type") in contract["data_types"]
        and task.get("method") in contract["methods"]
    )


def _validate_transition_episode(
    records: Sequence[RLTransition],
    *,
    task: Mapping[str, object],
    transfer: Mapping[str, object],
    resolved: Mapping[str, object] | None,
) -> None:
    if not records:
        raise RuntimeError("selected attempt contains no transitions")
    if [record.transition_id for record in records] != list(range(len(records))):
        raise RuntimeError("attempt transition IDs are not contiguous from zero")
    episode_ids = {record.episode_id for record in records}
    if len(episode_ids) != 1:
        raise RuntimeError("attempt transitions do not share one episode identity")
    transfer_id = transfer.get("transfer_id")
    if transfer_id is not None and episode_ids != {str(transfer_id)}:
        raise RuntimeError("attempt transition episode differs from the transfer identity")
    for index, record in enumerate(records):
        terminal = index == len(records) - 1
        if record.terminated is not terminal or record.truncated:
            raise RuntimeError("attempt terminal flags do not end in one successful terminal transition")
        if index + 1 < len(records):
            successor = records[index + 1]
            if (
                record.next_observation != successor.observation
                or record.next_action_mask != successor.action_mask
                or successor.timestamp_s < record.timestamp_s
            ):
                raise RuntimeError("attempt transition state chain is discontinuous")
    if resolved is not None:
        superblock = resolved.get("superblock_size")
        if type(superblock) is not int or superblock <= 0:
            raise RuntimeError("resolved_config superblock_size is invalid")
        expected = math.ceil(int(task["file_size_mib"]) * 1024 * 1024 / superblock)
        if len(records) != expected:
            raise RuntimeError("attempt transition count differs from the planned superblock count")
        for field in ("blocks", "dynamic_policy_decisions", "receiver_confirmed_blocks"):
            if transfer.get(field) != expected:
                raise RuntimeError(f"transfer {field} differs from the transition count")


def export_dataset(
    run_root: Path,
    output: Path,
    *,
    methods: set[str] | None = None,
    require_complete_matrix: bool = False,
) -> dict[str, object]:
    root = run_root.resolve()
    manifest_path = root / "manifest.json"
    manifest = _json(manifest_path)
    if manifest.get("execution_scope") != "linux_three_namespace_netem":
        raise RuntimeError("training transitions must come from the real three-namespace runner")
    if manifest.get("network_execution") != "linux_netns_veth_tc_netem":
        raise RuntimeError("run manifest network execution is not controlled netem")
    attempts = manifest.get("attempts")
    if not isinstance(attempts, dict) or not attempts:
        raise RuntimeError("run manifest lacks published immutable attempt history")
    if require_complete_matrix and methods is not None and methods != set(FORMAL_METHODS):
        raise RuntimeError("formal export method filter must be BC OfflinePPO Shadow")
    context = _formal_context(root, manifest) if require_complete_matrix else None

    serialized: list[tuple[int, int, str]] = []
    all_records: list[tuple[int, RLTransition]] = []
    selected_attempts: list[dict[str, object]] = []
    identities: set[tuple[str, int]] = set()
    schema_bindings: set[tuple[str, str, str, str]] = set()
    selected_methods: set[str] = set()
    selected_profiles: set[str] = set()
    dynamic_count = 0
    expected_task_index = {} if context is None else context["task_index"]
    if not isinstance(expected_task_index, dict):
        raise RuntimeError("formal task index is malformed")
    for task_key, entries in attempts.items():
        if require_complete_matrix and task_key not in expected_task_index:
            raise RuntimeError("run attempt history contains a task outside the complete plan")
        attempt_index = _effective_attempt(entries)
        if attempt_index is None:
            if require_complete_matrix:
                raise RuntimeError(f"expected task has no successful effective attempt: {task_key}")
            continue
        attempt_path = (root / str(attempt_index["attempt_path"])).resolve()
        try:
            attempt_path.relative_to(root)
        except ValueError as exc:
            raise RuntimeError("attempt path escapes the run root") from exc
        attempt_manifest_path = (root / str(attempt_index["attempt_manifest_path"])).resolve()
        try:
            attempt_manifest_path.relative_to(root)
        except ValueError as exc:
            raise RuntimeError("attempt manifest path escapes the run root") from exc
        if (
            not attempt_manifest_path.is_file()
            or attempt_manifest_path.is_symlink()
            or sha256_file(attempt_manifest_path) != attempt_index.get("attempt_manifest_sha256")
        ):
            raise RuntimeError(f"attempt manifest hash mismatch: {attempt_manifest_path}")
        attempt_manifest = _json(attempt_manifest_path)
        files = attempt_manifest.get("files")
        if not isinstance(files, dict) or not isinstance(files.get("attempt.json"), dict):
            raise RuntimeError(f"attempt manifest has no bound attempt.json: {attempt_manifest_path}")
        bound_attempt_path = _verify_file(
            attempt_manifest_path.parent,
            "attempt.json",
            dict(files["attempt.json"]),
        )
        if bound_attempt_path != attempt_path:
            raise RuntimeError("run and attempt manifests refer to different attempt records")
        attempt = _json(attempt_path)
        claimed_record_hash = attempt.get("record_hash")
        attempt_payload = dict(attempt)
        attempt_payload.pop("record_hash", None)
        if (
            claimed_record_hash != attempt_index.get("record_hash")
            or claimed_record_hash != domain_hash("sacf-linux-netem-attempt-v1", attempt_payload)
        ):
            raise RuntimeError(f"attempt record hash mismatch: {attempt_path}")
        task = attempt.get("task")
        transfer = attempt.get("transfer")
        blocks_raw = attempt.get("blocks")
        if not isinstance(task, dict) or not isinstance(transfer, dict) or not isinstance(blocks_raw, list):
            raise RuntimeError(f"attempt lacks task/transfer/blocks evidence: {attempt_path}")
        blocks = [dict(row) for row in blocks_raw if isinstance(row, dict)]
        if len(blocks) != len(blocks_raw):
            raise RuntimeError(f"attempt block evidence is malformed: {attempt_path}")
        if str(task.get("task_key")) != task_key:
            raise RuntimeError(f"attempt task key mismatch: {attempt_path}")
        if require_complete_matrix and task != expected_task_index[task_key]:
            raise RuntimeError("effective attempt task differs from the registered complete plan")
        if task.get("domain_label") != "in_domain":
            raise RuntimeError("offline training export refuses non-training domain attempts")
        method = str(task.get("method"))
        if methods is not None and method not in methods:
            if require_complete_matrix:
                raise RuntimeError("formal export cannot filter a complete-plan task")
            continue
        source_hash = transfer.get("source_sha256")
        destination_hash = transfer.get("destination_sha256")
        if (
            transfer.get("status") != "ok"
            or transfer.get("completed") is not True
            or transfer.get("hash_match") is not True
            or not _valid_sha256(source_hash)
            or destination_hash != source_hash
            or transfer.get("execution_scope") != "linux_three_namespace_netem"
            or transfer.get("network_execution") != "linux_netns_veth_tc_netem"
            or transfer.get("measurement_class") != "controlled_emulation"
            or transfer.get("result_class")
            not in {
                "wsl2_netns_netem_real_protocol",
                "native_linux_netns_netem_real_protocol",
            }
            or transfer.get("key_mode") != "secure_random"
            or transfer.get("predictable_test_key") is not False
            or transfer.get("security_claim_eligible") is not True
            or transfer.get("security_evidence_complete") is not True
            or transfer.get("security_violations") != 0
            or transfer.get("illegal_actions") != 0
            or transfer.get("hash_failures") != 0
            or transfer.get("authentication_failures") != 0
        ):
            raise RuntimeError(f"selected training attempt is not a clean completed transfer: {attempt_path}")

        attempt_dir = attempt_path.parent
        if not isinstance(files.get("transitions.jsonl"), dict):
            raise RuntimeError(f"attempt has no bound transitions.jsonl: {attempt_manifest_path}")
        transitions_path = _verify_file(
            attempt_dir,
            "transitions.jsonl",
            dict(files["transitions.jsonl"]),
        )
        transition_records: list[RLTransition] = []
        for line_number, line in enumerate(
            transitions_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("transition is not an object")
                transition = RLTransition.from_dict(raw)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"invalid transition {transitions_path}:{line_number}"
                ) from exc
            if (
                transition.scenario_id != str(task.get("scenario_id"))
                or transition.network_profile != str(task.get("network_profile"))
                or transition.seed != int(task.get("comparison_seed"))
            ):
                raise RuntimeError(f"transition/task identity mismatch: {transitions_path}:{line_number}")
            identity = (transition.episode_id, transition.transition_id)
            if identity in identities:
                raise RuntimeError(f"duplicate transition identity: {identity}")
            identities.add(identity)
            binding = tuple(
                str(getattr(transition, name)) for name in SCHEMA_BINDING_FIELDS
            )
            schema_bindings.add(binding)  # type: ignore[arg-type]
            if require_complete_matrix and (
                transition.action_schema_hash != task.get("action_schema_hash")
                or transition.state_schema_hash != task.get("state_schema_hash")
                or transition.state_stats_hash != task.get("state_stats_hash")
                or transition.reward_schema_hash != transfer.get("reward_schema_hash")
            ):
                raise RuntimeError("formal transition schema binding differs from task/transfer evidence")
            canonical = json.dumps(
                transition.to_dict(),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ) + "\n"
            serialized.append(
                (int(task.get("global_index")), transition.transition_id, canonical)
            )
            all_records.append((int(task.get("global_index")), transition))
            transition_records.append(transition)
        resolved = None if context is None else context["resolved"]
        if resolved is not None and not isinstance(resolved, Mapping):
            raise RuntimeError("formal resolved config is malformed")
        if require_complete_matrix:
            _validate_transition_episode(
                transition_records,
                task=task,
                transfer=transfer,
                resolved=resolved,
            )
        elif not transition_records:
            raise RuntimeError(f"selected attempt contains no transitions: {transitions_path}")
        if require_complete_matrix and len(blocks) != len(transition_records):
            raise RuntimeError("attempt block evidence count differs from transition count")

        exposure = {
            "netem_segment_indices_expected": _parse_segment_set(
                transfer.get("netem_segment_indices_expected", []),
                label="transfer expected segments",
            ),
            "netem_segment_indices_applied": _parse_segment_set(
                transfer.get("netem_segment_indices_applied", []),
                label="transfer applied segments",
            ),
            "netem_segment_indices_observed": _parse_segment_set(
                transfer.get("netem_segment_indices_observed", []),
                label="transfer observed segments",
            ),
            "profile_exposure_complete": transfer.get("profile_exposure_complete") is True,
        }
        contract = None if context is None else context["contract"]
        if isinstance(contract, dict) and _task_matches_dynamic_contract(task, contract):
            exposure = _dynamic_exposure(attempt_dir, files, transfer, blocks, contract)
            dynamic_count += 1
        selected_methods.add(method)
        selected_profiles.add(str(task.get("network_profile")))
        selected_attempts.append(
            {
                "task_key": task_key,
                "global_index": int(task["global_index"]),
                "attempt_number": int(attempt_index["attempt_number"]),
                "attempt_manifest_sha256": attempt_index["attempt_manifest_sha256"],
                "transitions_sha256": sha256_file(transitions_path),
                "method": method,
                "transport": str(task["transport"]),
                "network_profile": str(task["network_profile"]),
                "file_size_mib": int(task["file_size_mib"]),
                "data_type": str(task["data_type"]),
                "repetition": int(task["repetition"]),
                "comparison_seed": int(task["comparison_seed"]),
                "episode_id": transition_records[0].episode_id,
                "transition_count": len(transition_records),
                **exposure,
            }
        )

    if len(serialized) < 2:
        raise RuntimeError("offline training export requires at least two validated transitions")
    if len(schema_bindings) != 1:
        raise RuntimeError("selected transitions do not share one frozen schema/statistics binding")
    if require_complete_matrix:
        expected_keys = context["expected_task_keys"]  # type: ignore[index]
        if sorted(row["task_key"] for row in selected_attempts) != expected_keys:
            raise RuntimeError("formal export lacks an effective successful attempt for every planned task")
        if set(attempts) != set(expected_keys):
            raise RuntimeError("formal run manifest attempt coverage differs from the exact plan")
        if len(serialized) != context["expected_transition_count"]:  # type: ignore[index]
            raise RuntimeError(
                "formal transition count differs from the exact resolved-config contract"
            )
    serialized.sort(key=lambda row: (row[0], row[1]))
    all_records.sort(key=lambda row: (row[0], row[1].transition_id))
    _atomic_lines(output, (row[2] for row in serialized))
    dataset_hash = sha256_file(output)
    run_manifest_hash = sha256_file(manifest_path)
    binding = next(iter(schema_bindings))
    manifest_output = output.with_suffix(output.suffix + ".manifest.json")
    if require_complete_matrix:
        dimensions = context["dimensions"]  # type: ignore[index]
        contract = context["contract"]  # type: ignore[index]
        expected_keys = context["expected_task_keys"]  # type: ignore[index]
        plan = context["plan"]  # type: ignore[index]
        if not isinstance(dimensions, Mapping) or not isinstance(plan, Mapping):
            raise RuntimeError("formal context is malformed")
        result: dict[str, object] = {
            "schema_version": FORMAL_EXPORT_SCHEMA_VERSION,
            "export_mode": FORMAL_EXPORT_MODE,
            "formal_export": True,
            "manifest_hash_domain": FORMAL_EXPORT_HASH_DOMAIN,
            "source_run_root": str(root),
            "source_run_manifest_sha256": run_manifest_hash,
            "source_artifacts": context["source_artifacts"],
            "plan_hash": plan["plan_hash"],
            "config_hash": plan["config_hash"],
            "dataset_sha256": dataset_hash,
            "record_count": len(serialized),
            "attempt_count": len(selected_attempts),
            "expected_task_count": len(expected_keys),
            "expected_task_keys": expected_keys,
            "expected_task_keys_hash": domain_hash(FORMAL_TASK_SET_HASH_DOMAIN, expected_keys),
            "methods": list(FORMAL_METHODS),
            "network_profiles": dimensions["profiles"],
            "transports": dimensions["transports"],
            "file_sizes_mib": dimensions["file_sizes_mib"],
            "data_types": dimensions["data_types"],
            "repetitions": dimensions["repetitions"],
            "bindings": dict(zip(SCHEMA_BINDING_FIELDS, binding, strict=True)),
            "dynamic_exposure_contract": contract,
            "dynamic_exposure_contract_hash": (
                None
                if contract is None
                else domain_hash(FORMAL_DYNAMIC_CONTRACT_HASH_DOMAIN, contract)
            ),
            "dynamic_exposure_task_count": dynamic_count,
            "attempts": sorted(selected_attempts, key=lambda row: int(row["global_index"])),
            "skipped_count": 0,
        }
        result["manifest_hash"] = formal_export_manifest_hash(result)
        validate_formal_export_manifest(
            result,
            dataset_path=output,
            records=[record for _, record in all_records],
        )
    else:
        result = {
            "schema_version": 1,
            "source_run_root": str(root),
            "source_run_manifest_sha256": run_manifest_hash,
            "output": str(output.resolve()),
            "dataset_sha256": dataset_hash,
            "record_count": len(serialized),
            "attempt_count": len(selected_attempts),
            "methods": sorted(selected_methods),
            "network_profiles": sorted(selected_profiles),
            "action_schema_hash": binding[0],
            "state_schema_hash": binding[1],
            "state_stats_hash": binding[2],
            "reward_schema_hash": binding[3],
            "attempts": [
                {
                    "task_key": row["task_key"],
                    "attempt_number": row["attempt_number"],
                    "attempt_manifest_sha256": row["attempt_manifest_sha256"],
                    "method": row["method"],
                    "network_profile": row["network_profile"],
                    "transition_count": row["transition_count"],
                }
                for row in selected_attempts
            ],
        }
        result["manifest_hash"] = domain_hash("sacf-offline-transition-export-v1", result)
    _atomic_lines(
        manifest_output,
        (json.dumps(result, indent=2, sort_keys=True) + "\n",),
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export schema-consistent reward-bearing transitions from effective real attempts"
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+")
    parser.add_argument(
        "--require-complete-matrix",
        action="store_true",
        help="fail unless the registered BC/OfflinePPO/Shadow matrix and dynamic exposure are complete",
    )
    args = parser.parse_args()
    result = export_dataset(
        args.run_root,
        args.output,
        methods=None if args.methods is None else set(args.methods),
        require_complete_matrix=bool(args.require_complete_matrix),
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
