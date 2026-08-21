"""Paired, protocol-stratified statistics for ablation campaigns."""

from __future__ import annotations

import csv
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Iterable, Mapping, Sequence
import uuid

import numpy as np
import yaml

from sacf_rl.ablations.spec import AblationSpec, REFERENCE_VARIANT
from sacf_rl.ablations.surrogate_only import (
    COUNTERFACTUAL_RESULT_CLASS,
    PROJECT_CONFIG_HASH_DOMAIN,
    REAL_SECURITY_STATUS,
    SOURCE_SECURITY_POLICY_HASH_DOMAIN,
    SURROGATE_SECURITY_POLICY_HASH_DOMAIN,
)
from sacf_rl.common.config import load_project_config
from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.provenance import atomic_write_json
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.data_plane.models import TransportSecurityProfile
from sacf_rl.experiments.matrix_plan import (
    PLAN_HASH_DOMAIN,
    domain_hash as matrix_domain_hash,
)
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH
from sacf_rl.security import SecurityPolicy


PAIR_FIELDS = (
    "network_profile", "transport", "file_size_mib", "data_type",
    "repetition", "comparison_seed",
)
ORDERING_HASH_DOMAIN = "sacf-ablation-condition-balanced-order-v1"
INVOCATION_HASH_DOMAIN = "sacf-ablation-real-invocation-v1"
MASK_TRACE_HASH_DOMAIN = "sacf-ablation-action-mask-trace-v1"
PAIR_HASH_DOMAIN = "sacf-ablation-reference-pair-v1"
NO_SAFETY_PLAN_HASH_DOMAIN = "sacf-no-safety-mask-surrogate-plan-v2"
NO_SAFETY_EXECUTION_CLASS = "surrogate_test_only"
NO_SAFETY_TRANSPORT_DIMENSION = "surrogate_target_conditioning_only"
NO_SAFETY_PROJECTION_CLASS = "application_policy_projection_no_real_transport"
NO_SAFETY_TRANSPORT_EVIDENCE = "none_surrogate_no_real_channel"
VALIDATION_MODES = frozenset({"complete_campaign", "unit_incomplete"})


def _domain_hash(domain: str, value: object) -> str:
    return hashlib.sha256(
        domain.encode("ascii") + b"\x00" + json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _schedule_condition_key(
    row: Mapping[str, object],
) -> tuple[str, str, str, str, str]:
    return (
        str(row.get("network_profile", "")),
        str(row.get("transport", "")),
        str(row.get("file_size_mib", "")),
        str(row.get("data_type", "")),
        str(row.get("repetition", "")),
    )


def _load_balanced_schedule(
    root: Path,
    specs: Sequence[AblationSpec],
) -> tuple[
    dict[str, object] | None,
    dict[tuple[str, str, str, str, str], dict[str, object]],
]:
    path = root / "real_execution_schedule.json"
    if not path.is_file():
        return None, {}
    schedule = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(schedule, dict) or schedule.get("schema_version") != 1:
        raise ValueError("real ablation schedule has an unsupported schema")
    unsigned = dict(schedule)
    supplied_hash = unsigned.pop("schedule_hash", None)
    if supplied_hash != _domain_hash(ORDERING_HASH_DOMAIN, unsigned):
        raise ValueError("real ablation schedule hash mismatch")
    expected = {
        spec.variant: spec.canonical_hash
        for spec in specs
        if spec.execution_class == "linux_real_deployable"
    }
    index: dict[tuple[str, str, str, str, str], dict[str, object]] = {}
    for condition in schedule.get("conditions", []):
        if not isinstance(condition, dict):
            raise ValueError("real ablation schedule condition is not an object")
        if (
            condition.get("execution_unit") != "single_repetition"
            or not isinstance(condition.get("repetition"), int)
            or int(condition["repetition"]) < 0
        ):
            raise ValueError("real ablation schedule must use explicit single-repetition units")
        order = condition.get("variant_order")
        if not isinstance(order, list):
            raise ValueError("real ablation schedule omitted its variant order")
        observed = {
            str(entry.get("variant")): str(entry.get("ablation_spec_hash"))
            for entry in order
            if isinstance(entry, dict)
        }
        if observed != expected or condition.get("variant_order_hash") != _domain_hash(
            ORDERING_HASH_DOMAIN, order
        ):
            raise ValueError("real ablation schedule variant/spec binding mismatch")
        key = _schedule_condition_key(condition)
        if key in index:
            raise ValueError("real ablation schedule repeats a condition")
        index[key] = condition
    if len(index) != schedule.get("condition_count"):
        raise ValueError("real ablation schedule condition count mismatch")
    return schedule, index


def _schedule_additions(
    row: Mapping[str, object],
    spec: AblationSpec,
    schedule: Mapping[str, object] | None,
    schedule_index: Mapping[
        tuple[str, str, str, str, str], Mapping[str, object]
    ],
) -> dict[str, object]:
    if schedule is None:
        return {}
    condition = schedule_index.get(_schedule_condition_key(row))
    if condition is None:
        raise ValueError(f"{spec.variant} row is absent from the frozen execution schedule")
    entries = [
        entry for entry in condition["variant_order"]  # type: ignore[index]
        if isinstance(entry, dict) and entry.get("variant") == spec.variant
    ]
    if len(entries) != 1 or entries[0].get("ablation_spec_hash") != spec.canonical_hash:
        raise ValueError(f"{spec.variant} row conflicts with the scheduled variant/spec binding")
    return {
        "real_execution_schedule_hash": schedule["schedule_hash"],
        "execution_condition_id": condition["condition_id"],
        "variant_order_hash": condition["variant_order_hash"],
        "variant_execution_position": entries[0]["position"],
    }


def _validate_execution_journal(
    root: Path,
    schedule: Mapping[str, object],
    *,
    require_complete_pass: bool,
) -> dict[str, object] | None:
    path = root / "real_execution_journal.json"
    if not path.is_file():
        if require_complete_pass:
            raise ValueError("completed ablation campaign omitted its actual-order journal")
        return None
    journal = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(journal, dict)
        or journal.get("schema_version") != 1
        or journal.get("schedule_hash") != schedule["schedule_hash"]
    ):
        raise ValueError("real execution journal belongs to another balanced schedule")
    events = journal.get("events")
    if not isinstance(events, list) or not all(isinstance(event, dict) for event in events):
        raise ValueError("real execution journal events are malformed")
    expected: dict[int, dict[str, object]] = {}
    variant_count = int(schedule["variant_count"])
    for condition in schedule["conditions"]:  # type: ignore[index]
        for entry in condition["variant_order"]:
            ordinal = int(condition["condition_ordinal"]) * variant_count + int(entry["position"])
            expected[ordinal] = {
                "schedule_hash": schedule["schedule_hash"],
                "condition_id": condition["condition_id"],
                "condition_ordinal": condition["condition_ordinal"],
                "network_profile": condition["network_profile"],
                "transport": condition["transport"],
                "file_size_mib": condition["file_size_mib"],
                "data_type": condition["data_type"],
                "repetition": condition["repetition"],
                "variant_position": entry["position"],
                "scheduled_invocation_ordinal": ordinal,
                "variant_order_hash": condition["variant_order_hash"],
                "variant": entry["variant"],
                "ablation_spec_hash": entry["ablation_spec_hash"],
            }
    conditions = schedule["conditions"]  # type: ignore[index]
    if (
        len(expected) != len(conditions) * variant_count
        or set(expected) != set(range(len(expected)))
    ):
        raise ValueError("real ablation schedule invocation ordinals are not contiguous")

    def validate_event(
        event: Mapping[str, object],
        ordinal: int,
        phase: str,
    ) -> None:
        if event.get("phase") != phase:
            raise ValueError(
                "actual ablation invocation order is not a completed prefix with one pending start"
            )
        if any(event.get(field) != value for field, value in expected[ordinal].items()):
            raise ValueError("actual ablation invocation order differs from the frozen schedule")
        if event.get("invocation_key") != _domain_hash(
            INVOCATION_HASH_DOMAIN, expected[ordinal]
        ):
            raise ValueError("actual ablation invocation key hash mismatch")
        attempt_number = event.get("attempt_number")
        if (
            not isinstance(attempt_number, int)
            or isinstance(attempt_number, bool)
            or attempt_number != 1
        ):
            raise ValueError(
                "balanced ablation retry evidence requires a distinct campaign root"
            )

    completed = 0
    event_index = 0
    pending = False
    while event_index < len(events):
        if completed >= len(expected):
            raise ValueError("actual ablation journal contains a duplicate or extra pass")
        started = events[event_index]
        validate_event(started, completed, "started")
        if event_index + 1 == len(events):
            pending = True
            break
        terminal = events[event_index + 1]
        terminal_phase = terminal.get("phase")
        if terminal_phase not in {"completed", "failed"}:
            raise ValueError("actual ablation journal has conflicting pending invocations")
        validate_event(terminal, completed, str(terminal_phase))
        if terminal.get("attempt_number") != started.get("attempt_number"):
            raise ValueError("actual ablation journal attempt binding mismatch")
        if terminal_phase == "failed":
            raise ValueError(
                "actual ablation journal has a parent failed terminal; use a new campaign root"
            )
        if terminal.get("child_status") != "complete":
            raise ValueError(
                "actual ablation completed terminal lacks a complete child invocation"
            )
        completed += 1
        event_index += 2
    complete = completed == len(expected) and not pending
    if require_complete_pass and not complete:
        raise ValueError("completed ablation campaign has no complete balanced-order pass")
    return {
        "path": path.name,
        "sha256": sha256_file(path),
        "events": len(events),
        "started_invocations": completed + int(pending),
        "completed_invocations": completed,
        "passes": int(bool(events)),
        "last_pass_complete": complete,
    }


def _read_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _atomic_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    temporary = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _pair_key(row: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(str(row.get(name, "")) for name in PAIR_FIELDS)


def _ok(row: Mapping[str, object]) -> bool:
    return str(row.get("status", "")).lower() == "ok" and str(
        row.get("completed", "")
    ).lower() in {"true", "1"}


def _number(row: Mapping[str, object], field: str) -> float | None:
    try:
        value = float(str(row.get(field, "")))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _bootstrap_mean_ci(values: Sequence[float], *, seed: int, replicates: int) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    array = np.asarray(values, dtype=np.float64)
    if len(array) == 1:
        value = float(array[0])
        return value, value
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(replicates, len(array)))
    samples = array[indices].mean(axis=1)
    low, high = np.quantile(samples, (0.025, 0.975))
    return float(low), float(high)


def _stable_seed(seed: int, variant: str, transport: str) -> int:
    digest = hashlib.sha256(f"{seed}\0{variant}\0{transport}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _read_json_object(path: Path, *, artifact: str) -> dict[str, object]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{artifact} is unreadable or invalid JSON: {path}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{artifact} root is not an object: {path}")
    return raw


def _validate_registered_child_file(
    run_root: Path,
    manifest: Mapping[str, object],
    name: str,
) -> None:
    path = run_root / name
    files = manifest.get("files")
    registration = files.get(name) if isinstance(files, dict) else None
    if not path.is_file() or not isinstance(registration, dict):
        raise ValueError(f"child manifest omitted registered {name}: {run_root}")
    if (
        registration.get("sha256") != sha256_file(path)
        or registration.get("bytes") != path.stat().st_size
    ):
        raise ValueError(f"child manifest {name} registration hash/size mismatch: {run_root}")


def _validate_child_run_binding(
    campaign_root: Path,
    run_root: Path,
    spec: AblationSpec,
    *,
    execution_commit: str,
    require_present: bool,
    frozen_contract: Mapping[str, object] | None,
) -> dict[str, dict[str, object]] | None:
    """Validate one child inventory, immutable plan, and task index."""

    derived = campaign_root / "derived_configs" / f"{_slug(spec.variant)}.yaml"
    plan_path = run_root / "full_matrix_plan.json"
    manifest_path = run_root / "manifest.json"
    transfer_path = run_root / "per_transfer.csv"
    block_path = run_root / "per_block.csv"
    evidence_paths = (plan_path, manifest_path, transfer_path, block_path)
    if not any(path.exists() for path in evidence_paths):
        if require_present:
            raise ValueError(f"completed campaign omitted {spec.variant} child run")
        return None
    if not derived.is_file():
        raise ValueError(f"{spec.variant} evidence exists without its derived config")
    for path in evidence_paths:
        if not path.is_file():
            raise ValueError(f"{spec.variant} child evidence is incomplete: missing {path.name}")

    raw_config = yaml.safe_load(derived.read_text(encoding="utf-8"))
    if not isinstance(raw_config, dict) or raw_config.get("ablation_binding") != spec.to_dict():
        raise ValueError(f"{spec.variant} child run is not bound to its canonical AblationSpec")

    plan = _read_json_object(plan_path, artifact=f"{spec.variant} full matrix plan")
    claimed_plan_hash = plan.get("plan_hash")
    unsigned_plan = dict(plan)
    unsigned_plan.pop("plan_hash", None)
    if (
        not _is_sha256(claimed_plan_hash)
        or claimed_plan_hash != matrix_domain_hash(PLAN_HASH_DOMAIN, unsigned_plan)
    ):
        raise ValueError(f"{spec.variant} matrix plan hash mismatch")
    config_hash = sha256_file(derived)
    if (
        plan.get("config_hash") != config_hash
        or plan.get("git_commit") != execution_commit
    ):
        raise ValueError(f"{spec.variant} matrix plan lost its config/commit binding")
    current_action_hash = ActionCodec().schema_hash
    current_state_hash = StateBuilder().schema_hash
    if (
        plan.get("action_schema_hash") != current_action_hash
        or plan.get("state_schema_hash") != current_state_hash
        or not _is_sha256(plan.get("state_stats_hash"))
    ):
        raise ValueError(f"{spec.variant} matrix plan is not bound to the current schemas")
    model_bindings = plan.get("model_binding_hashes")
    method_schemas = plan.get("method_state_schema_hashes")
    method_stats = plan.get("method_state_stats_hashes")
    if (
        not isinstance(model_bindings, dict)
        or set(model_bindings) != {spec.runtime_method}
        or not _is_sha256(model_bindings.get(spec.runtime_method))
        or method_schemas != {spec.runtime_method: current_state_hash}
        or not isinstance(method_stats, dict)
        or set(method_stats) != {spec.runtime_method}
        or not _is_sha256(method_stats.get(spec.runtime_method))
    ):
        raise ValueError(f"{spec.variant} matrix plan method/model bindings are invalid")

    tasks_raw = plan.get("tasks")
    if not isinstance(tasks_raw, list) or not all(isinstance(task, dict) for task in tasks_raw):
        raise ValueError(f"{spec.variant} matrix plan tasks are malformed")
    task_index: dict[str, dict[str, object]] = {}
    for raw_task in tasks_raw:
        task = dict(raw_task)
        task_key = task.get("task_key")
        if not _is_sha256(task_key) or task_key in task_index:
            raise ValueError(f"{spec.variant} matrix plan task identities are invalid")
        if (
            task.get("git_commit") != execution_commit
            or task.get("config_hash") != config_hash
            or task.get("method") != spec.runtime_method
            or task.get("model_binding_hash") != model_bindings[spec.runtime_method]
            or task.get("action_schema_hash") != current_action_hash
            or task.get("state_schema_hash") != current_state_hash
            or task.get("state_stats_hash") != method_stats[spec.runtime_method]
        ):
            raise ValueError(
                f"{spec.variant} matrix plan task lost its schema/model/commit binding"
            )
        task_index[str(task_key)] = task
    if plan.get("deployable_transfer_count") != len(task_index):
        raise ValueError(f"{spec.variant} matrix plan task count mismatch")

    manifest = _read_json_object(manifest_path, artifact=f"{spec.variant} child manifest")
    if manifest.get("schema_version") != 1 or manifest.get("plan_hash") != claimed_plan_hash:
        raise ValueError(f"{spec.variant} child manifest lost its matrix-plan binding")
    registered = ["per_transfer.csv", "per_block.csv", "full_matrix_plan.json"]
    if frozen_contract is not None:
        registered.extend(["model_metadata.json", "model_freeze_manifest.json"])
    for name in registered:
        _validate_registered_child_file(run_root, manifest, name)
    if frozen_contract is not None:
        model_metadata = _read_json_object(
            run_root / "model_metadata.json",
            artifact=f"{spec.variant} child model metadata",
        )
        model_snapshot = _read_json_object(
            run_root / "model_freeze_manifest.json",
            artifact=f"{spec.variant} child model snapshot",
        )
        if model_snapshot.get("model_bindings") != model_metadata:
            raise ValueError(f"{spec.variant} child model snapshot differs from metadata")
        method_bindings = model_metadata.get("method_binding_hashes")
        expected_map = frozen_contract["expected_runtime_method_binding_hashes"]
        expected_binding = expected_map.get(  # type: ignore[union-attr]
            f"{spec.model_source}:{spec.runtime_method}"
        )
        task_bindings = {task.get("model_binding_hash") for task in task_index.values()}
        if (
            not _is_sha256(expected_binding)
            or not isinstance(method_bindings, dict)
            or method_bindings != {spec.runtime_method: expected_binding}
            or task_bindings != {expected_binding}
        ):
            raise ValueError(f"{spec.variant} child method binding differs from campaign freeze")
        source = model_metadata.get(spec.model_source)
        if not isinstance(source, dict):
            raise ValueError(f"{spec.variant} child omitted its {spec.model_source} model source")
        expected_source_hash = frozen_contract[
            f"{spec.model_source}_policy_artifact_binding_hash"
        ]
        expected_ood_hash = frozen_contract[
            f"{spec.model_source}_ood_artifact_binding_hash"
        ]
        if (
            source.get("hash") != expected_source_hash
            or model_metadata.get("ood_hash") != expected_ood_hash
            or source.get("state")
            != [frozen_contract["state_schema_hash"], frozen_contract["state_stats_hash"]]
        ):
            raise ValueError(f"{spec.variant} child model/freeze/OOD source binding mismatch")
    return task_index


def _require_exact_row_binding(
    row: Mapping[str, object],
    spec: AblationSpec,
    *,
    execution_commit: str,
    task_index: Mapping[str, Mapping[str, object]],
    artifact: str,
) -> None:
    for field, expected in (
        ("ablation_spec_hash", spec.canonical_hash),
        ("ablation_variant", spec.variant),
        ("ablation_reference", spec.reference),
        ("git_commit", execution_commit),
    ):
        if row.get(field) != expected:
            raise ValueError(
                f"{spec.variant} {artifact} requires exact {field}={expected!r} evidence"
            )
    task_key = row.get("task_key")
    task = task_index.get(str(task_key)) if _is_sha256(task_key) else None
    if task is None:
        raise ValueError(f"{spec.variant} {artifact} task_key is absent from its matrix plan")
    for field in (
        "network_profile",
        "transport",
        "file_size_mib",
        "data_type",
        "repetition",
        "comparison_seed",
        "scenario_id",
        "condition_hash",
        "global_index",
        "method",
        "config_hash",
        "model_binding_hash",
        "action_schema_hash",
        "state_schema_hash",
        "state_stats_hash",
    ):
        if field not in row or str(row[field]) != str(task.get(field)):
            raise ValueError(
                f"{spec.variant} {artifact} conflicts with planned task field {field}"
            )
    if row.get("action_schema_hash") != ActionCodec().schema_hash:
        raise ValueError(f"{spec.variant} {artifact} is not bound to the current action schema")
    if row.get("state_schema_hash") != StateBuilder().schema_hash:
        raise ValueError(f"{spec.variant} {artifact} is not bound to the current state schema")
    if row.get("reward_schema_hash") != DURATION_REWARD_SCHEMA_HASH:
        raise ValueError(f"{spec.variant} {artifact} is not bound to the current reward schema")


def _validate_complete_schedule_coverage(
    schedule: Mapping[str, object],
    specs: Sequence[AblationSpec],
    transfers: Sequence[Mapping[str, object]],
) -> None:
    deployable = [spec for spec in specs if spec.execution_class == "linux_real_deployable"]
    expected = {
        (str(condition["condition_id"]), spec.variant)
        for condition in schedule["conditions"]  # type: ignore[index]
        for spec in deployable
    }
    counts = Counter(
        (str(row.get("execution_condition_id", "")), str(row.get("ablation_variant", "")))
        for row in transfers
    )
    duplicates = sorted(identity for identity, count in counts.items() if count != 1)
    observed = set(counts)
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    if missing or unexpected or duplicates or len(transfers) != len(expected):
        raise ValueError(
            "completed ablation campaign lacks exact schedule-unit/variant coverage: "
            f"expected={len(expected)} observed={len(transfers)} "
            f"missing={len(missing)} unexpected={len(unexpected)} duplicates={len(duplicates)}"
        )


def _validate_no_safety_plan_security_binding(
    plan: Mapping[str, object],
) -> dict[str, object]:
    """Reconstruct the isolated policy projection frozen by the No-Safety plan."""

    if (
        plan.get("execution_class") != NO_SAFETY_EXECUTION_CLASS
        or plan.get("result_class") != COUNTERFACTUAL_RESULT_CLASS
        or plan.get("transport_dimension") != NO_SAFETY_TRANSPORT_DIMENSION
        or plan.get("real_protocol_execution") is not False
        or plan.get("real_security_event_measurement") != REAL_SECURITY_STATUS
        or plan.get("projection_class") != NO_SAFETY_PROJECTION_CLASS
        or plan.get("transport_evidence") != NO_SAFETY_TRANSPORT_EVIDENCE
    ):
        raise ValueError("No-Safety-Mask plan execution/security provenance is invalid")

    source_raw = plan.get("source_security_policy")
    projected_raw = plan.get("surrogate_security_policy")
    source_path_raw = plan.get("project_config_source")
    if (
        not isinstance(source_raw, dict)
        or not isinstance(projected_raw, dict)
        or not isinstance(source_path_raw, str)
        or not source_path_raw
    ):
        raise ValueError("No-Safety-Mask plan omitted its frozen security-policy provenance")
    source_path = Path(source_path_raw)
    if not source_path.is_absolute() or not source_path.is_file():
        raise ValueError("No-Safety-Mask project configuration source is unavailable")
    if plan.get("project_config_source_sha256") != sha256_file(source_path):
        raise ValueError("No-Safety-Mask project configuration source hash mismatch")
    try:
        project = load_project_config(source_path)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        raise ValueError("No-Safety-Mask project configuration is invalid") from exc

    source_policy = project.security_policy
    source_policy_dict = source_policy.to_dict()
    projected_policy = SecurityPolicy(
        name=f"{source_policy.name}:surrogate-application-projection",
        required_combined=source_policy.required_application,
        required_application=source_policy.required_application,
        allowed_application_profiles=source_policy.allowed_application_profiles,
        allowed_transport_profiles=frozenset({TransportSecurityProfile.NONE}),
        allow_test_crypto=source_policy.allow_test_crypto,
    )
    projected_policy_dict = projected_policy.to_dict()
    if (
        plan.get("project_config_hash_domain") != PROJECT_CONFIG_HASH_DOMAIN
        or plan.get("project_config_hash")
        != _domain_hash(PROJECT_CONFIG_HASH_DOMAIN, project.to_dict())
        or source_raw != source_policy_dict
        or plan.get("source_security_policy_hash_domain")
        != SOURCE_SECURITY_POLICY_HASH_DOMAIN
        or plan.get("source_security_policy_hash")
        != _domain_hash(SOURCE_SECURITY_POLICY_HASH_DOMAIN, source_policy_dict)
        or projected_raw != projected_policy_dict
        or plan.get("surrogate_security_policy_hash_domain")
        != SURROGATE_SECURITY_POLICY_HASH_DOMAIN
        or plan.get("surrogate_security_policy_hash")
        != _domain_hash(SURROGATE_SECURITY_POLICY_HASH_DOMAIN, projected_policy_dict)
    ):
        raise ValueError("No-Safety-Mask plan security-policy hash/projection mismatch")
    return {
        "project_config_hash": plan["project_config_hash"],
        "source_security_policy_hash": plan["source_security_policy_hash"],
        "surrogate_security_policy_hash": plan["surrogate_security_policy_hash"],
        "security_policy_projection_class": plan["projection_class"],
    }


def _validate_no_safety_artifacts(
    root: Path,
    spec: AblationSpec,
    *,
    frozen_contract: Mapping[str, object],
    execution_commit: str,
    training_commit: str,
) -> dict[str, object]:
    surrogate_root = root / "surrogate_runs" / "no_safety_mask"
    plan_path = surrogate_root / "plan.json"
    manifest_path = surrogate_root / "manifest.json"
    plan = _read_json_object(plan_path, artifact="No-Safety-Mask plan")
    unsigned_plan = dict(plan)
    supplied_plan_hash = unsigned_plan.pop("plan_hash", None)
    if (
        plan.get("schema_version") != 2
        or supplied_plan_hash != _domain_hash(NO_SAFETY_PLAN_HASH_DOMAIN, unsigned_plan)
        or plan.get("ablation_spec") != spec.to_dict()
        or plan.get("candidate_model_hash")
        != frozen_contract["cql_primary_model_sha256"]
        or plan.get("model_freeze_manifest_hash")
        != frozen_contract["cql_model_freeze_manifest_hash"]
        or plan.get("ood_detector_hash") != frozen_contract["cql_ood_detector_hash"]
        or plan.get("execution_git_commit") != execution_commit
        or plan.get("training_git_commit") != training_commit
    ):
        raise ValueError("No-Safety-Mask plan hash/model/spec binding mismatch")
    security_binding = _validate_no_safety_plan_security_binding(plan)
    episodes = plan.get("episodes")
    if (
        not isinstance(episodes, list)
        or not episodes
        or plan.get("episode_count") != len(episodes)
        or len({str(row.get("episode_key")) for row in episodes if isinstance(row, dict)})
        != len(episodes)
    ):
        raise ValueError("No-Safety-Mask plan episodes are malformed")
    episode_keys = {str(row["episode_key"]) for row in episodes}  # type: ignore[index]

    manifest = _read_json_object(manifest_path, artifact="No-Safety-Mask manifest")
    expected_names = {
        "plan.json",
        "no_safety_mask_per_transfer.csv",
        "no_safety_mask_per_block.csv",
        "no_safety_mask_failed_conditions.csv",
        "no_safety_mask_attempts.csv",
        "no_safety_mask_summary.json",
    }
    outputs = manifest.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != expected_names:
        raise ValueError("No-Safety-Mask manifest output inventory is incomplete")
    for name in expected_names:
        path = surrogate_root / name
        registration = outputs.get(name)
        if (
            not path.is_file()
            or not isinstance(registration, dict)
            or registration.get("sha256") != sha256_file(path)
            or registration.get("bytes") != path.stat().st_size
        ):
            raise ValueError(f"No-Safety-Mask output hash/size mismatch: {name}")
    summary = _read_json_object(
        surrogate_root / "no_safety_mask_summary.json",
        artifact="No-Safety-Mask summary",
    )
    if manifest != {
        **summary,
        "manifest_status": manifest.get("manifest_status"),
        "outputs": outputs,
    }:
        raise ValueError("No-Safety-Mask manifest differs from its registered summary")
    if (
        summary.get("plan_hash") != supplied_plan_hash
        or summary.get("plan_sha256") != sha256_file(plan_path)
        or summary.get("ablation_spec_hash") != spec.canonical_hash
        or summary.get("result_class") != plan["result_class"]
        or summary.get("counterfactual_only") is not True
        or summary.get("real_protocol_executed")
        is not plan["real_protocol_execution"]
        or summary.get("real_security_event_measurement")
        != plan["real_security_event_measurement"]
        or summary.get("candidate_model_hash")
        != frozen_contract["cql_primary_model_sha256"]
        or summary.get("model_freeze_manifest_hash")
        != frozen_contract["cql_model_freeze_manifest_hash"]
        or summary.get("ood_detector_hash") != frozen_contract["cql_ood_detector_hash"]
        or any(summary.get(name) != value for name, value in security_binding.items())
    ):
        raise ValueError("No-Safety-Mask summary is mislabeled or model-unbound")

    transfers = _read_rows(surrogate_root / "no_safety_mask_per_transfer.csv")
    blocks = _read_rows(surrogate_root / "no_safety_mask_per_block.csv")
    common_expected = {
        "ablation_spec_hash": spec.canonical_hash,
        "ablation_variant": spec.variant,
        "ablation_reference": spec.reference,
        "candidate_model_hash": frozen_contract["cql_primary_model_sha256"],
        "model_freeze_manifest_hash": frozen_contract[
            "cql_model_freeze_manifest_hash"
        ],
        "ood_detector_hash": frozen_contract["cql_ood_detector_hash"],
        "action_schema_hash": frozen_contract["action_schema_hash"],
        "state_schema_hash": frozen_contract["state_schema_hash"],
        "state_stats_hash": frozen_contract["state_stats_hash"],
        "reward_schema_hash": frozen_contract["cql_model_reward_schema_hash"],
        **security_binding,
    }
    for artifact, rows in (("transfer", transfers), ("block", blocks)):
        for row in rows:
            if (
                row.get("plan_hash") != supplied_plan_hash
                or row.get("episode_key") not in episode_keys
                or any(row.get(name) != value for name, value in common_expected.items())
                or row.get("result_class") != plan["result_class"]
                or str(row.get("counterfactual_only", "")).lower()
                not in {"true", "1"}
                or str(row.get("real_protocol_executed", "")).lower()
                != str(plan["real_protocol_execution"]).lower()
                or row.get("real_security_event_measurement")
                != plan["real_security_event_measurement"]
                or row.get("transport") != "none_surrogate"
            ):
                raise ValueError(
                    f"No-Safety-Mask {artifact} row lost plan/schema/model binding"
                )
            if artifact == "block" and (
                not _is_sha256(row.get("base_action_mask_hash"))
                or not _is_sha256(row.get("effective_action_mask_hash"))
            ):
                raise ValueError("No-Safety-Mask block omitted action-mask hashes")
    completed = sum(
        str(row.get("completed", "")).lower() in {"true", "1"} for row in transfers
    )
    unsafe = sum(
        str(row.get("counterfactual_unsafe_proposal", "")).lower() in {"true", "1"}
        for row in blocks
    )
    if (
        len(transfers) != len(episodes)
        or set(row.get("episode_key") for row in transfers) != episode_keys
        or int(summary.get("completed_episodes", -1)) != completed
        or int(summary.get("proposal_count", -1)) != len(blocks)
        or int(summary.get("counterfactual_unsafe_proposal_count", -1)) != unsafe
    ):
        raise ValueError("No-Safety-Mask summary counts differ from registered rows")
    return manifest


def collate_ablation_artifacts(
    *,
    campaign_root: str | Path,
    specs: Sequence[AblationSpec],
    execution_commit: str,
    training_model_commits: Mapping[str, str],
    seed: int,
    bootstrap_replicates: int,
    validation_mode: str = "complete_campaign",
) -> dict[str, object]:
    """Collate immutable child runs without dropping failures or mixing protocols."""

    if validation_mode not in VALIDATION_MODES:
        raise ValueError(f"unsupported ablation statistics validation mode: {validation_mode}")
    if len(execution_commit) not in {40, 64} or any(
        character not in "0123456789abcdef" for character in execution_commit
    ):
        raise ValueError("execution commit must be a full lowercase Git object ID")
    required_model_sources = {
        spec.model_source for spec in specs if spec.execution_class == "linux_real_deployable"
    }
    if set(training_model_commits) != required_model_sources or any(
        len(commit) not in {40, 64}
        or any(character not in "0123456789abcdef" for character in commit)
        for commit in training_model_commits.values()
    ):
        raise ValueError("training model commits must exactly bind all deployable model sources")
    root = Path(campaign_root).resolve()
    spec_by_variant = {spec.variant: spec for spec in specs}
    plan_path = root / "ablation_plan_manifest.json"
    plan_manifest = (
        _read_json_object(plan_path, artifact="ablation plan manifest")
        if plan_path.is_file()
        else None
    )
    campaign_complete = (
        plan_manifest is not None and plan_manifest.get("run_status") == "complete"
    )
    if validation_mode == "complete_campaign" and not campaign_complete:
        raise ValueError(
            "complete_campaign statistics require a completed ablation plan manifest; "
            "use validation_mode='unit_incomplete' only for explicit incomplete/unit fixtures"
        )
    require_complete_evidence = validation_mode == "complete_campaign" or campaign_complete
    schedule, schedule_index = _load_balanced_schedule(root, specs)
    if require_complete_evidence and schedule is None:
        raise ValueError("completed ablation campaign omitted its frozen execution schedule")
    frozen_contract: Mapping[str, object] | None = None
    if plan_manifest is not None:
        if (
            plan_manifest.get("execution_git_commit") != execution_commit
            or plan_manifest.get("training_model_git_commits")
            != dict(training_model_commits)
            or plan_manifest.get("specifications") != [spec.to_dict() for spec in specs]
        ):
            raise ValueError("ablation plan manifest conflicts with spec/model/commit bindings")
        if schedule is not None and (
            plan_manifest.get("real_execution_schedule_hash") != schedule["schedule_hash"]
            or plan_manifest.get("real_execution_schedule_sha256")
            != sha256_file(root / "real_execution_schedule.json")
        ):
            raise ValueError("ablation plan manifest conflicts with schedule bindings")
        raw_contract = plan_manifest.get("frozen_model_contract")
        if raw_contract is not None:
            if not isinstance(raw_contract, dict):
                raise ValueError("ablation plan frozen model contract is malformed")
            expected_current = {
                "action_schema_hash": ActionCodec().schema_hash,
                "state_schema_hash": StateBuilder().schema_hash,
                "cql_model_reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
                "runtime_transition_reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
            }
            if (
                any(raw_contract.get(name) != value for name, value in expected_current.items())
                or not _is_sha256(raw_contract.get("state_stats_hash"))
                or not _is_sha256(raw_contract.get("ppo_model_reward_schema_hash"))
                or any(
                    not _is_sha256(raw_contract.get(name))
                    for name in (
                        "ppo_primary_model_sha256",
                        "cql_primary_model_sha256",
                        "ppo_model_freeze_manifest_hash",
                        "cql_model_freeze_manifest_hash",
                        "ppo_ood_detector_hash",
                        "cql_ood_detector_hash",
                        "ppo_policy_artifact_binding_hash",
                        "cql_policy_artifact_binding_hash",
                        "ppo_ood_artifact_binding_hash",
                        "cql_ood_artifact_binding_hash",
                    )
                )
            ):
                raise ValueError("ablation plan is not bound to the current frozen model contract")
            method_bindings = raw_contract.get("expected_runtime_method_binding_hashes")
            if (
                not isinstance(method_bindings, dict)
                or set(method_bindings) != {
                    "ppo:Guarded", "cql:Guarded", "cql:OfflineQ",
                }
                or not all(_is_sha256(value) for value in method_bindings.values())
            ):
                raise ValueError("ablation plan runtime method bindings are malformed")
            freeze_hashes = plan_manifest.get("model_freeze_manifest_hashes")
            if freeze_hashes != {
                "ppo": raw_contract["ppo_model_freeze_manifest_hash"],
                "cql": raw_contract["cql_model_freeze_manifest_hash"],
            }:
                raise ValueError("ablation plan model freeze hashes conflict with preflight")
            frozen_contract = raw_contract
        elif require_complete_evidence:
            raise ValueError("completed ablation campaign omitted its frozen model contract")
    transfers: list[dict[str, object]] = []
    blocks: list[dict[str, object]] = []
    child_bindings: dict[str, dict[str, object]] = {}
    for spec in specs:
        if spec.execution_class != "linux_real_deployable":
            continue
        run_root = root / "runs" / _slug(spec.variant)
        task_index = _validate_child_run_binding(
            root,
            run_root,
            spec,
            execution_commit=execution_commit,
            require_present=require_complete_evidence,
            frozen_contract=frozen_contract,
        )
        if task_index is None:
            continue
        child_plan = _read_json_object(
            run_root / "full_matrix_plan.json",
            artifact=f"{spec.variant} full matrix plan",
        )
        child_bindings[spec.variant] = {
            "manifest_sha256": sha256_file(run_root / "manifest.json"),
            "full_matrix_plan_sha256": sha256_file(run_root / "full_matrix_plan.json"),
            "plan_hash": child_plan["plan_hash"],
            "planned_tasks": len(task_index),
        }
        training_commit = training_model_commits[spec.model_source]
        additions = {
            "ablation_spec_hash": spec.canonical_hash,
            "ablation_variant": spec.variant,
            "ablation_reference": spec.reference,
            "execution_git_commit": execution_commit,
            "training_model_git_commit": training_commit,
        }
        for row in _read_rows(run_root / "per_transfer.csv"):
            _require_exact_row_binding(
                row,
                spec,
                execution_commit=execution_commit,
                task_index=task_index,
                artifact="transfer",
            )
            transfers.append({
                **row,
                **additions,
                **_schedule_additions(row, spec, schedule, schedule_index),
            })
        for row in _read_rows(run_root / "per_block.csv"):
            _require_exact_row_binding(
                row,
                spec,
                execution_commit=execution_commit,
                task_index=task_index,
                artifact="block",
            )
            if not _is_sha256(row.get("base_action_mask_hash")):
                raise ValueError(f"{spec.variant} block omitted base action-mask hash")
            if not _is_sha256(row.get("effective_action_mask_hash")):
                raise ValueError(f"{spec.variant} block omitted effective action-mask hash")
            blocks.append({
                **row,
                **additions,
                **_schedule_additions(row, spec, schedule, schedule_index),
            })
    seen_transfers: set[tuple[str, tuple[str, ...]]] = set()
    for row in transfers:
        identity = (str(row["ablation_variant"]), _pair_key(row))
        if identity in seen_transfers:
            raise ValueError("ablation artifacts contain duplicate variant/reference pair identities")
        seen_transfers.add(identity)
    if require_complete_evidence:
        assert schedule is not None
        _validate_complete_schedule_coverage(schedule, specs, transfers)
    block_groups: dict[tuple[str, tuple[str, ...]], list[dict[str, object]]] = {}
    for row in blocks:
        block_groups.setdefault(
            (str(row["ablation_variant"]), _pair_key(row)), []
        ).append(row)
    trace_hashes: dict[tuple[str, tuple[str, ...]], str] = {}
    for identity, rows in block_groups.items():
        ordered = sorted(rows, key=lambda row: int(str(row.get("block_id", "0"))))
        block_ids = [int(str(row.get("block_id", "0"))) for row in ordered]
        if len(block_ids) != len(set(block_ids)):
            raise ValueError("ablation mask trace repeats a block ID")
        trace_hashes[identity] = _domain_hash(MASK_TRACE_HASH_DOMAIN, {
            "ablation_variant": identity[0],
            "pair_fields": dict(zip(PAIR_FIELDS, identity[1], strict=True)),
            "blocks": [
                {
                    "block_id": block_id,
                    "base_action_mask_hash": row["base_action_mask_hash"],
                    "effective_action_mask_hash": row["effective_action_mask_hash"],
                }
                for block_id, row in zip(block_ids, ordered, strict=True)
            ],
        })
    for row in transfers:
        row["action_mask_trace_hash"] = trace_hashes.get(
            (str(row["ablation_variant"]), _pair_key(row))
        )
        if _ok(row) and not _is_sha256(row["action_mask_trace_hash"]):
            raise ValueError("completed ablation transfer omitted its base/effective mask trace")
    schema_bindings: dict[str, str | None] = {}
    for field in (
        "action_schema_hash", "state_schema_hash", "state_stats_hash", "reward_schema_hash",
    ):
        identities = {
            str(row[field]) for row in transfers if row.get(field) not in {None, ""}
        }
        if len(identities) > 1:
            raise ValueError(f"ablation rows mix incompatible {field} identities")
        schema_bindings[field] = None if not identities else next(iter(identities))
    if frozen_contract is not None and any(
        schema_bindings[field] != expected
        for field, expected in (
            ("action_schema_hash", frozen_contract["action_schema_hash"]),
            ("state_schema_hash", frozen_contract["state_schema_hash"]),
            ("state_stats_hash", frozen_contract["state_stats_hash"]),
            (
                "reward_schema_hash",
                frozen_contract["runtime_transition_reward_schema_hash"],
            ),
        )
    ):
        raise ValueError("ablation rows conflict with the campaign frozen model contract")
    transfers.sort(key=lambda row: (_pair_key(row), str(row["ablation_variant"])))
    blocks.sort(
        key=lambda row: (
            _pair_key(row), str(row["ablation_variant"]), int(str(row.get("block_id", "0")))
        )
    )
    transfer_path = root / "ablation_per_transfer.csv"
    block_path = root / "ablation_per_block.csv"
    _atomic_csv(transfer_path, transfers)
    _atomic_csv(block_path, blocks)

    reference_rows: dict[tuple[str, ...], dict[str, object]] = {}
    for row in transfers:
        if row.get("ablation_variant") != REFERENCE_VARIANT:
            continue
        key = _pair_key(row)
        if key in reference_rows:
            raise ValueError("ablation artifacts contain duplicate Guarded-CQL reference rows")
        reference_rows[key] = row
    raw_pairs: list[dict[str, object]] = []
    for row in transfers:
        variant = str(row.get("ablation_variant"))
        if variant == REFERENCE_VARIANT:
            continue
        key = _pair_key(row)
        reference = reference_rows.get(key)
        if schedule is not None and reference is not None and (
            row.get("real_execution_schedule_hash") != reference.get("real_execution_schedule_hash")
            or row.get("execution_condition_id") != reference.get("execution_condition_id")
            or row.get("variant_order_hash") != reference.get("variant_order_hash")
        ):
            raise ValueError("variant/reference rows conflict with the same-condition execution order")
        pair_valid = reference is not None and _ok(reference) and _ok(row)
        variant_elapsed = _number(row, "elapsed_s")
        reference_elapsed = None if reference is None else _number(reference, "elapsed_s")
        variant_goodput = _number(row, "goodput_mbps")
        reference_goodput = None if reference is None else _number(reference, "goodput_mbps")
        elapsed_delta_pct = None
        goodput_delta_pct = None
        if pair_valid and reference_elapsed is not None and reference_elapsed > 0 and variant_elapsed is not None:
            elapsed_delta_pct = (variant_elapsed - reference_elapsed) / reference_elapsed * 100
        if pair_valid and reference_goodput is not None and reference_goodput > 0 and variant_goodput is not None:
            goodput_delta_pct = (variant_goodput - reference_goodput) / reference_goodput * 100
        raw_pairs.append({
            **{name: row.get(name, "") for name in PAIR_FIELDS},
            "pair_key_hash": _domain_hash(
                PAIR_HASH_DOMAIN,
                dict(zip(PAIR_FIELDS, key, strict=True)),
            ),
            "ablation_variant": variant,
            "ablation_spec_hash": spec_by_variant[variant].canonical_hash,
            "ablation_reference": spec_by_variant[variant].reference,
            "reference_spec_hash": spec_by_variant[REFERENCE_VARIANT].canonical_hash,
            "real_execution_schedule_hash": row.get("real_execution_schedule_hash"),
            "execution_condition_id": row.get("execution_condition_id"),
            "variant_order_hash": row.get("variant_order_hash"),
            "variant_execution_position": row.get("variant_execution_position"),
            "reference_execution_position": (
                None if reference is None else reference.get("variant_execution_position")
            ),
            "reference_task_key": None if reference is None else reference.get("task_key"),
            "variant_task_key": row.get("task_key"),
            "reference_action_mask_trace_hash": (
                None if reference is None else reference.get("action_mask_trace_hash")
            ),
            "variant_action_mask_trace_hash": row.get("action_mask_trace_hash"),
            "reference_status": None if reference is None else reference.get("status"),
            "variant_status": row.get("status"),
            "reference_completed": None if reference is None else reference.get("completed"),
            "variant_completed": row.get("completed"),
            "pair_valid_for_duration": pair_valid,
            "pair_exclusion_reason": (
                "" if pair_valid else "reference_missing_or_noncompleted" if reference is None or not _ok(reference)
                else "variant_noncompleted"
            ),
            "reference_elapsed_s": reference_elapsed,
            "variant_elapsed_s": variant_elapsed,
            "elapsed_delta_pct": elapsed_delta_pct,
            "reference_goodput_mbps": reference_goodput,
            "variant_goodput_mbps": variant_goodput,
            "goodput_delta_pct": goodput_delta_pct,
            "completion_delta": int(_ok(row)) - int(reference is not None and _ok(reference)),
            "reference_security_violations": (
                None if reference is None else reference.get("security_violations")
            ),
            "variant_security_violations": row.get("security_violations"),
        })
    raw_pairs.sort(key=lambda row: (str(row["transport"]), str(row["ablation_variant"]), _pair_key(row)))
    raw_path = root / "paired_ablation_raw.csv"
    _atomic_csv(raw_path, raw_pairs)

    aggregates: list[dict[str, object]] = []
    transports = sorted({str(row["transport"]) for row in raw_pairs})
    real_variants = [
        spec.variant for spec in specs
        if spec.execution_class == "linux_real_deployable" and spec.variant != REFERENCE_VARIANT
    ]
    for transport in transports:
        for variant in real_variants:
            group = [
                row for row in raw_pairs
                if row["transport"] == transport and row["ablation_variant"] == variant
            ]
            if not group:
                continue
            elapsed = [float(row["elapsed_delta_pct"]) for row in group if row["elapsed_delta_pct"] is not None]
            goodput = [float(row["goodput_delta_pct"]) for row in group if row["goodput_delta_pct"] is not None]
            low, high = _bootstrap_mean_ci(
                elapsed,
                seed=_stable_seed(seed, variant, transport),
                replicates=bootstrap_replicates,
            )
            aggregates.append({
                "transport": transport,
                "ablation_variant": variant,
                "ablation_spec_hash": spec_by_variant[variant].canonical_hash,
                "ablation_reference": spec_by_variant[variant].reference,
                "planned_pairs_observed": len(group),
                "valid_duration_pairs": len(elapsed),
                "excluded_duration_pairs": len(group) - len(elapsed),
                "reference_completion_rate": sum(
                    str(row["reference_completed"]).lower() in {"true", "1"} for row in group
                ) / len(group),
                "variant_completion_rate": sum(
                    str(row["variant_completed"]).lower() in {"true", "1"} for row in group
                ) / len(group),
                "mean_elapsed_delta_pct": None if not elapsed else float(np.mean(elapsed)),
                "elapsed_delta_pct_ci95_low": low,
                "elapsed_delta_pct_ci95_high": high,
                "mean_goodput_delta_pct": None if not goodput else float(np.mean(goodput)),
                "variant_faster_pair_rate": None if not elapsed else sum(value < 0 for value in elapsed) / len(elapsed),
                "bootstrap_replicates": bootstrap_replicates,
                "protocols_pooled": False,
            })
    paired_path = root / "paired_ablation.csv"
    _atomic_csv(paired_path, aggregates)

    output_files = [transfer_path, block_path, raw_path, paired_path]
    no_safety_path = root / "surrogate_runs" / "no_safety_mask" / "manifest.json"
    no_safety: dict[str, object] | None = None
    if no_safety_path.is_file():
        no_safety_spec = spec_by_variant.get("No-Safety-Mask")
        if no_safety_spec is None:
            raise ValueError("No-Safety-Mask surrogate manifest is mislabeled or unbound")
        if frozen_contract is not None:
            no_safety = _validate_no_safety_artifacts(
                root,
                no_safety_spec,
                frozen_contract=frozen_contract,
                execution_commit=execution_commit,
                training_commit=training_model_commits["cql"],
            )
        else:
            raw_no_safety = json.loads(no_safety_path.read_text(encoding="utf-8"))
            if (
                not isinstance(raw_no_safety, dict)
                or raw_no_safety.get("ablation_spec_hash") != no_safety_spec.canonical_hash
                or raw_no_safety.get("result_class") != "surrogate_counterfactual_policy_probe"
                or raw_no_safety.get("real_protocol_executed") is not False
                or raw_no_safety.get("real_security_event_measurement")
                != "not_applicable_no_real_transport"
            ):
                raise ValueError("No-Safety-Mask surrogate manifest is mislabeled or unbound")
            no_safety = raw_no_safety
    if require_complete_evidence and (
        no_safety is None or no_safety.get("manifest_status") != "complete"
    ):
        raise ValueError("completed ablation campaign lacks complete No-Safety-Mask evidence")
    journal_evidence = (
        None
        if schedule is None
        else _validate_execution_journal(
            root,
            schedule,
            require_complete_pass=require_complete_evidence,
        )
    )
    if (
        plan_manifest is not None
        and journal_evidence is not None
        and plan_manifest.get("real_execution_journal_sha256")
        not in {None, journal_evidence["sha256"]}
    ):
        raise ValueError("ablation plan manifest conflicts with the actual-order journal")
    manifest = {
        "schema_version": 2,
        "campaign_class": "strict_ablation_only",
        "validation_mode": validation_mode,
        "campaign_complete": campaign_complete,
        "execution_git_commit": execution_commit,
        "training_model_git_commits": dict(sorted(training_model_commits.items())),
        "reference": "Guarded-CQL",
        "specifications": [spec.to_dict() for spec in specs],
        "no_safety_mask_execution": "surrogate_counterfactual_separate_outputs",
        "no_safety_mask_manifest": (
            None
            if no_safety is None
            else {
                "path": str(no_safety_path.relative_to(root)).replace("\\", "/"),
                "sha256": sha256_file(no_safety_path),
                "planned_episodes": no_safety.get("planned_episodes"),
                "completed_episodes": no_safety.get("completed_episodes"),
                "proposal_count": no_safety.get("proposal_count"),
                "counterfactual_unsafe_proposal_count": no_safety.get(
                    "counterfactual_unsafe_proposal_count"
                ),
                "counterfactual_unsafe_proposal_rate": no_safety.get(
                    "counterfactual_unsafe_proposal_rate"
                ),
                "real_protocol_executed": False,
            }
        ),
        "real_execution_schedule": (
            None
            if schedule is None
            else {
                "design": schedule["design"],
                "schedule_hash": schedule["schedule_hash"],
                "sha256": sha256_file(root / "real_execution_schedule.json"),
                "condition_count": schedule["condition_count"],
                "maximum_position_imbalance_per_variant": schedule[
                    "maximum_position_imbalance_per_variant"
                ],
            }
        ),
        "real_execution_journal": journal_evidence,
        "validated_child_runs": dict(sorted(child_bindings.items())),
        "reference_pair_hash_domain": PAIR_HASH_DOMAIN,
        "action_mask_trace_hash_domain": MASK_TRACE_HASH_DOMAIN,
        "state_schema_changed": False,
        "action_schema_changed": False,
        "reward_changed": False,
        "model_retrained_for_ablation": False,
        "schema_and_reward_bindings": schema_bindings,
        "ablation_plan_manifest_sha256": sha256_file(plan_path) if plan_path.is_file() else None,
        "transfer_rows": len(transfers),
        "block_rows": len(blocks),
        "raw_pairs": len(raw_pairs),
        "paired_statistics_rows": len(aggregates),
        "outputs": {
            path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in output_files
        },
    }
    atomic_write_json(root / "ablation_manifest.json", manifest)
    return manifest
def _slug(variant: str) -> str:
    return variant.lower().replace("-", "_")
