"""Deterministic, model-bound plans for Linux real-protocol matrices."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Iterable, Mapping, Sequence


PLAN_SCHEMA_VERSION = 1
TASK_HASH_DOMAIN = "sacf-linux-netem-task-v1"
PLAN_HASH_DOMAIN = "sacf-linux-netem-plan-v1"
ORDER_HASH_DOMAIN = "sacf-linux-netem-method-order-v1"
ANALYSIS_HASH_DOMAIN = "sacf-linux-netem-analysis-v1"

TASK_IDENTITY_FIELDS = (
    "git_commit",
    "config_hash",
    "scenario_id",
    "condition_hash",
    "method",
    "model_binding_hash",
    "action_schema_hash",
    "state_schema_hash",
    "state_stats_hash",
    "candidate_evaluation_authorization_hash",
    "timeout_s",
)
TASK_PROJECT_SCOPE_FIELDS = (
    "project_config_hash",
    "security_policy_hash",
)


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def domain_hash(domain: str, value: object) -> str:
    return hashlib.sha256(domain.encode("ascii") + b"\x00" + canonical_json_bytes(value)).hexdigest()


def _is_hash(value: object, length: int = 64) -> bool:
    return (
        isinstance(value, str)
        and len(value) == length
        and value == value.lower()
        and all(character in "0123456789abcdef" for character in value)
    )


@dataclass(frozen=True, slots=True)
class ConditionSpec:
    """One method-independent paired protocol condition."""

    scenario_id: str
    condition_hash: str
    network_profile: str
    transport: str
    file_size_mib: int
    data_type: str
    repetition: int
    comparison_seed: int
    domain_label: str

    def __post_init__(self) -> None:
        if not self.scenario_id or not _is_hash(self.condition_hash):
            raise ValueError("condition identity is invalid")
        if self.transport not in {"tls", "quic"}:
            raise ValueError("condition transport must be tls or quic")
        if self.file_size_mib <= 0 or self.repetition < 0 or self.comparison_seed <= 0:
            raise ValueError("condition numeric fields are invalid")
        if not self.network_profile or not self.data_type or not self.domain_label:
            raise ValueError("condition labels must be non-empty")

    @property
    def balance_key(self) -> dict[str, object]:
        """Key shared by repetitions so cyclic rotations balance positions."""

        return {
            "network_profile": self.network_profile,
            "transport": self.transport,
            "file_size_mib": self.file_size_mib,
            "data_type": self.data_type,
            "domain_label": self.domain_label,
        }


def balanced_method_order(
    methods: Sequence[str],
    *,
    base_seed: int,
    balance_key: Mapping[str, object],
    repetition: int,
) -> tuple[str, ...]:
    """Return a reproducible shuffled base order with cyclic repetition balance."""

    values = tuple(methods)
    if not values or len(set(values)) != len(values) or "Oracle" in values:
        raise ValueError("deployable methods must be unique, non-empty, and exclude Oracle")
    if repetition < 0:
        raise ValueError("repetition must be non-negative")
    # Hash ranking is pseudorandom yet stable across Python implementations;
    # the complete order is also persisted in every planned task.
    shuffled = sorted(
        values,
        key=lambda method: domain_hash(ORDER_HASH_DOMAIN, {
            "base_seed": base_seed,
            "balance_key": dict(balance_key),
            "method": method,
        }),
    )
    rotation = repetition % len(shuffled)
    return tuple(shuffled[rotation:] + shuffled[:rotation])


def validate_timeout_s(value: object, *, label: str = "timeout_s") -> float:
    """Return the canonical positive finite timeout used by immutable plans."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a finite positive number")
    timeout_s = float(value)
    if not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError(f"{label} must be a finite positive number")
    return timeout_s


def canonical_task_binding(payload: Mapping[str, object]) -> dict[str, object]:
    """Project a task onto the one canonical hash-binding contract.

    Plans are first created without an effective ProjectConfig scope, then the
    runner binds both the normalized project configuration and security policy
    before publication.  Those two fields are an atomic pair: accepting only
    one would create a third, ambiguous task identity contract.
    """

    project_scope_presence = tuple(field in payload for field in TASK_PROJECT_SCOPE_FIELDS)
    if any(project_scope_presence) and not all(project_scope_presence):
        raise ValueError("task project/security scope binding is incomplete")
    fields = list(TASK_IDENTITY_FIELDS)
    if all(project_scope_presence):
        fields[2:2] = TASK_PROJECT_SCOPE_FIELDS
    missing = [field for field in fields if field not in payload]
    if missing:
        raise ValueError(f"task identity binding omits fields: {', '.join(missing)}")
    binding = {field: payload[field] for field in fields}
    binding["timeout_s"] = validate_timeout_s(
        binding["timeout_s"],
        label="task identity timeout_s",
    )
    return binding


def stable_task_key(payload: Mapping[str, object]) -> str:
    """Hash only the canonical identity fields from an unbound or bound task."""

    return domain_hash(TASK_HASH_DOMAIN, canonical_task_binding(payload))


def build_matrix_plan(
    conditions: Sequence[ConditionSpec],
    *,
    methods: Sequence[str],
    base_seed: int,
    git_commit: str,
    config_hash: str,
    model_binding_hashes: Mapping[str, str],
    action_schema_hash: str,
    state_schema_hash: str,
    state_stats_hash: str,
    method_state_schema_hashes: Mapping[str, str] | None = None,
    method_state_stats_hashes: Mapping[str, str] | None = None,
    method_authorization_hashes: Mapping[str, str | None] | None = None,
    timeout_s: float = 300.0,
) -> dict[str, object]:
    """Build the complete physical-transfer plan and a separate Oracle plan."""

    method_values = tuple(methods)
    frozen_timeout_s = validate_timeout_s(timeout_s)
    if not _is_hash(git_commit, 40):
        raise ValueError("git_commit must be a lowercase 40-character SHA-1")
    for name, value in (
        ("config_hash", config_hash),
        ("action_schema_hash", action_schema_hash),
        ("state_schema_hash", state_schema_hash),
        ("state_stats_hash", state_stats_hash),
    ):
        if not _is_hash(value):
            raise ValueError(f"{name} must be a lowercase SHA-256")
    if set(model_binding_hashes) != set(method_values):
        raise ValueError("model bindings must cover every deployable method exactly")
    if not all(_is_hash(value) for value in model_binding_hashes.values()):
        raise ValueError("model binding hashes must be lowercase SHA-256 values")
    method_schemas = dict(method_state_schema_hashes or {
        method: state_schema_hash for method in method_values
    })
    method_stats = dict(method_state_stats_hashes or {
        method: state_stats_hash for method in method_values
    })
    if set(method_schemas) != set(method_values) or set(method_stats) != set(method_values):
        raise ValueError("method state bindings must cover every deployable method")
    if not all(_is_hash(value) for value in (*method_schemas.values(), *method_stats.values())):
        raise ValueError("method state binding hashes must be lowercase SHA-256 values")
    method_authorizations = dict(method_authorization_hashes or {
        method: None for method in method_values
    })
    if set(method_authorizations) != set(method_values) or not all(
        value is None or _is_hash(value) for value in method_authorizations.values()
    ):
        raise ValueError("method authorization bindings must cover every method with SHA-256 or null")
    scenario_ids = [condition.scenario_id for condition in conditions]
    if len(set(scenario_ids)) != len(scenario_ids):
        raise ValueError("matrix conditions contain duplicate scenario IDs")

    tasks: list[dict[str, object]] = []
    analysis_only: list[dict[str, object]] = []
    for condition in conditions:
        order = balanced_method_order(
            method_values,
            base_seed=base_seed,
            balance_key=condition.balance_key,
            repetition=condition.repetition,
        )
        condition_fields = asdict(condition)
        for position, method in enumerate(order):
            binding = {
                "git_commit": git_commit,
                "config_hash": config_hash,
                "scenario_id": condition.scenario_id,
                "condition_hash": condition.condition_hash,
                "method": method,
                "model_binding_hash": model_binding_hashes[method],
                "action_schema_hash": action_schema_hash,
                "state_schema_hash": method_schemas[method],
                "state_stats_hash": method_stats[method],
                "candidate_evaluation_authorization_hash": method_authorizations[method],
                "timeout_s": frozen_timeout_s,
            }
            tasks.append({
                **condition_fields,
                "global_index": len(tasks),
                "task_key": stable_task_key(binding),
                "method": method,
                "method_order_index": position,
                "method_order": list(order),
                "model_binding_hash": model_binding_hashes[method],
                "git_commit": git_commit,
                "config_hash": config_hash,
                "action_schema_hash": action_schema_hash,
                "state_schema_hash": method_schemas[method],
                "state_stats_hash": method_stats[method],
                "candidate_evaluation_authorization_hash": method_authorizations[method],
                "timeout_s": frozen_timeout_s,
            })
        analysis_payload = {
            "git_commit": git_commit,
            "config_hash": config_hash,
            "scenario_id": condition.scenario_id,
            "condition_hash": condition.condition_hash,
            "method": "Oracle",
            "execution": "analysis_only",
            "action_schema_hash": action_schema_hash,
            "state_schema_hash": state_schema_hash,
            "state_stats_hash": state_stats_hash,
        }
        analysis_only.append({
            **condition_fields,
            "analysis_id": domain_hash(ANALYSIS_HASH_DOMAIN, analysis_payload),
            "method": "Oracle",
            "execution": "analysis_only",
            "status": "planned_not_executed",
            "allowed_semantics": [
                "deterministic_replay_oracle",
                "calibrated_surrogate_oracle",
            ],
        })

    plan: dict[str, object] = {
        "schema_version": PLAN_SCHEMA_VERSION,
        "execution_scope": "linux_three_namespace_netem",
        "platform_class_required": "WSL2_or_native_linux",
        "network_execution": "linux_netns_veth_tc_netem",
        "measurement_class": "controlled_emulation",
        "timeout_s": frozen_timeout_s,
        "git_commit": git_commit,
        "config_hash": config_hash,
        "action_schema_hash": action_schema_hash,
        "state_schema_hash": state_schema_hash,
        "state_stats_hash": state_stats_hash,
        "model_binding_hashes": dict(sorted(model_binding_hashes.items())),
        "method_state_schema_hashes": dict(sorted(method_schemas.items())),
        "method_state_stats_hashes": dict(sorted(method_stats.items())),
        "method_authorization_hashes": dict(sorted(method_authorizations.items())),
        "scenario_count": len(conditions),
        "deployable_transfer_count": len(tasks),
        "analysis_only_count": len(analysis_only),
        "tasks": tasks,
        "analysis_only": analysis_only,
    }
    plan["plan_hash"] = domain_hash(PLAN_HASH_DOMAIN, plan)
    return plan


def select_plan_tasks(
    tasks: Iterable[Mapping[str, object]],
    *,
    only_profiles: set[str] | None = None,
    only_transports: set[str] | None = None,
    only_methods: set[str] | None = None,
    only_sizes: set[int] | None = None,
    only_contents: set[str] | None = None,
    only_repetitions: set[int] | None = None,
    start_index: int = 0,
) -> list[dict[str, object]]:
    """Filter without renumbering or changing stable task identities."""

    if start_index < 0:
        raise ValueError("start_index must be non-negative")
    selected: list[dict[str, object]] = []
    for raw in tasks:
        task = dict(raw)
        if int(task["global_index"]) < start_index:
            continue
        if only_profiles is not None and str(task["network_profile"]) not in only_profiles:
            continue
        if only_transports is not None and str(task["transport"]) not in only_transports:
            continue
        if only_methods is not None and str(task["method"]) not in only_methods:
            continue
        if only_sizes is not None and int(task["file_size_mib"]) not in only_sizes:
            continue
        if only_contents is not None and str(task["data_type"]) not in only_contents:
            continue
        if only_repetitions is not None and int(task["repetition"]) not in only_repetitions:
            continue
        selected.append(task)
    return selected
