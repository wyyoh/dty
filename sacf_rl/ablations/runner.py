"""Standalone orchestration for the strict ablation-only campaign."""

from __future__ import annotations

import argparse
import copy
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Iterator, Mapping, Sequence

import yaml

from sacf_rl.ablations.runtime import DEPLOYABLE_ABLATION_ENV
from sacf_rl.ablations.spec import (
    AblationCampaignConfig,
    AblationSpec,
    build_ablation_specs,
    load_ablation_campaign,
    write_spec,
)
from sacf_rl.ablations.statistics import collate_ablation_artifacts
from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.provenance import (
    ModelFreezeManifest,
    atomic_write_json,
    canonical_json_hash,
    verify_model_freeze_manifest,
)
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.experiments.experiment_config import ExperimentConfig, load_experiment_config
from sacf_rl.experiments.matrix_artifacts import hash_path
from sacf_rl.experiments.matrix_plan import domain_hash as matrix_domain_hash
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH


ORDERING_HASH_DOMAIN = "sacf-ablation-condition-balanced-order-v1"
INVOCATION_HASH_DOMAIN = "sacf-ablation-real-invocation-v1"


def _slug(value: str) -> str:
    return value.lower().replace("-", "_")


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


def _selected(values: Sequence[object], requested: Sequence[object] | None, name: str) -> tuple[object, ...]:
    result = tuple(values if not requested else requested)
    if not result or len(set(result)) != len(result) or not set(result) <= set(values):
        raise ValueError(f"{name} filter is empty, duplicated, or outside the base matrix")
    return result


def build_balanced_execution_schedule(
    *,
    campaign: AblationCampaignConfig,
    experiment: ExperimentConfig,
    specs: Sequence[AblationSpec],
    only_profiles: Sequence[str] | None = None,
    only_transports: Sequence[str] | None = None,
    only_sizes: Sequence[int] | None = None,
    only_contents: Sequence[str] | None = None,
    only_repetitions: Sequence[int] | None = None,
) -> dict[str, object]:
    """Build a deterministic cyclic Latin order over exact repetition units.

    A schedule unit is one profile/transport/size/content/repetition tuple.
    The hash-permuted base order is rotated once per hash-ordered unit, so every variant occupies each
    ordinal either ``floor(C/V)`` or ``ceil(C/V)`` times.  This removes the
    previous fixed variant-major execution order without weakening pairing.
    """

    deployable = tuple(spec for spec in specs if spec.execution_class == "linux_real_deployable")
    variants = tuple(spec.variant for spec in deployable)
    if len(variants) < 2 or len(set(variants)) != len(variants):
        raise ValueError("balanced ablation order requires unique deployable variants")
    profiles = _selected(experiment.network_profiles, only_profiles, "profile")
    transports = _selected(experiment.real_protocols.transports, only_transports, "transport")
    sizes = _selected(experiment.real_protocols.file_sizes_mib, only_sizes, "size")
    contents = _selected(experiment.real_protocols.data_types, only_contents, "content")
    repetitions = _selected(
        tuple(range(experiment.repetitions)), only_repetitions, "repetition"
    )
    binding = {
        "campaign_id": campaign.campaign_id,
        "base_seed": experiment.seed,
        "variants": [
            {"variant": spec.variant, "ablation_spec_hash": spec.canonical_hash}
            for spec in deployable
        ],
    }
    base_order = tuple(sorted(
        deployable,
        key=lambda spec: _domain_hash(
            ORDERING_HASH_DOMAIN,
            {**binding, "order_role": "base_permutation", "variant": spec.variant},
        ),
    ))
    conditions: list[dict[str, object]] = []
    for profile in profiles:
        for transport in transports:
            for size in sizes:
                for content in contents:
                    for repetition in repetitions:
                        condition = {
                            "network_profile": profile,
                            "transport": transport,
                            "file_size_mib": size,
                            "data_type": content,
                            "repetition": repetition,
                        }
                        conditions.append({
                            **condition,
                            "condition_id": _domain_hash(
                                ORDERING_HASH_DOMAIN,
                                {**binding, "order_role": "condition", **condition},
                            ),
                        })
    conditions.sort(key=lambda row: str(row["condition_id"]))
    schedule_rows: list[dict[str, object]] = []
    position_counts = {variant: [0] * len(variants) for variant in variants}
    for condition_ordinal, condition in enumerate(conditions):
        rotation = condition_ordinal % len(base_order)
        ordered = base_order[rotation:] + base_order[:rotation]
        variant_order = [
            {
                "position": position,
                "variant": spec.variant,
                "ablation_spec_hash": spec.canonical_hash,
            }
            for position, spec in enumerate(ordered)
        ]
        for entry in variant_order:
            position_counts[str(entry["variant"])][int(entry["position"])] += 1
        schedule_rows.append({
            **condition,
            "condition_ordinal": condition_ordinal,
            "rotation": rotation,
            "execution_unit": "single_repetition",
            "variant_order": variant_order,
            "variant_order_hash": _domain_hash(ORDERING_HASH_DOMAIN, variant_order),
        })
    unsigned: dict[str, object] = {
        "schema_version": 1,
        "design": "hash_permuted_cyclic_latin_single_repetition_units",
        "hash_domain": ORDERING_HASH_DOMAIN,
        "campaign_id": campaign.campaign_id,
        "base_seed": experiment.seed,
        "condition_count": len(schedule_rows),
        "variant_count": len(variants),
        "base_variant_order": [
            {"variant": spec.variant, "ablation_spec_hash": spec.canonical_hash}
            for spec in base_order
        ],
        "position_counts": position_counts,
        "maximum_position_imbalance_per_variant": {
            variant: max(counts) - min(counts) for variant, counts in position_counts.items()
        },
        "conditions": schedule_rows,
    }
    if any(value > 1 for value in unsigned["maximum_position_imbalance_per_variant"].values()):  # type: ignore[union-attr]
        raise RuntimeError("cyclic ablation schedule lost its balance guarantee")
    return {**unsigned, "schedule_hash": _domain_hash(ORDERING_HASH_DOMAIN, unsigned)}


def _scheduled_invocations(
    schedule: Mapping[str, object],
) -> list[dict[str, object]]:
    """Expand the frozen balanced schedule into its only valid invocation order."""

    conditions = schedule.get("conditions")
    if not isinstance(conditions, list):
        raise RuntimeError("balanced ablation schedule conditions are malformed")
    variant_count = schedule.get("variant_count")
    if not isinstance(variant_count, int) or isinstance(variant_count, bool) or variant_count < 1:
        raise RuntimeError("balanced ablation schedule variant count is malformed")
    invocations: list[dict[str, object]] = []
    for condition_ordinal, condition in enumerate(conditions):
        if (
            not isinstance(condition, dict)
            or condition.get("condition_ordinal") != condition_ordinal
        ):
            raise RuntimeError("balanced ablation schedule condition ordinals are not contiguous")
        order = condition.get("variant_order")
        if not isinstance(order, list) or len(order) != variant_count:
            raise RuntimeError("balanced ablation schedule variant order is malformed")
        for position, entry in enumerate(order):
            if not isinstance(entry, dict) or entry.get("position") != position:
                raise RuntimeError("balanced ablation schedule positions are not contiguous")
            unsigned = {
                "schedule_hash": schedule["schedule_hash"],
                "condition_id": condition["condition_id"],
                "condition_ordinal": condition_ordinal,
                "network_profile": condition["network_profile"],
                "transport": condition["transport"],
                "file_size_mib": condition["file_size_mib"],
                "data_type": condition["data_type"],
                "repetition": condition["repetition"],
                "variant_position": position,
                "scheduled_invocation_ordinal": len(invocations),
                "variant_order_hash": condition["variant_order_hash"],
                "variant": entry["variant"],
                "ablation_spec_hash": entry["ablation_spec_hash"],
            }
            invocations.append({
                "unsigned": unsigned,
                "invocation_key": _domain_hash(INVOCATION_HASH_DOMAIN, unsigned),
                "condition": condition,
            })
    if (
        len(conditions) != schedule.get("condition_count")
        or len(invocations) != len(conditions) * variant_count
    ):
        raise RuntimeError("balanced ablation schedule invocation count is inconsistent")
    return invocations


def _validate_journal_event(
    event: Mapping[str, object],
    invocation: Mapping[str, object],
    *,
    phase: str,
) -> None:
    unsigned = invocation["unsigned"]
    if not isinstance(unsigned, dict):
        raise RuntimeError("internal balanced invocation binding is malformed")
    if event.get("phase") != phase:
        raise RuntimeError(
            "real ablation execution journal is not a completed-prefix plus one pending start"
        )
    if any(event.get(field) != value for field, value in unsigned.items()):
        raise RuntimeError(
            "real ablation execution journal conflicts with the frozen schedule prefix"
        )
    if event.get("invocation_key") != invocation["invocation_key"]:
        raise RuntimeError("real ablation execution journal invocation key hash mismatch")
    attempt_number = event.get("attempt_number")
    if (
        not isinstance(attempt_number, int)
        or isinstance(attempt_number, bool)
        or attempt_number != 1
    ):
        raise RuntimeError(
            "balanced ablation campaign retries require a new output root and full schedule"
        )


def _load_execution_journal_state(
    path: Path,
    schedule: Mapping[str, object],
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    int,
    dict[str, object] | None,
]:
    """Load a single immutable schedule pass as completed-prefix + optional pending.

    A parent ``failed`` terminal is intentionally non-resumable.  A lone final
    ``started`` event is recoverable because the child runner can reconcile its
    original attempt under ``--resume`` without creating a second parent pass.
    """

    invocations = _scheduled_invocations(schedule)
    if not path.is_file():
        return invocations, [], 0, None
    try:
        journal = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("real ablation execution journal is unreadable") from exc
    if (
        not isinstance(journal, dict)
        or journal.get("schema_version") != 1
        or journal.get("schedule_hash") != schedule.get("schedule_hash")
    ):
        raise RuntimeError("real ablation execution journal belongs to another schedule")
    raw_events = journal.get("events")
    if not isinstance(raw_events, list) or not all(
        isinstance(event, dict) for event in raw_events
    ):
        raise RuntimeError("real ablation execution journal events are malformed")
    events: list[dict[str, object]] = list(raw_events)
    completed = 0
    event_index = 0
    pending: dict[str, object] | None = None
    while event_index < len(events):
        if completed >= len(invocations):
            raise RuntimeError(
                "real ablation execution journal contains a duplicate or extra pass"
            )
        invocation = invocations[completed]
        started = events[event_index]
        _validate_journal_event(started, invocation, phase="started")
        if event_index + 1 == len(events):
            pending = started
            break
        terminal = events[event_index + 1]
        terminal_phase = terminal.get("phase")
        if terminal_phase not in {"completed", "failed"}:
            raise RuntimeError(
                "real ablation execution journal has conflicting or non-prefix pending work"
            )
        _validate_journal_event(terminal, invocation, phase=str(terminal_phase))
        if terminal.get("attempt_number") != started.get("attempt_number"):
            raise RuntimeError("real ablation execution journal attempt binding mismatch")
        if terminal_phase == "failed":
            raise RuntimeError(
                "real ablation execution journal has a parent failed terminal; "
                "use a new output root for the full balanced schedule"
            )
        if terminal.get("child_status") != "complete":
            raise RuntimeError(
                "real ablation completed terminal lacks a complete child invocation"
            )
        completed += 1
        event_index += 2
    return invocations, events, completed, pending


def _write_execution_journal(
    path: Path,
    schedule_hash: object,
    events: Sequence[Mapping[str, object]],
) -> None:
    atomic_write_json(path, {
        "schema_version": 1,
        "schedule_hash": schedule_hash,
        "events": list(events),
    })


def _git_commit(repository: Path) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    value = completed.stdout.strip().lower()
    if len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
        raise RuntimeError("ablation execution requires a full SHA-1 Git commit")
    return value


def _require_clean(repository: Path) -> None:
    completed = subprocess.run(
        ["git", "-C", str(repository), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    )
    if completed.stdout:
        raise RuntimeError("formal ablation execution requires a clean Git worktree")


def _training_commit(model_dir: Path) -> str:
    manifest = verify_model_freeze_manifest(model_dir)
    commit = manifest.provenance.get("git_commit")
    if not isinstance(commit, str) or len(commit) not in {40, 64}:
        raise ValueError("frozen model omitted its training Git commit")
    return commit


def _cql_model_dir(registry_root: Path, candidate_id: str) -> Path:
    from sacf_rl.online.registry import CandidateRegistry

    return CandidateRegistry(registry_root).model_directory(candidate_id, require_active=True)


def _linux_artifact_binding(label: str, path: Path) -> str:
    """Reproduce the Linux runner's path-independent single-artifact binding."""

    resolved = path.resolve()
    kind = "directory" if resolved.is_dir() else "file" if resolved.is_file() else "missing"
    content_hash = (
        hash_path(resolved)
        if kind != "missing"
        else matrix_domain_hash(
            "sacf-linux-netem-missing-artifact-v1",
            {"label": label, "slot": 0, "leaf_name": resolved.name},
        )
    )
    return matrix_domain_hash(
        "sacf-linux-netem-model-binding-v1",
        {
            "label": label,
            "artifacts": [{
                "slot": 0,
                "leaf_name": resolved.name,
                "kind": kind,
                "hash": content_hash,
            }],
        },
    )


def _validate_campaign_model_bindings(
    *,
    ppo_model_dir: Path,
    cql_model_dir: Path,
    ood_detector_path: Path | None,
) -> dict[str, object]:
    """Fail before any real invocation unless every frozen policy uses current v3 state.

    The PPO and CQL artifacts are loaded through ``StateBuilder`` rather than
    trusting hash-looking strings in their JSON.  Their normalization must be
    identical because every deployment-time ablation preserves the frozen
    observation contract.  The PPO OOD detector used by ``No-CQL`` is checked
    against the same bindings here, before the Linux runner can create a
    namespace or journal an invocation.
    """

    current = StateBuilder()
    current_action_hash = ActionCodec().schema_hash
    artifacts: dict[str, tuple[Path, ModelFreezeManifest, StateBuilder]] = {}
    for label, directory in (("ppo", ppo_model_dir), ("cql", cql_model_dir)):
        root = directory.resolve()
        freeze = verify_model_freeze_manifest(root)
        builder = StateBuilder.load(root / "state_schema.json")
        if not builder.is_frozen:
            raise ValueError(f"{label.upper()} state normalization is not frozen")
        if builder.schema_hash != current.schema_hash:
            raise ValueError(f"{label.upper()} state schema is not the current v3 contract")
        artifacts[label] = (root, freeze, builder)

    ppo_builder = artifacts["ppo"][2]
    cql_builder = artifacts["cql"][2]
    if ppo_builder.stats_hash != cql_builder.stats_hash:
        raise ValueError("PPO and CQL normalization statistics differ")

    cql_root, cql_freeze, _cql_builder = artifacts["cql"]
    cql_bindings = {
        "action_schema_hash": current_action_hash,
        "state_schema_hash": cql_builder.schema_hash,
        "state_stats_hash": cql_builder.stats_hash,
        "reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
    }
    if any(cql_freeze.bindings.get(name) != value for name, value in cql_bindings.items()):
        raise ValueError("CQL freeze manifest schema/reward binding mismatch")
    if (
        cql_freeze.algorithm != "discrete_cql"
        or cql_freeze.primary_artifact != "offline_q_model.pt"
    ):
        raise ValueError("CQL freeze algorithm or primary artifact type mismatch")
    try:
        cql_metadata = json.loads(
            (cql_root / "training_metadata.json").read_text(encoding="utf-8")
        )
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("CQL training metadata is missing or invalid") from exc
    if not isinstance(cql_metadata, dict):
        raise ValueError("CQL training metadata is malformed")
    cql_split_hash = cql_freeze.bindings.get("split_manifest_hash")
    if any(
        cql_metadata.get(name) != value
        for name, value in {
            "algorithm": "discrete_cql",
            "candidate_model_hash": cql_freeze.primary_artifact_sha256,
            "action_schema_hash": current_action_hash,
            "state_schema_hash": cql_builder.schema_hash,
            "state_stats_hash": cql_builder.stats_hash,
            "reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
            "split_manifest_hash": cql_split_hash,
            "model_freeze_manifest_path": "model_freeze_manifest.json",
        }.items()
    ):
        raise ValueError("CQL metadata/model/schema binding mismatch")
    cql_ood_path_raw = cql_metadata.get("ood_detector_path")
    if not isinstance(cql_ood_path_raw, str) or Path(cql_ood_path_raw).is_absolute():
        raise ValueError("CQL OOD detector path is invalid")
    cql_ood_path = (cql_root / cql_ood_path_raw).resolve()
    if not cql_ood_path.is_relative_to(cql_root):
        raise ValueError("CQL OOD detector escapes the frozen model directory")
    cql_detector = OODDetector.load(
        cql_ood_path,
        action_schema_hash=current_action_hash,
        state_schema_hash=cql_builder.schema_hash,
        state_stats_hash=cql_builder.stats_hash,
        split_manifest_hash=str(cql_split_hash),
        candidate_model_hash=cql_freeze.primary_artifact_sha256,
        reward_schema_hash=DURATION_REWARD_SCHEMA_HASH,
        require_candidate_binding=True,
    )
    if cql_metadata.get("ood_detector_hash") != cql_detector.detector_hash:
        raise ValueError("CQL OOD detector differs from frozen training metadata")

    ppo_root, ppo_freeze, _builder = artifacts["ppo"]
    try:
        metadata = json.loads((ppo_root / "model_metadata.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("PPO model metadata is missing or invalid") from exc
    if not isinstance(metadata, dict) or not isinstance(metadata.get("reward"), dict):
        raise ValueError("PPO model metadata omits its weighted reward definition")
    ppo_reward_hash = canonical_json_hash({
        "format_version": 1,
        "algorithm": "safe_acf_weighted_surrogate_reward",
        "hard_security_outside_reward": True,
        "weights": metadata["reward"],
    })
    ppo_codec = ActionCodec.load_and_validate(ppo_root / "action_schema.json")
    if (
        metadata.get("algorithm") != "MaskablePPO"
        or metadata.get("action_schema_hash") != ppo_codec.schema_hash
        or ppo_codec.schema_hash != current_action_hash
        or metadata.get("state_schema_hash") != ppo_builder.schema_hash
        or metadata.get("state_stats_hash") != ppo_builder.stats_hash
        or metadata.get("reward_schema_hash") != ppo_reward_hash
        or metadata.get("model_path") != ppo_freeze.primary_artifact
        or metadata.get("model_sha256") != ppo_freeze.primary_artifact_sha256
        or metadata.get("model_freeze_manifest_path") != "model_freeze_manifest.json"
        or ppo_freeze.algorithm != "MaskablePPO"
        or ppo_freeze.primary_artifact != "model.zip"
    ):
        raise ValueError("PPO metadata/model/schema binding mismatch")
    ppo_bindings = {
        "action_schema_hash": current_action_hash,
        "state_schema_hash": ppo_builder.schema_hash,
        "state_stats_hash": ppo_builder.stats_hash,
        "reward_schema_hash": ppo_reward_hash,
        "split_manifest_hash": metadata.get("split_manifest_hash"),
    }
    if ppo_freeze.bindings != ppo_bindings:
        raise ValueError("PPO freeze manifest schema/reward binding mismatch")
    try:
        split = json.loads((ppo_root / "split_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("PPO split manifest is missing or invalid") from exc
    if not isinstance(split, dict):
        raise ValueError("PPO split manifest is malformed")
    unsigned_split = dict(split)
    embedded_split_hash = unsigned_split.pop("split_manifest_hash", None)
    if (
        embedded_split_hash != canonical_json_hash(unsigned_split)
        or embedded_split_hash != metadata.get("split_manifest_hash")
    ):
        raise ValueError("PPO split manifest hash mismatch")
    detector_path = (
        ood_detector_path.resolve()
        if ood_detector_path is not None
        else ppo_root / "ood_detector.json"
    )
    detector = OODDetector.load(
        detector_path,
        action_schema_hash=current_action_hash,
        state_schema_hash=ppo_builder.schema_hash,
        state_stats_hash=ppo_builder.stats_hash,
        split_manifest_hash=ppo_freeze.bindings["split_manifest_hash"],
        candidate_model_hash=ppo_freeze.primary_artifact_sha256,
        reward_schema_hash=ppo_reward_hash,
        require_candidate_binding=True,
    )
    ood_metadata = metadata.get("ood_detector")
    if (
        not isinstance(ood_metadata, dict)
        or ood_metadata.get("detector_hash") != detector.detector_hash
    ):
        raise ValueError("PPO OOD detector differs from frozen model metadata")
    ppo_policy_binding = _linux_artifact_binding("ppo", ppo_root)
    cql_artifact_binding = _linux_artifact_binding("cql-candidate", cql_root)
    cql_policy_binding = matrix_domain_hash(
        "sacf-linux-netem-cql-access-binding-v1",
        {
            "artifact_binding_hash": cql_artifact_binding,
            "access": "active_deployment",
            "authorization_hash": None,
        },
    )
    implicit_ood_binding = matrix_domain_hash(
        "sacf-linux-netem-model-binding-v1",
        {"label": "explicit-ood", "status": "implicit_or_missing"},
    )
    ppo_ood_binding = _linux_artifact_binding("explicit-ood", detector_path)
    guarded_cql_binding = matrix_domain_hash(
        "sacf-linux-netem-guarded-binding-v1",
        {"policy": cql_policy_binding, "ood": implicit_ood_binding},
    )
    guarded_ppo_binding = matrix_domain_hash(
        "sacf-linux-netem-guarded-binding-v1",
        {"policy": ppo_policy_binding, "ood": ppo_ood_binding},
    )
    return {
        "state_schema_hash": ppo_builder.schema_hash,
        "state_stats_hash": ppo_builder.stats_hash,
        "action_schema_hash": current_action_hash,
        "ppo_model_reward_schema_hash": ppo_reward_hash,
        "cql_model_reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
        "runtime_transition_reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
        "ppo_primary_model_sha256": ppo_freeze.primary_artifact_sha256,
        "cql_primary_model_sha256": cql_freeze.primary_artifact_sha256,
        "ppo_model_freeze_manifest_hash": ppo_freeze.freeze_manifest_hash,
        "cql_model_freeze_manifest_hash": cql_freeze.freeze_manifest_hash,
        "ppo_ood_detector_hash": detector.detector_hash,
        "cql_ood_detector_hash": cql_detector.detector_hash,
        "ppo_policy_artifact_binding_hash": ppo_policy_binding,
        "cql_policy_artifact_binding_hash": cql_policy_binding,
        "ppo_ood_artifact_binding_hash": ppo_ood_binding,
        "cql_ood_artifact_binding_hash": implicit_ood_binding,
        "expected_runtime_method_binding_hashes": {
            "ppo:Guarded": guarded_ppo_binding,
            "cql:Guarded": guarded_cql_binding,
            "cql:OfflineQ": cql_policy_binding,
        },
    }


def _derived_config(
    base: dict[str, object],
    *,
    spec: AblationSpec,
    destination: Path,
) -> None:
    raw = copy.deepcopy(base)
    raw["run_id"] = "auto"
    raw["methods"] = [spec.runtime_method]
    real = raw.get("real_protocols")
    if not isinstance(real, dict):
        raise ValueError("base experiment config has no real_protocols mapping")
    real["enabled"] = True
    real["execution_scope"] = "linux_netem"
    real["methods"] = [spec.runtime_method]
    raw["surrogate"] = False
    raw["ablation_binding"] = spec.to_dict()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".yaml.tmp")
    temporary.write_text(
        yaml.safe_dump(raw, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    temporary.replace(destination)


@contextmanager
def _ablation_environment(spec_path: Path) -> Iterator[None]:
    previous = os.environ.get(DEPLOYABLE_ABLATION_ENV)
    os.environ[DEPLOYABLE_ABLATION_ENV] = str(spec_path.resolve())
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(DEPLOYABLE_ABLATION_ENV, None)
        else:
            os.environ[DEPLOYABLE_ABLATION_ENV] = previous


def _linux_arguments(
    args: argparse.Namespace,
    *,
    spec: AblationSpec,
    config_path: Path,
    run_root: Path,
    condition: dict[str, object] | None = None,
    resume: bool | None = None,
) -> list[str]:
    values = [
        "--config", str(config_path),
        "--output", str(run_root),
        "--topology-prefix", f"abl{_slug(spec.variant)[:5]}",
        "--timeout-s", str(args.timeout_s),
        "--minimum-free-gib", str(args.minimum_free_gib),
        "--bootstrap-replicates", str(args.bootstrap_replicates),
    ]
    if args.apply:
        values.append("--apply")
    if args.resume if resume is None else resume:
        values.append("--resume")
    if args.project_config is not None:
        values.extend(["--project-config", str(args.project_config.resolve())])
    if condition is None:
        selections = (
            (args.only_profile, "--only-profile"),
            (args.only_transport, "--only-transport"),
            (args.only_size, "--only-size"),
            (args.only_content, "--only-content"),
            (getattr(args, "only_repetition", None), "--only-repetition"),
        )
    else:
        selections = (
            ([condition["network_profile"]], "--only-profile"),
            ([condition["transport"]], "--only-transport"),
            ([condition["file_size_mib"]], "--only-size"),
            ([condition["data_type"]], "--only-content"),
            ([condition["repetition"]], "--only-repetition"),
        )
    for selected, option in selections:
        if selected:
            values.append(option)
            values.extend(str(value) for value in selected)
    if spec.model_source == "cql":
        values.extend([
            "--candidate-registry-root", str(args.candidate_registry_root.resolve()),
            "--candidate-id", args.candidate_id,
        ])
    elif spec.model_source == "ppo":
        values.extend(["--ppo-model-dir", str(args.ppo_model_dir.resolve())])
        detector = args.ood_detector_path or args.ppo_model_dir / "ood_detector.json"
        values.extend(["--ood-detector-path", str(detector.resolve())])
    return values


def run_campaign(args: argparse.Namespace) -> dict[str, object]:
    if getattr(args, "retry_failed", False):
        raise ValueError(
            "--retry-failed is forbidden for a balanced ablation campaign; "
            "use a new output root and run the complete frozen schedule"
        )
    campaign = load_ablation_campaign(args.config)
    if args.bootstrap_replicates is None:
        args.bootstrap_replicates = campaign.bootstrap_replicates
    if args.bootstrap_replicates < 100:
        raise ValueError("bootstrap replicates must be at least 100")
    specs = build_ablation_specs(campaign)
    deployable = [spec for spec in specs if spec.execution_class == "linux_real_deployable"]
    by_variant = {spec.variant: spec for spec in specs}
    repository = Path(__file__).resolve().parents[2]
    if args.apply:
        _require_clean(repository)
    execution_commit = _git_commit(repository)
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load(campaign.base_experiment_config.read_text(encoding="utf-8"))
    if not isinstance(base, dict):
        raise ValueError("base experiment configuration must be a mapping")
    experiment = load_experiment_config(campaign.base_experiment_config)
    if args.ppo_model_dir is None or args.candidate_registry_root is None or args.candidate_id is None:
        raise ValueError("ablation campaign requires frozen PPO and active CQL bindings")
    cql_model_dir = _cql_model_dir(args.candidate_registry_root.resolve(), args.candidate_id)
    training_commits = {
        "ppo": _training_commit(args.ppo_model_dir.resolve()),
        "cql": _training_commit(cql_model_dir),
    }
    model_freezes = {
        "ppo": verify_model_freeze_manifest(args.ppo_model_dir.resolve()).freeze_manifest_hash,
        "cql": verify_model_freeze_manifest(cql_model_dir).freeze_manifest_hash,
    }
    model_contract = _validate_campaign_model_bindings(
        ppo_model_dir=args.ppo_model_dir.resolve(),
        cql_model_dir=cql_model_dir,
        ood_detector_path=(
            None if args.ood_detector_path is None else args.ood_detector_path.resolve()
        ),
    )
    for spec in specs:
        write_spec(root / "specs" / f"{_slug(spec.variant)}.json", spec)
        if spec.execution_class == "linux_real_deployable":
            _derived_config(
                base,
                spec=spec,
                destination=root / "derived_configs" / f"{_slug(spec.variant)}.yaml",
            )
    schedule = build_balanced_execution_schedule(
        campaign=campaign,
        experiment=experiment,
        specs=specs,
        only_profiles=args.only_profile,
        only_transports=args.only_transport,
        only_sizes=args.only_size,
        only_contents=args.only_content,
        only_repetitions=args.only_repetition,
    )
    schedule_path = root / "real_execution_schedule.json"
    if schedule_path.is_file():
        existing_schedule = json.loads(schedule_path.read_text(encoding="utf-8"))
        if existing_schedule != schedule:
            raise RuntimeError("ablation resume schedule differs from the frozen balanced order")
        if not args.resume:
            raise FileExistsError(schedule_path)
    else:
        atomic_write_json(schedule_path, schedule)
    journal_path = root / "real_execution_journal.json"
    scheduled_invocations, events, completed_prefix, pending_started = (
        _load_execution_journal_state(journal_path, schedule)
    )

    from sacf_rl.ablations.surrogate_only import run_no_safety_mask_campaign

    no_safety_spec = by_variant["No-Safety-Mask"]
    no_safety_root = root / "surrogate_runs" / _slug(no_safety_spec.variant)
    # Freeze the isolated plan before any real transfer. Its target transport
    # affects surrogate telemetry only and never claims a real protocol path.
    no_safety_plan = run_no_safety_mask_campaign(
        spec=no_safety_spec,
        experiment_config_path=campaign.base_experiment_config,
        output=no_safety_root,
        cql_model_dir=cql_model_dir,
        candidate_id=args.candidate_id,
        execution_git_commit=execution_commit,
        training_git_commit=training_commits["cql"],
        project_config_path=args.project_config,
        only_profiles=args.only_profile,
        only_transports=args.only_transport,
        only_sizes=args.only_size,
        only_contents=args.only_content,
        only_repetitions=args.only_repetition,
        apply=False,
        resume=args.resume or (no_safety_root / "plan.json").is_file(),
        retry_failed=args.retry_failed,
    )
    results: dict[str, object] = {
        spec.variant: {
            "status": "planned_balanced_single_repetition_units",
            "scheduled_units": int(schedule["condition_count"]),
        }
        for spec in deployable
    }
    results["No-Safety-Mask"] = no_safety_plan
    plan_manifest: dict[str, object] = {
        "schema_version": 2,
        "campaign_id": campaign.campaign_id,
        "campaign_config": str(Path(args.config).resolve()),
        "campaign_config_sha256": sha256_file(args.config),
        "base_experiment_config": str(campaign.base_experiment_config),
        "base_experiment_config_sha256": sha256_file(campaign.base_experiment_config),
        "execution_git_commit": execution_commit,
        "training_model_git_commits": training_commits,
        "model_freeze_manifest_hashes": model_freezes,
        "frozen_model_contract": model_contract,
        "specifications": [spec.to_dict() for spec in specs],
        "real_scheduled_variants": [spec.variant for spec in deployable],
        "real_execution_order_design": schedule["design"],
        "real_execution_schedule_hash": schedule["schedule_hash"],
        "real_execution_schedule_sha256": sha256_file(schedule_path),
        "real_execution_schedule": schedule_path.name,
        "surrogate_only_variants": ["No-Safety-Mask"],
        "surrogate_transport_filter_handling": "target_conditioning_only_no_real_protocol",
        "apply": bool(args.apply),
        "run_status": "planned" if not args.apply else "running",
        "results": results,
    }
    atomic_write_json(root / "ablation_plan_manifest.json", plan_manifest)
    if not args.apply:
        return {"status": "dry_run", "plan": plan_manifest}

    from sacf_rl.experiments.linux_netem_runner import build_parser as linux_parser
    from sacf_rl.experiments.linux_netem_runner import run as linux_run

    invocation_counts = {spec.variant: 0 for spec in deployable}
    for invocation in scheduled_invocations[:completed_prefix]:
        unsigned = invocation["unsigned"]
        if not isinstance(unsigned, dict):
            raise RuntimeError("internal balanced invocation binding is malformed")
        invocation_counts[str(unsigned["variant"])] += 1
    for ordinal in range(completed_prefix, len(scheduled_invocations)):
        invocation = scheduled_invocations[ordinal]
        invocation_unsigned = invocation["unsigned"]
        condition = invocation["condition"]
        if not isinstance(invocation_unsigned, dict) or not isinstance(condition, dict):
            raise RuntimeError("internal balanced invocation binding is malformed")
        spec = by_variant[str(invocation_unsigned["variant"])]
        invocation_key = str(invocation["invocation_key"])
        recovering_pending = pending_started is not None and ordinal == completed_prefix
        if recovering_pending:
            attempt_number = int(pending_started["attempt_number"])
        else:
            attempt_number = 1
            started = {
                **invocation_unsigned,
                "invocation_key": invocation_key,
                "attempt_number": attempt_number,
                "phase": "started",
            }
            events.append(started)
            _write_execution_journal(journal_path, schedule["schedule_hash"], events)
        derived = root / "derived_configs" / f"{_slug(spec.variant)}.yaml"
        run_root = root / "runs" / _slug(spec.variant)
        child_recovery: dict[str, object] = {}
        child_plan = run_root / "full_matrix_plan.json"
        if run_root.exists() and not child_plan.is_file():
            if not recovering_pending:
                raise RuntimeError(
                    "ablation child root exists without an immutable matrix plan"
                )
            quarantine_root = root / "recovery_quarantine"
            quarantine_root.mkdir(parents=True, exist_ok=True)
            quarantine = quarantine_root / (
                f"{_slug(spec.variant)}-{invocation_key[:16]}"
            )
            if quarantine.exists():
                raise RuntimeError(
                    "ablation child recovery quarantine already exists"
                )
            partial_hash = hash_path(run_root)
            run_root.replace(quarantine)
            child_recovery = {
                "recovered_partial_child_root": str(
                    quarantine.relative_to(root).as_posix()
                ),
                "recovered_partial_child_tree_hash": partial_hash,
            }
        try:
            child_args = linux_parser().parse_args(
                _linux_arguments(
                    args,
                    spec=spec,
                    config_path=derived,
                    run_root=run_root,
                    condition=condition,
                    # A pending parent start can precede the child's mkdir.  In
                    # that earliest crash window there is no child state to
                    # reconcile, so start the child inside the same parent
                    # attempt.  Once a child root exists, --resume is mandatory
                    # and validates/reuses its immutable attempt ledger.
                    resume=run_root.exists(),
                )
            )
            with _ablation_environment(root / "specs" / f"{_slug(spec.variant)}.json"):
                child_result = linux_run(child_args)
            if child_result.get("status") != "complete":
                raise RuntimeError(
                    "balanced ablation child invocation did not reach a complete terminal"
                )
        except BaseException as exc:
            events.append({
                **invocation_unsigned,
                "invocation_key": invocation_key,
                "attempt_number": attempt_number,
                "phase": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                **child_recovery,
            })
            _write_execution_journal(journal_path, schedule["schedule_hash"], events)
            raise
        events.append({
            **invocation_unsigned,
            "invocation_key": invocation_key,
            "attempt_number": attempt_number,
            "phase": "completed",
            "child_status": child_result.get("status"),
            "selected": child_result.get("selected"),
            "successful": child_result.get("successful"),
            **child_recovery,
        })
        _write_execution_journal(journal_path, schedule["schedule_hash"], events)
        pending_started = None
        invocation_counts[spec.variant] += 1
    for spec in deployable:
        results[spec.variant] = {
            "status": "complete",
            "single_repetition_invocations": invocation_counts[spec.variant],
            "run_root": str(root / "runs" / _slug(spec.variant)),
        }
    results["No-Safety-Mask"] = run_no_safety_mask_campaign(
        spec=no_safety_spec,
        experiment_config_path=campaign.base_experiment_config,
        output=no_safety_root,
        cql_model_dir=cql_model_dir,
        candidate_id=args.candidate_id,
        execution_git_commit=execution_commit,
        training_git_commit=training_commits["cql"],
        project_config_path=args.project_config,
        only_profiles=args.only_profile,
        only_transports=args.only_transport,
        only_sizes=args.only_size,
        only_contents=args.only_content,
        only_repetitions=args.only_repetition,
        apply=True,
        resume=True,
        retry_failed=args.retry_failed,
    )
    surrogate_complete = results["No-Safety-Mask"].get("status") == "complete"  # type: ignore[union-attr]
    plan_manifest["run_status"] = "complete" if surrogate_complete else "incomplete"
    plan_manifest["results"] = results
    plan_manifest["real_execution_journal"] = journal_path.name
    plan_manifest["real_execution_journal_sha256"] = sha256_file(journal_path)
    atomic_write_json(root / "ablation_plan_manifest.json", plan_manifest)
    final_manifest = collate_ablation_artifacts(
        campaign_root=root,
        specs=specs,
        execution_commit=execution_commit,
        training_model_commits=training_commits,
        seed=int(base["seed"]),
        bootstrap_replicates=args.bootstrap_replicates,
    )
    return {
        "status": "complete" if surrogate_complete else "incomplete",
        "plan": plan_manifest,
        "manifest": final_manifest,
    }


def summarize_campaign(args: argparse.Namespace) -> dict[str, object]:
    campaign = load_ablation_campaign(args.config)
    bootstrap_replicates = (
        campaign.bootstrap_replicates
        if args.bootstrap_replicates is None
        else args.bootstrap_replicates
    )
    if bootstrap_replicates < 100:
        raise ValueError("bootstrap replicates must be at least 100")
    specs = build_ablation_specs(campaign)
    plan_path = args.output.resolve() / "ablation_plan_manifest.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    return collate_ablation_artifacts(
        campaign_root=args.output,
        specs=specs,
        execution_commit=str(plan["execution_git_commit"]),
        training_model_commits=dict(plan["training_model_git_commits"]),
        seed=int(yaml.safe_load(campaign.base_experiment_config.read_text(encoding="utf-8"))["seed"]),
        bootstrap_replicates=bootstrap_replicates,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m sacf_rl.ablations")
    sub = parser.add_subparsers(dest="command", required=True)

    def common(item: argparse.ArgumentParser) -> None:
        item.add_argument("--config", type=Path, required=True)
        item.add_argument("--output", type=Path, required=True)
        item.add_argument("--bootstrap-replicates", type=int)

    run_parser = sub.add_parser("run")
    common(run_parser)
    run_parser.add_argument("--project-config", type=Path)
    run_parser.add_argument("--ppo-model-dir", type=Path, required=True)
    run_parser.add_argument("--candidate-registry-root", type=Path, required=True)
    run_parser.add_argument("--candidate-id", required=True)
    run_parser.add_argument("--ood-detector-path", type=Path)
    run_parser.add_argument("--apply", action="store_true")
    run_parser.add_argument("--resume", action="store_true")
    run_parser.add_argument(
        "--retry-failed",
        action="store_true",
        help="rejected: failed balanced campaigns require a new output root and full pass",
    )
    run_parser.add_argument("--only-profile", nargs="+")
    run_parser.add_argument("--only-transport", nargs="+")
    run_parser.add_argument("--only-size", nargs="+", type=int)
    run_parser.add_argument("--only-content", nargs="+")
    run_parser.add_argument("--only-repetition", nargs="+", type=int)
    run_parser.add_argument("--timeout-s", type=float, default=300.0)
    run_parser.add_argument("--minimum-free-gib", type=float, default=0.0)
    run_parser.set_defaults(handler=run_campaign)

    summary_parser = sub.add_parser("summarize")
    common(summary_parser)
    summary_parser.set_defaults(handler=summarize_campaign)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    payload = args.handler(args)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0
