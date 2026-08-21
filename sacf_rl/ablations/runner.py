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
from typing import Iterator, Sequence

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
from sacf_rl.common.provenance import atomic_write_json, verify_model_freeze_manifest
from sacf_rl.experiments.experiment_config import ExperimentConfig, load_experiment_config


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
    if args.retry_failed:
        values.append("--retry-failed")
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

    from sacf_rl.ablations.surrogate_only import run_no_safety_mask_campaign

    no_safety_spec = by_variant["No-Safety-Mask"]
    no_safety_root = root / "surrogate_runs" / _slug(no_safety_spec.variant)
    # Freeze the isolated plan before any real transfer. It deliberately has
    # no transport dimension, so --only-transport cannot relabel its output.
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
        "specifications": [spec.to_dict() for spec in specs],
        "real_scheduled_variants": [spec.variant for spec in deployable],
        "real_execution_order_design": schedule["design"],
        "real_execution_schedule_hash": schedule["schedule_hash"],
        "real_execution_schedule_sha256": sha256_file(schedule_path),
        "real_execution_schedule": schedule_path.name,
        "surrogate_only_variants": ["No-Safety-Mask"],
        "surrogate_transport_filter_handling": "not_applied_transport_dimension_absent",
        "apply": bool(args.apply),
        "run_status": "planned" if not args.apply else "running",
        "results": results,
    }
    atomic_write_json(root / "ablation_plan_manifest.json", plan_manifest)
    if not args.apply:
        return {"status": "dry_run", "plan": plan_manifest}

    from sacf_rl.experiments.linux_netem_runner import build_parser as linux_parser
    from sacf_rl.experiments.linux_netem_runner import run as linux_run

    journal_path = root / "real_execution_journal.json"
    if journal_path.is_file():
        journal = json.loads(journal_path.read_text(encoding="utf-8"))
        if not isinstance(journal, dict) or journal.get("schedule_hash") != schedule["schedule_hash"]:
            raise RuntimeError("real ablation execution journal belongs to another schedule")
        events = list(journal.get("events", []))
    else:
        events = []
    invocation_counts = {spec.variant: 0 for spec in deployable}
    for condition in schedule["conditions"]:  # type: ignore[union-attr]
        for order_entry in condition["variant_order"]:
            spec = by_variant[str(order_entry["variant"])]
            invocation_unsigned = {
                "schedule_hash": schedule["schedule_hash"],
                "condition_id": condition["condition_id"],
                "condition_ordinal": condition["condition_ordinal"],
                "network_profile": condition["network_profile"],
                "transport": condition["transport"],
                "file_size_mib": condition["file_size_mib"],
                "data_type": condition["data_type"],
                "repetition": condition["repetition"],
                "variant_position": order_entry["position"],
                "scheduled_invocation_ordinal": (
                    int(condition["condition_ordinal"]) * int(schedule["variant_count"])
                    + int(order_entry["position"])
                ),
                "variant_order_hash": condition["variant_order_hash"],
                "variant": spec.variant,
                "ablation_spec_hash": spec.canonical_hash,
            }
            invocation_key = _domain_hash(INVOCATION_HASH_DOMAIN, invocation_unsigned)
            attempt_number = 1 + sum(
                event.get("invocation_key") == invocation_key
                and event.get("phase") == "started"
                for event in events
                if isinstance(event, dict)
            )
            started = {
                **invocation_unsigned,
                "invocation_key": invocation_key,
                "attempt_number": attempt_number,
                "phase": "started",
            }
            events.append(started)
            atomic_write_json(journal_path, {
                "schema_version": 1,
                "schedule_hash": schedule["schedule_hash"],
                "events": events,
            })
            derived = root / "derived_configs" / f"{_slug(spec.variant)}.yaml"
            run_root = root / "runs" / _slug(spec.variant)
            try:
                child_args = linux_parser().parse_args(
                    _linux_arguments(
                        args,
                        spec=spec,
                        config_path=derived,
                        run_root=run_root,
                        condition=condition,
                        resume=args.resume or run_root.exists(),
                    )
                )
                with _ablation_environment(root / "specs" / f"{_slug(spec.variant)}.json"):
                    child_result = linux_run(child_args)
            except BaseException as exc:
                events.append({
                    **invocation_unsigned,
                    "invocation_key": invocation_key,
                    "attempt_number": attempt_number,
                    "phase": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                })
                atomic_write_json(journal_path, {
                    "schema_version": 1,
                    "schedule_hash": schedule["schedule_hash"],
                    "events": events,
                })
                raise
            events.append({
                **invocation_unsigned,
                "invocation_key": invocation_key,
                "attempt_number": attempt_number,
                "phase": "completed",
                "child_status": child_result.get("status"),
                "selected": child_result.get("selected"),
                "successful": child_result.get("successful"),
            })
            atomic_write_json(journal_path, {
                "schema_version": 1,
                "schedule_hash": schedule["schedule_hash"],
                "events": events,
            })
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
    run_parser.add_argument("--retry-failed", action="store_true")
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
