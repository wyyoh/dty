from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import threading

import pytest
import yaml

from sacf_rl.common.hashing import sha256_file
from sacf_rl.cli import build_parser as build_cli_parser
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.experiments.matrix_artifacts import AttemptJournal, atomic_write_json
from sacf_rl.experiments.matrix_plan import (
    PLAN_HASH_DOMAIN,
    ConditionSpec,
    build_matrix_plan,
    domain_hash,
    stable_task_key,
)
from sacf_rl.experiments.linux_netem_runner import (
    _bind_project_snapshot_to_plan,
    build_parser as build_netem_parser,
    run,
)
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH, TrajectoryBuffer
from sacf_rl.online.learner import train_conservative_offline_q
from sacf_rl.online.registry import (
    CANDIDATE_EVALUATION_DOMAIN,
    CANDIDATE_EVALUATION_SCOPE,
    CandidateRegistry,
)
from sacf_rl.online.trajectory_lineage import (
    FORMAL_METHODS,
    load_formal_export_manifest,
)
from sacf_rl.tests.formal_lineage_fixture import (
    formal_manifest_for_records,
    registered_formal_manifest_for_records,
)
from sacf_rl.tests.test_online_shadow import trajectory
from scripts.export_effective_transitions import (
    _resolved_matrix_contract,
    _validate_plan,
    _validate_plan_against_resolved,
    export_dataset,
)


def _formal_run(
    root: Path,
    *,
    complete_exposure: bool = True,
    include_noncontract_profile: bool = False,
) -> None:
    builder = StateBuilder()
    action_hash = ActionCodec().schema_hash
    config_hash = "b" * 64
    profiles = (
        ("bandwidth_drop", "stable_good")
        if include_noncontract_profile
        else ("bandwidth_drop",)
    )
    condition_dimensions = [
        (profile, transport)
        for profile in profiles
        for transport in ("tls", "quic")
    ]
    conditions = [
        ConditionSpec(
            scenario_id=f"formal-{profile}-{transport}",
            condition_hash=domain_hash(
                "test-formal-condition-v1", {"profile": profile, "transport": transport}
            ),
            network_profile=profile,
            transport=transport,
            file_size_mib=4,
            data_type="incompressible",
            repetition=0,
            comparison_seed=20260729 + index,
            domain_label="in_domain",
        )
        for index, (profile, transport) in enumerate(condition_dimensions)
    ]
    plan = build_matrix_plan(
        conditions,
        methods=FORMAL_METHODS,
        base_seed=20260729,
        git_commit="a" * 40,
        config_hash=config_hash,
        model_binding_hashes={method: domain_hash("test-model-v1", method) for method in FORMAL_METHODS},
        action_schema_hash=action_hash,
        state_schema_hash=builder.schema_hash,
        state_stats_hash=builder.stats_hash,
        timeout_s=300.0,
    )
    project_config_hash = domain_hash("test-project-config-v1", {"fixture": "formal"})
    security_policy_hash = domain_hash("test-security-policy-v1", {"fixture": "formal"})
    plan = _bind_project_snapshot_to_plan(
        plan,
        {
            "project_config_hash": project_config_hash,
            "security_policy_hash": security_policy_hash,
        },
    )
    journal = AttemptJournal(root)
    for task in plan["tasks"]:
        number, attempt_dir = journal.allocate(task)
        transfer_id = f"formal-{task['global_index']}"
        record = replace(
            trajectory(2, state_builder=builder),
            episode_id=transfer_id,
            transition_id=0,
            scenario_id=str(task["scenario_id"]),
            network_profile=str(task["network_profile"]),
            seed=int(task["comparison_seed"]),
            terminated=True,
        )
        (attempt_dir / "transitions.jsonl").write_text(
            json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        atomic_write_json(
            attempt_dir / "netem_commands.json",
            [{"segment": 0}, {"segment": 1}],
        )
        applied = [0, 1] if complete_exposure else [0]
        atomic_write_json(
            attempt_dir / "netem_schedule.json",
            [{"segment": segment} for segment in applied],
        )
        observed = applied
        blocks = [{
            "block_id": 0,
            "netem_segment_overlap": json.dumps(
                [{"segment": segment, "overlap_ns": 10} for segment in observed],
                separators=(",", ":"),
            ),
        }]
        journal.commit(
            task,
            attempt_number=number,
            attempt_dir=attempt_dir,
            transfer={
                **task,
                "transfer_id": transfer_id,
                "status": "ok",
                "completed": True,
                "hash_match": True,
                "source_sha256": "f" * 64,
                "destination_sha256": "f" * 64,
                "execution_scope": "linux_three_namespace_netem",
                "network_execution": "linux_netns_veth_tc_netem",
                "measurement_class": "controlled_emulation",
                "result_class": "wsl2_netns_netem_real_protocol",
                "key_mode": "secure_random",
                "predictable_test_key": False,
                "security_claim_eligible": True,
                "security_evidence_complete": True,
                "security_violations": 0,
                "illegal_actions": 0,
                "hash_failures": 0,
                "authentication_failures": 0,
                "reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
                "timeout_s": 300.0,
                "blocks": 1,
                "dynamic_policy_decisions": 1,
                "receiver_confirmed_blocks": 1,
                "netem_segment_indices_expected": "[0,1]",
                "netem_segment_indices_applied": json.dumps(applied, separators=(",", ":")),
                "netem_segment_indices_observed": json.dumps(observed, separators=(",", ":")),
                "profile_exposure_complete": complete_exposure,
                "dynamic_claim_eligible": complete_exposure,
            },
            blocks=blocks,
        )

    contract = {
        "profiles": ["bandwidth_drop"],
        "transports": ["tls", "quic"],
        "file_sizes_mib": [4],
        "data_types": ["incompressible"],
        "methods": list(FORMAL_METHODS),
        "require_profile_exposure_complete": True,
        "require_exact_segment_sets": True,
    }
    root_files = {
        "full_matrix_plan.json": plan,
        "selection_scope.json": {
            "schema_version": 1,
            "plan_hash": plan["plan_hash"],
            "selected_task_count": len(plan["tasks"]),
            "selected_task_keys": sorted(task["task_key"] for task in plan["tasks"]),
        },
        "resolved_config.json": {
            "schema_version": 1,
            "plan_hash": plan["plan_hash"],
            "execution_scope": "linux_three_namespace_netem",
            "apply_requested": True,
            "project_config_hash": project_config_hash,
            "security_policy_hash": security_policy_hash,
            "network_profiles": list(profiles),
            "linux_netem_profiles": list(profiles),
            "methods": list(FORMAL_METHODS),
            "file_sizes_mib": [4],
            "data_types": ["incompressible"],
            "repetitions": 1,
            "superblock_size": 4 * 1024 * 1024,
            "real_protocols": {
                "enabled": True,
                "execution_scope": "linux_netem",
                "methods": list(FORMAL_METHODS),
                "transports": ["tls", "quic"],
                "file_sizes_mib": [4],
                "data_types": ["incompressible"],
            },
            "formal_transition_export": {"dynamic_exposure_contract": contract},
        },
        "skipped.json": [],
    }
    for name, payload in root_files.items():
        atomic_write_json(root / name, payload)
    journal.register_files(root / name for name in root_files)
    journal.publish_attempt_history()


def test_formal_export_binds_complete_matrix_and_source(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _formal_run(root)
    output = tmp_path / "formal.jsonl"
    manifest = export_dataset(root, output, require_complete_matrix=True)

    assert manifest["formal_export"] is True
    assert manifest["attempt_count"] == 6
    assert manifest["record_count"] == 6
    assert manifest["dynamic_exposure_task_count"] == 6
    assert manifest["methods"] == list(FORMAL_METHODS)
    loaded = load_formal_export_manifest(
        output.with_suffix(".jsonl.manifest.json"),
        dataset_path=output,
        require_source=True,
    )
    assert loaded["manifest_hash"] == manifest["manifest_hash"]


def test_formal_export_enforces_dynamic_contract_as_complete_matrix_subset(
    tmp_path: Path,
) -> None:
    root = tmp_path / "run-subset"
    _formal_run(root, include_noncontract_profile=True)
    output = tmp_path / "formal-subset.jsonl"
    manifest = export_dataset(root, output, require_complete_matrix=True)

    assert manifest["attempt_count"] == 12
    assert manifest["dynamic_exposure_task_count"] == 6
    assert manifest["network_profiles"] == ["bandwidth_drop", "stable_good"]


def test_formal_export_rejects_resigned_plan_truncated_against_resolved_config(
    tmp_path: Path,
) -> None:
    root = tmp_path / "run-truncated"
    _formal_run(root, include_noncontract_profile=True)
    plan_path = root / "full_matrix_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    tasks = [
        task for task in plan["tasks"]
        if task["network_profile"] == "bandwidth_drop"
    ]
    for global_index, task in enumerate(tasks):
        task["global_index"] = global_index
    analysis = [
        row for row in plan["analysis_only"]
        if row["network_profile"] == "bandwidth_drop"
    ]
    plan["tasks"] = tasks
    plan["analysis_only"] = analysis
    plan["scenario_count"] = len(analysis)
    plan["deployable_transfer_count"] = len(tasks)
    plan["analysis_only_count"] = len(analysis)
    plan.pop("plan_hash")
    plan["plan_hash"] = domain_hash(PLAN_HASH_DOMAIN, plan)
    atomic_write_json(plan_path, plan)

    scope_path = root / "selection_scope.json"
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    scope["plan_hash"] = plan["plan_hash"]
    scope["selected_task_keys"] = sorted(task["task_key"] for task in tasks)
    scope["selected_task_count"] = len(tasks)
    atomic_write_json(scope_path, scope)
    resolved_path = root / "resolved_config.json"
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    resolved["plan_hash"] = plan["plan_hash"]
    atomic_write_json(resolved_path, resolved)
    root_manifest_path = root / "manifest.json"
    root_manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
    for path in (plan_path, scope_path, resolved_path):
        relative = path.relative_to(root).as_posix()
        root_manifest["files"][relative] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    atomic_write_json(root_manifest_path, root_manifest)

    with pytest.raises(RuntimeError, match="resolved-config Cartesian contract"):
        export_dataset(
            root,
            tmp_path / "truncated.jsonl",
            require_complete_matrix=True,
        )


def test_runner_preserves_config_hashed_dynamic_contract_in_resolved_snapshot(
    tmp_path: Path,
) -> None:
    source = Path(__file__).resolve().parents[1] / "configs" / "experiment_wsl_smoke.yaml"
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    contract = {
        "profiles": ["bandwidth_drop"],
        "transports": ["tls", "quic"],
        "file_sizes_mib": [48],
        "data_types": ["incompressible"],
        "methods": list(FORMAL_METHODS),
        "require_profile_exposure_complete": True,
        "require_exact_segment_sets": True,
    }
    raw["formal_transition_export"] = {"dynamic_exposure_contract": contract}
    config = tmp_path / "experiment.yaml"
    config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    output = tmp_path / "dry"

    result = run(build_netem_parser().parse_args([
        "--config", str(config),
        "--output", str(output),
        "--only-profile", "stable_good",
        "--only-transport", "tls",
        "--only-method", "FCST",
        "--only-size", "1",
        "--only-content", "mixed",
    ]))

    assert result["status"] == "dry_run"
    resolved = json.loads((output / "resolved_config.json").read_text(encoding="utf-8"))
    assert resolved["formal_transition_export"] == {
        "dynamic_exposure_contract": contract
    }
    root_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert root_manifest["files"]["resolved_config.json"]["sha256"] == sha256_file(
        output / "resolved_config.json"
    )


def test_formal_collection_config_has_exact_task_transition_and_exposure_counts() -> None:
    config = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "experiment_wsl_cql_collection.yaml"
    )
    raw = yaml.safe_load(config.read_text(encoding="utf-8"))
    profiles = raw["network_profiles"]
    transports = raw["real_protocols"]["transports"]
    sizes = raw["file_sizes_mib"]
    data_types = raw["data_types"]
    methods = raw["methods"]
    repetitions = int(raw["repetitions"])
    resolved = dict(raw)
    resolved["linux_netem_profiles"] = list(profiles)
    resolved["project_config_hash"] = "a" * 64
    resolved["security_policy_hash"] = "b" * 64
    matrix_contract = _resolved_matrix_contract(resolved)
    contract = raw["formal_transition_export"]["dynamic_exposure_contract"]
    dynamic_task_count = (
        len(contract["profiles"])
        * len(contract["transports"])
        * len(contract["file_sizes_mib"])
        * len(contract["data_types"])
        * repetitions
        * len(contract["methods"])
    )

    assert matrix_contract["profiles"] == sorted(profiles)
    assert matrix_contract["transports"] == sorted(transports)
    assert matrix_contract["file_sizes_mib"] == sorted(sizes)
    assert matrix_contract["data_types"] == sorted(data_types)
    assert matrix_contract["methods"] == sorted(methods)
    assert matrix_contract["task_count"] == 288
    assert matrix_contract["transition_count"] == 1224
    assert dynamic_task_count == 12


def test_formal_collection_production_plan_has_canonical_scoped_task_keys(
    tmp_path: Path,
) -> None:
    config = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "experiment_wsl_cql_collection.yaml"
    )
    output = tmp_path / "production-plan"
    result = run(build_netem_parser().parse_args([
        "--config",
        str(config),
        "--output",
        str(output),
    ]))

    assert result["status"] == "dry_run"
    assert result["planned_deployable"] == 288
    plan = json.loads((output / "full_matrix_plan.json").read_text(encoding="utf-8"))
    resolved = json.loads((output / "resolved_config.json").read_text(encoding="utf-8"))
    tasks = _validate_plan(plan)
    contract = _resolved_matrix_contract(resolved)
    _validate_plan_against_resolved(plan, tasks, contract)
    assert len(tasks) == 288
    assert all(task["project_config_hash"] == plan["project_config_hash"] for task in tasks)
    assert all(task["security_policy_hash"] == plan["security_policy_hash"] for task in tasks)
    tampered_resolved = dict(resolved)
    tampered_resolved["project_config_hash"] = "0" * 64
    with pytest.raises(RuntimeError, match="resolved-config project/security"):
        _validate_plan_against_resolved(
            plan,
            tasks,
            _resolved_matrix_contract(tampered_resolved),
        )


@pytest.mark.parametrize("field", ["project_config_hash", "security_policy_hash"])
def test_formal_collection_rejects_resigned_scoped_task_identity_tamper(
    tmp_path: Path,
    field: str,
) -> None:
    config = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "experiment_wsl_cql_collection.yaml"
    )
    output = tmp_path / f"tampered-production-plan-{field}"
    run(build_netem_parser().parse_args([
        "--config",
        str(config),
        "--output",
        str(output),
    ]))
    plan = json.loads((output / "full_matrix_plan.json").read_text(encoding="utf-8"))
    invalid_global = json.loads(json.dumps(plan))
    invalid_global[field] = "invalid"
    invalid_global.pop("plan_hash")
    invalid_global["plan_hash"] = domain_hash(PLAN_HASH_DOMAIN, invalid_global)
    with pytest.raises(RuntimeError, match="project/security bindings are invalid"):
        _validate_plan(invalid_global)

    plan["tasks"][0][field] = "0" * 64
    plan["tasks"][0]["task_key"] = stable_task_key(plan["tasks"][0])
    plan.pop("plan_hash")
    plan["plan_hash"] = domain_hash(PLAN_HASH_DOMAIN, plan)

    with pytest.raises(RuntimeError, match="task differs from global bindings"):
        _validate_plan(plan)


def test_offline_learn_minimum_records_1224_fails_before_training(tmp_path: Path) -> None:
    buffer = TrajectoryBuffer(capacity=6)
    for index in range(6):
        buffer.append(trajectory(index))
    transitions = tmp_path / "too-small.jsonl"
    assert buffer.export_jsonl(transitions) == 6
    args = build_cli_parser().parse_args([
        "offline-learn",
        "--trajectories",
        str(transitions),
        "--registry-root",
        str(tmp_path / "registry"),
        "--minimum-records",
        "1224",
    ])

    with pytest.raises(ValueError, match=r"6 records; minimum_records=1224"):
        args.handler(args)


def test_formal_export_rejects_missing_task_skip_tamper_and_exposure(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    _formal_run(missing)
    root_manifest_path = missing / "manifest.json"
    root_manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
    root_manifest["attempts"].pop(next(iter(root_manifest["attempts"])))
    atomic_write_json(root_manifest_path, root_manifest)
    with pytest.raises(RuntimeError, match="lacks an effective|coverage differs"):
        export_dataset(missing, tmp_path / "missing.jsonl", require_complete_matrix=True)

    skipped = tmp_path / "skipped"
    _formal_run(skipped)
    atomic_write_json(skipped / "skipped.json", [{"reason": "fixture"}])
    root_manifest = json.loads((skipped / "manifest.json").read_text(encoding="utf-8"))
    root_manifest["files"]["skipped.json"] = {
        "bytes": (skipped / "skipped.json").stat().st_size,
        "sha256": sha256_file(skipped / "skipped.json"),
    }
    atomic_write_json(skipped / "manifest.json", root_manifest)
    with pytest.raises(RuntimeError, match="empty skipped"):
        export_dataset(skipped, tmp_path / "skipped.jsonl", require_complete_matrix=True)

    tampered = tmp_path / "tampered"
    _formal_run(tampered)
    transition_path = next(tampered.glob("attempts/*/attempt-*/transitions.jsonl"))
    transition_path.write_text(transition_path.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest hash mismatch"):
        export_dataset(tampered, tmp_path / "tampered.jsonl", require_complete_matrix=True)

    exposure = tmp_path / "exposure"
    _formal_run(exposure, complete_exposure=False)
    with pytest.raises(RuntimeError, match="segment|exposure"):
        export_dataset(exposure, tmp_path / "exposure.jsonl", require_complete_matrix=True)


def test_candidate_authorization_revalidates_frozen_formal_lineage(tmp_path: Path) -> None:
    records = [trajectory(index) for index in range(6)]
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, directory = registry.allocate_directory()
    source_root = tmp_path / "formal-training-source"
    metadata = train_conservative_offline_q(
        records,
        directory,
        threading.Event(),
        epochs=1,
        trajectory_manifest=registered_formal_manifest_for_records(
            records,
            source_root,
        ),
    )
    registry.register_candidate(
        candidate_id,
        directory,
        action_schema_hash=str(metadata["action_schema_hash"]),
        state_schema_hash=str(metadata["state_schema_hash"]),
        state_stats_hash=str(metadata["state_stats_hash"]),
        reward_schema_hash=str(metadata["reward_schema_hash"]),
        metadata=metadata,
    )
    freeze = json.loads(
        (directory / "model_freeze_manifest.json").read_text(encoding="utf-8")
    )
    assert freeze["bindings"]["trajectory_manifest_hash"] == metadata[
        "trajectory_manifest_hash"
    ]
    authorization = registry.authorize_candidate_evaluation(
        candidate_id,
        execution_scope=CANDIDATE_EVALUATION_SCOPE,
        domain_label=CANDIDATE_EVALUATION_DOMAIN,
        transport="tls",
        explicit_authorization=True,
    )
    assert authorization.trajectory_manifest_hash == metadata["trajectory_manifest_hash"]

    source_transition = next(source_root.glob("attempts/*/attempt-*/transitions.jsonl"))
    original_source_bytes = source_transition.read_bytes()
    source_transition.write_bytes(original_source_bytes + b"\n")
    with pytest.raises(PermissionError, match="source evidence"):
        registry.authorize_candidate_evaluation(
            candidate_id,
            execution_scope=CANDIDATE_EVALUATION_SCOPE,
            domain_label=CANDIDATE_EVALUATION_DOMAIN,
            transport="quic",
            explicit_authorization=True,
        )
    with pytest.raises(PermissionError, match="source evidence"):
        registry.candidate_evaluation_model_directory(
            authorization,
            execution_scope=CANDIDATE_EVALUATION_SCOPE,
            domain_label=CANDIDATE_EVALUATION_DOMAIN,
            transport="tls",
        )
    source_transition.write_bytes(original_source_bytes)

    lineage_path = directory / "trajectory_manifest.json"
    lineage = json.loads(lineage_path.read_text(encoding="utf-8"))
    lineage["record_count"] += 1
    atomic_write_json(lineage_path, lineage)
    with pytest.raises(ValueError, match="artifact set changed|lineage"):
        registry.authorize_candidate_evaluation(
            candidate_id,
            execution_scope=CANDIDATE_EVALUATION_SCOPE,
            domain_label=CANDIDATE_EVALUATION_DOMAIN,
            transport="quic",
            explicit_authorization=True,
        )


def test_public_trainer_rejects_structural_manifest_without_source(tmp_path: Path) -> None:
    records = [trajectory(index) for index in range(6)]
    with pytest.raises(ValueError, match="source run manifest changed"):
        train_conservative_offline_q(
            records,
            tmp_path / "candidate",
            threading.Event(),
            epochs=1,
            trajectory_manifest=formal_manifest_for_records(records),
        )
