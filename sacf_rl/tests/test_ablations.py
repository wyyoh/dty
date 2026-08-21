from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from sacf_rl.ablations.runtime import (
    DEPLOYABLE_ABLATION_ENV,
    DeployableAblationRuntime,
    ablation_invocation_hash,
    runtime_from_environment,
    validate_ablation_invocation_binding,
)
from sacf_rl.ablations.runner import (
    INVOCATION_HASH_DOMAIN,
    _domain_hash,
    _derived_config,
    build_balanced_execution_schedule,
)
from sacf_rl.ablations import runner as ablation_runner
from sacf_rl.ablations.spec import (
    ABLATION_VARIANTS,
    AblationSpec,
    CONTENT_FEATURES,
    PROTOCOL_TELEMETRY_FEATURES,
    build_ablation_specs,
    load_ablation_campaign,
    write_spec,
)
from sacf_rl.ablations.statistics import (
    _validate_execution_journal,
    collate_ablation_artifacts,
)
from sacf_rl.ablations.surrogate_only import (
    NoSafetyMaskSurrogateEnv,
    _execute_episode,
    build_no_safety_mask_plan,
    no_safety_mask_for_test,
)
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import load_baselines
from sacf_rl.control_plane.policy_runner import PolicyRunner
from sacf_rl.control_plane.safety import SafetyShield
from sacf_rl.control_plane.state import FEATURE_NAMES, StateBuilder
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.experiments.experiment_config import load_experiment_config
from sacf_rl.experiments.linux_netem_runner import _endpoint_environments
from sacf_rl.experiments.matrix_plan import (
    PLAN_HASH_DOMAIN,
    domain_hash as matrix_domain_hash,
)
from sacf_rl.rl.network import load_network_profiles
from sacf_rl.data_plane.models import ApplicationCryptoProfile
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence
from sacf_rl.common.hashing import sha256_file


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ablation_wsl_full.yaml"


def _specs():
    return build_ablation_specs(load_ablation_campaign(CONFIG))


def test_catalog_contains_exact_nine_ablation_definitions() -> None:
    specs = _specs()
    assert tuple(spec.variant for spec in specs[1:]) == ABLATION_VARIANTS
    assert len({spec.canonical_hash for spec in specs}) == 10
    assert all(not spec.state_schema_mutated for spec in specs)
    assert all(not spec.action_schema_mutated for spec in specs)
    assert all(not spec.reward_mutated and not spec.retrain_model for spec in specs)
    assert next(spec for spec in specs if spec.variant == "No-content-feature").occluded_features == CONTENT_FEATURES
    assert next(spec for spec in specs if spec.variant == "No-protocol-telemetry").occluded_features == PROTOCOL_TELEMETRY_FEATURES


def test_derived_real_config_runs_only_the_variant_runtime_method(tmp_path: Path) -> None:
    import yaml

    campaign = load_ablation_campaign(CONFIG)
    base = yaml.safe_load(campaign.base_experiment_config.read_text(encoding="utf-8"))
    spec = next(spec for spec in _specs() if spec.variant == "No-RiskGuard")
    destination = tmp_path / "derived.yaml"
    _derived_config(base, spec=spec, destination=destination)
    derived = load_experiment_config(destination)
    assert derived.methods == ("OfflineQ",)
    assert derived.real_protocols.methods == ("OfflineQ",)
    assert derived.real_protocols.execution_scope == "linux_netem"


def test_no_safety_mask_is_surrogate_only_and_real_loader_fails_closed(tmp_path: Path) -> None:
    spec = next(spec for spec in _specs() if spec.variant == "No-Safety-Mask")
    path = tmp_path / "no-safety.json"
    write_spec(path, spec)
    codec = ActionCodec()
    mask = no_safety_mask_for_test(spec, backend="surrogate", codec=codec)
    assert mask.shape == (len(codec),) and bool(mask.all())
    with pytest.raises(PermissionError, match="real protocol"):
        no_safety_mask_for_test(spec, backend="tcp_tls13_netem", codec=codec)
    with pytest.raises(PermissionError, match="test-only"):
        runtime_from_environment(
            StateBuilder().freeze(), codec,
            environment={"SACF_DEPLOYABLE_ABLATION_SPEC": str(path)},
        )


def test_linux_runner_clears_ambient_ablation_and_sets_only_explicit_client_spec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(DEPLOYABLE_ABLATION_ENV, str(tmp_path / "ambient.json"))
    server, client = _endpoint_environments(None)
    assert DEPLOYABLE_ABLATION_ENV not in server
    assert DEPLOYABLE_ABLATION_ENV not in client

    spec_path = tmp_path / "task-bound.json"
    write_spec(spec_path, next(spec for spec in _specs() if spec.variant == "No-History"))
    server, client = _endpoint_environments(spec_path)
    assert DEPLOYABLE_ABLATION_ENV not in server
    assert client[DEPLOYABLE_ABLATION_ENV] == str(spec_path.resolve())


def test_deployable_ablation_invocation_is_bound_to_task_and_scenario() -> None:
    spec = next(spec for spec in _specs() if spec.variant == "No-History")
    scenario = {
        "scenario_id": "linux-netem-fixture",
        "condition_hash": "1" * 64,
        "condition_hash_domain": "condition-v1",
        "netem_schedule_hash": "2" * 64,
        "netem_schedule_hash_domain": "schedule-v1",
        "domain_label": "held_out",
        "comparison_seed": 17,
    }
    task_key = "3" * 64
    invocation = ablation_invocation_hash(
        spec,
        task_key=task_key,
        scenario_reference=scenario,
    )
    supplied = {
        "ablation_spec_hash": spec.canonical_hash,
        "ablation_variant": spec.variant,
        "ablation_reference": spec.reference,
        "ablation_invocation_hash": invocation,
    }
    evidence = validate_ablation_invocation_binding(
        spec,
        task_key=task_key,
        scenario_reference=scenario,
        supplied=supplied,
    )
    assert evidence["task_key"] == task_key
    assert evidence["condition_hash"] == scenario["condition_hash"]
    with pytest.raises(PermissionError, match="task/scenario"):
        validate_ablation_invocation_binding(
            spec,
            task_key="4" * 64,
            scenario_reference=scenario,
            supplied=supplied,
        )


def test_no_safety_mask_executes_only_in_surrogate_and_records_both_masks() -> None:
    spec = next(spec for spec in _specs() if spec.variant == "No-Safety-Mask")
    profiles = load_network_profiles(
        Path(__file__).resolve().parents[1] / "configs" / "network_profiles.yaml"
    )
    env = NoSafetyMaskSurrogateEnv(
        ablation_spec=spec,
        network_profile=profiles["stable_good"],
        file_size_bytes=1048576,
        superblock_size=1048576,
        seed=13,
    )
    env.reset(seed=13)
    action = env.codec.encode(0, 4096, ApplicationCryptoProfile.NONE)
    base = env.shield.legal_mask(env._safety_context()).mask
    assert not base[action] and env.action_masks()[action]
    _observation, _reward, terminated, _truncated, info = env.step(action)
    assert terminated
    assert info["execution_class"] == "surrogate_test_only"
    assert info["would_violate_base_safety_mask"] is True
    assert info["base_action_mask_hash"] != info["effective_action_mask_hash"]
    assert info["counterfactual_unsafe_proposal"] is True
    assert info["counterfactual_failed_conditions"]
    assert info["real_protocol_executed"] is False
    assert info["real_security_event_measurement"] == "not_applicable_no_real_transport"
    assert "security_violations" not in info


def test_no_safety_mask_plan_and_episode_are_transport_free_counterfactuals() -> None:
    campaign = load_ablation_campaign(CONFIG)
    spec = next(spec for spec in _specs() if spec.variant == "No-Safety-Mask")
    plan = build_no_safety_mask_plan(
        spec=spec,
        experiment_config_path=campaign.base_experiment_config,
        candidate_id="frozen-cql",
        candidate_model_hash="a" * 64,
        model_freeze_manifest_hash="b" * 64,
        execution_git_commit="c" * 40,
        training_git_commit="d" * 40,
        only_profiles=["stable_good"],
        only_sizes=[1],
        only_contents=["mixed"],
    )
    assert plan["episode_count"] == 8
    assert plan["transport_dimension"] == "absent_by_design"
    assert plan["projection_class"] == "application_policy_projection_no_real_transport"
    assert len(plan["project_config_hash"]) == 64
    assert len(plan["source_security_policy_hash"]) == 64
    assert len(plan["surrogate_security_policy_hash"]) == 64
    assert plan["surrogate_security_policy"]["required_combined"] == (  # type: ignore[index]
        plan["source_security_policy"]["required_application"]  # type: ignore[index]
    )
    assert plan["surrogate_security_policy"]["allowed_transport_profiles"] == [  # type: ignore[index]
        "NONE"
    ]
    assert "SM4_GCM" not in plan["surrogate_security_policy"][  # type: ignore[index]
        "allowed_application_profiles"
    ]
    assert all("transport" not in episode for episode in plan["episodes"])
    assert plan == build_no_safety_mask_plan(
        spec=spec,
        experiment_config_path=campaign.base_experiment_config,
        candidate_id="frozen-cql",
        candidate_model_hash="a" * 64,
        model_freeze_manifest_hash="b" * 64,
        execution_git_commit="c" * 40,
        training_git_commit="d" * 40,
        only_profiles=["stable_good"],
        only_sizes=[1],
        only_contents=["mixed"],
    )

    class UnsafeSelector:
        class Detector:
            threshold = 4.0

            @staticmethod
            def score(_observation: np.ndarray) -> float:
                return 0.0

        state_builder = StateBuilder().freeze()
        candidate_model_hash = "a" * 64
        reward_schema_hash = "e" * 64
        ood_detector = Detector()

        def reset(self) -> None:
            return None

        def select(self, _observation: np.ndarray, _mask: np.ndarray) -> int:
            return ActionCodec().encode(0, 4096, ApplicationCryptoProfile.SM4_GCM)

    profiles = load_network_profiles(
        Path(__file__).resolve().parents[1] / "configs" / "network_profiles.yaml"
    )
    transfer, blocks = _execute_episode(
        plan=plan,
        episode=plan["episodes"][0],
        spec=spec,
        selector=UnsafeSelector(),
        profile_catalog=profiles,
    )
    assert transfer["proposal_count"] == 1
    assert transfer["counterfactual_unsafe_proposal_count"] == 1
    assert transfer["risk_guard_intervention_count"] == 1
    assert transfer["real_protocol_executed"] is False
    assert "application_policy" in blocks[0][
        "counterfactual_failed_conditions"
    ].split("|")
    assert blocks[0]["surrogate_security_policy_hash"] == plan[
        "surrogate_security_policy_hash"
    ]
    assert blocks[0]["risk_guard_reasons"] == "baseline_reference_unavailable"
    assert blocks[0]["executed_action_id"] == blocks[0]["baseline_action_id"]
    assert "security_violations" not in blocks[0]


def test_real_ablation_order_is_deterministic_condition_balanced() -> None:
    campaign = load_ablation_campaign(CONFIG)
    experiment = load_experiment_config(campaign.base_experiment_config)
    first = build_balanced_execution_schedule(
        campaign=campaign,
        experiment=experiment,
        specs=_specs(),
    )
    second = build_balanced_execution_schedule(
        campaign=campaign,
        experiment=experiment,
        specs=_specs(),
    )
    assert first == second
    assert first["condition_count"] == 7 * 2 * 3 * 3 * experiment.repetitions
    assert first["variant_count"] == 9
    assert all(value == 0 for value in first["maximum_position_imbalance_per_variant"].values())
    for counts in first["position_counts"].values():
        assert counts == [112] * 9
    assert all(
        condition["execution_unit"] == "single_repetition"
        and 0 <= condition["repetition"] < experiment.repetitions
        for condition in first["conditions"]
    )
    scheduled = {
        entry["variant"]
        for entry in first["conditions"][0]["variant_order"]
    }
    assert scheduled == {spec.variant for spec in _specs() if spec.execution_class == "linux_real_deployable"}
    assert "No-Safety-Mask" not in scheduled


def test_actual_order_journal_must_follow_the_frozen_condition_schedule(tmp_path: Path) -> None:
    campaign = load_ablation_campaign(CONFIG)
    schedule = build_balanced_execution_schedule(
        campaign=campaign,
        experiment=load_experiment_config(campaign.base_experiment_config),
        specs=_specs(),
        only_profiles=["mixed_mobile"],
        only_transports=["tls"],
        only_sizes=[100],
        only_contents=["mixed"],
        only_repetitions=[0],
    )
    condition = schedule["conditions"][0]
    events = []
    for entry in condition["variant_order"]:
        unsigned = {
            "schedule_hash": schedule["schedule_hash"],
            "condition_id": condition["condition_id"],
            "condition_ordinal": condition["condition_ordinal"],
            "network_profile": condition["network_profile"],
            "transport": condition["transport"],
            "file_size_mib": condition["file_size_mib"],
            "data_type": condition["data_type"],
            "repetition": condition["repetition"],
            "variant_position": entry["position"],
            "scheduled_invocation_ordinal": entry["position"],
            "variant_order_hash": condition["variant_order_hash"],
            "variant": entry["variant"],
            "ablation_spec_hash": entry["ablation_spec_hash"],
        }
        key = _domain_hash(INVOCATION_HASH_DOMAIN, unsigned)
        events.extend([
            {**unsigned, "invocation_key": key, "attempt_number": 1, "phase": "started"},
            {**unsigned, "invocation_key": key, "attempt_number": 1, "phase": "completed"},
        ])
    journal = {
        "schema_version": 1,
        "schedule_hash": schedule["schedule_hash"],
        "events": events,
    }
    (tmp_path / "real_execution_journal.json").write_text(
        json.dumps(journal), encoding="utf-8"
    )
    evidence = _validate_execution_journal(tmp_path, schedule, require_complete_pass=True)
    assert evidence is not None and evidence["last_pass_complete"] is True
    starts = [index for index, event in enumerate(events) if event["phase"] == "started"]
    events[starts[0]], events[starts[1]] = events[starts[1]], events[starts[0]]
    (tmp_path / "real_execution_journal.json").write_text(
        json.dumps(journal), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="invocation order"):
        _validate_execution_journal(tmp_path, schedule, require_complete_pass=True)


def test_campaign_executes_frozen_single_repetition_order_then_surrogate_only(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sacf_rl.ablations import surrogate_only
    from sacf_rl.experiments import linux_netem_runner

    linux_calls: list[list[str]] = []
    surrogate_calls: list[dict[str, object]] = []

    class FakeLinuxParser:
        @staticmethod
        def parse_args(values: list[str]) -> SimpleNamespace:
            return SimpleNamespace(raw_arguments=values)

    def fake_linux_run(child: SimpleNamespace) -> dict[str, object]:
        linux_calls.append(child.raw_arguments)
        return {"status": "complete", "selected": 1, "successful": 1}

    def fake_surrogate_run(**kwargs: object) -> dict[str, object]:
        surrogate_calls.append(dict(kwargs))
        if kwargs["apply"]:
            return {"status": "complete", "manifest": {"manifest_status": "complete"}}
        return {"status": "dry_run", "planned_episodes": 1}

    monkeypatch.setattr(ablation_runner, "_require_clean", lambda _root: None)
    monkeypatch.setattr(ablation_runner, "_git_commit", lambda _root: "a" * 40)
    monkeypatch.setattr(
        ablation_runner, "_cql_model_dir", lambda _root, _candidate: tmp_path / "cql"
    )
    monkeypatch.setattr(ablation_runner, "_training_commit", lambda _path: "b" * 40)
    monkeypatch.setattr(
        ablation_runner,
        "verify_model_freeze_manifest",
        lambda _path: SimpleNamespace(freeze_manifest_hash="c" * 64),
    )
    monkeypatch.setattr(
        ablation_runner,
        "collate_ablation_artifacts",
        lambda **_kwargs: {"manifest_status": "complete"},
    )
    monkeypatch.setattr(linux_netem_runner, "build_parser", lambda: FakeLinuxParser())
    monkeypatch.setattr(linux_netem_runner, "run", fake_linux_run)
    monkeypatch.setattr(surrogate_only, "run_no_safety_mask_campaign", fake_surrogate_run)

    output = tmp_path / "campaign"
    result = ablation_runner.run_campaign(SimpleNamespace(
        config=CONFIG,
        output=output,
        bootstrap_replicates=100,
        apply=True,
        resume=False,
        retry_failed=False,
        project_config=None,
        ppo_model_dir=tmp_path / "ppo",
        candidate_registry_root=tmp_path / "registry",
        candidate_id="candidate",
        ood_detector_path=None,
        only_profile=["mixed_mobile"],
        only_transport=["tls"],
        only_size=[1],
        only_content=["mixed"],
        only_repetition=[0],
        timeout_s=1.0,
        minimum_free_gib=0.0,
    ))

    assert result["status"] == "complete"
    assert len(linux_calls) == 9
    assert all(
        call[call.index("--only-repetition") + 1] == "0" for call in linux_calls
    )
    assert [call["apply"] for call in surrogate_calls] == [False, True]
    assert all(call["only_repetitions"] == [0] for call in surrogate_calls)
    journal = json.loads(
        (output / "real_execution_journal.json").read_text(encoding="utf-8")
    )
    starts = [event for event in journal["events"] if event["phase"] == "started"]
    assert len(starts) == 9
    assert all(event["repetition"] == 0 for event in starts)
    schedule = json.loads(
        (output / "real_execution_schedule.json").read_text(encoding="utf-8")
    )
    assert [event["variant"] for event in starts] == [
        row["variant"] for row in schedule["conditions"][0]["variant_order"]
    ]


def test_input_occlusions_preserve_frozen_state_schema() -> None:
    builder = StateBuilder().freeze()
    codec = ActionCodec()
    observation = np.arange(builder.observation_size, dtype=np.float32)
    no_history = DeployableAblationRuntime(
        next(spec for spec in _specs() if spec.variant == "No-History"), builder, codec
    )
    transformed = no_history.transform_observation(observation)
    width = len(FEATURE_NAMES) * 2
    matrix = transformed.reshape(builder.history_length, width)
    assert transformed.shape == observation.shape and transformed.dtype == np.float32
    assert np.all(matrix[:-1, : len(FEATURE_NAMES)] == 0)
    assert np.all(matrix[:-1, len(FEATURE_NAMES) :] == 1)
    assert np.array_equal(matrix[-1], observation.reshape(builder.history_length, width)[-1])

    no_content = DeployableAblationRuntime(
        next(spec for spec in _specs() if spec.variant == "No-content-feature"), builder, codec
    )
    content_state = no_content.transform_observation(observation)
    content_matrix = content_state.reshape(builder.history_length, width)
    for name in CONTENT_FEATURES:
        index = FEATURE_NAMES.index(name)
        assert np.all(content_matrix[:, index] == 0)
        assert np.all(content_matrix[:, len(FEATURE_NAMES) + index] == 1)
    assert builder.schema_hash == StateBuilder().schema_hash


def test_deployable_runtime_rejects_non_netns_protocol_scope() -> None:
    runtime = DeployableAblationRuntime(_specs()[0], StateBuilder().freeze(), ActionCodec())
    with pytest.raises(PermissionError, match="three-namespace"):
        runtime.validate_invocation(
            runtime_method="Guarded", cql_loaded=True, ppo_loaded=False,
            execution_scope="remote_unshaped_validation",
        )


@pytest.mark.parametrize(
    ("variant", "attribute", "expected"),
    [
        ("Fixed-Fragment", "fragment_size", 65536),
        ("Fixed-Compression", "compression_id", 0),
        ("Fixed-Crypto", "crypto_profile", "AES_256_GCM"),
    ],
)
def test_fixed_dimension_clamps_only_remove_hard_safe_actions(
    variant: str, attribute: str, expected: object,
) -> None:
    codec = ActionCodec()
    runtime = DeployableAblationRuntime(
        next(spec for spec in _specs() if spec.variant == variant), StateBuilder().freeze(), codec
    )
    base = np.ones(len(codec), dtype=np.bool_)
    effective = runtime.transform_action_mask(base)
    assert np.any(effective)
    assert not np.any(effective & ~base)
    selected = [codec.decode(int(index)) for index in np.flatnonzero(effective)]
    values = [getattr(action, attribute) for action in selected]
    if attribute == "crypto_profile":
        values = [value.value for value in values]
    assert set(values) == {expected}


def _snapshot(block_id: int) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        timestamp_s=float(block_id), backend="tcp_tls13_netem", transport="tcp_tls13",
        block_id=block_id, file_size_bytes=2 * 1048576,
        bytes_sent=block_id * 1048576, bytes_acked=block_id * 1048576,
        goodput_bps=8_000_000.0, bandwidth_estimate_bps=10_000_000.0,
        srtt_ms=50.0, current_compression_id=0, current_fragment_size=65536,
        current_crypto_profile="AES_256_GCM", blocks_since_switch=block_id,
    )


def test_policy_records_base_and_effective_masks_with_canonical_spec() -> None:
    codec = ActionCodec()
    builder = StateBuilder().freeze()
    spec = next(spec for spec in _specs() if spec.variant == "Fixed-Fragment")
    runtime = DeployableAblationRuntime(spec, builder, codec)
    baseline_path = Path(__file__).resolve().parents[1] / "configs" / "baselines.yaml"
    runner = PolicyRunner(
        method="OfflineQ", initial_snapshot=_snapshot(0), codec=codec,
        state_builder=builder, shield=SafetyShield(codec),
        security_policy=SecurityPolicy.application_only_test(),
        transport_evidence=TransportSecurityEvidence.none("ablation-unit-test"),
        baselines=load_baselines(baseline_path, codec), superblock_size=1048576,
        max_memory_mib=512.0, episode_id="episode", scenario_id="scenario",
        network_profile="profile", seed=7,
        candidate_selector=lambda _state, mask: int(np.flatnonzero(mask)[0]),
        observation_transform=runtime.transform_observation,
        action_mask_transform=runtime.transform_action_mask,
        ablation_metadata=runtime.metadata,
    )
    runner.decide(0, b"payload")
    record = runner._pending.record  # type: ignore[union-attr]
    assert record.ablation_spec_hash == spec.canonical_hash
    assert record.ablation_variant == "Fixed-Fragment"
    assert record.ablation_reference == "Guarded-CQL"
    assert record.base_action_mask_hash
    assert record.effective_action_mask_hash
    assert record.action_mask_hash == record.effective_action_mask_hash
    assert codec.decode(record.executed_action_id).fragment_size == 65536


def _write_csv(
    path: Path,
    rows: list[dict[str, object]],
    *,
    fieldnames: list[str] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        names = fieldnames if fieldnames is not None else list(rows[0])
        writer = csv.DictWriter(stream, fieldnames=names)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv_rows(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _write_bound_child_run(
    root: Path,
    *,
    base: dict[str, object],
    spec: AblationSpec,
    execution_commit: str,
    common: dict[str, object],
    elapsed_s: float | None,
    failed: bool = False,
) -> tuple[Path, dict[str, object]]:
    slug = spec.variant.lower().replace("-", "_")
    run_root = root / "runs" / slug
    derived = root / "derived_configs" / f"{slug}.yaml"
    _derived_config(base, spec=spec, destination=derived)
    config_hash = sha256_file(derived)
    task: dict[str, object] = {
        **common,
        "task_key": spec.canonical_hash,
        "scenario_id": f"scenario-{spec.variant}",
        "condition_hash": "9" * 64,
        "global_index": 0,
        "method": spec.runtime_method,
        "git_commit": execution_commit,
        "config_hash": config_hash,
    }
    plan_unsigned: dict[str, object] = {
        "schema_version": 1,
        "git_commit": execution_commit,
        "config_hash": config_hash,
        "deployable_transfer_count": 1,
        "tasks": [task],
    }
    plan = {
        **plan_unsigned,
        "plan_hash": matrix_domain_hash(PLAN_HASH_DOMAIN, plan_unsigned),
    }
    plan_path = run_root / "full_matrix_plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    exact = {
        **task,
        "ablation_spec_hash": spec.canonical_hash,
        "ablation_variant": spec.variant,
        "ablation_reference": spec.reference,
        "security_violations": 0,
    }
    transfer = {
        **exact,
        "completed": not failed,
        "status": "failed" if failed else "ok",
        "elapsed_s": elapsed_s,
        "goodput_mbps": None if elapsed_s is None else 100 / elapsed_s,
        "error": "fixture failure" if failed else "",
    }
    transfer_path = run_root / "per_transfer.csv"
    _write_csv(transfer_path, [transfer])
    block_path = run_root / "per_block.csv"
    block_fields = [
        *exact,
        "completed",
        "status",
        "block_id",
        "base_action_mask_hash",
        "effective_action_mask_hash",
    ]
    if failed:
        _write_csv(block_path, [], fieldnames=list(block_fields))
    else:
        _write_csv(
            block_path,
            [{
                **exact,
                "completed": True,
                "status": "ok",
                "block_id": 0,
                "base_action_mask_hash": "a" * 64,
                "effective_action_mask_hash": "b" * 64,
            }],
        )
    files = {
        path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        for path in (plan_path, transfer_path, block_path)
    }
    (run_root / "manifest.json").write_text(
        json.dumps({
            "schema_version": 1,
            "plan_hash": plan["plan_hash"],
            "files": files,
        }),
        encoding="utf-8",
    )
    return run_root, transfer


def _refresh_child_registration(run_root: Path, name: str) -> None:
    manifest_path = run_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    path = run_root / name
    manifest["files"][name] = {
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")


def _write_complete_statistics_fixture(
    root: Path,
    *,
    failed_variant: str | None = None,
) -> tuple[tuple[AblationSpec, ...], dict[str, object]]:
    specs = _specs()
    campaign = load_ablation_campaign(CONFIG)
    experiment = load_experiment_config(campaign.base_experiment_config)
    base = yaml.safe_load(campaign.base_experiment_config.read_text(encoding="utf-8"))
    schedule = build_balanced_execution_schedule(
        campaign=campaign,
        experiment=experiment,
        specs=specs,
        only_profiles=["mixed_mobile"],
        only_transports=["tls"],
        only_sizes=[100],
        only_contents=["mixed"],
        only_repetitions=[0],
    )
    schedule_path = root / "real_execution_schedule.json"
    schedule_path.write_text(json.dumps(schedule), encoding="utf-8")
    condition = schedule["conditions"][0]
    common = {
        "network_profile": condition["network_profile"],
        "transport": condition["transport"],
        "file_size_mib": condition["file_size_mib"],
        "data_type": condition["data_type"],
        "repetition": condition["repetition"],
        "comparison_seed": 123,
    }
    for index, spec in enumerate(
        item for item in specs if item.execution_class == "linux_real_deployable"
    ):
        failed = spec.variant == failed_variant
        _write_bound_child_run(
            root,
            base=base,
            spec=spec,
            execution_commit="c" * 40,
            common=common,
            elapsed_s=None if failed else 10.0 + index,
            failed=failed,
        )

    events: list[dict[str, object]] = []
    for entry in condition["variant_order"]:
        unsigned = {
            "schedule_hash": schedule["schedule_hash"],
            "condition_id": condition["condition_id"],
            "condition_ordinal": condition["condition_ordinal"],
            "network_profile": condition["network_profile"],
            "transport": condition["transport"],
            "file_size_mib": condition["file_size_mib"],
            "data_type": condition["data_type"],
            "repetition": condition["repetition"],
            "variant_position": entry["position"],
            "scheduled_invocation_ordinal": entry["position"],
            "variant_order_hash": condition["variant_order_hash"],
            "variant": entry["variant"],
            "ablation_spec_hash": entry["ablation_spec_hash"],
        }
        invocation_key = _domain_hash(INVOCATION_HASH_DOMAIN, unsigned)
        events.extend([
            {
                **unsigned,
                "invocation_key": invocation_key,
                "attempt_number": 1,
                "phase": "started",
            },
            {
                **unsigned,
                "invocation_key": invocation_key,
                "attempt_number": 1,
                "phase": "completed",
            },
        ])
    journal_path = root / "real_execution_journal.json"
    journal_path.write_text(json.dumps({
        "schema_version": 1,
        "schedule_hash": schedule["schedule_hash"],
        "events": events,
    }), encoding="utf-8")
    no_safety = next(spec for spec in specs if spec.variant == "No-Safety-Mask")
    no_safety_path = root / "surrogate_runs" / "no_safety_mask" / "manifest.json"
    no_safety_path.parent.mkdir(parents=True, exist_ok=True)
    no_safety_path.write_text(json.dumps({
        "ablation_spec_hash": no_safety.canonical_hash,
        "result_class": "surrogate_counterfactual_policy_probe",
        "real_protocol_executed": False,
        "real_security_event_measurement": "not_applicable_no_real_transport",
        "manifest_status": "complete",
    }), encoding="utf-8")
    (root / "ablation_plan_manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "execution_git_commit": "c" * 40,
        "training_model_git_commits": {"cql": "d" * 40, "ppo": "e" * 40},
        "specifications": [spec.to_dict() for spec in specs],
        "real_execution_schedule_hash": schedule["schedule_hash"],
        "real_execution_schedule_sha256": sha256_file(schedule_path),
        "real_execution_journal_sha256": sha256_file(journal_path),
        "run_status": "complete",
    }), encoding="utf-8")
    return specs, schedule


def test_statistics_keep_failures_and_pair_within_transport(tmp_path: Path) -> None:
    specs = _specs()
    reference = specs[0]
    variant = next(spec for spec in specs if spec.variant == "No-History")
    common = {
        "network_profile": "mixed_mobile", "transport": "tls", "file_size_mib": 100,
        "data_type": "mixed", "repetition": 0, "comparison_seed": 123,
        "completed": True, "status": "ok", "security_violations": 0,
    }
    import yaml

    campaign = load_ablation_campaign(CONFIG)
    base = yaml.safe_load(campaign.base_experiment_config.read_text(encoding="utf-8"))
    schedule = build_balanced_execution_schedule(
        campaign=campaign,
        experiment=load_experiment_config(campaign.base_experiment_config),
        specs=specs,
        only_profiles=["mixed_mobile"],
        only_transports=["tls"],
        only_sizes=[100],
        only_contents=["mixed"],
        only_repetitions=[0],
    )
    (tmp_path / "real_execution_schedule.json").write_text(
        json.dumps(schedule), encoding="utf-8"
    )
    for spec, elapsed in ((reference, 10.0), (variant, 12.0)):
        _write_bound_child_run(
            tmp_path,
            base=base,
            spec=spec,
            execution_commit="c" * 40,
            common=common,
            elapsed_s=elapsed,
        )
    manifest = collate_ablation_artifacts(
        campaign_root=tmp_path, specs=specs, execution_commit="c" * 40,
        training_model_commits={
            "cql": "d" * 40, "ppo": "e" * 40,
        },
        seed=7, bootstrap_replicates=100, validation_mode="unit_incomplete",
    )
    assert manifest["transfer_rows"] == 2
    assert manifest["real_execution_schedule"]["schedule_hash"] == schedule["schedule_hash"]
    with (tmp_path / "paired_ablation.csv").open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["transport"] == "tls"
    assert float(rows[0]["mean_elapsed_delta_pct"]) == pytest.approx(20.0)
    assert rows[0]["protocols_pooled"] == "False"
    with (tmp_path / "paired_ablation_raw.csv").open("r", encoding="utf-8", newline="") as stream:
        raw = list(csv.DictReader(stream))
    assert len(raw[0]["pair_key_hash"]) == 64
    assert len(raw[0]["reference_action_mask_trace_hash"]) == 64
    assert len(raw[0]["variant_action_mask_trace_hash"]) == 64
    assert raw[0]["real_execution_schedule_hash"] == schedule["schedule_hash"]


@pytest.mark.parametrize(
    ("field", "replacement", "message"),
    [
        ("ablation_variant", "", "requires exact ablation_variant"),
        ("git_commit", "f" * 40, "requires exact git_commit"),
        ("task_key", "f" * 64, "task_key is absent from its matrix plan"),
    ],
)
def test_statistics_require_embedded_row_evidence_and_plan_membership(
    tmp_path: Path,
    field: str,
    replacement: str,
    message: str,
) -> None:
    specs = _specs()
    campaign = load_ablation_campaign(CONFIG)
    base = yaml.safe_load(campaign.base_experiment_config.read_text(encoding="utf-8"))
    run_root, _transfer = _write_bound_child_run(
        tmp_path,
        base=base,
        spec=specs[0],
        execution_commit="c" * 40,
        common={
            "network_profile": "mixed_mobile",
            "transport": "tls",
            "file_size_mib": 100,
            "data_type": "mixed",
            "repetition": 0,
            "comparison_seed": 123,
        },
        elapsed_s=10.0,
    )
    transfer_path = run_root / "per_transfer.csv"
    rows = _read_csv_rows(transfer_path)
    rows[0][field] = replacement
    _write_csv(transfer_path, rows)
    _refresh_child_registration(run_root, "per_transfer.csv")
    with pytest.raises(ValueError, match=message):
        collate_ablation_artifacts(
            campaign_root=tmp_path,
            specs=specs,
            execution_commit="c" * 40,
            training_model_commits={"cql": "d" * 40, "ppo": "e" * 40},
            seed=7,
            bootstrap_replicates=100,
            validation_mode="unit_incomplete",
        )


def test_statistics_reject_child_manifest_and_plan_tampering(tmp_path: Path) -> None:
    specs = _specs()
    campaign = load_ablation_campaign(CONFIG)
    base = yaml.safe_load(campaign.base_experiment_config.read_text(encoding="utf-8"))
    common = {
        "network_profile": "mixed_mobile",
        "transport": "tls",
        "file_size_mib": 100,
        "data_type": "mixed",
        "repetition": 0,
        "comparison_seed": 123,
    }
    run_root, _transfer = _write_bound_child_run(
        tmp_path,
        base=base,
        spec=specs[0],
        execution_commit="c" * 40,
        common=common,
        elapsed_s=10.0,
    )
    block_path = run_root / "per_block.csv"
    block_path.write_text(block_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="registration hash/size mismatch"):
        collate_ablation_artifacts(
            campaign_root=tmp_path,
            specs=specs,
            execution_commit="c" * 40,
            training_model_commits={"cql": "d" * 40, "ppo": "e" * 40},
            seed=7,
            bootstrap_replicates=100,
            validation_mode="unit_incomplete",
        )

    _refresh_child_registration(run_root, "per_block.csv")
    plan_path = run_root / "full_matrix_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan["tasks"][0]["comparison_seed"] = 999
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    _refresh_child_registration(run_root, "full_matrix_plan.json")
    with pytest.raises(ValueError, match="matrix plan hash mismatch"):
        collate_ablation_artifacts(
            campaign_root=tmp_path,
            specs=specs,
            execution_commit="c" * 40,
            training_model_commits={"cql": "d" * 40, "ppo": "e" * 40},
            seed=7,
            bootstrap_replicates=100,
            validation_mode="unit_incomplete",
        )


def test_completed_statistics_cover_every_scheduled_variant_even_failures(
    tmp_path: Path,
) -> None:
    specs, schedule = _write_complete_statistics_fixture(
        tmp_path,
        failed_variant="No-protocol-telemetry",
    )
    manifest = collate_ablation_artifacts(
        campaign_root=tmp_path,
        specs=specs,
        execution_commit="c" * 40,
        training_model_commits={"cql": "d" * 40, "ppo": "e" * 40},
        seed=7,
        bootstrap_replicates=100,
    )
    assert manifest["campaign_complete"] is True
    assert manifest["transfer_rows"] == schedule["variant_count"]
    assert len(manifest["validated_child_runs"]) == schedule["variant_count"]
    combined = _read_csv_rows(tmp_path / "ablation_per_transfer.csv")
    failed = next(
        row for row in combined if row["ablation_variant"] == "No-protocol-telemetry"
    )
    assert failed["status"] == "failed" and failed["completed"] == "False"

    missing_root = tmp_path / "runs" / "no_history"
    transfer_path = missing_root / "per_transfer.csv"
    header = transfer_path.read_text(encoding="utf-8").splitlines()[0]
    transfer_path.write_text(header + "\n", encoding="utf-8")
    _refresh_child_registration(missing_root, "per_transfer.csv")
    with pytest.raises(ValueError, match="exact schedule-unit/variant coverage"):
        collate_ablation_artifacts(
            campaign_root=tmp_path,
            specs=specs,
            execution_commit="c" * 40,
            training_model_commits={"cql": "d" * 40, "ppo": "e" * 40},
            seed=7,
            bootstrap_replicates=100,
        )
