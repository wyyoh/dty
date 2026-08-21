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
    _load_execution_journal_state,
    _validate_campaign_model_bindings,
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
    COUNTERFACTUAL_RESULT_CLASS,
    NoSafetyMaskSurrogateEnv,
    PROJECT_CONFIG_HASH_DOMAIN,
    REAL_SECURITY_STATUS,
    SOURCE_SECURITY_POLICY_HASH_DOMAIN,
    SURROGATE_SECURITY_POLICY_HASH_DOMAIN,
    _execute_episode,
    build_no_safety_mask_plan,
    no_safety_mask_for_test,
)
from sacf_rl.common.config import default_config_path, load_project_config
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import load_baselines
from sacf_rl.control_plane.policy_runner import PolicyRunner
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.safety import SafetyShield
from sacf_rl.control_plane.state import FEATURE_NAMES, StateBuilder
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.experiments.experiment_config import load_experiment_config
from sacf_rl.experiments.linux_netem_runner import (
    _endpoint_environments,
    _failure_from_exception,
)
from sacf_rl.experiments.matrix_plan import (
    PLAN_HASH_DOMAIN,
    domain_hash as matrix_domain_hash,
)
from sacf_rl.rl.network import load_network_profiles
from sacf_rl.data_plane.models import ApplicationCryptoProfile, TransportSecurityProfile
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence
from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.provenance import canonical_json_hash
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH


CONFIG = Path(__file__).resolve().parents[1] / "configs" / "ablation_wsl_full.yaml"
PPO_REWARD_WEIGHTS = {
    "completion_time": 1.0,
    "goodput": 0.10,
    "cpu": 0.05,
    "switching": 0.02,
    "wire_overhead": 0.05,
}
PPO_REWARD_SCHEMA_HASH = canonical_json_hash({
    "format_version": 1,
    "algorithm": "safe_acf_weighted_surrogate_reward",
    "hard_security_outside_reward": True,
    "weights": PPO_REWARD_WEIGHTS,
})
TEST_MODEL_BINDINGS = {
    "ppo:Guarded": "4" * 64,
    "cql:Guarded": "5" * 64,
    "cql:OfflineQ": "6" * 64,
}
TEST_POLICY_BINDINGS = {"ppo": "7" * 64, "cql": "8" * 64}
TEST_OOD_ARTIFACT_BINDINGS = {"ppo": "9" * 64, "cql": "a" * 64}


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
    assert set(PROTOCOL_TELEMETRY_FEATURES) <= set(FEATURE_NAMES)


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


def test_no_safety_mask_plan_conditions_state_on_target_transport_only() -> None:
    campaign = load_ablation_campaign(CONFIG)
    spec = next(spec for spec in _specs() if spec.variant == "No-Safety-Mask")
    plan = build_no_safety_mask_plan(
        spec=spec,
        experiment_config_path=campaign.base_experiment_config,
        candidate_id="frozen-cql",
        candidate_model_hash="a" * 64,
        model_freeze_manifest_hash="b" * 64,
        ood_detector_hash="e" * 64,
        execution_git_commit="c" * 40,
        training_git_commit="d" * 40,
        only_profiles=["stable_good"],
        only_transports=["tls"],
        only_sizes=[1],
        only_contents=["mixed"],
    )
    assert plan["episode_count"] == 8
    assert plan["transport_dimension"] == "surrogate_target_conditioning_only"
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
    assert {episode["target_transport"] for episode in plan["episodes"]} == {
        "tcp_tls13"
    }
    assert {episode["transport_selector"] for episode in plan["episodes"]} == {"tls"}
    assert plan == build_no_safety_mask_plan(
        spec=spec,
        experiment_config_path=campaign.base_experiment_config,
        candidate_id="frozen-cql",
        candidate_model_hash="a" * 64,
        model_freeze_manifest_hash="b" * 64,
        ood_detector_hash="e" * 64,
        execution_git_commit="c" * 40,
        training_git_commit="d" * 40,
        only_profiles=["stable_good"],
        only_transports=["tls"],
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
        seen_observations: list[np.ndarray] = []

        def reset(self) -> None:
            return None

        def select(self, observation: np.ndarray, _mask: np.ndarray) -> int:
            self.seen_observations.append(observation.copy())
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
    assert transfer["target_transport"] == "tcp_tls13"
    assert blocks[0]["target_transport"] == "tcp_tls13"
    assert "application_policy" in blocks[0][
        "counterfactual_failed_conditions"
    ].split("|")
    assert blocks[0]["surrogate_security_policy_hash"] == plan[
        "surrogate_security_policy_hash"
    ]
    assert blocks[0]["risk_guard_reasons"] == "baseline_reference_unavailable"
    assert blocks[0]["executed_action_id"] == blocks[0]["baseline_action_id"]
    assert blocks[0]["state_schema_hash"] == StateBuilder().schema_hash
    observed = UnsafeSelector.seen_observations[0].reshape(
        StateBuilder().history_length, len(FEATURE_NAMES) * 2
    )
    assert observed[-1, FEATURE_NAMES.index("transport_tcp_tls")] == 1.0
    assert observed[-1, FEATURE_NAMES.index("transport_quic_tls")] == 0.0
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
            {
                **unsigned,
                "invocation_key": key,
                "attempt_number": 1,
                "phase": "completed",
                "child_status": "complete",
            },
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
    journal["events"] = events + [dict(event) for event in events]
    (tmp_path / "real_execution_journal.json").write_text(
        json.dumps(journal), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="duplicate or extra pass"):
        _validate_execution_journal(tmp_path, schedule, require_complete_pass=True)

    failed_events = [dict(event) for event in events]
    failed_events[-1]["phase"] = "failed"
    journal["events"] = failed_events
    (tmp_path / "real_execution_journal.json").write_text(
        json.dumps(journal), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="parent failed terminal"):
        _validate_execution_journal(tmp_path, schedule, require_complete_pass=False)

    journal["events"] = events
    starts = [index for index, event in enumerate(events) if event["phase"] == "started"]
    events[starts[0]], events[starts[1]] = events[starts[1]], events[starts[0]]
    (tmp_path / "real_execution_journal.json").write_text(
        json.dumps(journal), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="invocation order"):
        _validate_execution_journal(tmp_path, schedule, require_complete_pass=True)
    with pytest.raises(RuntimeError, match="frozen schedule prefix"):
        _load_execution_journal_state(
            tmp_path / "real_execution_journal.json", schedule
        )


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
        child_output = Path(
            child.raw_arguments[child.raw_arguments.index("--output") + 1]
        )
        child_output.mkdir(parents=True, exist_ok=True)
        (child_output / "full_matrix_plan.json").write_text(
            json.dumps({"fixture": "complete-child-initialization"}),
            encoding="utf-8",
        )
        # A selected transfer may have a failed result while the child
        # invocation itself completed and durably committed that evidence.
        successful = 0 if len(linux_calls) == 1 else 1
        return {"status": "complete", "selected": 1, "successful": successful}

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
    monkeypatch.setattr(
        ablation_runner,
        "_validate_campaign_model_bindings",
        lambda **_kwargs: {
            "action_schema_hash": ActionCodec().schema_hash,
            "state_schema_hash": StateBuilder().schema_hash,
            "state_stats_hash": StateBuilder().stats_hash,
            "ppo_model_reward_schema_hash": PPO_REWARD_SCHEMA_HASH,
            "cql_model_reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
            "runtime_transition_reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
            "ppo_primary_model_sha256": "e" * 64,
            "cql_primary_model_sha256": "f" * 64,
            "ppo_model_freeze_manifest_hash": "1" * 64,
            "cql_model_freeze_manifest_hash": "2" * 64,
            "ppo_ood_detector_hash": "d" * 64,
            "cql_ood_detector_hash": "3" * 64,
        },
    )
    monkeypatch.setattr(linux_netem_runner, "build_parser", lambda: FakeLinuxParser())
    monkeypatch.setattr(linux_netem_runner, "run", fake_linux_run)
    monkeypatch.setattr(surrogate_only, "run_no_safety_mask_campaign", fake_surrogate_run)

    output = tmp_path / "campaign"
    args = SimpleNamespace(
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
    )
    result = ablation_runner.run_campaign(args)

    assert result["status"] == "complete"
    assert len(linux_calls) == 9
    assert all(
        call[call.index("--only-repetition") + 1] == "0" for call in linux_calls
    )
    assert [call["apply"] for call in surrogate_calls] == [False, True]
    assert all(call["only_repetitions"] == [0] for call in surrogate_calls)
    assert all(call["only_transports"] == ["tls"] for call in surrogate_calls)
    journal = json.loads(
        (output / "real_execution_journal.json").read_text(encoding="utf-8")
    )
    starts = [event for event in journal["events"] if event["phase"] == "started"]
    terminals = [event for event in journal["events"] if event["phase"] == "completed"]
    assert len(starts) == 9
    assert len(terminals) == 9 and terminals[0]["successful"] == 0
    assert all(event["repetition"] == 0 for event in starts)
    schedule = json.loads(
        (output / "real_execution_schedule.json").read_text(encoding="utf-8")
    )
    assert [event["variant"] for event in starts] == [
        row["variant"] for row in schedule["conditions"][0]["variant_order"]
    ]

    # A completed parent prefix is immutable: resume neither records another
    # start nor calls the Linux child for any of the nine completed units.
    linux_calls.clear()
    args.resume = True
    resumed = ablation_runner.run_campaign(args)
    assert resumed["status"] == "complete"
    assert linux_calls == []
    journal = json.loads(
        (output / "real_execution_journal.json").read_text(encoding="utf-8")
    )
    assert len([event for event in journal["events"] if event["phase"] == "started"]) == 9

    # A hard parent crash may leave exactly one final started event.  Reconcile
    # that original attempt through child --resume without a second start/pass.
    journal["events"].pop()
    (output / "real_execution_journal.json").write_text(
        json.dumps(journal), encoding="utf-8"
    )
    linux_calls.clear()
    recovered = ablation_runner.run_campaign(args)
    assert recovered["status"] == "complete"
    assert len(linux_calls) == 1 and "--resume" in linux_calls[0]
    journal = json.loads(
        (output / "real_execution_journal.json").read_text(encoding="utf-8")
    )
    starts = [event for event in journal["events"] if event["phase"] == "started"]
    assert len(starts) == 9
    assert starts[-1]["attempt_number"] == 1

    # The even earlier crash window has a parent start but no child directory.
    # It starts that child once inside the same parent attempt (there is no
    # child ledger to resume) and still must not add a second parent start.
    journal["events"].pop()
    pending_variant = str(journal["events"][-1]["variant"])
    pending_run_root = output / "runs" / pending_variant.lower().replace("-", "_")
    (pending_run_root / "full_matrix_plan.json").unlink()
    pending_run_root.rmdir()
    (output / "real_execution_journal.json").write_text(
        json.dumps(journal), encoding="utf-8"
    )
    linux_calls.clear()
    recovered_before_child_mkdir = ablation_runner.run_campaign(args)
    assert recovered_before_child_mkdir["status"] == "complete"
    assert len(linux_calls) == 1 and "--resume" not in linux_calls[0]
    journal = json.loads(
        (output / "real_execution_journal.json").read_text(encoding="utf-8")
    )
    assert len([event for event in journal["events"] if event["phase"] == "started"]) == 9

    # A crash after mkdir but before the immutable child plan is preserved in
    # a content-hashed quarantine, then the same parent attempt starts cleanly.
    journal["events"].pop()
    pending_variant = str(journal["events"][-1]["variant"])
    pending_run_root = output / "runs" / pending_variant.lower().replace("-", "_")
    (pending_run_root / "full_matrix_plan.json").unlink()
    (pending_run_root / "partial-initialization.json").write_text(
        '{"phase":"before-plan"}', encoding="utf-8"
    )
    (output / "real_execution_journal.json").write_text(
        json.dumps(journal), encoding="utf-8"
    )
    linux_calls.clear()
    recovered_after_child_mkdir = ablation_runner.run_campaign(args)
    assert recovered_after_child_mkdir["status"] == "complete"
    assert len(linux_calls) == 1 and "--resume" not in linux_calls[0]
    journal = json.loads(
        (output / "real_execution_journal.json").read_text(encoding="utf-8")
    )
    terminal = journal["events"][-1]
    quarantine = output / str(terminal["recovered_partial_child_root"])
    assert quarantine.is_dir()
    assert len(str(terminal["recovered_partial_child_tree_hash"])) == 64
    assert (quarantine / "partial-initialization.json").is_file()

    # A parent failure is terminal for this campaign root even when --resume is
    # supplied; preserving balance requires a fresh root and a complete pass.
    journal["events"][-1]["phase"] = "failed"
    journal["events"][-1]["error"] = "RuntimeError: interrupted child"
    (output / "real_execution_journal.json").write_text(
        json.dumps(journal), encoding="utf-8"
    )
    linux_calls.clear()
    with pytest.raises(RuntimeError, match="parent failed terminal"):
        ablation_runner.run_campaign(args)
    assert linux_calls == []


def test_balanced_campaign_rejects_retry_failed_before_writing(tmp_path: Path) -> None:
    output = tmp_path / "retry-root"
    with pytest.raises(ValueError, match="new output root"):
        ablation_runner.run_campaign(SimpleNamespace(
            config=CONFIG,
            output=output,
            bootstrap_replicates=100,
            apply=True,
            resume=True,
            retry_failed=True,
        ))
    assert not output.exists()


def _write_model_preflight_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    cql_builder: StateBuilder | None = None,
    detector_state_hash: str | None = None,
    cql_freeze_reward_hash: str = DURATION_REWARD_SCHEMA_HASH,
    ppo_primary_artifact: str = "model.zip",
) -> tuple[Path, Path, StateBuilder, StateBuilder]:
    ppo = tmp_path / "ppo"
    cql = tmp_path / "cql"
    ppo_builder = StateBuilder().freeze()
    cql_builder = cql_builder or StateBuilder().freeze()
    ppo_builder.save(ppo / "state_schema.json")
    cql_builder.save(cql / "state_schema.json")
    ActionCodec().save(ppo / "action_schema.json")
    action_hash = ActionCodec().schema_hash
    model_path = ppo / "model.zip"
    model_path.write_bytes(b"frozen-ppo-fixture")
    primary_hashes = {"ppo": sha256_file(model_path), "cql": "b" * 64}
    split_unsigned = {
        "format_version": 1,
        "partition_kind": "on_policy_training_seed_domain",
        "state_schema_hash": ppo_builder.schema_hash,
        "state_stats_hash": ppo_builder.stats_hash,
        "reward_schema_hash": PPO_REWARD_SCHEMA_HASH,
    }
    split_hash = canonical_json_hash(split_unsigned)
    (ppo / "split_manifest.json").write_text(
        json.dumps({**split_unsigned, "split_manifest_hash": split_hash}),
        encoding="utf-8",
    )
    detector = OODDetector(
        np.zeros(ppo_builder.observation_size),
        np.ones(ppo_builder.observation_size),
        threshold=4.0,
        action_schema_hash=action_hash,
        state_schema_hash=detector_state_hash or ppo_builder.schema_hash,
        state_stats_hash=ppo_builder.stats_hash,
        split_manifest_hash=split_hash,
        candidate_model_hash=primary_hashes["ppo"],
        reward_schema_hash=PPO_REWARD_SCHEMA_HASH,
    )
    detector.save(ppo / "ood_detector.json")
    cql_detector = OODDetector(
        np.zeros(cql_builder.observation_size),
        np.ones(cql_builder.observation_size),
        threshold=4.0,
        action_schema_hash=action_hash,
        state_schema_hash=cql_builder.schema_hash,
        state_stats_hash=cql_builder.stats_hash,
        split_manifest_hash=split_hash,
        candidate_model_hash=primary_hashes["cql"],
        reward_schema_hash=DURATION_REWARD_SCHEMA_HASH,
    )
    cql_detector.save(cql / "ood_detector.json")
    (cql / "training_metadata.json").write_text(json.dumps({
        "algorithm": "discrete_cql",
        "candidate_model_hash": primary_hashes["cql"],
        "action_schema_hash": action_hash,
        "state_schema_hash": cql_builder.schema_hash,
        "state_stats_hash": cql_builder.stats_hash,
        "reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
        "split_manifest_hash": split_hash,
        "model_freeze_manifest_path": "model_freeze_manifest.json",
        "ood_detector_path": "ood_detector.json",
        "ood_detector_hash": cql_detector.detector_hash,
    }), encoding="utf-8")
    (ppo / "model_metadata.json").write_text(json.dumps({
        "algorithm": "MaskablePPO",
        "action_schema_hash": action_hash,
        "state_schema_hash": ppo_builder.schema_hash,
        "state_stats_hash": ppo_builder.stats_hash,
        "reward_schema_hash": PPO_REWARD_SCHEMA_HASH,
        "reward": PPO_REWARD_WEIGHTS,
        "split_manifest_hash": split_hash,
        "model_path": "model.zip",
        "model_sha256": primary_hashes["ppo"],
        "model_freeze_manifest_path": "model_freeze_manifest.json",
        "ood_detector": {"detector_hash": detector.detector_hash},
    }), encoding="utf-8")

    def fake_freeze(directory: Path) -> SimpleNamespace:
        label = Path(directory).name
        builder = ppo_builder if label == "ppo" else cql_builder
        bindings = {
            "action_schema_hash": action_hash,
            "state_schema_hash": builder.schema_hash,
            "state_stats_hash": builder.stats_hash,
            "reward_schema_hash": (
                PPO_REWARD_SCHEMA_HASH
                if label == "ppo"
                else cql_freeze_reward_hash
            ),
            "split_manifest_hash": split_hash,
        }
        return SimpleNamespace(
            algorithm="MaskablePPO" if label == "ppo" else "discrete_cql",
            primary_artifact=(
                ppo_primary_artifact if label == "ppo" else "offline_q_model.pt"
            ),
            bindings=bindings,
            primary_artifact_sha256=primary_hashes[label],
            freeze_manifest_hash=("d" if label == "ppo" else "e") * 64,
        )

    monkeypatch.setattr(
        ablation_runner, "verify_model_freeze_manifest", fake_freeze
    )
    return ppo, cql, ppo_builder, cql_builder


def test_campaign_model_preflight_accepts_valid_v3_ppo_and_cql_bindings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ppo, cql, builder, _cql_builder = _write_model_preflight_fixture(
        tmp_path, monkeypatch
    )
    bindings = _validate_campaign_model_bindings(
        ppo_model_dir=ppo,
        cql_model_dir=cql,
        ood_detector_path=None,
    )
    assert bindings["state_schema_hash"] == builder.schema_hash
    assert bindings["state_stats_hash"] == builder.stats_hash
    assert bindings["action_schema_hash"] == ActionCodec().schema_hash
    assert bindings["ppo_model_reward_schema_hash"] == PPO_REWARD_SCHEMA_HASH
    assert bindings["cql_model_reward_schema_hash"] == DURATION_REWARD_SCHEMA_HASH
    assert bindings["runtime_transition_reward_schema_hash"] == DURATION_REWARD_SCHEMA_HASH
    assert bindings["ppo_primary_model_sha256"] == sha256_file(ppo / "model.zip")
    assert bindings["cql_primary_model_sha256"] == "b" * 64
    assert set(bindings["expected_runtime_method_binding_hashes"]) == {
        "ppo:Guarded", "cql:Guarded", "cql:OfflineQ",
    }
    for key, value in bindings.items():
        if key.endswith("_hash") and key != "expected_runtime_method_binding_hashes":
            assert isinstance(value, str) and len(value) == 64


@pytest.mark.parametrize(
    "fault",
    [
        "legacy_ppo_state",
        "legacy_cql_state",
        "normalization_mismatch",
        "legacy_ood_binding",
        "freeze_binding_mismatch",
        "ppo_reward_claim_mismatch",
        "ppo_primary_type_mismatch",
    ],
)
def test_campaign_model_preflight_rejects_non_v3_or_inconsistent_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    cql_builder = (
        StateBuilder(
            mean=[1.0, *([0.0] * (len(FEATURE_NAMES) - 1))],
            std=[1.0] * len(FEATURE_NAMES),
            fitted=True,
            frozen=True,
        )
        if fault == "normalization_mismatch"
        else None
    )
    ppo, cql, _ppo_builder, _cql_builder = _write_model_preflight_fixture(
        tmp_path,
        monkeypatch,
        cql_builder=cql_builder,
        detector_state_hash="f" * 64 if fault == "legacy_ood_binding" else None,
        cql_freeze_reward_hash=(
            "f" * 64
            if fault == "freeze_binding_mismatch"
            else DURATION_REWARD_SCHEMA_HASH
        ),
        ppo_primary_artifact=(
            "weights.pt" if fault == "ppo_primary_type_mismatch" else "model.zip"
        ),
    )
    if fault in {"legacy_ppo_state", "legacy_cql_state"}:
        target = ppo if fault == "legacy_ppo_state" else cql
        raw = json.loads((target / "state_schema.json").read_text(encoding="utf-8"))
        raw["version"] = 2
        (target / "state_schema.json").write_text(json.dumps(raw), encoding="utf-8")
    if fault == "ppo_reward_claim_mismatch":
        metadata_path = ppo / "model_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["reward"]["completion_time"] = 2.0
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ValueError):
        _validate_campaign_model_bindings(
            ppo_model_dir=ppo,
            cql_model_dir=cql,
            ood_detector_path=None,
        )


def test_outer_failure_row_keeps_formal_runtime_reward_and_ablation_binding() -> None:
    spec = next(spec for spec in _specs() if spec.variant == "No-History")
    task = {
        "task_key": "1" * 64,
        "global_index": 1,
        "transport": "tls",
        "method": spec.runtime_method,
        "method_order": [spec.runtime_method],
        "model_binding_hash": "2" * 64,
        "action_schema_hash": ActionCodec().schema_hash,
        "state_schema_hash": StateBuilder().schema_hash,
        "state_stats_hash": StateBuilder().stats_hash,
    }
    row = _failure_from_exception(
        SimpleNamespace(candidate_id=None),
        task,
        attempt_number=1,
        exc=TimeoutError("timeout"),
        platform_metadata={"platform_class": "native_linux"},
        ablation_spec=spec,
    )
    assert row["reward_schema_hash"] == DURATION_REWARD_SCHEMA_HASH
    assert row["ablation_spec_hash"] == spec.canonical_hash
    assert row["ablation_variant"] == spec.variant
    assert row["model_binding_hash"] == task["model_binding_hash"]


def test_campaign_model_preflight_fails_before_schedule_journal_or_real_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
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
        "_validate_campaign_model_bindings",
        lambda **_kwargs: (_ for _ in ()).throw(ValueError("legacy v2 state")),
    )
    output = tmp_path / "campaign"
    with pytest.raises(ValueError, match="legacy v2 state"):
        ablation_runner.run_campaign(SimpleNamespace(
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
    assert not (output / "real_execution_schedule.json").exists()
    assert not (output / "real_execution_journal.json").exists()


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

    no_protocol = DeployableAblationRuntime(
        next(
            spec for spec in _specs() if spec.variant == "No-protocol-telemetry"
        ),
        builder,
        codec,
    )
    protocol_state = no_protocol.transform_observation(observation)
    protocol_matrix = protocol_state.reshape(builder.history_length, width)
    source_matrix = observation.reshape(builder.history_length, width)
    for name in PROTOCOL_TELEMETRY_FEATURES:
        index = FEATURE_NAMES.index(name)
        assert np.all(protocol_matrix[:, index] == 0)
        assert np.all(protocol_matrix[:, len(FEATURE_NAMES) + index] == 1)
    retained = [
        index
        for index, name in enumerate(FEATURE_NAMES)
        if name not in PROTOCOL_TELEMETRY_FEATURES
    ]
    assert np.array_equal(protocol_matrix[:, retained], source_matrix[:, retained])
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
    state_builder = StateBuilder()
    action_schema_hash = ActionCodec().schema_hash
    model_binding_hash = TEST_MODEL_BINDINGS[
        f"{spec.model_source}:{spec.runtime_method}"
    ]
    task: dict[str, object] = {
        **common,
        "task_key": spec.canonical_hash,
        "scenario_id": f"scenario-{spec.variant}",
        "condition_hash": "9" * 64,
        "global_index": 0,
        "method": spec.runtime_method,
        "git_commit": execution_commit,
        "config_hash": config_hash,
        "model_binding_hash": model_binding_hash,
        "action_schema_hash": action_schema_hash,
        "state_schema_hash": state_builder.schema_hash,
        "state_stats_hash": state_builder.stats_hash,
    }
    plan_unsigned: dict[str, object] = {
        "schema_version": 1,
        "git_commit": execution_commit,
        "config_hash": config_hash,
        "action_schema_hash": action_schema_hash,
        "state_schema_hash": state_builder.schema_hash,
        "state_stats_hash": state_builder.stats_hash,
        "model_binding_hashes": {spec.runtime_method: model_binding_hash},
        "method_state_schema_hashes": {
            spec.runtime_method: state_builder.schema_hash
        },
        "method_state_stats_hashes": {
            spec.runtime_method: state_builder.stats_hash
        },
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
        "reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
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
    source_state = [state_builder.schema_hash, state_builder.stats_hash]
    model_metadata = {
        spec.model_source: {
            "path": f"/frozen/{spec.model_source}",
            "hash": TEST_POLICY_BINDINGS[spec.model_source],
            "state": source_state,
        },
        "ood_hash": TEST_OOD_ARTIFACT_BINDINGS[spec.model_source],
        "method_binding_hashes": {spec.runtime_method: model_binding_hash},
        "method_state_schema_hashes": {
            spec.runtime_method: state_builder.schema_hash
        },
        "method_state_stats_hashes": {
            spec.runtime_method: state_builder.stats_hash
        },
    }
    model_metadata_path = run_root / "model_metadata.json"
    model_metadata_path.write_text(json.dumps(model_metadata), encoding="utf-8")
    model_snapshot_path = run_root / "model_freeze_manifest.json"
    model_snapshot_path.write_text(json.dumps({
        "action_schema_hash": action_schema_hash,
        "model_bindings": model_metadata,
    }), encoding="utf-8")
    files = {
        path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        for path in (
            plan_path,
            transfer_path,
            block_path,
            model_metadata_path,
            model_snapshot_path,
        )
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


def _write_bound_no_safety_run(
    root: Path,
    spec: AblationSpec,
    frozen_contract: dict[str, object],
) -> None:
    surrogate = root / "surrogate_runs" / "no_safety_mask"
    surrogate.mkdir(parents=True, exist_ok=True)
    project_path = default_config_path().resolve()
    project = load_project_config(project_path)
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
    project_config_hash = _domain_hash(
        PROJECT_CONFIG_HASH_DOMAIN, project.to_dict()
    )
    source_policy_hash = _domain_hash(
        SOURCE_SECURITY_POLICY_HASH_DOMAIN, source_policy_dict
    )
    projected_policy_hash = _domain_hash(
        SURROGATE_SECURITY_POLICY_HASH_DOMAIN, projected_policy_dict
    )
    episode_key = "1" * 64
    plan_unsigned = {
        "schema_version": 2,
        "execution_class": "surrogate_test_only",
        "result_class": COUNTERFACTUAL_RESULT_CLASS,
        "transport_dimension": "surrogate_target_conditioning_only",
        "real_protocol_execution": False,
        "real_security_event_measurement": REAL_SECURITY_STATUS,
        "projection_class": "application_policy_projection_no_real_transport",
        "project_config_source": str(project_path),
        "project_config_source_sha256": sha256_file(project_path),
        "project_config_hash_domain": PROJECT_CONFIG_HASH_DOMAIN,
        "project_config_hash": project_config_hash,
        "source_security_policy": source_policy_dict,
        "source_security_policy_hash_domain": SOURCE_SECURITY_POLICY_HASH_DOMAIN,
        "source_security_policy_hash": source_policy_hash,
        "surrogate_security_policy": projected_policy_dict,
        "surrogate_security_policy_hash_domain": SURROGATE_SECURITY_POLICY_HASH_DOMAIN,
        "surrogate_security_policy_hash": projected_policy_hash,
        "transport_evidence": "none_surrogate_no_real_channel",
        "ablation_spec": spec.to_dict(),
        "execution_git_commit": "c" * 40,
        "training_git_commit": "d" * 40,
        "candidate_model_hash": frozen_contract["cql_primary_model_sha256"],
        "model_freeze_manifest_hash": frozen_contract[
            "cql_model_freeze_manifest_hash"
        ],
        "ood_detector_hash": frozen_contract["cql_ood_detector_hash"],
        "episode_count": 1,
        "episodes": [{
            "episode_key": episode_key,
            "network_profile": "mixed_mobile",
            "target_transport": "tcp_tls13",
            "file_size_mib": 100,
            "data_type": "mixed",
            "repetition": 0,
        }],
    }
    plan = {
        **plan_unsigned,
        "plan_hash": _domain_hash(
            "sacf-no-safety-mask-surrogate-plan-v2", plan_unsigned
        ),
    }
    plan_path = surrogate / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    common = {
        "plan_hash": plan["plan_hash"],
        "episode_key": episode_key,
        "transport": "none_surrogate",
        "result_class": plan["result_class"],
        "counterfactual_only": True,
        "real_protocol_executed": False,
        "real_security_event_measurement": plan["real_security_event_measurement"],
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
        "project_config_hash": project_config_hash,
        "source_security_policy_hash": source_policy_hash,
        "surrogate_security_policy_hash": projected_policy_hash,
        "security_policy_projection_class": plan["projection_class"],
    }
    transfer_path = surrogate / "no_safety_mask_per_transfer.csv"
    _write_csv(transfer_path, [{
        **common,
        "completed": True,
        "status": "ok",
        "counterfactual_unsafe_proposal_count": 0,
    }])
    block_path = surrogate / "no_safety_mask_per_block.csv"
    _write_csv(block_path, [{
        **common,
        "block_id": 0,
        "counterfactual_unsafe_proposal": False,
        "base_action_mask_hash": "2" * 64,
        "effective_action_mask_hash": "3" * 64,
    }])
    reason_path = surrogate / "no_safety_mask_failed_conditions.csv"
    _write_csv(reason_path, [], fieldnames=["failed_condition"])
    attempt_path = surrogate / "no_safety_mask_attempts.csv"
    _write_csv(attempt_path, [{
        "episode_key": episode_key,
        "attempt_number": 1,
        "status": "ok",
        "completed": True,
        "attempt_record_hash": "4" * 64,
        "plan_hash": plan["plan_hash"],
    }])
    summary = {
        "schema_version": 1,
        "result_class": plan["result_class"],
        "counterfactual_only": True,
        "real_protocol_executed": False,
        "real_security_event_measurement": plan["real_security_event_measurement"],
        "plan_hash": plan["plan_hash"],
        "planned_episodes": 1,
        "effective_episodes": 1,
        "completed_episodes": 1,
        "attempt_count": 1,
        "proposal_count": 1,
        "counterfactual_unsafe_proposal_count": 0,
        "counterfactual_unsafe_proposal_rate": 0.0,
        "ablation_spec_hash": spec.canonical_hash,
        "candidate_model_hash": frozen_contract["cql_primary_model_sha256"],
        "model_freeze_manifest_hash": frozen_contract[
            "cql_model_freeze_manifest_hash"
        ],
        "ood_detector_hash": frozen_contract["cql_ood_detector_hash"],
        "project_config_hash": project_config_hash,
        "source_security_policy_hash": source_policy_hash,
        "surrogate_security_policy_hash": projected_policy_hash,
        "security_policy_projection_class": plan["projection_class"],
        "plan_sha256": sha256_file(plan_path),
    }
    summary_path = surrogate / "no_safety_mask_summary.json"
    summary_path.write_text(json.dumps(summary), encoding="utf-8")
    outputs = {
        path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
        for path in (
            plan_path,
            transfer_path,
            block_path,
            reason_path,
            attempt_path,
            summary_path,
        )
    }
    (surrogate / "manifest.json").write_text(json.dumps({
        **summary,
        "manifest_status": "complete",
        "outputs": outputs,
    }), encoding="utf-8")


def _write_complete_statistics_fixture(
    root: Path,
    *,
    failed_variant: str | None = None,
) -> tuple[tuple[AblationSpec, ...], dict[str, object]]:
    specs = _specs()
    frozen_contract: dict[str, object] = {
        "action_schema_hash": ActionCodec().schema_hash,
        "state_schema_hash": StateBuilder().schema_hash,
        "state_stats_hash": StateBuilder().stats_hash,
        "ppo_model_reward_schema_hash": PPO_REWARD_SCHEMA_HASH,
        "cql_model_reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
        "runtime_transition_reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
        "ppo_primary_model_sha256": "a" * 64,
        "cql_primary_model_sha256": "b" * 64,
        "ppo_model_freeze_manifest_hash": "c" * 64,
        "cql_model_freeze_manifest_hash": "d" * 64,
        "ppo_ood_detector_hash": "f" * 64,
        "cql_ood_detector_hash": "e" * 64,
        "ppo_policy_artifact_binding_hash": TEST_POLICY_BINDINGS["ppo"],
        "cql_policy_artifact_binding_hash": TEST_POLICY_BINDINGS["cql"],
        "ppo_ood_artifact_binding_hash": TEST_OOD_ARTIFACT_BINDINGS["ppo"],
        "cql_ood_artifact_binding_hash": TEST_OOD_ARTIFACT_BINDINGS["cql"],
        "expected_runtime_method_binding_hashes": TEST_MODEL_BINDINGS,
    }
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
                "child_status": "complete",
            },
        ])
    journal_path = root / "real_execution_journal.json"
    journal_path.write_text(json.dumps({
        "schema_version": 1,
        "schedule_hash": schedule["schedule_hash"],
        "events": events,
    }), encoding="utf-8")
    no_safety = next(spec for spec in specs if spec.variant == "No-Safety-Mask")
    _write_bound_no_safety_run(root, no_safety, frozen_contract)
    (root / "ablation_plan_manifest.json").write_text(json.dumps({
        "schema_version": 2,
        "execution_git_commit": "c" * 40,
        "training_model_git_commits": {"cql": "d" * 40, "ppo": "e" * 40},
        "specifications": [spec.to_dict() for spec in specs],
        "real_execution_schedule_hash": schedule["schedule_hash"],
        "real_execution_schedule_sha256": sha256_file(schedule_path),
        "real_execution_journal_sha256": sha256_file(journal_path),
        "model_freeze_manifest_hashes": {"ppo": "c" * 64, "cql": "d" * 64},
        "frozen_model_contract": frozen_contract,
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
        ("model_binding_hash", "f" * 64, "planned task field model_binding_hash"),
        ("action_schema_hash", "f" * 64, "planned task field action_schema_hash"),
        ("state_schema_hash", "", "planned task field state_schema_hash"),
        ("state_stats_hash", "f" * 64, "planned task field state_stats_hash"),
        ("reward_schema_hash", "f" * 64, "current reward schema"),
        ("reward_schema_hash", "", "current reward schema"),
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


def test_statistics_rejects_internally_rehashed_noncurrent_state_plan(
    tmp_path: Path,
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
    plan_path = run_root / "full_matrix_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan.pop("plan_hash")
    plan["state_schema_hash"] = "f" * 64
    plan["method_state_schema_hashes"] = {specs[0].runtime_method: "f" * 64}
    plan["tasks"][0]["state_schema_hash"] = "f" * 64
    plan["plan_hash"] = matrix_domain_hash(PLAN_HASH_DOMAIN, plan)
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    _refresh_child_registration(run_root, "full_matrix_plan.json")
    with pytest.raises(ValueError, match="current schemas"):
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


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("child_ood", "child model/freeze/OOD source binding mismatch"),
        ("no_safety_candidate", "No-Safety-Mask transfer row lost plan/schema/model binding"),
        ("no_safety_policy", "No-Safety-Mask transfer row lost plan/schema/model binding"),
    ],
)
def test_completed_statistics_rejects_rehashed_model_binding_tampering(
    tmp_path: Path,
    tamper: str,
    message: str,
) -> None:
    specs, _schedule = _write_complete_statistics_fixture(tmp_path)
    if tamper == "child_ood":
        run_root = tmp_path / "runs" / "no_history"
        metadata_path = run_root / "model_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        metadata["ood_hash"] = "0" * 64
        metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
        snapshot_path = run_root / "model_freeze_manifest.json"
        snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
        snapshot["model_bindings"] = metadata
        snapshot_path.write_text(json.dumps(snapshot), encoding="utf-8")
        _refresh_child_registration(run_root, "model_metadata.json")
        _refresh_child_registration(run_root, "model_freeze_manifest.json")
    else:
        surrogate = tmp_path / "surrogate_runs" / "no_safety_mask"
        transfer_path = surrogate / "no_safety_mask_per_transfer.csv"
        rows = _read_csv_rows(transfer_path)
        field = (
            "candidate_model_hash"
            if tamper == "no_safety_candidate"
            else "surrogate_security_policy_hash"
        )
        rows[0][field] = "0" * 64
        _write_csv(transfer_path, rows)
        manifest_path = surrogate / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["outputs"][transfer_path.name] = {
            "sha256": sha256_file(transfer_path),
            "bytes": transfer_path.stat().st_size,
        }
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        collate_ablation_artifacts(
            campaign_root=tmp_path,
            specs=specs,
            execution_commit="c" * 40,
            training_model_commits={"cql": "d" * 40, "ppo": "e" * 40},
            seed=7,
            bootstrap_replicates=100,
        )


@pytest.mark.parametrize(
    ("tamper", "message"),
    [
        ("missing_source_policy", "omitted its frozen security-policy provenance"),
        ("reproject_transport", "security-policy hash/projection mismatch"),
    ],
)
def test_completed_statistics_rejects_rehashed_no_safety_policy_plan_tampering(
    tmp_path: Path,
    tamper: str,
    message: str,
) -> None:
    specs, _schedule = _write_complete_statistics_fixture(tmp_path)
    plan_path = tmp_path / "surrogate_runs" / "no_safety_mask" / "plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    plan.pop("plan_hash")
    if tamper == "missing_source_policy":
        plan.pop("source_security_policy")
    else:
        projected = dict(plan["surrogate_security_policy"])
        projected["allowed_transport_profiles"] = ["TLS13"]
        plan["surrogate_security_policy"] = projected
        plan["surrogate_security_policy_hash"] = _domain_hash(
            SURROGATE_SECURITY_POLICY_HASH_DOMAIN, projected
        )
    plan["plan_hash"] = _domain_hash(
        "sacf-no-safety-mask-surrogate-plan-v2", plan
    )
    plan_path.write_text(json.dumps(plan), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        collate_ablation_artifacts(
            campaign_root=tmp_path,
            specs=specs,
            execution_commit="c" * 40,
            training_model_commits={"cql": "d" * 40, "ppo": "e" * 40},
            seed=7,
            bootstrap_replicates=100,
        )
