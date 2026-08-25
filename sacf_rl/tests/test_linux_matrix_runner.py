from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from sacf_rl.cli import _linux_netem, build_parser as build_root_parser
from sacf_rl.common.hashing import sha256_file
from sacf_rl.experiments.full_run_finalize import finalize_full_run
from sacf_rl.experiments.linux_netem_runner import (
    PROJECT_CONFIG_HASH_DOMAIN,
    SECURITY_POLICY_HASH_DOMAIN,
    _append_model_args,
    _remote_endpoint_command,
    _task_result_bindings,
    build_parser,
    run,
)
from sacf_rl.experiments.matrix_plan import domain_hash


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


@pytest.mark.skipif(os.name != "posix", reason="POSIX venvs use interpreter symlinks")
def test_remote_endpoint_command_preserves_venv_symlink_and_is_absolute(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_python = tmp_path / "base" / "python3"
    base_python.parent.mkdir()
    base_python.write_text("#!/bin/sh\n", encoding="utf-8")
    base_python.chmod(0o755)
    venv_python = tmp_path / "venv" / "bin" / "python"
    venv_python.parent.mkdir(parents=True)
    venv_python.symlink_to(base_python)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "sacf_rl.experiments.linux_netem_runner.sys.executable",
        "venv/bin/python",
    )

    command = _remote_endpoint_command()

    assert command == [
        str(venv_python.absolute()),
        "-m",
        "sacf_rl.experiments.remote_endpoint",
    ]
    assert Path(command[0]).is_symlink()
    assert Path(command[0]).resolve() == base_python


def test_task_result_bindings_include_project_and_security_scope() -> None:
    task = {
        "git_commit": "c" * 40,
        "config_hash": "1" * 64,
        "project_config_hash": "2" * 64,
        "security_policy_hash": "3" * 64,
        "model_binding_hash": "4" * 64,
        "action_schema_hash": "5" * 64,
        "state_schema_hash": "6" * 64,
        "state_stats_hash": "7" * 64,
    }

    assert _task_result_bindings(task) == task


@pytest.mark.parametrize(
    ("server_scope", "expected_status"),
    [
        pytest.param(None, "failed", id="missing"),
        pytest.param("remote_unshaped_validation", "failed", id="wrong"),
        pytest.param("linux_three_namespace_netem", "ok", id="correct"),
    ],
)
def test_execute_task_fails_closed_on_server_scope_and_preserves_formal_bindings(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    server_scope: str | None,
    expected_status: str,
) -> None:
    from sacf_rl.experiments import linux_netem_runner

    scenario = {
        "scenario_id": "a" * 64,
        "condition_hash": "b" * 64,
        "condition_hash_domain": "test-condition-v1",
        "netem_schedule_hash": "c" * 64,
        "netem_schedule_hash_domain": "test-schedule-v1",
        "domain_label": "held_out",
        "comparison_seed": 17,
    }
    task = {
        **scenario,
        "task_key": "d" * 64,
        "global_index": 0,
        "method": "FCST",
        "method_order_index": 0,
        "method_order": ["FCST"],
        "transport": "tls",
        "network_profile": "stable_good",
        "file_size_mib": 1,
        "data_type": "mixed",
        "repetition": 0,
        "git_commit": "e" * 40,
        "config_hash": "1" * 64,
        "project_config_hash": "2" * 64,
        "security_policy_hash": "3" * 64,
        "model_binding_hash": "4" * 64,
        "action_schema_hash": "5" * 64,
        "state_schema_hash": "6" * 64,
        "state_stats_hash": "7" * 64,
        "candidate_evaluation_authorization_hash": None,
        "timeout_s": 30.0,
    }
    attempt_dir = tmp_path / "attempt"
    attempt_dir.mkdir()
    source = tmp_path / "source.bin"
    source.write_bytes(b"scope-binding-fixture")
    source_hash = sha256_file(source)
    destination = attempt_dir / "received.bin"
    destination.write_bytes(source.read_bytes())

    endpoint_result = {
        "completed": True,
        "source_sha256": source_hash,
        "destination_sha256": source_hash,
    }
    client_payload = {
        "status": "ok",
        "scenario": scenario,
        "ablation": None,
        "result": endpoint_result,
        "security_evidence": {"fixture": "client"},
        "execution_scope": "linux_three_namespace_netem",
        "network_profile": task["network_profile"],
        "candidate_id": None,
        "candidate_evaluation_authorization_hash": None,
        "timing": {
            "profile_conditioned_monotonic_ns": 1,
            "client_handshake_start_monotonic_ns": 2,
            "client_handshake_end_monotonic_ns": 3,
            "profile_start_monotonic_ns": 4,
            "client_transfer_start_monotonic_ns": 5,
        },
        "pre_telemetry": {},
        "blocks": 1,
        "block_records": [{}],
        "decisions": [{"executed_action_id": 0, "inference_ms": 0.1}],
        "transitions": [{"scenario_id": scenario["scenario_id"]}],
        "elapsed_s": 1.0,
    }
    server_payload = {
        "status": "ok",
        "scenario": scenario,
        "result": {**endpoint_result, "blocks_completed": 1},
        "security_evidence": {"fixture": "server"},
    }
    if server_scope is not None:
        server_payload["execution_scope"] = server_scope

    class FinishedProcess:
        returncode = 0

        def poll(self) -> int:
            return self.returncode

        def wait(self, *, timeout: float | None = None) -> int:
            del timeout
            return self.returncode

        def terminate(self) -> None:
            self.returncode = -15

        def kill(self) -> None:
            self.returncode = -9

    def popen(command: list[str], **_kwargs: object) -> FinishedProcess:
        payload = server_payload if "tls-server" in command else client_payload
        name = "server.json" if "tls-server" in command else "client.json"
        (attempt_dir / name).write_text(json.dumps(payload), encoding="utf-8")
        return FinishedProcess()

    class FixtureScheduler:
        error = None
        events: list[dict[str, object]] = []

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    class FixtureKeyProvider:
        def provide(self, *, transfer_id: str) -> SimpleNamespace:
            del transfer_id
            return SimpleNamespace(
                key=b"K" * 32,
                provenance=SimpleNamespace(
                    mode="secure_random",
                    predictable=False,
                    security_claim_eligible=True,
                ),
            )

    class FixtureTopology:
        server_ip = "10.203.2.2"
        server = "fixture-server"
        client = "fixture-client"

        def condition_commands(
            self,
            _conditions: object,
            *,
            random_seed: int,
        ) -> list[list[str]]:
            assert random_seed > 0
            return []

        def namespace_command(self, _namespace: str, command: list[str]) -> list[str]:
            return command

    monkeypatch.setattr(
        linux_netem_runner,
        "load_experiment_config",
        lambda _path: SimpleNamespace(key_mode="secure_random", superblock_size=1024),
    )
    monkeypatch.setattr(
        linux_netem_runner,
        "experiment_key_provider",
        lambda *_args, **_kwargs: FixtureKeyProvider(),
    )
    monkeypatch.setattr(
        linux_netem_runner,
        "_create_key_memfd",
        lambda *_args: os.open(source, os.O_RDONLY),
    )
    monkeypatch.setattr(linux_netem_runner, "_wait_for_server_ready", lambda *_args: None)
    monkeypatch.setattr(linux_netem_runner, "_ProfileScheduler", FixtureScheduler)
    monkeypatch.setattr(linux_netem_runner.subprocess, "Popen", popen)
    monkeypatch.setattr(linux_netem_runner, "_security_evidence_complete", lambda *_args, **_kwargs: True)
    monkeypatch.setattr(
        linux_netem_runner,
        "_flatten_blocks",
        lambda *_args, **_kwargs: [{"block_id": 0}],
    )
    monkeypatch.setattr(
        linux_netem_runner,
        "_profile_exposure_evidence",
        lambda *_args, **_kwargs: {
            "profile_exposure_complete": True,
            "dynamic_claim_eligible": True,
            "netem_segments_expected": 1,
            "netem_segments_observed": 1,
        },
    )

    transfer, blocks = linux_netem_runner._execute_task(
        argparse.Namespace(
            config=tmp_path / "config.yaml",
            project_config=None,
            candidate_registry_root=None,
            candidate_id=None,
        ),
        topology=FixtureTopology(),
        profile=SimpleNamespace(segments=(SimpleNamespace(conditions={}),)),
        scenario=scenario,
        task=task,
        attempt_number=0,
        attempt_dir=attempt_dir,
        source=source,
        source_hash=source_hash,
        certificates=SimpleNamespace(
            certificate=tmp_path / "certificate.pem",
            private_key=tmp_path / "private-key.pem",
        ),
        platform_metadata={
            "platform_class": "WSL2",
            "environment_binding_hash": "8" * 64,
        },
        ablation_spec=None,
    )

    assert transfer["status"] == expected_status
    assert transfer["project_config_hash"] == task["project_config_hash"]
    assert transfer["security_policy_hash"] == task["security_policy_hash"]
    if expected_status == "failed":
        assert blocks == []
        assert transfer["error"] == (
            "remote scope, profile, candidate, or evaluation authorization mismatch"
        )
    else:
        assert transfer["completed"] is True
        assert blocks == [{"block_id": 0}]


def test_top_level_cli_wires_resume_retry_and_matrix_filters(tmp_path: Path) -> None:
    args = build_root_parser().parse_args([
        "linux-netem",
        "--config", str(CONFIG_ROOT / "experiment_wsl_smoke.yaml"),
        "--output", str(tmp_path / "run"),
        "--resume",
        "--retry-failed",
        "--start-index", "17",
        "--only-profile", "stable_good",
        "--only-transport", "tls",
        "--only-method", "FCST",
        "--only-size", "1",
        "--only-content", "mixed",
        "--only-repetition", "0",
        "--candidate-evaluation-authorization-hash", "a" * 64,
    ])
    assert args.resume and args.retry_failed
    assert args.start_index == 17
    assert args.only_profile == ["stable_good"]
    assert args.only_transport == ["tls"]
    assert args.only_method == ["FCST"]
    assert args.only_size == [1]
    assert args.only_content == ["mixed"]
    assert args.only_repetition == [0]
    assert args.candidate_evaluation_authorization_hash == "a" * 64


def test_candidate_evaluation_authorization_reaches_only_registry_methods(tmp_path: Path) -> None:
    args = argparse.Namespace(
        ppo_model_dir=None,
        bc_model_path=None,
        candidate_registry_root=tmp_path / "registry",
        candidate_id="candidate-1",
        candidate_evaluation_authorization_hash="b" * 64,
        ood_detector_path=None,
        auto_rollback_active_candidate=False,
    )
    candidate = ["python", "-m", "sacf_rl.experiments.remote_endpoint"]
    _append_model_args(candidate, args, method="OfflineQ")
    assert "--candidate-evaluation" in candidate
    assert candidate[candidate.index("--candidate-evaluation-authorization-hash") + 1] == "b" * 64
    baseline = ["python", "-m", "sacf_rl.experiments.remote_endpoint"]
    _append_model_args(baseline, args, method="FCST")
    assert "--candidate-evaluation" not in baseline
    assert "--candidate-evaluation-authorization-hash" not in baseline


def test_top_level_cli_allows_scoped_evaluation_before_candidate_activation(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    from sacf_rl.experiments import linux_netem_runner

    monkeypatch.setattr(
        linux_netem_runner,
        "run",
        lambda _args: {"status": "dry_run", "performance_results_created": False},
    )
    args = build_root_parser().parse_args([
        "linux-netem",
        "--config", str(CONFIG_ROOT / "experiment_wsl_smoke.yaml"),
        "--output", str(tmp_path / "run"),
        "--candidate-registry-root", str(tmp_path / "registry"),
        "--candidate-id", "inactive-candidate",
        "--candidate-evaluation-authorization-hash", "a" * 64,
    ])
    assert _linux_netem(args) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "dry_run"


def test_wsl_full_dry_run_emits_exact_unexecuted_plan(tmp_path: Path) -> None:
    output = tmp_path / "full-plan"
    args = build_parser().parse_args([
        "--config", str(CONFIG_ROOT / "experiment_wsl_full.yaml"),
        "--output", str(output),
    ])
    result = run(args)
    assert result["status"] == "dry_run"
    assert result["planned_deployable"] == 10_080
    assert result["planned_analysis_only"] == 1_008
    assert result["selected_deployable"] == 10_080
    assert result["performance_results_created"] is False
    plan = json.loads((output / "full_matrix_plan.json").read_text(encoding="utf-8"))
    assert plan["scenario_count"] == 1_008
    assert len(plan["tasks"]) == 10_080
    assert len(plan["analysis_only"]) == 1_008
    assert plan["timeout_s"] == 300.0
    assert {task["timeout_s"] for task in plan["tasks"]} == {300.0}
    storage = json.loads((output / "storage_plan.json").read_text(encoding="utf-8"))
    assert storage["remaining_tasks"] == 10_080
    assert storage["serial_timeout_upper_bound_seconds"] == 10_080 * 300
    assert storage["required_free_bytes"] > storage["new_source_bytes"]
    assert not (output / "per_transfer.csv").exists()
    assert not (output / "per_block.csv").exists()
    snapshot = json.loads(
        (output / "project_config_snapshot.json").read_text(encoding="utf-8")
    )
    assert snapshot["project_config_hash"]
    assert snapshot["security_policy_hash"]
    assert snapshot["secret_material_included"] is False
    assert plan["project_config_hash"] == snapshot["project_config_hash"]
    assert plan["security_policy_hash"] == snapshot["security_policy_hash"]
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["planning_only"] is True
    assert manifest["timeout_s"] == 300.0
    assert manifest["files"]["full_matrix_plan.json"]["sha256"] == sha256_file(
        output / "full_matrix_plan.json"
    )
    assert manifest["files"]["project_config_snapshot.json"]["sha256"] == sha256_file(
        output / "project_config_snapshot.json"
    )
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    scope = json.loads((output / "selection_scope.json").read_text(encoding="utf-8"))
    resolved = json.loads((output / "resolved_config.json").read_text(encoding="utf-8"))
    assert selection["timeout_s"] == scope["timeout_s"] == resolved["timeout_s"] == 300.0


def test_wsl_full_selectors_keep_full_identity_and_oracle_scenarios(tmp_path: Path) -> None:
    output = tmp_path / "filtered-plan"
    args = build_parser().parse_args([
        "--config", str(CONFIG_ROOT / "experiment_wsl_full.yaml"),
        "--output", str(output),
        "--only-profile", "stable_good",
        "--only-transport", "tls",
        "--only-method", "FCST", "Guarded",
        "--only-size", "100",
        "--only-content", "mixed",
    ])
    result = run(args)
    assert result["planned_deployable"] == 10_080
    assert result["selected_deployable"] == 16
    assert result["selected_analysis_only"] == 8
    selection = json.loads((output / "selection.json").read_text(encoding="utf-8"))
    assert selection["selected_task_count"] == 16
    oracle = json.loads((output / "analysis_only_oracle_plan.json").read_text(encoding="utf-8"))
    assert len(oracle) == 8
    assert {row["status"] for row in oracle} == {"planned_not_executed"}

    resumed = build_parser().parse_args([
        "--config", str(CONFIG_ROOT / "experiment_wsl_full.yaml"),
        "--output", str(output),
        "--resume",
        "--only-profile", "stable_weak",
        "--only-transport", "tls",
        "--only-method", "FCST", "Guarded",
        "--only-size", "100",
        "--only-content", "mixed",
    ])
    resumed_result = run(resumed)
    assert resumed_result["selected_deployable"] == 16
    assert resumed_result["cumulative_selected_deployable"] == 32
    scope = json.loads((output / "selection_scope.json").read_text(encoding="utf-8"))
    assert scope["selected_task_count"] == 32
    assert scope["selected_analysis_only_count"] == 16
    oracle = json.loads((output / "analysis_only_oracle_plan.json").read_text(encoding="utf-8"))
    assert len(oracle) == 16


def test_resume_retry_rejects_timeout_change_before_topology_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sacf_rl.experiments import linux_netem_runner

    monkeypatch.setattr(
        linux_netem_runner,
        "git_state",
        lambda _root: {
            "commit": "c" * 40,
            "branch": "fixture",
            "dirty": False,
            "porcelain": [],
        },
    )
    output = tmp_path / "timeout-bound"
    common = [
        "--config", str(CONFIG_ROOT / "experiment_wsl_smoke.yaml"),
        "--output", str(output),
        "--only-profile", "stable_good",
        "--only-transport", "tls",
        "--only-method", "FCST",
        "--only-size", "1",
        "--only-content", "mixed",
    ]
    dry_result = run(build_parser().parse_args([*common, "--timeout-s", "300"]))
    assert dry_result["status"] == "dry_run"

    class ForbiddenTopology:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise AssertionError("topology execution began before timeout validation")

    monkeypatch.setattr(linux_netem_runner, "LinuxNetemTopology", ForbiddenTopology)
    with pytest.raises(RuntimeError, match="timeout"):
        run(build_parser().parse_args([
            *common,
            "--timeout-s", "600",
            "--apply",
            "--resume",
            "--retry-failed",
        ]))
    assert not (output / "per_transfer.csv").exists()


def test_applied_runner_registers_effective_project_config_and_resume_rejects_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from sacf_rl.experiments import linux_netem_runner

    project_raw = yaml.safe_load(
        (CONFIG_ROOT / "default.yaml").read_text(encoding="utf-8")
    )
    project_raw["security_policy"]["name"] = "fixture-effective-policy"
    project_path = tmp_path / "project.yaml"
    project_path.write_text(
        yaml.safe_dump(project_raw, allow_unicode=True, sort_keys=True),
        encoding="utf-8",
    )

    class FixtureTopology:
        def __init__(self, prefix: str, *, apply: bool = False) -> None:
            self.prefix = prefix
            self.apply = apply
            self.capability = SimpleNamespace(supported=True, reason="fixture")
            self.client = f"{prefix}-client"
            self.router = f"{prefix}-router"
            self.server = f"{prefix}-server"
            self.client_ip = "10.203.1.2"
            self.server_ip = "10.203.2.2"
            self.offload_evidence = {"fixture": True}
            self.cleanup_evidence = {"status": "complete", "fixture": True}

        def __enter__(self) -> "FixtureTopology":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def printable_plan(self, _conditions: object) -> str:
            return "fixture topology plan"

        def apply_conditions(self, _conditions: object, *, random_seed: int) -> None:
            assert random_seed > 0

        def validation(self) -> dict[str, object]:
            return {"ping": "fixture ping\n", "qdisc": "fixture qdisc\n"}

        def execute(
            self,
            _namespace: str,
            _command: object,
            *,
            timeout: int,
        ) -> SimpleNamespace:
            assert timeout == 30
            return SimpleNamespace(stdout="fixture evidence\n")

    monkeypatch.setattr(linux_netem_runner, "LinuxNetemTopology", FixtureTopology)
    monkeypatch.setattr(
        linux_netem_runner,
        "git_state",
        lambda _root: {
            "commit": "c" * 40,
            "branch": "fixture",
            "dirty": False,
            "porcelain": [],
        },
    )
    fixture_environment = linux_netem_runner.environment_metadata()
    fixture_environment["platform_class"] = "native_linux"
    fixture_environment["environment_schema_version"] = 2
    fixture_environment["environment_binding_domain"] = (
        "sacf-linux-netem-environment-binding-v2"
    )
    fixture_environment["wsl_application_provenance"] = None
    fixture_environment["wsl_application_version"] = None
    fixture_environment["wsl_version_output"] = []
    monkeypatch.setattr(
        linux_netem_runner,
        "environment_metadata",
        lambda **_kwargs: dict(fixture_environment),
    )
    monkeypatch.setattr(
        linux_netem_runner,
        "generate_localhost_certificate",
        lambda _directory: SimpleNamespace(),
    )

    def fail_without_network(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("fixture intentionally avoids a network transfer")

    monkeypatch.setattr(linux_netem_runner, "_execute_task", fail_without_network)
    output = tmp_path / "applied"
    common = [
        "--config", str(CONFIG_ROOT / "experiment_wsl_smoke.yaml"),
        "--project-config", str(project_path),
        "--output", str(output),
        "--apply",
        "--only-profile", "stable_good",
        "--only-transport", "tls",
        "--only-method", "FCST",
        "--only-size", "1",
        "--only-content", "mixed",
        "--timeout-s", "300",
        "--bootstrap-replicates", "10",
    ]
    dry_run_arguments = [value for value in common if value != "--apply"]
    dry_result = run(build_parser().parse_args(dry_run_arguments))
    assert dry_result["status"] == "dry_run"
    dry_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert dry_manifest["planning_only"] is True

    result = run(build_parser().parse_args([*common, "--resume"]))
    assert result["status"] == "complete"

    snapshot_path = output / "project_config_snapshot.json"
    frozen_snapshot_bytes = snapshot_path.read_bytes()
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    normalized = snapshot["project_config"]
    security_policy = normalized["security_policy"]
    assert snapshot["project_config_hash_domain"] == PROJECT_CONFIG_HASH_DOMAIN
    assert snapshot["project_config_hash"] == domain_hash(
        PROJECT_CONFIG_HASH_DOMAIN,
        normalized,
    )
    assert snapshot["security_policy_hash_domain"] == SECURITY_POLICY_HASH_DOMAIN
    assert snapshot["security_policy_hash"] == domain_hash(
        SECURITY_POLICY_HASH_DOMAIN,
        security_policy,
    )
    assert snapshot["secret_material_included"] is False
    serialized = json.dumps(snapshot, sort_keys=True)
    assert "file_key" not in serialized
    assert "key_material" not in serialized

    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["planning_only"] is False
    assert manifest["execution_scope"] == "linux_three_namespace_netem"
    assert manifest["network_execution"] == "linux_netns_veth_tc_netem"
    assert manifest["measurement_class"] == "controlled_emulation"
    assert manifest["platform_class"] == "native_linux"
    assert manifest["result_class"] == "native_linux_netns_netem_real_protocol"
    binding = manifest["files"]["project_config_snapshot.json"]
    assert binding["sha256"] == sha256_file(snapshot_path)
    assert manifest["project_config_hash"] == snapshot["project_config_hash"]
    assert manifest["security_policy_hash"] == snapshot["security_policy_hash"]
    assert manifest["timeout_s"] == 300.0

    with (output / "per_transfer.csv").open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as stream:
        transfer_rows = list(csv.DictReader(stream))
    assert len(transfer_rows) == 1
    assert float(transfer_rows[0]["timeout_s"]) == 300.0
    failures = json.loads((output / "failures.json").read_text(encoding="utf-8"))
    assert len(failures) == 1
    assert failures[0]["timeout_s"] == 300.0
    assert failures[0]["task"]["timeout_s"] == 300.0
    assert failures[0]["transfer"]["timeout_s"] == 300.0

    finalization = finalize_full_run(output)
    assert finalization["finalization_status"] == "artifact_finalization_complete"
    assert finalization["experiment_task_coverage_status"] == (
        "all_selected_tasks_attempted"
    )
    assert finalization["succeeded_task_count"] == 0
    assert finalization["failed_task_count"] == 1
    assert finalization["security_policy_hash"] == snapshot["security_policy_hash"]
    assert finalization["security_policy_hash_source"] == (
        "project_config_snapshot.json"
    )
    assert finalization["missing_security_policy_hash"] is False

    tampered_snapshot = dict(snapshot)
    tampered_snapshot["source"] = {
        **snapshot["source"],
        "file_name": "tampered-but-semantically-ignored.yaml",
    }
    snapshot_path.write_text(
        json.dumps(tampered_snapshot, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="registered project config snapshot"):
        run(build_parser().parse_args([*common, "--resume"]))
    snapshot_path.write_bytes(frozen_snapshot_bytes)

    project_raw["security_policy"]["name"] = "changed-policy"
    project_path.write_text(
        yaml.safe_dump(project_raw, allow_unicode=True, sort_keys=True),
        encoding="utf-8",
    )
    resumed = build_parser().parse_args([*common, "--resume"])
    with pytest.raises(RuntimeError, match="plan hash differs|project configuration differs"):
        run(resumed)
