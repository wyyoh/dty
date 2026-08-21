from __future__ import annotations

import argparse
import json
from pathlib import Path

from sacf_rl.cli import _linux_netem, build_parser as build_root_parser
from sacf_rl.experiments.linux_netem_runner import _append_model_args, build_parser, run


CONFIG_ROOT = Path(__file__).resolve().parents[1] / "configs"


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
        "--candidate-evaluation-authorization-hash", "a" * 64,
    ])
    assert args.resume and args.retry_failed
    assert args.start_index == 17
    assert args.only_profile == ["stable_good"]
    assert args.only_transport == ["tls"]
    assert args.only_method == ["FCST"]
    assert args.only_size == [1]
    assert args.only_content == ["mixed"]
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
    storage = json.loads((output / "storage_plan.json").read_text(encoding="utf-8"))
    assert storage["remaining_tasks"] == 10_080
    assert storage["serial_timeout_upper_bound_seconds"] == 10_080 * 300
    assert storage["required_free_bytes"] > storage["new_source_bytes"]
    assert not (output / "per_transfer.csv").exists()
    assert not (output / "per_block.csv").exists()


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
