"""Scientific-boundary tests for the analysis-only surrogate Oracle."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
import yaml

from sacf_rl.common.config import load_project_config
from sacf_rl.common.hashing import sha256_file
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.experiments.linux_netem_runner import (
    _bind_project_snapshot_to_plan,
    _project_config_snapshot,
    _scenario_evidence,
)
from sacf_rl.experiments.matrix_plan import ConditionSpec, build_matrix_plan
import sacf_rl.experiments.surrogate_oracle as oracle
from sacf_rl.rl.network import load_network_profiles


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ORACLE_CONFIG = REPOSITORY_ROOT / "sacf_rl/configs/surrogate_oracle_calibration.yaml"
PROJECT_CONFIG = REPOSITORY_ROOT / "sacf_rl/configs/default.yaml"
NETWORK_PROFILES = REPOSITORY_ROOT / "sacf_rl/configs/network_profiles.yaml"
FAKE_COMMIT = "a" * 40


def _csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _fixture_files(tmp_path: Path) -> tuple[Path, Path, dict[str, object]]:
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(
        """schema_version: 1
run_id: oracle-test
seed: 20260729
domain_label: held_out
repetitions: 1
superblock_size: 4194304
file_sizes_mib: [1]
data_types: [mixed]
network_profiles: [stable_good]
methods: [FCST, Oracle]
surrogate: false
key_mode: secure_random
analysis_only:
  methods: [Oracle]
  status: planned_not_executed
real_protocols:
  enabled: true
  execution_scope: linux_netem
  methods: [FCST]
  transports: [tls]
  file_sizes_mib: [1]
  data_types: [mixed]
""",
        encoding="utf-8",
    )
    profiles_path = NETWORK_PROFILES
    profile = load_network_profiles(profiles_path)["stable_good"]
    scenario = _scenario_evidence(
        profile=profile,
        file_size_mib=1,
        data_type="mixed",
        transport="tls",
        repetition=0,
        comparison_seed=123456,
        domain_label="held_out",
        superblock_size=4194304,
    )
    condition = ConditionSpec(
        scenario_id=str(scenario["scenario_id"]),
        condition_hash=str(scenario["condition_hash"]),
        network_profile="stable_good",
        transport="tls",
        file_size_mib=1,
        data_type="mixed",
        repetition=0,
        comparison_seed=123456,
        domain_label="held_out",
    )
    codec = ActionCodec()
    state = StateBuilder()
    plan = build_matrix_plan(
        [condition],
        methods=["FCST"],
        base_seed=20260729,
        git_commit=FAKE_COMMIT,
        config_hash=sha256_file(experiment),
        model_binding_hashes={"FCST": "b" * 64},
        action_schema_hash=codec.schema_hash,
        state_schema_hash=state.schema_hash,
        state_stats_hash=state.stats_hash,
    )
    snapshot = _project_config_snapshot(
        load_project_config(PROJECT_CONFIG),
        source_path=PROJECT_CONFIG,
        explicit=False,
    )
    plan = _bind_project_snapshot_to_plan(plan, snapshot)
    plan_path = tmp_path / "full_matrix_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2, sort_keys=True), encoding="utf-8")
    snapshot_path = tmp_path / "project_config_snapshot.json"
    snapshot_path.write_text(json.dumps(snapshot, indent=2, sort_keys=True), encoding="utf-8")
    (tmp_path / "manifest.json").write_text(
        json.dumps({
            "schema_version": 1,
            "plan_hash": plan["plan_hash"],
            "files": {
                path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
                for path in (plan_path, snapshot_path)
            },
        }, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return experiment, profiles_path, plan


def test_analysis_only_oracle_enumerates_every_legal_action_and_manifests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment, profiles, plan = _fixture_files(tmp_path)
    monkeypatch.setattr(
        oracle,
        "git_state",
        lambda _root: {"commit": FAKE_COMMIT, "branch": "test", "dirty": False, "porcelain": []},
    )
    output = tmp_path / "oracle-output"
    result = oracle.run_surrogate_oracle(
        matrix_plan_path=tmp_path / "full_matrix_plan.json",
        experiment_config_path=experiment,
        network_profiles_path=profiles,
        oracle_config_path=ORACLE_CONFIG,
        project_config_path=PROJECT_CONFIG,
        output_path=output,
        repository_root=REPOSITORY_ROOT,
    )
    assert result["analysis_only"] is True
    assert result["real_protocol_executed"] is False
    assert result["conditions"] == 1
    assert result["blocks"] == 1

    transfers = _csv_rows(output / "oracle_per_transfer.csv")
    blocks = _csv_rows(output / "oracle_per_block.csv")
    candidates = _csv_rows(output / "oracle_candidates.csv")
    summary = _csv_rows(output / "oracle_summary.csv")
    assert len(transfers) == len(blocks) == len(summary) == 1
    assert len(candidates) == 48  # 4 compression x 6 fragments x 2 legal authenticated profiles
    assert transfers[0]["analysis_only"] == "True"
    assert transfers[0]["result_class"] == oracle.ORACLE_RESULT_CLASS
    assert transfers[0]["network_execution"] == "not_executed"
    assert transfers[0]["real_protocol_executed"] == "False"
    assert transfers[0]["all_legal_actions_enumerated"] == "True"
    assert blocks[0]["legal_action_count"] == blocks[0]["enumerated_legal_action_count"] == "48"
    assert blocks[0]["block_id"] == "0"
    assert blocks[0]["boundary_block_id"] == "1"
    assert "model_bandwidth_capacity_bps" in json.loads(blocks[0]["simulator_audit_metrics"])
    assert sum(row["selected"] == "True" for row in candidates) == 1
    assert {row["preview_boundary_block_id"] for row in candidates} == {"1"}
    assert all(
        "model_bandwidth_capacity_bps" in json.loads(row["simulator_audit_metrics"])
        for row in candidates
    )
    assert {row["candidate_set_hash"] for row in candidates} == {blocks[0]["candidate_set_hash"]}
    assert {row["condition_hash"] for row in candidates} == {str(plan["analysis_only"][0]["condition_hash"])}
    assert summary[0]["measurement_class"] == "surrogate_model_output"

    provenance = json.loads((output / "oracle_provenance.json").read_text(encoding="utf-8"))
    assert provenance["input_boundary"]["real_measurement_inputs"] == []
    assert "future_network_telemetry" in provenance["input_boundary"]["forbidden_classes"]
    assert provenance["git_commit"] == FAKE_COMMIT
    assert provenance["surrogate_calibration_hash"] == transfers[0]["surrogate_calibration_hash"]
    assert len(provenance["verified_calibration_evidence"]) == 4

    manifest = json.loads((output / "oracle_manifest.json").read_text(encoding="utf-8"))
    assert manifest["analysis_only"] is True
    assert manifest["real_protocol_executed"] is False
    assert set(manifest["files"]) == {
        "oracle_candidates.csv",
        "oracle_environment.json",
        "oracle_per_block.csv",
        "oracle_per_transfer.csv",
        "oracle_provenance.json",
        "oracle_report.md",
        "oracle_summary.csv",
    }
    for relative, record in manifest["files"].items():
        assert sha256_file(output / relative) == record["sha256"]


def test_oracle_refuses_tampered_plan_before_creating_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment, profiles, _plan = _fixture_files(tmp_path)
    path = tmp_path / "full_matrix_plan.json"
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["analysis_only"][0]["comparison_seed"] += 1
    path.write_text(json.dumps(raw), encoding="utf-8")
    monkeypatch.setattr(
        oracle,
        "git_state",
        lambda _root: {"commit": FAKE_COMMIT, "branch": "test", "dirty": False, "porcelain": []},
    )
    output = tmp_path / "should-not-exist"
    with pytest.raises(ValueError, match="plan hash mismatch"):
        oracle.run_surrogate_oracle(
            matrix_plan_path=path,
            experiment_config_path=experiment,
            network_profiles_path=profiles,
            oracle_config_path=ORACLE_CONFIG,
            project_config_path=PROJECT_CONFIG,
            output_path=output,
            repository_root=REPOSITORY_ROOT,
        )
    assert not output.exists()


def test_oracle_summary_rejects_real_protocol_rows() -> None:
    config = oracle.load_surrogate_oracle_config(ORACLE_CONFIG)
    with pytest.raises(ValueError, match="reject non-surrogate"):
        oracle.summarize_oracle_transfers(
            [{
                "network_profile": "stable_good",
                "transport_stratum": "tls",
                "file_size_mib": 1,
                "data_type": "mixed",
                "result_class": "wsl2_netns_netem_real_protocol",
                "analysis_only": False,
                "real_protocol_executed": True,
            }],
            config=config,
        )


def test_oracle_rejects_project_config_that_differs_from_frozen_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    experiment, profiles, _plan = _fixture_files(tmp_path)
    altered = yaml.safe_load(PROJECT_CONFIG.read_text(encoding="utf-8"))
    altered["max_memory_mib"] = int(altered["max_memory_mib"]) + 1
    altered_path = tmp_path / "altered-project.yaml"
    altered_path.write_text(
        yaml.safe_dump(altered, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        oracle,
        "git_state",
        lambda _root: {"commit": FAKE_COMMIT, "branch": "test", "dirty": False, "porcelain": []},
    )
    output = tmp_path / "should-not-exist-project-mismatch"
    with pytest.raises(ValueError, match="differs from the frozen run snapshot"):
        oracle.run_surrogate_oracle(
            matrix_plan_path=tmp_path / "full_matrix_plan.json",
            experiment_config_path=experiment,
            network_profiles_path=profiles,
            oracle_config_path=ORACLE_CONFIG,
            project_config_path=altered_path,
            output_path=output,
            repository_root=REPOSITORY_ROOT,
        )
    assert not output.exists()


def test_selected_analysis_plan_must_match_full_plan_exactly(tmp_path: Path) -> None:
    _experiment, _profiles, plan = _fixture_files(tmp_path)
    selection = [dict(plan["analysis_only"][0])]
    selection[0]["status"] = "completed"
    selected_path = tmp_path / "analysis_only_oracle_plan.json"
    selected_path.write_text(json.dumps(selection), encoding="utf-8")
    with pytest.raises(ValueError, match="differs from the frozen full plan"):
        oracle._load_selected_analysis_rows(plan, selected_path)
