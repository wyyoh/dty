from __future__ import annotations

import csv
import json
from pathlib import Path
import threading

import pytest

from sacf_rl.experiments.experiment_config import load_experiment_config
from sacf_rl.experiments.runner import ExperimentRunner
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH, RLTransition
from sacf_rl.online.learner import train_conservative_offline_q


def write_config(path: Path) -> None:
    path.write_text(
        """schema_version: 1
run_id: test-run
seed: 77
repetitions: 1
superblock_size: 1048576
file_sizes_mib: [1]
data_types: [mixed]
network_profiles: [bandwidth_drop]
methods: [FCST, OfflinePPO, Oracle]
surrogate: true
key_mode: deterministic_test_only
real_protocols:
  enabled: true
  execution_scope: localhost_validation
  methods: [FCST]
  transports: [tls, quic]
  file_sizes_mib: [2]
  data_types: [incompressible]
""",
        encoding="utf-8",
    )


def test_experiment_config_rejects_unknown_method(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    write_config(path)
    path.write_text(path.read_text(encoding="utf-8").replace("Oracle", "Invented"), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported"):
        load_experiment_config(path)


def test_experiment_config_rejects_oracle_on_real_protocols(tmp_path: Path) -> None:
    path = tmp_path / "real-oracle.yaml"
    write_config(path)
    content = path.read_text(encoding="utf-8")
    content = content.replace(
        "real_protocols:\n  enabled: true\n  execution_scope: localhost_validation\n  methods: [FCST]",
        "real_protocols:\n  enabled: true\n  execution_scope: localhost_validation\n  methods: [Oracle]",
    )
    path.write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported"):
        load_experiment_config(path)


def test_runner_writes_source_backed_artifact_tree_and_skips_missing_model(tmp_path: Path) -> None:
    config = tmp_path / "experiment.yaml"
    write_config(config)
    result = ExperimentRunner(config, artifact_root=tmp_path / "artifacts").run()
    run_dir = Path(result.run_dir)
    assert result.transfers == 6  # FCST + Oracle under two surrogate transports, then two real FCST rows.
    assert result.skipped == 2  # Missing OfflinePPO is recorded once per surrogate transport stratum.
    assert result.security_violations == 0
    assert result.illegal_actions == 0
    required = {
        "resolved_config.yaml", "environment.json", "raw/events.jsonl", "per_transfer.csv",
        "per_block.csv", "summary.csv", "model_metadata.json", "skipped.json", "report.md", "manifest.json",
    }
    assert required <= {path.relative_to(run_dir).as_posix() for path in run_dir.rglob("*") if path.is_file()}
    with (run_dir / "per_transfer.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6
    assert {row["backend"] for row in rows} == {"surrogate", "tcp_tls13_loopback", "quic_tls13_loopback"}
    assert all(row["method"] != "OfflinePPO" for row in rows)
    surrogate_rows = [row for row in rows if row["backend"] == "surrogate"]
    assert len(surrogate_rows) == 4
    assert {row["transport"] for row in surrogate_rows} == {"tls", "quic"}
    assert {row["transport_capability"] for row in surrogate_rows} == {
        "tcp_tls13", "quic_v1_tls13",
    }
    assert all(row["simulator_audit_record_count"] == "1" for row in surrogate_rows)
    real_rows = [row for row in rows if row["backend"] != "surrogate"]
    assert all(row["dynamic_policy_decisions"] == "2" for row in real_rows)
    assert all(row["receiver_confirmed_blocks"] == "2" for row in real_rows)
    assert all(row["key_mode"] == "deterministic_test_only" for row in real_rows)
    assert all(row["predictable_test_key"] == "True" for row in real_rows)
    assert all(row["security_claim_eligible"] == "False" for row in real_rows)
    for row in real_rows:
        pre_telemetry_path = run_dir / row["pre_telemetry_path"]
        assert pre_telemetry_path.is_file()
        pre_telemetry = json.loads(pre_telemetry_path.read_text(encoding="utf-8"))
        assert pre_telemetry["block_id"] == 0
        assert pre_telemetry["bytes_sent"] == 0
        assert pre_telemetry["bytes_acked"] == 0
    with (run_dir / "per_block.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        block_rows = list(csv.DictReader(stream))
    surrogate_blocks = [row for row in block_rows if row["backend"] == "surrogate"]
    assert len(surrogate_blocks) == 4
    assert all(row["block_id"] == "0" and row["boundary_block_id"] == "1" for row in surrogate_blocks)
    assert {
        row["transport_capability"] for row in surrogate_blocks
    } == {"tcp_tls13", "quic_v1_tls13"}
    assert all(
        "model_bandwidth_capacity_bps" in json.loads(row["simulator_audit_metrics"])
        for row in surrogate_blocks
    )
    real_blocks = [row for row in block_rows if row["backend"] != "surrogate"]
    assert len(real_blocks) == 4
    assert all(row["granularity"] == "receiver_confirmed_superblock_closed_loop" for row in real_blocks)
    assert all(row["receiver_confirmed"] == "True" for row in real_blocks)
    assert all(float(row["duration_s"]) > 0 for row in real_blocks)
    assert all(row["executed_action_id"] for row in real_blocks)
    assert all(row["receipt_accepted"] == "True" for row in real_blocks)
    assert all(row["receipt_file_id"] for row in real_blocks)
    assert all(int(row["receipt_block_id"]) >= 0 for row in real_blocks)
    assert all(int(row["receipt_config_version"]) >= 1 for row in real_blocks)
    assert all(int(row["receipt_plain_bytes"]) > 0 for row in real_blocks)
    assert all(int(row["receipt_processing_ns"]) >= 0 for row in real_blocks)
    assert all(len(row["receipt_block_sha256"]) == 64 for row in real_blocks)
    assert all(row["receipt_reason"] == "" for row in real_blocks)
    assert all(
        float(row["receiver_processing_s"])
        == pytest.approx(int(row["receipt_processing_ns"]) / 1_000_000_000)
        for row in real_blocks
    )
    skipped = json.loads((run_dir / "skipped.json").read_text(encoding="utf-8"))
    assert len(skipped) == 2
    assert {row["method"] for row in skipped} == {"OfflinePPO"}
    assert {row["transport_capability"] for row in skipped} == {
        "tcp_tls13", "quic_v1_tls13",
    }
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "not weak-network performance claims" in report
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "summary.csv" in manifest["files"]


def test_cql_candidate_runs_through_experiment_runner_with_bound_hashes(tmp_path: Path) -> None:
    codec = ActionCodec()
    builder = StateBuilder().freeze()
    observation = tuple(0.0 for _ in range(builder.observation_size))
    mask = tuple(True for _ in range(len(codec)))
    records = []
    for index in range(4):
        group = index // 2
        records.append(RLTransition(
            episode_id=f"episode-{group}",
            transition_id=index % 2,
            scenario_id=f"profile-{group}:seed-{100 + group}",
            timestamp_s=float(index),
            observation=observation,
            action_mask=mask,
            proposed_action_id=0,
            baseline_action_id=0,
            executed_action_id=0,
            behavior_policy_id="FCST",
            policy_version="baseline:FCST",
            reward=-0.2,
            next_observation=observation,
            next_action_mask=mask,
            terminated=index % 2 == 1,
            truncated=False,
            duration_s=0.2,
            network_profile=f"profile-{group}",
            seed=100 + group,
            action_schema_hash=codec.schema_hash,
            state_schema_hash=builder.schema_hash,
            state_stats_hash=builder.stats_hash,
            reward_schema_hash=DURATION_REWARD_SCHEMA_HASH,
        ))
    candidate_dir = tmp_path / "candidate"
    metadata = train_conservative_offline_q(
        records,
        candidate_dir,
        threading.Event(),
        epochs=1,
        state_builder=builder,
    )
    config = tmp_path / "cql-experiment.yaml"
    config.write_text(
        """schema_version: 1
run_id: cql-run
seed: 91
repetitions: 1
superblock_size: 1048576
file_sizes_mib: [1]
data_types: [mixed]
network_profiles: [bandwidth_drop]
methods: [OfflineQ]
surrogate: true
key_mode: deterministic_test_only
real_protocols:
  enabled: false
  execution_scope: localhost_validation
  methods: [FCST]
  transports: [tls]
  file_sizes_mib: [1]
  data_types: [mixed]
""",
        encoding="utf-8",
    )
    result = ExperimentRunner(
        config,
        artifact_root=tmp_path / "artifacts",
        cql_model_dir=candidate_dir,
    ).run()
    assert result.transfers == 1
    with (Path(result.run_dir) / "per_transfer.csv").open(
        "r", encoding="utf-8-sig", newline=""
    ) as stream:
        transfer = next(csv.DictReader(stream))
    assert transfer["transport"] == "tls"
    assert transfer["transport_capability"] == "tcp_tls13"
    loaded = json.loads((Path(result.run_dir) / "model_metadata.json").read_text(encoding="utf-8"))
    assert loaded["offline_q"]["candidate_model_hash"] == metadata["candidate_model_hash"]
    assert loaded["state_stats_hash"] == builder.stats_hash
