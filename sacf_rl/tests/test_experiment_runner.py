from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from sacf_rl.experiments.experiment_config import load_experiment_config
from sacf_rl.experiments.runner import ExperimentRunner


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
real_protocols:
  enabled: true
  methods: [FCST]
  transports: [tls, quic]
  file_sizes_mib: [1]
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


def test_runner_writes_source_backed_artifact_tree_and_skips_missing_model(tmp_path: Path) -> None:
    config = tmp_path / "experiment.yaml"
    write_config(config)
    result = ExperimentRunner(config, artifact_root=tmp_path / "artifacts").run()
    run_dir = Path(result.run_dir)
    assert result.transfers == 4  # FCST + Oracle surrogate, then TLS + QUIC FCST.
    assert result.skipped == 1  # OfflinePPO is absent and is not replaced by a fabricated row.
    assert result.security_violations == 0
    assert result.illegal_actions == 0
    required = {
        "resolved_config.yaml", "environment.json", "raw/events.jsonl", "per_transfer.csv",
        "per_block.csv", "summary.csv", "model_metadata.json", "skipped.json", "report.md", "manifest.json",
    }
    assert required <= {path.relative_to(run_dir).as_posix() for path in run_dir.rglob("*") if path.is_file()}
    with (run_dir / "per_transfer.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    assert {row["backend"] for row in rows} == {"surrogate", "tcp_tls13_loopback", "quic_tls13_loopback"}
    assert all(row["method"] != "OfflinePPO" for row in rows)
    skipped = json.loads((run_dir / "skipped.json").read_text(encoding="utf-8"))
    assert skipped[0]["method"] == "OfflinePPO"
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "not weak-network performance claims" in report
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    assert "summary.csv" in manifest["files"]

