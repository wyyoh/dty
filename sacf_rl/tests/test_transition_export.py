from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

import pytest

from sacf_rl.experiments.matrix_artifacts import AttemptJournal
from sacf_rl.tests.test_online_shadow import trajectory
from scripts.export_effective_transitions import export_dataset


def _real_training_run(root: Path, *, domain_label: str = "in_domain") -> Path:
    journal = AttemptJournal(root)
    task: dict[str, object] = {
        "task_key": "d" * 64,
        "global_index": 3,
        "scenario_id": "training-scenario-1",
        "condition_hash": "e" * 64,
        "method": "OfflinePPO",
        "transport": "tls",
        "network_profile": "stable_good",
        "file_size_mib": 4,
        "data_type": "mixed",
        "repetition": 0,
        "comparison_seed": 123,
        "domain_label": domain_label,
    }
    number, attempt_dir = journal.allocate(task)
    records = [
        replace(
            trajectory(index),
            episode_id="training-episode",
            scenario_id=str(task["scenario_id"]),
            network_profile=str(task["network_profile"]),
            seed=int(task["comparison_seed"]),
        )
        for index in (0, 1)
    ]
    transitions = attempt_dir / "transitions.jsonl"
    transitions.write_text(
        "".join(
            json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
            for record in records
        ),
        encoding="utf-8",
    )
    journal.commit(
        task,
        attempt_number=number,
        attempt_dir=attempt_dir,
        transfer={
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
        },
        blocks=[],
    )
    journal.publish_attempt_history()
    return transitions


def test_export_effective_real_training_transitions(tmp_path: Path) -> None:
    root = tmp_path / "run"
    _real_training_run(root)
    output = tmp_path / "training.jsonl"
    manifest = export_dataset(root, output, methods={"OfflinePPO"})

    assert manifest["record_count"] == 2
    assert manifest["attempt_count"] == 1
    assert manifest["methods"] == ["OfflinePPO"]
    assert manifest["network_profiles"] == ["stable_good"]
    assert output.is_file()
    assert output.with_suffix(".jsonl.manifest.json").is_file()


def test_export_rejects_held_out_or_tampered_transitions(tmp_path: Path) -> None:
    held_out = tmp_path / "held-out"
    _real_training_run(held_out, domain_label="held_out")
    with pytest.raises(RuntimeError, match="non-training domain"):
        export_dataset(held_out, tmp_path / "held-out.jsonl")

    tampered = tmp_path / "tampered"
    transitions = _real_training_run(tampered)
    transitions.write_text(transitions.read_text(encoding="utf-8") + "{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="manifest hash mismatch"):
        export_dataset(tampered, tmp_path / "tampered.jsonl")
