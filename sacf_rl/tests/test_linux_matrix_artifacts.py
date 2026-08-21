from __future__ import annotations

import json
from pathlib import Path

import pytest

from sacf_rl.common.hashing import sha256_file
from sacf_rl.experiments.matrix_artifacts import AttemptJournal, RunLock


def _task() -> dict[str, object]:
    return {
        "task_key": "a" * 64,
        "global_index": 7,
        "scenario_id": "scenario-1",
        "method": "Guarded",
        "transport": "quic",
        "network_profile": "mixed_mobile",
        "file_size_mib": 100,
        "data_type": "mixed",
        "repetition": 0,
        "timeout_s": 300.0,
    }


def test_attempts_are_immutable_and_first_failure_is_retained(tmp_path: Path) -> None:
    journal = AttemptJournal(tmp_path)
    task = _task()
    first_number, first_dir = journal.allocate(task)
    first = journal.commit(
        task,
        attempt_number=first_number,
        attempt_dir=first_dir,
        transfer={
            "status": "failed",
            "error": "timeout",
            "timed_out": True,
            "timeout_s": 300.0,
        },
        blocks=[],
    )
    assert first["attempt_number"] == 0
    with pytest.raises(FileExistsError):
        journal.commit(
            task,
            attempt_number=first_number,
            attempt_dir=first_dir,
            transfer={
                "status": "ok",
                "completed": True,
                "elapsed_s": 1.0,
                "timeout_s": 300.0,
            },
            blocks=[],
        )

    second_number, second_dir = journal.allocate(task)
    journal.commit(
        task,
        attempt_number=second_number,
        attempt_dir=second_dir,
        transfer={
            "status": "ok",
            "completed": True,
            "elapsed_s": 2.0,
            "timeout_s": 300.0,
        },
        blocks=[{"block_id": 0, "duration_s": 2.0}],
    )
    records = journal.records()
    assert [record["attempt_number"] for record in records] == [0, 1]
    assert len(journal.failures()) == 1
    assert journal.effective_by_task()[task["task_key"]]["attempt_number"] == 1
    assert json.loads((first_dir / "attempt.json").read_text(encoding="utf-8"))["transfer"]["error"] == "timeout"
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["attempt_count"] == 2
    assert manifest["effective_task_count"] == 1
    assert manifest["failed_attempt_count"] == 1
    assert "attempts" not in manifest
    assert manifest["latest_attempt"]["attempt_number"] == 1
    failure = json.loads((tmp_path / "failures.json").read_text(encoding="utf-8"))[0]
    assert failure["timeout_s"] == 300.0
    assert failure["task"]["timeout_s"] == 300.0
    assert failure["transfer"]["timeout_s"] == 300.0

    journal.publish_attempt_history()
    published = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert [
        row["attempt_number"] for row in published["attempts"][task["task_key"]]
    ] == [0, 1]
    assert all(
        len(row["attempt_manifest_sha256"]) == 64
        for row in published["attempts"][task["task_key"]]
    )

    reopened = AttemptJournal(tmp_path)
    reconciled = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert reconciled["attempt_count"] == 2
    assert len(reopened.failures()) == 1


def test_resume_policy_distinguishes_completed_failed_and_unattempted(tmp_path: Path) -> None:
    journal = AttemptJournal(tmp_path)
    failed = _task()
    ok = {**_task(), "task_key": "b" * 64}
    unattempted = {**_task(), "task_key": "c" * 64}
    n, directory = journal.allocate(failed)
    journal.commit(
        failed,
        attempt_number=n,
        attempt_dir=directory,
        transfer={"status": "failed", "timeout_s": 300.0},
        blocks=[],
    )
    n, directory = journal.allocate(ok)
    journal.commit(
        ok,
        attempt_number=n,
        attempt_dir=directory,
        transfer={"status": "ok", "completed": True, "timeout_s": 300.0},
        blocks=[],
    )

    assert journal.should_run(failed, retry_failed=False) is False
    assert journal.should_run(failed, retry_failed=True) is True
    assert journal.should_run(ok, retry_failed=True) is False
    assert journal.should_run(unattempted, retry_failed=False) is True


def test_run_lock_blocks_concurrency_and_is_reusable_after_release(tmp_path: Path) -> None:
    with RunLock(tmp_path):
        with pytest.raises(RuntimeError, match="locked"):
            with RunLock(tmp_path):
                pass
    assert (tmp_path / ".runner.lock").is_file()
    with RunLock(tmp_path):
        pass


def test_registered_source_cannot_silently_change(tmp_path: Path) -> None:
    journal = AttemptJournal(tmp_path)
    source = journal.source_root / "scenario-1.bin"
    source.write_bytes(b"paired-source")
    digest = sha256_file(source)
    journal.register_source("scenario-1", source, digest)
    assert journal.source_record("scenario-1") == {
        "path": "sources/scenario-1.bin",
        "bytes": len(b"paired-source"),
        "sha256": digest,
    }
    source.write_bytes(b"changed-bytes")
    with pytest.raises((RuntimeError, ValueError), match="source"):
        journal.register_source("scenario-1", source, sha256_file(source))


def test_attempt_and_manifest_reject_timeout_rebinding(tmp_path: Path) -> None:
    journal = AttemptJournal(tmp_path)
    journal.register_files([], timeout_s=300.0)
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["timeout_s"] == 300.0

    with pytest.raises(RuntimeError, match="manifest timeout_s"):
        journal.register_files([], timeout_s=600.0)

    task = _task()
    number, directory = journal.allocate(task)
    with pytest.raises(ValueError, match="differs from its frozen task binding"):
        journal.commit(
            task,
            attempt_number=number,
            attempt_dir=directory,
            transfer={"status": "failed", "timeout_s": 600.0},
            blocks=[],
        )
