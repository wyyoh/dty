from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from sacf_rl.common.hashing import sha256_file
from sacf_rl.experiments import crypto_benchmark
import sacf_rl.experiments.full_run_finalize as finalizer
from sacf_rl.experiments.crypto_benchmark import (
    BENCHMARK_HASH_DOMAIN,
    SCHEDULE_HASH_DOMAIN,
    CryptoBenchmarkConfig,
    run_crypto_benchmark,
)
from sacf_rl.experiments.full_run_finalize import (
    EVENT_HASH_DOMAIN,
    finalize_full_run,
)
from sacf_rl.experiments.matrix_artifacts import (
    AttemptJournal,
    atomic_write_csv,
    atomic_write_json,
)
from sacf_rl.experiments.matrix_plan import PLAN_HASH_DOMAIN, domain_hash


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _applied_manifest_identity() -> dict[str, object]:
    return {
        "planning_only": False,
        "platform_class": "WSL2",
        "execution_scope": "linux_three_namespace_netem",
        "network_execution": "linux_netns_veth_tc_netem",
        "measurement_class": "controlled_emulation",
        "result_class": "wsl2_netns_netem_real_protocol",
    }


def test_crypto_benchmark_executes_real_profiles_and_binds_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generated: list[bytes] = []
    secure_random = crypto_benchmark.secrets.token_bytes

    def capture_secure_random(size: int) -> bytes:
        value = secure_random(size)
        generated.append(value)
        return value

    monkeypatch.setattr(crypto_benchmark.secrets, "token_bytes", capture_secure_random)
    monkeypatch.setattr(
        crypto_benchmark,
        "git_state",
        lambda _root: {
            "commit": "a" * 40,
            "branch": "codex/test",
            "dirty": False,
            "porcelain": [],
        },
    )
    output = tmp_path / "crypto"
    evidence = run_crypto_benchmark(
        output,
        config=CryptoBenchmarkConfig(
            input_bytes=1024,
            warmup_iterations=1,
            repetitions=2,
            aad_bytes=8,
        ),
    )

    rows = _read_csv(output / "crypto_benchmark_raw.csv")
    summary_rows = _read_csv(output / "crypto_benchmark_summary.csv")
    assert len(rows) == 8
    assert {row["profile"] for row in rows} == {
        "AES_256_GCM",
        "SM4_CBC_HMAC_SM3",
    }
    assert {row["operation"] for row in rows} == {"protect", "unprotect"}
    assert all(int(row["input_bytes"]) == 1024 for row in rows)
    assert all(float(row["bytes_per_second"]) > 0 for row in rows)
    assert {
        (row["profile"], row["operation"], int(row["sample_count"]))
        for row in summary_rows
    } == {
        ("AES_256_GCM", "protect", 2),
        ("AES_256_GCM", "unprotect", 2),
        ("SM4_CBC_HMAC_SM3", "protect", 2),
        ("SM4_CBC_HMAC_SM3", "unprotect", 2),
    }
    assert evidence["key_mode"] == "secure_random"
    assert evidence["warmup_excluded_from_results"] is True
    assert evidence["secret_material_persisted"] is False
    assert evidence["fixed_input_across_profiles_and_repetitions"] is True
    assert evidence["git"] == {
        "repository_root": str(Path(crypto_benchmark.__file__).resolve().parents[2]),
        "commit": "a" * 40,
        "branch": "codex/test",
        "dirty": False,
        "porcelain": [],
    }
    assert evidence["profile_order"] == ["AES_256_GCM", "SM4_CBC_HMAC_SM3"]
    assert evidence["execution_order"] == [
        "AES_256_GCM",
        "SM4_CBC_HMAC_SM3",
        "SM4_CBC_HMAC_SM3",
        "AES_256_GCM",
    ]
    assert evidence["operation_order"] == "protect then unprotect within each repetition"
    assert evidence["known_implementation_limitations"]
    environment = evidence["environment"]
    assert isinstance(environment, dict)
    clocks = environment["clocks"]
    assert isinstance(clocks, dict)
    assert clocks["wall"]["function"] == "time.perf_counter_ns"  # type: ignore[index]
    excluded = evidence["excluded_profiles"]
    assert isinstance(excluded, list)
    assert excluded[0]["profile"] == "SM4_GCM"  # type: ignore[index]
    assert excluded[0]["enforced_exclusion"] is True  # type: ignore[index]

    # The measured protect rows are emitted in the actual execution order.
    # Two repetitions form ABBA, and each profile occupies each position once.
    protect_rows = [row for row in rows if row["operation"] == "protect"]
    assert [row["profile"] for row in protect_rows] == evidence["execution_order"]
    assert [int(row["schedule_index"]) for row in protect_rows] == [0, 1, 2, 3]
    assert [int(row["position_within_repetition"]) for row in protect_rows] == [
        0,
        1,
        0,
        1,
    ]
    for repetition in (0, 1):
        profiles = {
            row["profile"]
            for row in protect_rows
            if int(row["repetition"]) == repetition
        }
        assert profiles == {"AES_256_GCM", "SM4_CBC_HMAC_SM3"}

    schedule = evidence["execution_schedule"]
    assert isinstance(schedule, dict)
    assert schedule["algorithm"] == "two_profile_cyclic_latin_square_v1"
    assert [entry["profile"] for entry in schedule["warmup"]] == [
        "AES_256_GCM",
        "SM4_CBC_HMAC_SM3",
    ]
    balance = schedule["measurement_balance"]
    assert balance["profile_execution_counts"] == {
        "AES_256_GCM": 2,
        "SM4_CBC_HMAC_SM3": 2,
    }
    assert balance["position_counts"] == {
        "AES_256_GCM": {"0": 1, "1": 1},
        "SM4_CBC_HMAC_SM3": {"0": 1, "1": 1},
    }
    assert balance["max_within_profile_position_imbalance"] == 0
    assert evidence["schedule_hash_domain"] == SCHEDULE_HASH_DOMAIN
    assert evidence["schedule_hash"] == domain_hash(SCHEDULE_HASH_DOMAIN, schedule)

    unsigned = dict(evidence)
    benchmark_hash = unsigned.pop("benchmark_hash")
    assert benchmark_hash == domain_hash(BENCHMARK_HASH_DOMAIN, unsigned)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schedule_hash_domain"] == SCHEDULE_HASH_DOMAIN
    assert manifest["schedule_hash"] == evidence["schedule_hash"]
    assert manifest["git_commit"] == "a" * 40
    assert manifest["git_branch"] == "codex/test"
    assert manifest["git_dirty"] is False
    for relative, binding in manifest["files"].items():
        path = output / relative
        assert binding["bytes"] == path.stat().st_size
        assert binding["sha256"] == sha256_file(path)

    # The third token_bytes call is the 256-bit file key. Its bytes or hex
    # representation must never be published in the textual artifacts.
    assert len(generated) >= 3
    persisted = "\n".join(
        path.read_text(encoding="utf-8", errors="replace")
        for path in output.iterdir()
        if path.is_file()
    )
    assert generated[2].hex() not in persisted
    assert "file_key" not in persisted


def test_crypto_schedule_is_deterministic_interleaved_and_nearly_position_balanced() -> None:
    config = CryptoBenchmarkConfig(
        input_bytes=1,
        warmup_iterations=3,
        repetitions=3,
        aad_bytes=0,
    )
    first = crypto_benchmark._execution_schedule(config)
    second = crypto_benchmark._execution_schedule(config)
    assert first == second

    measurement = first["measurement"]
    assert isinstance(measurement, list)
    assert [entry["profile"] for entry in measurement] == [
        "AES_256_GCM",
        "SM4_CBC_HMAC_SM3",
        "SM4_CBC_HMAC_SM3",
        "AES_256_GCM",
        "AES_256_GCM",
        "SM4_CBC_HMAC_SM3",
    ]
    for repetition in range(3):
        pair = measurement[2 * repetition:2 * repetition + 2]
        assert {entry["profile"] for entry in pair} == {
            "AES_256_GCM",
            "SM4_CBC_HMAC_SM3",
        }
        assert {entry["position_within_iteration"] for entry in pair} == {0, 1}

    balance = first["measurement_balance"]
    assert balance["profile_execution_counts"] == {
        "AES_256_GCM": 3,
        "SM4_CBC_HMAC_SM3": 3,
    }
    assert balance["max_within_profile_position_imbalance"] == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"input_bytes": 0}, "input_bytes"),
        ({"warmup_iterations": 0}, "warmup_iterations"),
        ({"repetitions": 1}, "repetitions"),
        ({"aad_bytes": -1}, "aad_bytes"),
    ],
)
def test_crypto_benchmark_rejects_non_formal_parameters(
    kwargs: dict[str, int],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        CryptoBenchmarkConfig(**kwargs)


def test_crypto_benchmark_requires_a_new_output_directory(tmp_path: Path) -> None:
    output = tmp_path / "already-created"
    output.mkdir()
    with pytest.raises(FileExistsError):
        run_crypto_benchmark(output)


def test_crypto_benchmark_rejects_dirty_repository_before_creating_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        crypto_benchmark,
        "git_state",
        lambda _root: {
            "commit": "b" * 40,
            "branch": "codex/dirty",
            "dirty": True,
            "porcelain": [" M sacf_rl/data_plane/crypto.py"],
        },
    )
    output = tmp_path / "must-not-be-created"
    with pytest.raises(RuntimeError, match="clean Git worktree"):
        run_crypto_benchmark(
            output,
            config=CryptoBenchmarkConfig(
                input_bytes=1,
                warmup_iterations=1,
                repetitions=2,
                aad_bytes=0,
            ),
        )
    assert not output.exists()


def _scenario(superblock_size: int) -> dict[str, object]:
    return {
        "condition": {"superblock_size": superblock_size},
        "netem_schedule": {
            "profile": "burst_loss",
            "comparison_seed": 981,
            "segments": [
                {
                    "segment_index": 0,
                    "start_superblock": 0,
                    "conditions": {
                        "client_to_server": {"loss_pct": 1.0},
                        "server_to_client": {"loss_pct": 0.5},
                    },
                    "netem_seed": 12345,
                }
            ],
        },
    }


def _transfer(task_key: str, *, status: str, completed: bool) -> dict[str, object]:
    return {
        "task_key": task_key,
        "global_index": 0,
        "transfer_id": f"transfer-{status}",
        "method": "ACFE",
        "transport": "tls",
        "network_profile": "burst_loss",
        "file_size_mib": 100,
        "data_type": "mixed",
        "repetition": 0,
        "status": status,
        "completed": completed,
        "timed_out": False,
        "elapsed_s": 2.5 if completed else None,
        "error": None if completed else "synthetic fixture failure",
    }


def _write_attempt_inputs(
    directory: Path,
    *,
    client: dict[str, object] | None,
) -> None:
    atomic_write_json(directory / "scenario.json", _scenario(4 * 1024 * 1024))
    if client is not None:
        atomic_write_json(directory / "client.json", client)


def test_full_run_finalizer_mechanically_enriches_and_indexes_evidence(
    tmp_path: Path,
) -> None:
    output = tmp_path / "full"
    task_key = "a" * 64
    task = {"task_key": task_key, "global_index": 0}
    journal = AttemptJournal(output)

    failed_number, failed_directory = journal.allocate(task)
    _write_attempt_inputs(failed_directory, client=None)
    journal.commit(
        task,
        attempt_number=failed_number,
        attempt_dir=failed_directory,
        transfer=_transfer(task_key, status="failed", completed=False),
        blocks=[],
    )

    success_number, success_directory = journal.allocate(task)
    client = {
        "client_process_cpu_time_s": 0.75,
        "cpu_time_measurement": "process_time_during_transfer",
        "timing": {
            "client_handshake_start_wall_time_ns": 1_700_000_000_000_000_000,
            "client_handshake_end_wall_time_ns": 1_700_000_000_010_000_000,
            "client_transfer_start_wall_time_ns": 1_700_000_000_020_000_000,
            "client_transfer_end_wall_time_ns": 1_700_000_002_520_000_000,
        },
        "final_transport_metrics": {"bytes_retrans": 321},
    }
    _write_attempt_inputs(success_directory, client=client)
    block = {
        "task_key": task_key,
        "transfer_id": "transfer-ok",
        "block_id": 0,
        "method": "ACFE",
        "transport": "tls",
        "network_profile": "burst_loss",
        "netem_segment": 0,
        "executed_action_id": 7,
        "duration_s": 0.25,
        "reward": 1.0,
        "receipt_accepted": True,
        "block_start_wall_time_ns": 1_700_000_000_020_000_000,
        "block_end_wall_time_ns": 1_700_000_000_270_000_000,
        "transport_metrics": {"bytes_retrans": 111},
    }
    journal.commit(
        task,
        attempt_number=success_number,
        attempt_dir=success_directory,
        transfer=_transfer(task_key, status="ok", completed=True),
        blocks=[block],
    )

    plan = {
        "schema_version": 1,
        "execution_scope": "linux_three_namespace_netem",
        "deployable_transfer_count": 1,
        "analysis_only_count": 0,
        "tasks": [task],
        "analysis_only": [],
    }
    plan_hash = domain_hash(PLAN_HASH_DOMAIN, plan)
    plan["plan_hash"] = plan_hash
    atomic_write_json(output / "full_matrix_plan.json", plan)
    atomic_write_json(
        output / "resolved_config.json",
        {
            "security_policy": {
                "name": "fixture-strict",
                "allowed_application_profiles": ["AES_256_GCM"],
            }
        },
    )
    atomic_write_csv(
        output / "per_transfer.csv",
        [_transfer(task_key, status="ok", completed=True)],
    )
    atomic_write_csv(output / "per_block.csv", [block])
    atomic_write_csv(
        output / "summary.csv",
        [{
            "method": "ACFE",
            "transport": "tls",
            "network_profile": "burst_loss",
            "file_size_mib": 100,
            "data_type": "mixed",
            "attempted_runs": 1,
            "completed_runs": 1,
            "success_median_elapsed_s": 2.5,
            "success_median_bootstrap_ci_low_s": 2.5,
            "success_median_bootstrap_ci_high_s": 2.5,
            "bootstrap_replicates": 2000,
        }],
    )
    atomic_write_csv(
        output / "paired_comparisons.csv",
        [{
            "method": "ACFE",
            "baseline_method": "FCST",
            "transport": "tls",
            "network_profile": "burst_loss",
            "file_size_mib": 100,
            "data_type": "mixed",
            "both_completed_pairs": 1,
            "paired_median_delta_s": -0.25,
            "paired_median_delta_bootstrap_ci_low_s": -0.25,
            "paired_median_delta_bootstrap_ci_high_s": -0.25,
            "bootstrap_replicates": 2000,
        }],
    )
    atomic_write_json(output / "skipped.json", [])
    atomic_write_json(
        output / "selection_scope.json",
        {
            "schema_version": 1,
            "plan_hash": plan_hash,
            "selected_task_count": 1,
            "selected_analysis_only_count": 0,
            "selected_task_keys": [task_key],
            "selected_analysis_ids": [],
        },
    )
    registered = [
        output / "full_matrix_plan.json",
        output / "resolved_config.json",
        output / "per_transfer.csv",
        output / "per_block.csv",
        output / "summary.csv",
        output / "paired_comparisons.csv",
        output / "skipped.json",
        output / "selection_scope.json",
    ]
    journal.register_files(
        registered,
        plan_hash=plan_hash,
        selected_deployable_transfers=1,
        skipped_task_count=0,
        **_applied_manifest_identity(),
    )

    result = finalize_full_run(output)
    assert result["finalization_status"] == "artifact_finalization_complete"
    assert result["experiment_task_coverage_status"] == "all_selected_tasks_attempted"
    assert result["selected_task_count"] == 1
    assert result["attempted_task_count"] == 1
    assert result["succeeded_task_count"] == 1
    assert result["failed_task_count"] == 0
    assert result["timed_out_task_count"] == 0
    assert result["skipped_task_count"] == 0
    assert result["attempt_count"] == 2
    assert result["event_count"] == 3
    assert result["missing_security_policy_hash"] is False
    assert result["missing_client_cpu_time_count"] == 0
    assert result["missing_retransmitted_bytes_count"] == 0

    transfers = _read_csv(output / "per_transfer.csv")
    assert len(transfers) == 1
    transfer = transfers[0]
    assert transfer["client_process_cpu_time_s"] == "0.75"
    assert transfer["attempt_number"] == "1"
    assert transfer["attempt_record_hash"]
    assert transfer["retransmitted_bytes"] == "321"
    assert transfer["superblock_size"] == str(4 * 1024 * 1024)
    assert transfer["profile_hash"]
    assert transfer["security_policy_hash"]
    assert transfer["transfer_start_utc"].endswith("+00:00")

    blocks = _read_csv(output / "per_block.csv")
    assert blocks[0]["cumulative_retransmitted_bytes"] == "111"
    assert blocks[0]["client_process_cpu_time_s"] == ""
    assert blocks[0]["block_end_utc"].endswith("+00:00")

    events = [
        json.loads(line)
        for line in (output / "raw" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(events) == 3
    failed_event = next(
        event for event in events
        if event["event_type"] == "attempt_committed" and event["attempt_number"] == 0
    )
    success_event = next(
        event for event in events
        if event["event_type"] == "attempt_committed" and event["attempt_number"] == 1
    )
    assert failed_event["client_process_cpu_time_s"] is None
    assert failed_event["retransmitted_bytes"] is None
    assert success_event["client_process_cpu_time_s"] == 0.75
    assert success_event["retransmitted_bytes"] == 321
    for event in events:
        claimed = event["event_hash"]
        unsigned = dict(event)
        unsigned.pop("event_hash")
        assert claimed == domain_hash(EVENT_HASH_DOMAIN, unsigned)

    claims = json.loads((output / "paper_claims.json").read_text(encoding="utf-8"))
    assert claims["automatic_superiority_claims"] is False
    assert len(claims["entries"]) == 2
    for entry in claims["entries"]:
        assert entry["source_sha256"]
        assert entry["filter_expression"]
        assert entry["sample_count"]
        assert entry["statistic"]
        assert entry["confidence_interval"]
        assert entry["automatic_superiority_claim"] is False

    native = output / "native_linux_replication.yaml"
    assert native.is_file()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    for relative in (
        "raw/events.jsonl",
        "native_linux_replication.yaml",
        "paper_claims.json",
        "paper_claims.md",
        "full_run_finalization.json",
    ):
        assert manifest["files"][relative]["sha256"] == sha256_file(output / relative)

    with pytest.raises(FileExistsError, match="already finalized"):
        finalize_full_run(output)


def test_finalizer_rejects_unregistered_attempt_client(tmp_path: Path) -> None:
    output = tmp_path / "unregistered-client"
    task_key = "b" * 64
    task = {"task_key": task_key, "global_index": 0}
    journal = AttemptJournal(output)
    attempt_number, attempt_directory = journal.allocate(task)
    atomic_write_json(attempt_directory / "scenario.json", _scenario(4096))
    record = journal.commit(
        task,
        attempt_number=attempt_number,
        attempt_dir=attempt_directory,
        transfer=_transfer(task_key, status="ok", completed=True),
        blocks=[],
    )
    atomic_write_json(
        attempt_directory / "client.json",
        {
            "client_process_cpu_time_s": 999.0,
            "final_transport_metrics": {"bytes_retrans": 424242},
        },
    )
    with pytest.raises(RuntimeError, match="unregistered attempt artifact"):
        finalizer._client_for(output, record)


def test_finalizer_rejects_unregistered_project_snapshot(tmp_path: Path) -> None:
    output = tmp_path / "unregistered-project-snapshot"
    output.mkdir()
    atomic_write_json(
        output / "project_config_snapshot.json",
        {"schema_version": 1, "project_config": {}},
    )
    with pytest.raises(RuntimeError, match="not registered"):
        finalizer._security_policy_binding(output, {"files": {}})


def test_finalizer_rejects_manifest_skip_without_actual_skip(tmp_path: Path) -> None:
    output = tmp_path / "false-skip"
    output.mkdir()
    task_key = "c" * 64
    task = {"task_key": task_key, "global_index": 0}
    plan = {
        "schema_version": 1,
        "deployable_transfer_count": 1,
        "tasks": [task],
        "plan_hash": "d" * 64,
    }
    atomic_write_json(
        output / "selection_scope.json",
        {
            "schema_version": 1,
            "plan_hash": plan["plan_hash"],
            "selected_task_count": 1,
            "selected_task_keys": [task_key],
        },
    )
    atomic_write_json(output / "skipped.json", [])
    manifest = {
        "selected_deployable_transfers": 1,
        "skipped_task_count": 1,
        "files": {
            name: {
                "bytes": (output / name).stat().st_size,
                "sha256": sha256_file(output / name),
            }
            for name in ("selection_scope.json", "skipped.json")
        },
    }
    with pytest.raises(RuntimeError, match="incomplete"):
        finalizer._validate_finalization_scope(
            output,
            manifest=manifest,
            plan=plan,
            records=[],
        )


def test_finalizer_rejects_planning_only_manifest() -> None:
    manifest = _applied_manifest_identity()
    manifest["planning_only"] = True
    with pytest.raises(RuntimeError, match="planning_only=false"):
        finalizer._validate_applied_manifest_identity(manifest)


def test_finalizer_rejects_selected_skipped_task(tmp_path: Path) -> None:
    output = tmp_path / "selected-skip"
    output.mkdir()
    task_key = "e" * 64
    task = {"task_key": task_key, "global_index": 0}
    plan = {
        "schema_version": 1,
        "deployable_transfer_count": 1,
        "tasks": [task],
        "plan_hash": "f" * 64,
    }
    atomic_write_json(
        output / "selection_scope.json",
        {
            "schema_version": 1,
            "plan_hash": plan["plan_hash"],
            "selected_task_count": 1,
            "selected_task_keys": [task_key],
        },
    )
    atomic_write_json(
        output / "skipped.json",
        [{**task, "reason": "missing formal model", "unexpected": True}],
    )
    manifest = {
        "selected_deployable_transfers": 1,
        "skipped_task_count": 1,
        "files": {
            name: {
                "bytes": (output / name).stat().st_size,
                "sha256": sha256_file(output / name),
            }
            for name in ("selection_scope.json", "skipped.json")
        },
    }
    with pytest.raises(RuntimeError, match="does not permit skipped selected tasks"):
        finalizer._validate_finalization_scope(
            output,
            manifest=manifest,
            plan=plan,
            records=[],
        )


def test_finalizer_accepts_all_failed_attempted_tasks_without_claiming_success(
    tmp_path: Path,
) -> None:
    output = tmp_path / "all-failed"
    task_key = "1" * 64
    task = {"task_key": task_key, "global_index": 0}
    journal = AttemptJournal(output)
    attempt_number, attempt_directory = journal.allocate(task)
    _write_attempt_inputs(attempt_directory, client=None)
    failed_transfer = _transfer(task_key, status="failed", completed=False)
    journal.commit(
        task,
        attempt_number=attempt_number,
        attempt_dir=attempt_directory,
        transfer=failed_transfer,
        blocks=[],
    )

    plan = {
        "schema_version": 1,
        "execution_scope": "linux_three_namespace_netem",
        "deployable_transfer_count": 1,
        "analysis_only_count": 0,
        "tasks": [task],
        "analysis_only": [],
    }
    plan_hash = domain_hash(PLAN_HASH_DOMAIN, plan)
    plan["plan_hash"] = plan_hash
    atomic_write_json(output / "full_matrix_plan.json", plan)
    atomic_write_json(
        output / "resolved_config.json",
        {
            "security_policy": {
                "name": "fixture-strict",
                "allowed_application_profiles": ["AES_256_GCM"],
            }
        },
    )
    atomic_write_csv(output / "per_transfer.csv", [failed_transfer])
    atomic_write_csv(
        output / "per_block.csv",
        [],
        fieldnames=("task_key", "block_id"),
    )
    atomic_write_csv(
        output / "summary.csv",
        [{
            "method": "ACFE",
            "transport": "tls",
            "network_profile": "burst_loss",
            "file_size_mib": 100,
            "data_type": "mixed",
            "attempted_runs": 1,
            "completed_runs": 0,
            "success_median_elapsed_s": "",
            "success_median_bootstrap_ci_low_s": "",
            "success_median_bootstrap_ci_high_s": "",
            "bootstrap_replicates": "",
        }],
    )
    atomic_write_csv(
        output / "paired_comparisons.csv",
        [],
        fieldnames=(
            "method",
            "baseline_method",
            "transport",
            "network_profile",
            "file_size_mib",
            "data_type",
            "both_completed_pairs",
        ),
    )
    atomic_write_json(output / "skipped.json", [])
    atomic_write_json(
        output / "selection_scope.json",
        {
            "schema_version": 1,
            "plan_hash": plan_hash,
            "selected_task_count": 1,
            "selected_analysis_only_count": 0,
            "selected_task_keys": [task_key],
            "selected_analysis_ids": [],
        },
    )
    registered = [
        output / "full_matrix_plan.json",
        output / "resolved_config.json",
        output / "per_transfer.csv",
        output / "per_block.csv",
        output / "summary.csv",
        output / "paired_comparisons.csv",
        output / "skipped.json",
        output / "selection_scope.json",
    ]
    journal.register_files(
        registered,
        plan_hash=plan_hash,
        selected_deployable_transfers=1,
        skipped_task_count=0,
        **_applied_manifest_identity(),
    )

    result = finalize_full_run(output)
    assert result["finalization_status"] == "artifact_finalization_complete"
    assert result["experiment_task_coverage_status"] == "all_selected_tasks_attempted"
    assert result["selected_task_count"] == 1
    assert result["attempted_task_count"] == 1
    assert result["succeeded_task_count"] == 0
    assert result["failed_task_count"] == 1
    assert result["timed_out_task_count"] == 0
    assert result["skipped_task_count"] == 0
    claims = json.loads((output / "paper_claims.json").read_text(encoding="utf-8"))
    assert claims["entries"] == []


def test_claim_index_rejects_unregistered_and_zero_sample_sources(tmp_path: Path) -> None:
    output = tmp_path / "empty-claims"
    output.mkdir()
    atomic_write_csv(
        output / "summary.csv",
        [{
            "method": "ACFE",
            "transport": "tls",
            "network_profile": "p",
            "file_size_mib": 1,
            "data_type": "mixed",
            "attempted_runs": 0,
            "completed_runs": 0,
            "success_median_elapsed_s": "",
            "success_median_bootstrap_ci_low_s": "",
            "success_median_bootstrap_ci_high_s": "",
            "bootstrap_replicates": "",
        }],
    )
    atomic_write_csv(
        output / "paired_comparisons.csv",
        [{
            "method": "ACFE",
            "baseline_method": "FCST",
            "transport": "tls",
            "network_profile": "p",
            "file_size_mib": 1,
            "data_type": "mixed",
            "both_completed_pairs": 0,
            "paired_median_delta_s": "",
            "paired_median_delta_bootstrap_ci_low_s": "",
            "paired_median_delta_bootstrap_ci_high_s": "",
            "bootstrap_replicates": "",
        }],
    )
    with pytest.raises(RuntimeError, match="not registered"):
        finalizer._claim_entries(output, manifest={"files": {}}, expected_transfer_count=0)
    manifest = {
        "files": {
            name: {
                "bytes": (output / name).stat().st_size,
                "sha256": sha256_file(output / name),
            }
            for name in ("summary.csv", "paired_comparisons.csv")
        }
    }
    assert finalizer._claim_entries(
        output,
        manifest=manifest,
        expected_transfer_count=0,
    ) == []
    atomic_write_csv(
        output / "summary.csv",
        [{
            "method": "ACFE",
            "transport": "tls",
            "network_profile": "p",
            "file_size_mib": 1,
            "data_type": "mixed",
            "attempted_runs": 1,
            "completed_runs": 1,
            "success_median_elapsed_s": "nan",
            "success_median_bootstrap_ci_low_s": 1.0,
            "success_median_bootstrap_ci_high_s": 1.0,
            "bootstrap_replicates": 100,
        }],
    )
    manifest["files"]["summary.csv"] = {  # type: ignore[index]
        "bytes": (output / "summary.csv").stat().st_size,
        "sha256": sha256_file(output / "summary.csv"),
    }
    with pytest.raises(RuntimeError, match="finite numeric evidence"):
        finalizer._claim_entries(output, manifest=manifest, expected_transfer_count=1)
