from __future__ import annotations

from pathlib import Path

import pytest

from sacf_rl.experiments.matrix_statistics import (
    build_action_timeline,
    paired_method_comparisons,
    summarize_transfers,
    write_matrix_statistics,
)


def _row(status: str, elapsed: float | None) -> dict[str, object]:
    row: dict[str, object] = {
        "method": "Guarded",
        "transport": "quic",
        "network_profile": "mixed_mobile",
        "file_size_mib": 100,
        "data_type": "mixed",
        "status": status,
        "completed": status == "ok",
        "timed_out": status == "timed_out",
        "security_violations": 0,
        "illegal_actions": 0,
        "hash_failures": 0,
        "authentication_failures": 0,
        "security_evidence_complete": True,
        "security_claim_eligible": True,
        "predictable_test_key": False,
        "profile_exposure_complete": True,
        "dynamic_claim_eligible": True,
        "timeout_s": 10.0,
    }
    if elapsed is not None:
        row["elapsed_s"] = elapsed
    return row


def test_summary_keeps_failures_and_separates_success_only_statistics() -> None:
    rows = [_row("ok", 1.0), _row("ok", 2.0), _row("ok", 3.0), _row("timed_out", None)]
    summary = summarize_transfers(rows, timeout_cap_s=10.0, bootstrap_replicates=200, seed=7)
    assert len(summary) == 1
    result = summary[0]
    assert result["attempted_runs"] == 4
    assert result["completed_runs"] == 3
    assert result["completion_rate"] == 0.75
    assert result["success_median_elapsed_s"] == 2.0
    assert result["success_q1_elapsed_s"] == 1.5
    assert result["success_q3_elapsed_s"] == 2.5
    assert result["success_p95_elapsed_s"] == 3.0
    assert result["success_std_elapsed_s"] == 1.0
    assert result["capped_mean_elapsed_s"] == 4.0
    assert result["capped_mean_cap_s"] == 10.0
    assert result["success_median_bootstrap_ci_low_s"] <= 2.0
    assert result["success_median_bootstrap_ci_high_s"] >= 2.0
    assert result["security_claim_ineligible_runs"] == 0
    assert result["predictable_test_key_runs"] == 0


def test_capped_statistics_reject_a_cap_outside_the_frozen_transfer_binding() -> None:
    with pytest.raises(ValueError, match="differs from the frozen statistics cap"):
        summarize_transfers(
            [_row("timed_out", None)],
            timeout_cap_s=20.0,
            bootstrap_replicates=0,
        )


def test_paired_comparison_uses_identical_conditions_and_reports_missing_pairs() -> None:
    rows: list[dict[str, object]] = []
    for condition, baseline_s, guarded_s in (("a", 10.0, 8.0), ("b", 12.0, 12.0)):
        shared = {
            "condition_hash": condition,
            "transport": "quic",
            "network_profile": "mixed_mobile",
            "file_size_mib": 100,
            "data_type": "mixed",
            "status": "ok",
            "completed": True,
        }
        rows.append({**shared, "method": "FCST", "elapsed_s": baseline_s})
        rows.append({**shared, "method": "Guarded", "elapsed_s": guarded_s})
    rows.append({
        **rows[-1],
        "condition_hash": "candidate-only",
        "elapsed_s": 9.0,
    })
    result = paired_method_comparisons(
        rows,
        bootstrap_replicates=100,
        seed=7,
    )[0]
    assert result["paired_union_conditions"] == 3
    assert result["paired_conditions"] == 2
    assert result["missing_baseline_conditions"] == 1
    assert result["missing_candidate_conditions"] == 0
    assert result["both_completed_pairs"] == 2
    assert result["candidate_wins"] == 1
    assert result["ties"] == 1
    assert result["candidate_losses"] == 0
    assert result["paired_median_delta_s"] == -1.0
    assert result["candidate_completion_rate"] == 1.0
    assert result["baseline_completion_rate"] == 2 / 3
    assert result["completion_rate_delta"] == 1 / 3


def test_action_timeline_marks_first_switch_after_profile_change() -> None:
    blocks = [
        {"transfer_id": "t1", "block_id": 0, "netem_segment": 0, "executed_action_id": 1, "elapsed_s": 1.0},
        {"transfer_id": "t1", "block_id": 1, "netem_segment": 1, "executed_action_id": 1, "elapsed_s": 2.0},
        {"transfer_id": "t1", "block_id": 2, "netem_segment": 1, "executed_action_id": 2, "elapsed_s": 3.0},
    ]
    timeline = build_action_timeline(blocks)
    assert timeline[1]["profile_phase_changed"] is True
    assert timeline[1]["switch_response_latency_blocks"] == 1
    assert timeline[1]["switch_response_latency_s"] == 1.0
    assert timeline[2]["action_switched"] is True


def test_empty_statistics_framework_keeps_machine_readable_headers(tmp_path: Path) -> None:
    write_matrix_statistics(
        tmp_path,
        transfers=[],
        blocks=[],
        timeout_cap_s=10.0,
        bootstrap_replicates=0,
        seed=7,
        expected_tasks=2,
        analysis_only_count=1,
    )
    assert (tmp_path / "summary.csv").read_text(encoding="utf-8-sig").startswith("method,")
    assert "switch_response_latency_blocks" in (
        tmp_path / "action_timeline.csv"
    ).read_text(encoding="utf-8-sig").splitlines()[0]
    assert (tmp_path / "paper_tables" / "table_quic.csv").stat().st_size > 0
