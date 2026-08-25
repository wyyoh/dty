"""Failure-aware statistics and paper-ready views for Linux matrices."""

from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import statistics
from typing import Iterable, Mapping

import numpy as np

from sacf_rl.experiments.matrix_artifacts import atomic_write_csv, atomic_write_text
from sacf_rl.experiments.matrix_plan import validate_timeout_s


SUMMARY_KEYS = ("method", "transport", "network_profile", "file_size_mib", "data_type")
SUMMARY_FIELDS = (
    *SUMMARY_KEYS,
    "attempted_runs",
    "completed_runs",
    "failed_runs",
    "timed_out_runs",
    "completion_rate",
    "success_median_elapsed_s",
    "success_q1_elapsed_s",
    "success_q3_elapsed_s",
    "success_p95_elapsed_s",
    "success_mean_elapsed_s",
    "success_std_elapsed_s",
    "success_median_bootstrap_ci_low_s",
    "success_median_bootstrap_ci_high_s",
    "bootstrap_replicates",
    "p95_method",
    "capped_mean_elapsed_s",
    "capped_mean_cap_s",
    "unknown_security_evidence_runs",
    "security_claim_ineligible_runs",
    "predictable_test_key_runs",
    "security_violations",
    "illegal_actions",
    "hash_failures",
    "authentication_failures",
    "dynamic_claim_eligible_runs",
    "profile_exposure_incomplete_runs",
)
PAIRED_FIELDS = (
    "method",
    "baseline_method",
    "transport",
    "network_profile",
    "file_size_mib",
    "data_type",
    "candidate_rows",
    "baseline_rows",
    "paired_union_conditions",
    "paired_conditions",
    "missing_candidate_conditions",
    "missing_baseline_conditions",
    "both_completed_pairs",
    "candidate_completion_rate",
    "baseline_completion_rate",
    "completion_rate_delta",
    "candidate_wins",
    "ties",
    "candidate_losses",
    "paired_median_delta_s",
    "paired_mean_delta_s",
    "paired_median_improvement_pct",
    "paired_median_delta_bootstrap_ci_low_s",
    "paired_median_delta_bootstrap_ci_high_s",
    "bootstrap_replicates",
)
TIMELINE_EMPTY_FIELDS = (
    "transfer_id",
    "block_id",
    "netem_segment",
    "executed_action_id",
    "profile_phase_changed",
    "action_switched",
    "switch_response_latency_blocks",
    "switch_response_latency_s",
)
DYNAMIC_PROFILES = frozenset({
    "bandwidth_drop",
    "rtt_spike",
    "burst_loss",
    "recovery",
    "mixed_mobile",
})


def _finite(value: object) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        if math.isfinite(number) and number >= 0:
            return number
    return None


def _nearest_rank(values: list[float], probability: float) -> float:
    if not values:
        raise ValueError("nearest-rank percentile requires data")
    ordered = sorted(values)
    index = max(0, math.ceil(probability * len(ordered)) - 1)
    return ordered[index]


def _bootstrap_median_ci(
    values: list[float],
    *,
    replicates: int,
    rng: np.random.Generator,
) -> tuple[float | str, float | str]:
    if not values or replicates <= 0:
        return "", ""
    array = np.asarray(values, dtype=np.float64)
    samples = rng.choice(array, size=(replicates, len(array)), replace=True)
    medians = np.median(samples, axis=1)
    low, high = np.percentile(medians, [2.5, 97.5])
    return float(low), float(high)


def summarize_transfers(
    rows: Iterable[Mapping[str, object]],
    *,
    timeout_cap_s: float,
    bootstrap_replicates: int = 2000,
    seed: int = 20260729,
) -> list[dict[str, object]]:
    """Keep every effective attempt while separating success-only distributions."""

    frozen_timeout_s = validate_timeout_s(
        timeout_cap_s,
        label="frozen timeout_cap_s",
    )
    if bootstrap_replicates < 0:
        raise ValueError("bootstrap_replicates must be non-negative")
    groups: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    for raw in rows:
        row = dict(raw)
        if validate_timeout_s(
            row.get("timeout_s"),
            label="transfer timeout_s",
        ) != frozen_timeout_s:
            raise ValueError("transfer timeout_s differs from the frozen statistics cap")
        groups[tuple(row.get(key, "") for key in SUMMARY_KEYS)].append(row)
    summaries: list[dict[str, object]] = []
    for group_number, (key, values) in enumerate(
        sorted(groups.items(), key=lambda item: tuple(str(value) for value in item[0]))
    ):
        successful = [
            row for row in values
            if row.get("status") == "ok" and row.get("completed") is True
        ]
        elapsed = [
            number
            for row in successful
            if (number := _finite(row.get("elapsed_s"))) is not None
        ]
        if len(elapsed) != len(successful):
            raise ValueError("successful transfer is missing a finite elapsed_s")
        capped: list[float] = []
        for row in values:
            duration = _finite(row.get("elapsed_s"))
            completed = row.get("status") == "ok" and row.get("completed") is True
            capped.append(
                min(duration, frozen_timeout_s)
                if completed and duration is not None
                else frozen_timeout_s
            )
        rng = np.random.default_rng(seed + group_number)
        ci_low, ci_high = _bootstrap_median_ci(
            elapsed,
            replicates=bootstrap_replicates,
            rng=rng,
        )
        if elapsed:
            q1, q3 = np.percentile(np.asarray(elapsed), [25, 75])
            median: float | str = float(statistics.median(elapsed))
            mean: float | str = float(statistics.fmean(elapsed))
            std: float | str = float(statistics.stdev(elapsed)) if len(elapsed) >= 2 else 0.0
            p95: float | str = _nearest_rank(elapsed, 0.95)
        else:
            q1 = q3 = ""
            median = mean = std = p95 = ""
        summaries.append({
            **dict(zip(SUMMARY_KEYS, key, strict=True)),
            "attempted_runs": len(values),
            "completed_runs": len(successful),
            "failed_runs": len(values) - len(successful),
            "timed_out_runs": sum(
                row.get("timed_out") is True or row.get("status") == "timed_out"
                for row in values
            ),
            "completion_rate": len(successful) / len(values),
            "success_median_elapsed_s": median,
            "success_q1_elapsed_s": float(q1) if q1 != "" else "",
            "success_q3_elapsed_s": float(q3) if q3 != "" else "",
            "success_p95_elapsed_s": p95,
            "success_mean_elapsed_s": mean,
            "success_std_elapsed_s": std,
            "success_median_bootstrap_ci_low_s": ci_low,
            "success_median_bootstrap_ci_high_s": ci_high,
            "bootstrap_replicates": bootstrap_replicates,
            "p95_method": "nearest_rank",
            "capped_mean_elapsed_s": float(statistics.fmean(capped)),
            "capped_mean_cap_s": frozen_timeout_s,
            "unknown_security_evidence_runs": sum(
                row.get("security_evidence_complete") is not True for row in values
            ),
            "security_claim_ineligible_runs": sum(
                row.get("security_claim_eligible") is not True for row in values
            ),
            "predictable_test_key_runs": sum(
                row.get("predictable_test_key") is True for row in values
            ),
            "security_violations": sum(int(row.get("security_violations", 0) or 0) for row in values),
            "illegal_actions": sum(int(row.get("illegal_actions", 0) or 0) for row in values),
            "hash_failures": sum(int(row.get("hash_failures", 0) or 0) for row in values),
            "authentication_failures": sum(int(row.get("authentication_failures", 0) or 0) for row in values),
            "dynamic_claim_eligible_runs": sum(
                row.get("dynamic_claim_eligible") is True for row in values
            ),
            "profile_exposure_incomplete_runs": sum(
                row.get("network_profile") in DYNAMIC_PROFILES
                and row.get("profile_exposure_complete") is not True
                for row in values
            ),
        })
    return summaries


def paired_method_comparisons(
    rows: Iterable[Mapping[str, object]],
    *,
    baseline_method: str = "FCST",
    bootstrap_replicates: int = 2000,
    seed: int = 20260729,
) -> list[dict[str, object]]:
    """Compare each method with FCST on identical condition hashes."""

    if bootstrap_replicates < 0:
        raise ValueError("bootstrap_replicates must be non-negative")
    values = [dict(row) for row in rows]
    dimensions = ("transport", "network_profile", "file_size_mib", "data_type")
    baselines: dict[tuple[object, ...], dict[str, dict[str, object]]] = defaultdict(dict)
    candidates: dict[tuple[object, ...], dict[str, dict[str, object]]] = defaultdict(dict)
    for row in values:
        condition = str(row.get("condition_hash", ""))
        if not condition:
            continue
        group = tuple(row.get(key, "") for key in dimensions)
        method = str(row.get("method", ""))
        target = baselines if method == baseline_method else candidates
        key = group if method == baseline_method else (method, *group)
        if condition in target[key]:
            raise ValueError("paired statistics contain duplicate method/condition rows")
        target[key][condition] = row
    output: list[dict[str, object]] = []
    for group_number, (key, candidate_index) in enumerate(
        sorted(candidates.items(), key=lambda item: tuple(str(value) for value in item[0]))
    ):
        method = str(key[0])
        dimensions_key = tuple(key[1:])
        baseline_index = baselines.get(dimensions_key, {})
        candidate_conditions = set(candidate_index)
        baseline_conditions = set(baseline_index)
        union_conditions = candidate_conditions | baseline_conditions
        paired = sorted(candidate_conditions & baseline_conditions)
        candidate_completed = sum(
            row.get("status") == "ok" and row.get("completed") is True
            for row in candidate_index.values()
        )
        baseline_completed = sum(
            row.get("status") == "ok" and row.get("completed") is True
            for row in baseline_index.values()
        )
        deltas: list[float] = []
        improvements: list[float] = []
        wins = ties = losses = 0
        for condition in paired:
            candidate = candidate_index[condition]
            baseline = baseline_index[condition]
            if not (
                candidate.get("status") == "ok"
                and candidate.get("completed") is True
                and baseline.get("status") == "ok"
                and baseline.get("completed") is True
            ):
                continue
            candidate_elapsed = _finite(candidate.get("elapsed_s"))
            baseline_elapsed = _finite(baseline.get("elapsed_s"))
            if candidate_elapsed is None or baseline_elapsed is None or baseline_elapsed == 0:
                raise ValueError("completed paired transfer lacks a positive finite elapsed_s")
            delta = candidate_elapsed - baseline_elapsed
            deltas.append(delta)
            improvements.append((baseline_elapsed - candidate_elapsed) / baseline_elapsed * 100.0)
            if math.isclose(delta, 0.0, rel_tol=1e-12, abs_tol=1e-12):
                ties += 1
            elif delta < 0:
                wins += 1
            else:
                losses += 1
        rng = np.random.default_rng(seed + group_number)
        ci_low, ci_high = _bootstrap_median_ci(
            deltas,
            replicates=bootstrap_replicates,
            rng=rng,
        )
        output.append({
            "method": method,
            "baseline_method": baseline_method,
            **dict(zip(dimensions, dimensions_key, strict=True)),
            "candidate_rows": len(candidate_index),
            "baseline_rows": len(baseline_index),
            "paired_union_conditions": len(union_conditions),
            "paired_conditions": len(paired),
            "missing_candidate_conditions": len(baseline_conditions - candidate_conditions),
            "missing_baseline_conditions": len(candidate_conditions - baseline_conditions),
            "both_completed_pairs": len(deltas),
            "candidate_completion_rate": (
                candidate_completed / len(union_conditions) if union_conditions else ""
            ),
            "baseline_completion_rate": (
                baseline_completed / len(union_conditions) if union_conditions else ""
            ),
            "completion_rate_delta": (
                (candidate_completed - baseline_completed) / len(union_conditions)
                if union_conditions
                else ""
            ),
            "candidate_wins": wins,
            "ties": ties,
            "candidate_losses": losses,
            "paired_median_delta_s": float(statistics.median(deltas)) if deltas else "",
            "paired_mean_delta_s": float(statistics.fmean(deltas)) if deltas else "",
            "paired_median_improvement_pct": (
                float(statistics.median(improvements)) if improvements else ""
            ),
            "paired_median_delta_bootstrap_ci_low_s": ci_low,
            "paired_median_delta_bootstrap_ci_high_s": ci_high,
            "bootstrap_replicates": bootstrap_replicates,
        })
    return output


def build_action_timeline(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    """Annotate action switches and response latency after observed phase changes."""

    groups: dict[str, list[dict[str, object]]] = defaultdict(list)
    for raw in rows:
        row = dict(raw)
        groups[str(row.get("transfer_id", ""))].append(row)
    output: list[dict[str, object]] = []
    for _transfer_id, values in sorted(groups.items()):
        ordered = sorted(values, key=lambda row: int(row.get("block_id", -1)))
        annotated: list[dict[str, object]] = []
        previous_action: object = None
        previous_phase: object = None
        for index, row in enumerate(ordered):
            action = row.get("executed_action_id")
            phase = row.get("netem_segment")
            annotated.append({
                **row,
                "action_switched": index > 0 and action != previous_action,
                "profile_phase_changed": index > 0 and phase != previous_phase,
                "switch_response_latency_blocks": "",
                "switch_response_latency_s": "",
            })
            previous_action = action
            previous_phase = phase
        for index, row in enumerate(annotated):
            if not row["profile_phase_changed"]:
                continue
            for candidate in annotated[index:]:
                if candidate["action_switched"]:
                    row["switch_response_latency_blocks"] = (
                        int(candidate["block_id"]) - int(row["block_id"])
                    )
                    start = _finite(row.get("elapsed_s"))
                    end = _finite(candidate.get("elapsed_s"))
                    if start is not None and end is not None:
                        row["switch_response_latency_s"] = max(end - start, 0.0)
                    break
        output.extend(annotated)
    return output


def write_matrix_statistics(
    output: Path,
    *,
    transfers: list[dict[str, object]],
    blocks: list[dict[str, object]],
    timeout_cap_s: float,
    bootstrap_replicates: int,
    seed: int,
    expected_tasks: int,
    analysis_only_count: int,
) -> list[Path]:
    """Write reconstructible summaries and conservative paper-output scaffolding."""

    summary = summarize_transfers(
        transfers,
        timeout_cap_s=timeout_cap_s,
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )
    timeline = build_action_timeline(blocks)
    paired = paired_method_comparisons(
        transfers,
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )
    summary_path = output / "summary.csv"
    timeline_path = output / "action_timeline.csv"
    paired_path = output / "paired_comparisons.csv"
    summary_fields = sorted({key for row in summary for key in row}) if summary else list(SUMMARY_FIELDS)
    atomic_write_csv(summary_path, summary, fieldnames=summary_fields)
    atomic_write_csv(
        timeline_path,
        timeline,
        fieldnames=None if timeline else TIMELINE_EMPTY_FIELDS,
    )
    atomic_write_csv(
        paired_path,
        paired,
        fieldnames=None if paired else PAIRED_FIELDS,
    )

    paper = output / "paper_tables"
    paper.mkdir(parents=True, exist_ok=True)
    overall = paper / "table_overall.csv"
    tcp = paper / "table_tcp.csv"
    quic = paper / "table_quic.csv"
    dynamic = paper / "table_dynamic_profiles.csv"
    dynamic_exclusions = paper / "table_dynamic_profile_exclusions.csv"
    paired_table = paper / "table_paired_vs_fcst.csv"
    safety = paper / "table_safety.csv"
    ablation = paper / "table_ablation.csv"
    atomic_write_csv(overall, summary, fieldnames=summary_fields)
    atomic_write_csv(
        tcp,
        [row for row in summary if row["transport"] == "tls"],
        fieldnames=summary_fields,
    )
    atomic_write_csv(
        quic,
        [row for row in summary if row["transport"] == "quic"],
        fieldnames=summary_fields,
    )
    dynamic_summary = summarize_transfers(
        [
            row for row in transfers
            if row.get("network_profile") in DYNAMIC_PROFILES
            and row.get("dynamic_claim_eligible") is True
        ],
        timeout_cap_s=timeout_cap_s,
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )
    atomic_write_csv(dynamic, dynamic_summary, fieldnames=summary_fields)
    exclusion_rows = [
        {
            **{key: row[key] for key in SUMMARY_KEYS},
            "dynamic_total_runs": row["attempted_runs"],
            "dynamic_claim_eligible_runs": row["dynamic_claim_eligible_runs"],
            "excluded_from_dynamic_adaptation_runs": (
                int(row["attempted_runs"]) - int(row["dynamic_claim_eligible_runs"])
            ),
            "profile_exposure_incomplete_runs": row["profile_exposure_incomplete_runs"],
        }
        for row in summary
        if row["network_profile"] in DYNAMIC_PROFILES
    ]
    atomic_write_csv(
        dynamic_exclusions,
        exclusion_rows,
        fieldnames=(
            *SUMMARY_KEYS,
            "dynamic_total_runs",
            "dynamic_claim_eligible_runs",
            "excluded_from_dynamic_adaptation_runs",
            "profile_exposure_incomplete_runs",
        ),
    )
    atomic_write_csv(paired_table, paired, fieldnames=None if paired else PAIRED_FIELDS)
    safety_rows = [{
        key: row[key]
        for key in (*SUMMARY_KEYS, "attempted_runs", "completed_runs", "completion_rate",
                    "unknown_security_evidence_runs", "security_claim_ineligible_runs",
                    "predictable_test_key_runs", "security_violations", "illegal_actions",
                    "hash_failures", "authentication_failures")
    } for row in summary]
    safety_fields = (
        *SUMMARY_KEYS,
        "attempted_runs",
        "completed_runs",
        "completion_rate",
        "unknown_security_evidence_runs",
        "security_claim_ineligible_runs",
        "predictable_test_key_runs",
        "security_violations",
        "illegal_actions",
        "hash_failures",
        "authentication_failures",
    )
    atomic_write_csv(safety, safety_rows, fieldnames=safety_fields)
    atomic_write_csv(
        ablation,
        [],
        fieldnames=(
            "ablation",
            "transport",
            "network_profile",
            "file_size_mib",
            "data_type",
            "attempted_runs",
            "completion_rate",
            "success_median_elapsed_s",
        ),
    )

    completed = sum(row.get("status") == "ok" and row.get("completed") is True for row in transfers)
    failed = len(transfers) - completed
    claims = output / "paper_claims.md"
    atomic_write_text(
        claims,
        "\n".join([
            "# Paper claim evidence index",
            "",
            "No superiority claim is generated automatically. Every manuscript claim must cite a row in `summary.csv`, its filter, N, statistic and confidence interval.",
            "",
            f"- Expected deployable tasks in selected plan: {expected_tasks}",
            f"- Effective attempted tasks currently present: {len(transfers)}",
            f"- Completed: {completed}",
            f"- Failed or timed out: {failed}",
            f"- Planned analysis-only Oracle rows: {analysis_only_count}",
            "- Oracle rows remain planned-only until an explicitly identified replay or calibrated-surrogate analysis is run.",
            "- Shadow completion time is baseline execution time and must not support a learned-policy speedup claim.",
            "- TCP/TLS and QUIC must be analyzed within protocol before any cross-protocol discussion.",
            "",
        ]),
    )
    report = output / "report.md"
    atomic_write_text(
        report,
        "\n".join([
            "# WSL2 Linux netns/netem matrix report",
            "",
            f"Expected selected deployable tasks: {expected_tasks}",
            f"Effective attempted tasks: {len(transfers)}",
            f"Completed tasks: {completed}",
            f"Failed/timed-out tasks: {failed}",
            f"Per-block rows: {len(blocks)}",
            f"Analysis-only Oracle plan rows: {analysis_only_count}",
            "",
            "Statistics include every effective task for completion and capped-mean calculations. Distribution statistics prefixed `success_` use completed transfers only. P95 uses nearest rank; bootstrap intervals are percentile intervals for the success-only median.",
            "",
        ]),
    )
    return [
        summary_path,
        timeline_path,
        paired_path,
        overall,
        tcp,
        quic,
        dynamic,
        dynamic_exclusions,
        paired_table,
        safety,
        ablation,
        claims,
        report,
    ]
