"""CSV aggregation and self-contained Markdown experiment reporting."""

from __future__ import annotations

import csv
from collections import defaultdict
import json
from pathlib import Path
import statistics
from typing import Iterable

import numpy as np


def write_csv(path: str | Path, rows: list[dict[str, object]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        if not fields:
            stream.write("")
            return
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})


def summarize_transfers(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = defaultdict(list)
    keys = ("method", "backend", "network_profile", "file_size_mib", "data_type")
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    summaries: list[dict[str, object]] = []
    for group_key, values in sorted(groups.items(), key=lambda item: tuple(str(value) for value in item[0])):
        elapsed = [float(row["elapsed_s"]) for row in values if row.get("completed")]
        goodput = [float(row["goodput_mbps"]) for row in values if row.get("completed")]
        summaries.append({
            **dict(zip(keys, group_key, strict=True)),
            "runs": len(values),
            "completion_rate": sum(bool(row.get("completed")) for row in values) / len(values),
            "median_elapsed_s": statistics.median(elapsed) if elapsed else "",
            "p95_elapsed_s": float(np.percentile(elapsed, 95)) if elapsed else "",
            "mean_goodput_mbps": statistics.fmean(goodput) if goodput else "",
            "security_violations": sum(int(row.get("security_violations", 0)) for row in values),
            "illegal_actions": sum(int(row.get("illegal_actions", 0)) for row in values),
            "hash_failures": sum(int(row.get("hash_failures", 0)) for row in values),
            "authentication_failures": sum(int(row.get("authentication_failures", 0)) for row in values),
        })
    return summaries


def write_report(
    path: str | Path,
    *,
    run_id: str,
    summaries: list[dict[str, object]],
    transfer_count: int,
    block_count: int,
    skipped: list[dict[str, object]],
    test_command: str,
) -> None:
    output = Path(path)
    security_violations = sum(int(row["security_violations"]) for row in summaries)
    illegal_actions = sum(int(row["illegal_actions"]) for row in summaries)
    lines = [
        f"# SACF-RL experiment report — {run_id}",
        "",
        "## Outcome",
        "",
        f"The run produced {transfer_count} completed/attempted transfer rows and {block_count} per-block rows. "
        f"Recorded security violations: {security_violations}; recorded illegal actions: {illegal_actions}.",
        "",
        "Surrogate results are model outputs. TCP/TLS and QUIC rows are actual localhost protocol executions. "
        "Unshaped localhost timings validate protocol behavior and are not weak-network performance claims.",
        "",
        "## Summary",
        "",
        "| Method | Backend | Profile | Size (MiB) | Data | Runs | Completion | Median s | P95 s | Mean goodput Mb/s |",
        "|---|---|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['method']} | {row['backend']} | {row['network_profile']} | {row['file_size_mib']} | "
            f"{row['data_type']} | {row['runs']} | {float(row['completion_rate']):.3f} | "
            f"{row['median_elapsed_s']} | {row['p95_elapsed_s']} | {row['mean_goodput_mbps']} |"
        )
    lines.extend(["", "## Evidence files", "", "- `resolved_config.yaml`: exact run matrix and seeds.", "- `environment.json`: runtime capability and package metadata.", "- `raw/events.jsonl`: append-only decision/transfer events.", "- `per_block.csv`: actions, masks, reward components, telemetry, and durations.", "- `per_transfer.csv`: completion, timing, integrity, fallback, and security totals.", "- `summary.csv`: derived group statistics.", "- `model_metadata.json`: copied schema/model metadata without secret keys."])
    if skipped:
        lines.extend(["", "## Explicitly skipped combinations", "", "Skipped rows are not converted into zero-valued results.", "", "```json", json.dumps(skipped, ensure_ascii=False, indent=2, sort_keys=True), "```"])
    lines.extend([
        "",
        "## Reproduce",
        "",
        "```powershell",
        test_command,
        "```",
        "",
        "The fixed seed controls generated content and policy evaluation. Real protocol certificates and file keys are ephemeral and never logged.",
    ])
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")

