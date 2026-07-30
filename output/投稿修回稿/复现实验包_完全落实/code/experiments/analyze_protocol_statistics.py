"""Failure-aware summaries for the real TCP/TLS and QUIC measurements."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields = list(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def quantile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def km_rmst(observations: list[tuple[float, bool]], tau: float) -> float:
    """Kaplan-Meier restricted mean through ``tau``; True denotes completion."""

    grouped: dict[float, list[bool]] = defaultdict(list)
    for duration, completed in observations:
        grouped[min(duration, tau)].append(completed and duration <= tau)
    at_risk = len(observations)
    survival = 1.0
    area = 0.0
    previous = 0.0
    for time_value in sorted(grouped):
        area += survival * (time_value - previous)
        events = sum(grouped[time_value])
        censored = len(grouped[time_value]) - events
        if at_risk:
            survival *= 1.0 - events / at_risk
        at_risk -= events + censored
        previous = time_value
    area += survival * max(0.0, tau - previous)
    return area


def deff_bootstrap(raw: list[dict[str, str]], replicates: int, seed: int) -> dict[str, object]:
    rng = random.Random(seed)
    output: dict[str, object] = {
        "definition": "smallest offered window reaching 95% of bootstrap-sample peak median goodput",
        "bootstrap_replicates": replicates,
        "seed": seed,
        "protocols": {},
    }
    for protocol in sorted({row["protocol"] for row in raw}):
        rows = [row for row in raw if row["protocol"] == protocol and row["status"] == "ok"]
        repetitions = sorted({int(row["repetition"]) for row in rows})
        by_window_rep = {
            (int(row["offered_window"]), int(row["repetition"])): float(row["goodput_mbps"])
            for row in rows
        }
        windows = sorted({window for window, _ in by_window_rep})

        def select(sample: list[int]) -> int:
            medians = {
                window: statistics.median(by_window_rep[(window, repetition)] for repetition in sample)
                for window in windows
            }
            threshold = 0.95 * max(medians.values())
            return min(window for window in windows if medians[window] >= threshold)

        observed = select(repetitions)
        selections = [
            select([rng.choice(repetitions) for _ in repetitions])
            for _ in range(replicates)
        ]
        counts = Counter(selections)
        output["protocols"][protocol] = {
            "observed_selected_deff": observed,
            "modal_bootstrap_deff": counts.most_common(1)[0][0],
            "observed_selection_probability": counts[observed] / replicates,
            "bootstrap_interval_95": [quantile(selections, 0.025), quantile(selections, 0.975)],
            "selection_distribution": {str(window): counts[window] / replicates for window in windows},
        }
    return output


def pooled_baseline_summary(
    raw: list[dict[str, str]], tau: float, replicates: int, seed: int,
) -> list[dict[str, object]]:
    rng = random.Random(seed)
    groups: dict[tuple[str, int, int, int], list[dict[str, str]]] = defaultdict(list)
    for row in raw:
        key = (
            row["protocol"], int(row["file_size_bytes"]),
            int(row["loss_percent"]), int(row["offered_window"]),
        )
        groups[key].append(row)
    output = []
    for (protocol, file_size, loss, window), rows in sorted(groups.items()):
        observations = []
        completed_times = []
        source_blocks = Counter(row["experiment"] for row in rows)
        for row in rows:
            completed = row["status"] == "ok" and bool(row["total_seconds"])
            duration = float(row["total_seconds"]) if completed else tau
            observations.append((duration, completed))
            if completed:
                completed_times.append(duration)
        rmst = km_rmst(observations, tau)
        boot = []
        for _ in range(replicates):
            sample = [rng.choice(observations) for _ in observations]
            boot.append(km_rmst(sample, tau))
        output.append({
            "protocol": protocol,
            "file_size_bytes": file_size,
            "loss_percent": loss,
            "offered_window": window,
            "attempts": len(rows),
            "completed": len(completed_times),
            "censored_at_tau": len(rows) - len(completed_times),
            "completion_rate": len(completed_times) / len(rows),
            "successful_median_seconds": statistics.median(completed_times) if completed_times else "",
            "rmst_tau_seconds": tau,
            "km_rmst_seconds": rmst,
            "km_rmst_ci95_lower": quantile(boot, 0.025),
            "km_rmst_ci95_upper": quantile(boot, 0.975),
            "source_blocks": json.dumps(source_blocks, ensure_ascii=False, sort_keys=True),
        })
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260712)
    args = parser.parse_args()
    config = json.loads((args.input_dir / "run_config.json").read_text(encoding="utf-8"))
    tau = float(config["timeout_seconds"])
    deff = deff_bootstrap(
        read_csv(args.input_dir / "deff_runs_raw.csv"), args.replicates, args.seed
    )
    (args.input_dir / "deff_bootstrap.json").write_text(
        json.dumps(deff, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pooled = pooled_baseline_summary(
        read_csv(args.input_dir / "baseline_runs_raw.csv"),
        tau, args.replicates, args.seed + 1,
    )
    write_csv(args.input_dir / "baseline_pooled_failure_aware.csv", pooled)
    print(json.dumps({"deff": deff, "pooled_rows": len(pooled)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
