"""Measure fragment-index lookup and ordered reconstruction over multiple file sizes.

The raw observations are intentionally retained.  The fitted coefficient ``mu`` is
the fragment-count term of a two-variable regression

    elapsed_ns = intercept + beta_byte * file_bytes + mu * fragment_count.

This separates per-fragment bookkeeping from the unavoidable byte-copy cost.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


DEFAULT_SIZES = (64 * 1024, 1 * 1024 * 1024, 10 * 1024 * 1024, 100 * 1024 * 1024)
DEFAULT_FRAGMENTS = (4 * 1024, 16 * 1024, 64 * 1024, 256 * 1024, 1 * 1024 * 1024)


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), q))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results/real_protocol/mu"))
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260710)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    rows: list[dict[str, int | float]] = []
    gc_was_enabled = gc.isenabled()

    for file_size in DEFAULT_SIZES:
        for fragment_size in DEFAULT_FRAGMENTS:
            if fragment_size > file_size:
                continue
            count = (file_size + fragment_size - 1) // fragment_size
            fragments = {
                index: bytes(min(fragment_size, file_size - index * fragment_size))
                for index in range(count)
            }
            order = list(range(count))
            rng.shuffle(order)
            received = {index: fragments[index] for index in order}
            repeat_inner = max(1, (64 * 1024 * 1024) // file_size)

            for repetition in range(-args.warmups, args.repetitions):
                gc.collect()
                gc.disable()
                start = time.perf_counter_ns()
                rebuilt = b""
                for _ in range(repeat_inner):
                    rebuilt = b"".join(received[index] for index in range(count))
                elapsed_ns = time.perf_counter_ns() - start
                if gc_was_enabled:
                    gc.enable()
                if len(rebuilt) != file_size:
                    raise RuntimeError("reconstruction length mismatch")
                if repetition >= 0:
                    rows.append(
                        {
                            "file_size_bytes": file_size,
                            "fragment_size_bytes": fragment_size,
                            "fragment_count": count,
                            "repetition": repetition,
                            "inner_loops": repeat_inner,
                            "elapsed_ns_total": elapsed_ns,
                            "elapsed_ns_per_reconstruction": elapsed_ns / repeat_inner,
                        }
                    )

    raw_path = args.output_dir / "mu_multiscale_raw.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    x = np.asarray(
        [
            [1.0, float(row["file_size_bytes"]), float(row["fragment_count"])]
            for row in rows
        ],
        dtype=float,
    )
    y = np.asarray([float(row["elapsed_ns_per_reconstruction"]) for row in rows])
    coef, _, _, _ = np.linalg.lstsq(x, y, rcond=None)
    fitted = x @ coef
    residual = y - fitted
    r2 = 1.0 - float(np.dot(residual, residual) / np.dot(y - y.mean(), y - y.mean()))

    # Cluster bootstrap by repetition preserves the full size/fragment grid.
    bootstrap = []
    reps = list(range(args.repetitions))
    bootstrap_rng = np.random.default_rng(args.seed)
    for _ in range(2000):
        sampled = bootstrap_rng.choice(reps, size=len(reps), replace=True)
        selected_rows = [row for rep in sampled for row in rows if row["repetition"] == int(rep)]
        bx = np.asarray(
            [[1.0, float(row["file_size_bytes"]), float(row["fragment_count"])] for row in selected_rows]
        )
        by = np.asarray([float(row["elapsed_ns_per_reconstruction"]) for row in selected_rows])
        bcoef, _, _, _ = np.linalg.lstsq(bx, by, rcond=None)
        bootstrap.append(float(bcoef[2]))

    grouped: list[dict[str, float | int]] = []
    cases = sorted({(int(r["file_size_bytes"]), int(r["fragment_size_bytes"])) for r in rows})
    for file_size, fragment_size in cases:
        values = [
            float(r["elapsed_ns_per_reconstruction"])
            for r in rows
            if r["file_size_bytes"] == file_size and r["fragment_size_bytes"] == fragment_size
        ]
        grouped.append(
            {
                "file_size_bytes": file_size,
                "fragment_size_bytes": fragment_size,
                "fragment_count": (file_size + fragment_size - 1) // fragment_size,
                "n": len(values),
                "mean_ns": statistics.fmean(values),
                "stdev_ns": statistics.stdev(values),
                "median_ns": statistics.median(values),
                "p05_ns": percentile(values, 5),
                "p95_ns": percentile(values, 95),
            }
        )
    summary_path = args.output_dir / "mu_multiscale_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(grouped[0].keys()))
        writer.writeheader()
        writer.writerows(grouped)

    result = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "definition": "elapsed_ns = intercept + beta_byte*file_bytes + mu*fragment_count",
        "intercept_ns": float(coef[0]),
        "beta_byte_ns_per_byte": float(coef[1]),
        "mu_ns_per_fragment": float(coef[2]),
        "mu_ms_per_fragment": float(coef[2]) / 1e6,
        "mu_bootstrap_95_ci_ns": [percentile(bootstrap, 2.5), percentile(bootstrap, 97.5)],
        "r_squared": r2,
        "repetitions_per_case": args.repetitions,
        "warmups_per_case": args.warmups,
        "seed": args.seed,
        "raw_observations": len(rows),
        "file_sizes_bytes": list(DEFAULT_SIZES),
        "fragment_sizes_bytes": list(DEFAULT_FRAGMENTS),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "timer": "time.perf_counter_ns",
        },
    }
    (args.output_dir / "mu_fit.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

