"""Measure real zlib compression ratios and costs on heterogeneous local files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import time
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LEVELS = {0: None, 1: 1, 2: 6, 3: 9}
DEFAULT_INPUTS = (
    ("text", ROOT / "README.md"),
    ("source", ROOT / "paper" / "main.tex"),
    ("synthetic_binary", ROOT / "data" / "real_network_test" / "test_1MB.bin"),
    ("office", ROOT / "output" / "投稿修回稿" / "弱网环境下的压缩-分片-加密协同优化方法_完全落实修回稿.docx"),
    ("pdf", ROOT / "paper" / "build" / "main.pdf"),
    ("image", ROOT / "work" / "complete_revision_figures" / "workflow.png"),
    ("trace", ROOT / "results" / "real_protocol" / "network" / "qlog" / "representative_quic_deff4" / "e9f019d580bb5333.qlog"),
    ("tabular", ROOT / "results" / "route_b" / "experiments_protocol_final" / "candidate_traces.csv"),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "compression_corpus_calibration",
    )
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260712)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    for file_type, path in DEFAULT_INPUTS:
        if not path.exists():
            raise FileNotFoundError(path)
        data = path.read_bytes()
        cases.append((file_type, path, data, hashlib.sha256(data).hexdigest()))

    rows: list[dict[str, Any]] = []
    rng = random.Random(args.seed)
    for repetition in range(-args.warmups, args.repetitions):
        schedule = [
            (file_type, path, data, digest, level, zlib_level)
            for file_type, path, data, digest in cases
            for level, zlib_level in LEVELS.items()
        ]
        rng.shuffle(schedule)
        for file_type, path, data, digest, level, zlib_level in schedule:
            start = time.perf_counter_ns()
            compressed = data if zlib_level is None else zlib.compress(data, zlib_level)
            elapsed = time.perf_counter_ns() - start if zlib_level is not None else 0
            if repetition >= 0:
                rows.append(
                    {
                        "file_type": file_type,
                        "file_name": path.name,
                        "file_sha256": digest,
                        "original_size_bytes": len(data),
                        "compression_level": level,
                        "zlib_level": "none" if zlib_level is None else zlib_level,
                        "repetition": repetition,
                        "compressed_size_bytes": len(compressed),
                        "compression_ratio": len(compressed) / len(data),
                        "compression_seconds": elapsed / 1e9,
                        "compression_seconds_per_MiB": (
                            elapsed / 1e9 / (len(data) / (1024 * 1024))
                        ),
                    }
                )

    write_csv(args.output_dir / "compression_corpus_raw.csv", rows)
    summary: list[dict[str, Any]] = []
    for file_type, path, _, _ in cases:
        for level in LEVELS:
            group = [
                row for row in rows
                if row["file_type"] == file_type
                and row["file_name"] == path.name
                and row["compression_level"] == level
            ]
            summary.append(
                {
                    "file_type": file_type,
                    "file_name": path.name,
                    "original_size_bytes": group[0]["original_size_bytes"],
                    "compression_level": level,
                    "n": len(group),
                    "compression_ratio": statistics.median(
                        float(row["compression_ratio"]) for row in group
                    ),
                    "compression_seconds_median": statistics.median(
                        float(row["compression_seconds"]) for row in group
                    ),
                    "compression_seconds_per_MiB_median": statistics.median(
                        float(row["compression_seconds_per_MiB"]) for row in group
                    ),
                    "compression_seconds_stdev": statistics.stdev(
                        float(row["compression_seconds"]) for row in group
                    ) if len(group) > 1 else 0.0,
                }
            )
    write_csv(args.output_dir / "compression_corpus_summary.csv", summary)

    profiles: dict[str, dict[str, Any]] = {}
    for file_type, path, _, _ in cases:
        profiles[file_type] = {
            "file_name": path.name,
            "levels": {
                str(level): {
                    "compression_ratio": next(
                        row["compression_ratio"] for row in summary
                        if row["file_type"] == file_type and row["compression_level"] == level
                    ),
                    "compression_cost_per_MiB": next(
                        row["compression_seconds_per_MiB_median"] for row in summary
                        if row["file_type"] == file_type and row["compression_level"] == level
                    ),
                }
                for level in LEVELS
            },
        }
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "repetitions": args.repetitions,
        "warmups": args.warmups,
        "raw_observations": len(rows),
        "profiles": profiles,
        "code_sha256": sha256(Path(__file__).resolve()),
    }
    (args.output_dir / "compression_profiles.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"raw_observations": len(rows), "files": len(cases)}, indent=2))


if __name__ == "__main__":
    main()
