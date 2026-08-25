#!/usr/bin/env python3
"""Run the formal SACF application-crypto throughput calibration."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from sacf_rl.experiments.crypto_benchmark import (
    CryptoBenchmarkConfig,
    run_crypto_benchmark,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New, non-existing output directory for one immutable benchmark run.",
    )
    parser.add_argument(
        "--repository-root",
        type=Path,
        help=(
            "Clean Git checkout containing the executing SACF source; defaults "
            "to the checkout inferred from the installed module."
        ),
    )
    parser.add_argument("--input-bytes", type=int, default=1024 * 1024)
    parser.add_argument("--warmup-iterations", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=10)
    parser.add_argument("--aad-bytes", type=int, default=64)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    evidence = run_crypto_benchmark(
        args.output,
        repository_root=args.repository_root,
        config=CryptoBenchmarkConfig(
            input_bytes=args.input_bytes,
            warmup_iterations=args.warmup_iterations,
            repetitions=args.repetitions,
            aad_bytes=args.aad_bytes,
        ),
    )
    print(json.dumps({
        "status": "complete",
        "output": str(args.output.resolve()),
        "benchmark_hash": evidence["benchmark_hash"],
        "raw_rows": evidence["raw_rows"],
        "summary_rows": evidence["summary_rows"],
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
