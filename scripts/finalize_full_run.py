#!/usr/bin/env python3
"""Mechanically finalize an already completed Linux full-matrix run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from sacf_rl.experiments.full_run_finalize import finalize_full_run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Completed full-matrix output directory to finalize in place.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    result = finalize_full_run(args.output)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
