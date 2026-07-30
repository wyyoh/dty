"""Shared utilities for experiment execution and result persistence."""

from __future__ import annotations

import csv
import random
from pathlib import Path
from typing import Iterable

from config.default_config import EXPERIMENT_CONFIG


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
CSV_RESULTS_DIR = RESULTS_DIR / "csv"
FIGURE_RESULTS_DIR = RESULTS_DIR / "figures"


def get_default_config() -> dict:
    """Return the default experiment configuration dictionary."""

    return EXPERIMENT_CONFIG


def set_random_seed(seed: int) -> None:
    """Set all random seeds used by the lightweight simulation code."""

    random.seed(seed)


def ensure_results_directories() -> None:
    """Create result directories used by all experiment scripts."""

    CSV_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def save_records_to_csv(records: Iterable[dict], output_path: str | Path) -> None:
    """Save flat dictionaries to CSV with stable column order."""

    records = list(records)
    if not records:
        raise ValueError("Cannot save an empty record list.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames: list[str] = []
    for record in records:
        for key in record:
            if key not in fieldnames:
                fieldnames.append(key)

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def bytes_to_megabytes(size_bytes: int) -> float:
    """Convert bytes to MiB for readable experiment tables and plots."""

    return size_bytes / (1024 * 1024)

