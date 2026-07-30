"""Experiment 4: large file size vs throughput."""

from __future__ import annotations

from config.default_config import EXPERIMENT_CONFIG
from experiments.common import (
    DEFAULT_SCHEMES,
    records_to_dataframe,
    run_scheme_set,
    run_zero_payload_scheme_set,
)
from src.fragmentation import MB
from src.utils import RESULTS_DIR, ensure_results_directories


def run_experiment():
    """Run the large-file throughput sweep and save results/throughput_experiment.csv."""

    ensure_results_directories()
    records: list[dict[str, object]] = []
    for file_size in EXPERIMENT_CONFIG["large_file_sizes_bytes"]:
        if file_size == 0:
            records.extend(
                run_zero_payload_scheme_set(
                    bandwidth=10.0,
                    rtt=50.0,
                    loss_rate=0.02,
                    security_req=2,
                    schemes=DEFAULT_SCHEMES,
                    extra_fields={"x_value": 0.0, "x_name": "file_size_mb"},
                )
            )
        else:
            records.extend(
                run_scheme_set(
                    file_size=file_size,
                    bandwidth=10.0,
                    rtt=50.0,
                    loss_rate=0.02,
                    security_req=2,
                    schemes=DEFAULT_SCHEMES,
                    extra_fields={"x_value": file_size / MB, "x_name": "file_size_mb"},
                )
            )

    dataframe = records_to_dataframe(records)
    dataframe.to_csv(RESULTS_DIR / "throughput_experiment.csv", index=False, encoding="utf-8")
    return dataframe


if __name__ == "__main__":
    print(run_experiment())
