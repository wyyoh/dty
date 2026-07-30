"""Experiment 3: small file size vs transmission time."""

from __future__ import annotations

from experiments.common import DEFAULT_SCHEMES, records_to_dataframe, run_scheme_set
from src.fragmentation import KB, MB
from src.utils import RESULTS_DIR, ensure_results_directories


def run_experiment():
    """Run the small-file sweep and save results/small_file_experiment.csv."""

    ensure_results_directories()
    records: list[dict[str, object]] = []
    for file_size in [1 * KB, 10 * KB, 100 * KB, 1 * MB]:
        records.extend(
            run_scheme_set(
                file_size=file_size,
                bandwidth=10.0,
                rtt=50.0,
                loss_rate=0.02,
                security_req=2,
                schemes=DEFAULT_SCHEMES,
                extra_fields={
                    "file_size_kb": file_size / KB,
                    "x_value": file_size / KB,
                    "x_name": "file_size_kb",
                },
            )
        )

    dataframe = records_to_dataframe(records)
    dataframe.to_csv(RESULTS_DIR / "small_file_experiment.csv", index=False, encoding="utf-8")
    return dataframe


if __name__ == "__main__":
    print(run_experiment())
