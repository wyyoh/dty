"""Experiment 5: RTT vs transmission time."""

from __future__ import annotations

from experiments.common import DEFAULT_SCHEMES, records_to_dataframe, run_scheme_set
from src.fragmentation import MB
from src.utils import RESULTS_DIR, ensure_results_directories


def run_experiment():
    """Run the RTT sweep and save results/rtt_experiment.csv."""

    ensure_results_directories()
    records: list[dict[str, object]] = []
    for rtt in [10.0, 30.0, 50.0, 100.0, 200.0, 300.0]:
        records.extend(
            run_scheme_set(
                file_size=100 * MB,
                bandwidth=10.0,
                rtt=rtt,
                loss_rate=0.02,
                security_req=2,
                schemes=DEFAULT_SCHEMES,
                extra_fields={"x_value": rtt, "x_name": "rtt_ms"},
            )
        )

    dataframe = records_to_dataframe(records)
    dataframe.to_csv(RESULTS_DIR / "rtt_experiment.csv", index=False, encoding="utf-8")
    return dataframe


if __name__ == "__main__":
    print(run_experiment())
