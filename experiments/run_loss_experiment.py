"""Experiment 1: packet loss rate vs transmission time."""

from __future__ import annotations

from config.default_config import EXPERIMENT_CONFIG
from experiments.common import DEFAULT_SCHEMES, records_to_dataframe, run_scheme_set
from src.fragmentation import MB
from src.utils import RESULTS_DIR, ensure_results_directories


def run_experiment():
    """Run the loss-rate sweep and save results/loss_experiment.csv."""

    ensure_results_directories()
    records: list[dict[str, object]] = []
    for loss_rate in EXPERIMENT_CONFIG["network_sweeps"]["loss_rates"]:
        records.extend(
            run_scheme_set(
                file_size=100 * MB,
                bandwidth=10.0,
                rtt=50.0,
                loss_rate=loss_rate,
                security_req=2,
                schemes=DEFAULT_SCHEMES,
                extra_fields={"x_value": loss_rate, "x_name": "loss_rate"},
            )
        )

    dataframe = records_to_dataframe(records)
    dataframe.to_csv(RESULTS_DIR / "loss_experiment.csv", index=False, encoding="utf-8")
    return dataframe


if __name__ == "__main__":
    print(run_experiment())
