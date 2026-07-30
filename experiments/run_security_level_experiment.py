"""Experiment 6: security level vs transmission time."""

from __future__ import annotations

from experiments.common import DEFAULT_SCHEMES, records_to_dataframe, run_scheme_set
from src.fragmentation import MB
from src.utils import RESULTS_DIR, ensure_results_directories


def run_experiment():
    """Run the security-level sweep and save results/security_level_experiment.csv."""

    ensure_results_directories()
    records: list[dict[str, object]] = []
    for security_req in [1, 2, 3]:
        records.extend(
            run_scheme_set(
                file_size=100 * MB,
                bandwidth=10.0,
                rtt=50.0,
                loss_rate=0.02,
                security_req=security_req,
                schemes=DEFAULT_SCHEMES,
                extra_fields={"x_value": security_req, "x_name": "security_req"},
            )
        )

    dataframe = records_to_dataframe(records)
    dataframe.to_csv(RESULTS_DIR / "security_level_experiment.csv", index=False, encoding="utf-8")
    return dataframe


if __name__ == "__main__":
    print(run_experiment())
