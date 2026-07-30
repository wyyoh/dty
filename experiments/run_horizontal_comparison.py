"""Horizontal comparison experiment for ACFE and transport baselines."""

from __future__ import annotations

from config.default_config import EXPERIMENT_CONFIG
from src.baselines import run_horizontal_comparison
from src.utils import RESULTS_DIR, ensure_results_directories


def run_experiment():
    """Run FCST, TTT, QST, and ACFE under the default experiment condition."""

    ensure_results_directories()
    network_config = EXPERIMENT_CONFIG["network"]
    dataframe = run_horizontal_comparison(
        file_size=EXPERIMENT_CONFIG["experiment"]["default_file_size_bytes"],
        bandwidth=network_config["bandwidth_MBps"],
        rtt=network_config["rtt_ms"],
        loss_rate=network_config["loss_rate"],
        security_req=EXPERIMENT_CONFIG["security"]["minimum_security_level"],
    )
    csv_path = RESULTS_DIR / "horizontal_comparison_results.csv"
    dataframe.to_csv(csv_path, index=False, encoding="utf-8")
    return dataframe


if __name__ == "__main__":
    result_dataframe = run_experiment()
    print(result_dataframe)
