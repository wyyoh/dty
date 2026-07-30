"""Ablation experiment for ACFE component cooperation."""

from __future__ import annotations

from config.default_config import EXPERIMENT_CONFIG
from src.baselines import run_ablation_comparison
from src.plotting import plot_bar_chart
from src.utils import FIGURE_RESULTS_DIR, RESULTS_DIR, ensure_results_directories


def run_experiment():
    """Compare ACFE with Only-Compression, Only-Fragmentation, and Only-Encryption."""

    ensure_results_directories()
    network_config = EXPERIMENT_CONFIG["network"]
    dataframe = run_ablation_comparison(
        file_size=EXPERIMENT_CONFIG["experiment"]["default_file_size_bytes"],
        bandwidth=network_config["bandwidth_MBps"],
        rtt=network_config["rtt_ms"],
        loss_rate=network_config["loss_rate"],
        security_req=EXPERIMENT_CONFIG["security"]["minimum_security_level"],
    )

    csv_path = RESULTS_DIR / "ablation_results.csv"
    figure_path = FIGURE_RESULTS_DIR / "ablation_transmission_time.png"
    dataframe.to_csv(csv_path, index=False, encoding="utf-8")
    plot_bar_chart(
        records=dataframe.to_dict("records"),
        category_key="scheme_name",
        value_key="total_time",
        output_path=figure_path,
        title="Ablation Study",
        x_label="Scheme",
        y_label="Transmission Time (s)",
    )
    return dataframe


if __name__ == "__main__":
    result_dataframe = run_experiment()
    print(result_dataframe)
