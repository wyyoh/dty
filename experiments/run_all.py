"""Run all configured experiments."""

from __future__ import annotations

from experiments import (
    run_ablation_experiment,
    run_file_size_experiment,
    run_horizontal_comparison,
    run_loss_experiment,
    run_rtt_experiment,
    run_security_level_experiment,
    run_sensitivity_experiment,
    run_small_file_experiment,
    run_strategy_analysis,
    run_throughput_experiment,
)
from src.utils import set_random_seed
from config.default_config import EXPERIMENT_CONFIG


def run_all() -> dict[str, object]:
    """Execute all experiment scripts and return their DataFrame-like results."""

    set_random_seed(EXPERIMENT_CONFIG["experiment"]["random_seed"])
    return {
        "loss": run_loss_experiment.run_experiment(),
        "file_size": run_file_size_experiment.run_experiment(),
        "small_file": run_small_file_experiment.run_experiment(),
        "throughput": run_throughput_experiment.run_experiment(),
        "rtt": run_rtt_experiment.run_experiment(),
        "security_level": run_security_level_experiment.run_experiment(),
        "ablation": run_ablation_experiment.run_experiment(),
        "horizontal_comparison": run_horizontal_comparison.run_experiment(),
        "strategy_analysis": run_strategy_analysis.run_experiment(),
        "sensitivity": run_sensitivity_experiment.run_experiment(),
    }


if __name__ == "__main__":
    all_results = run_all()
    for experiment_name, records in all_results.items():
        print(f"{experiment_name}: {len(records)} records")
