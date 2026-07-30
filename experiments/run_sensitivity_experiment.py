"""Sensitivity experiments for key simulation assumptions."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.compression import CompressionModel
from src.environment import NetworkEnvironment
from src.fragmentation import MB
from src.baselines import run_fcst
from src.optimizer import ACFEOptimizer
from src.transmission import TransmissionModel
from src.utils import RESULTS_DIR, ensure_results_directories


def _candidate_to_record(parameter_name: str, parameter_value: float, optimizer: ACFEOptimizer) -> dict[str, object]:
    """Run ACFE under one sensitivity setting and return a flat record."""

    environment = NetworkEnvironment(
        bandwidth_MBps=10.0,
        rtt_ms=50.0,
        loss_rate=0.02,
    )
    result = optimizer.optimize(
        file_size_bytes=100 * MB,
        environment=environment,
        security_req=2,
    )
    best = result.best_strategy
    selected_strategy = {
        "compression_level": best.parameters.compression_level,
        "compression_ratio": best.compression.compression_ratio,
        "fragment_size": best.parameters.fragment_size_bytes,
        "fragment_count": best.fragmentation.fragment_count,
        "encryption_mode": best.parameters.encryption_mode,
        "security_level": best.encryption.security_level,
    }
    return {
        "parameter_name": parameter_name,
        "parameter_value": parameter_value,
        "total_time": best.total_time,
        "effective_throughput": best.throughput,
        "retransmission_overhead": best.retransmission_overhead,
        "selected_strategy": json.dumps(selected_strategy, ensure_ascii=False, sort_keys=True),
    }


def _build_compression_model_with_startup_scale(scale: float) -> CompressionModel:
    """Create a CompressionModel with scaled startup costs."""

    profiles = {
        level: replace(profile, startup_cost_seconds=profile.startup_cost_seconds * scale)
        for level, profile in CompressionModel.DEFAULT_PROFILES.items()
    }
    return CompressionModel(profiles=profiles)


def run_experiment() -> pd.DataFrame:
    """Run the requested 9 x 9 alpha/mu grid and save reproducible raw rows."""

    ensure_results_directories()
    records: list[dict[str, object]] = []

    environment = NetworkEnvironment(bandwidth_MBps=10.0, rtt_ms=50.0, loss_rate=0.02)
    for rtt_alpha in [round(0.02 + 0.01 * i, 2) for i in range(9)]:
        for recovery_ms in [1.0 + 0.5 * i for i in range(9)]:
            optimizer = ACFEOptimizer(transmission_model=TransmissionModel(
                rtt_alpha=rtt_alpha,
                recovery_cost_per_fragment_seconds=recovery_ms / 1000.0,
            ))
            result = optimizer.optimize(file_size_bytes=100 * MB, environment=environment, security_req=2)
            best = result.best_strategy
            fcst = run_fcst(100 * MB, 10.0, 50.0, 0.02, 2, optimizer=optimizer)
            records.append({
                "alpha": rtt_alpha, "mu_ms": recovery_ms,
                "acfe_total_time": best.total_time, "fcst_total_time": fcst["total_time"],
                "reduction_percent": (fcst["total_time"] - best.total_time) / fcst["total_time"] * 100.0,
                "compression_level": best.parameters.compression_level,
                "fragment_size": best.parameters.fragment_size_bytes,
                "fragment_count": best.fragmentation.fragment_count,
                "encryption_mode": best.parameters.encryption_mode,
                "candidate_count": result.candidate_count, "feasible_count": result.feasible_count,
            })

    dataframe = pd.DataFrame(records)
    dataframe.to_csv(RESULTS_DIR / "sensitivity_analysis.csv", index=False, encoding="utf-8")
    return dataframe


if __name__ == "__main__":
    print(run_experiment())
