"""Smoke test for network configuration and environment-grid generation."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_config import EXPERIMENT_CONFIG
from src.environment import create_environment_from_config, generate_environment_grid_from_config


def main() -> None:
    """Print the default network environment and full grid size."""

    default_environment = create_environment_from_config(EXPERIMENT_CONFIG)
    environment_grid = generate_environment_grid_from_config(EXPERIMENT_CONFIG)

    print("Default network environment:")
    print(f"  bandwidth_MBps: {default_environment.bandwidth_MBps}")
    print(f"  bandwidth_bytes_per_second: {default_environment.bandwidth_bytes_per_second:.2f}")
    print(f"  rtt_ms: {default_environment.rtt_ms}")
    print(f"  rtt_seconds: {default_environment.rtt_seconds:.3f}")
    print(f"  loss_rate: {default_environment.loss_rate:.2%}")
    print(f"Environment grid count: {len(environment_grid)}")


if __name__ == "__main__":
    main()
