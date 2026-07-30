"""Demo for the ACFE cooperative optimizer."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.environment import NetworkEnvironment
from src.fragmentation import MB
from src.optimizer import ACFEOptimizer


def main() -> None:
    """Run ACFE on the paper's representative 100 MB weak-network scenario."""

    file_size_bytes = 100 * MB
    environment = NetworkEnvironment(
        bandwidth_MBps=10.0,
        rtt_ms=50.0,
        loss_rate=0.02,
    )
    security_req = 2

    result = ACFEOptimizer().optimize(
        file_size_bytes=file_size_bytes,
        environment=environment,
        security_req=security_req,
        verbose=True,
    )

    print("")
    print(f"Candidate strategy count: {result.candidate_count}")
    print(f"Feasible strategy count: {result.feasible_count}")


if __name__ == "__main__":
    main()
