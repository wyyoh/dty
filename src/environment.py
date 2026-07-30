"""Network environment model for weak-network experiments.

The paper models a network condition with three core variables:

* B: bottleneck bandwidth in MB/s.
* RTT: round-trip time in ms.
* p: packet loss rate, represented as a probability in [0, 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable


def megabytes_per_second_to_bytes_per_second(bandwidth_MBps: float) -> float:
    """Convert bandwidth from MB/s to bytes/s using binary MB units.

    Args:
        bandwidth_MBps: Bandwidth in megabytes per second.

    Returns:
        Equivalent bandwidth in bytes per second.
    """

    if bandwidth_MBps <= 0:
        raise ValueError("bandwidth_MBps must be positive.")
    return bandwidth_MBps * 1024 * 1024


def milliseconds_to_seconds(rtt_ms: float) -> float:
    """Convert a time interval from milliseconds to seconds.

    Args:
        rtt_ms: Time interval in milliseconds.

    Returns:
        Equivalent time interval in seconds.
    """

    if rtt_ms < 0:
        raise ValueError("rtt_ms must be non-negative.")
    return rtt_ms / 1000


@dataclass(frozen=True)
class NetworkEnvironment:
    """Describe one weak-network condition for an experiment run.

    Attributes:
        bandwidth_MBps: Bottleneck bandwidth B in MB/s.
        rtt_ms: Round-trip time in milliseconds.
        loss_rate: Packet loss probability p in [0, 1).
    """

    bandwidth_MBps: float
    rtt_ms: float
    loss_rate: float

    def __post_init__(self) -> None:
        """Validate network parameters after dataclass initialization."""

        if self.bandwidth_MBps <= 0:
            raise ValueError("bandwidth_MBps must be positive.")
        if self.rtt_ms < 0:
            raise ValueError("rtt_ms must be non-negative.")
        if not 0 <= self.loss_rate < 1:
            raise ValueError("loss_rate must be in [0, 1).")

    @property
    def bandwidth_bytes_per_second(self) -> float:
        """Return bottleneck bandwidth in bytes per second."""

        return megabytes_per_second_to_bytes_per_second(self.bandwidth_MBps)

    @property
    def rtt_seconds(self) -> float:
        """Return round-trip time in seconds."""

        return milliseconds_to_seconds(self.rtt_ms)

    def with_updates(
        self,
        *,
        bandwidth_MBps: float | None = None,
        rtt_ms: float | None = None,
        loss_rate: float | None = None,
    ) -> "NetworkEnvironment":
        """Create a modified copy for one-dimensional parameter sweeps.

        Args:
            bandwidth_MBps: Optional replacement bandwidth in MB/s.
            rtt_ms: Optional replacement RTT in milliseconds.
            loss_rate: Optional replacement packet loss probability.

        Returns:
            A new NetworkEnvironment with updated values.
        """

        return NetworkEnvironment(
            bandwidth_MBps=self.bandwidth_MBps if bandwidth_MBps is None else bandwidth_MBps,
            rtt_ms=self.rtt_ms if rtt_ms is None else rtt_ms,
            loss_rate=self.loss_rate if loss_rate is None else loss_rate,
        )

    def to_dict(self) -> dict[str, float]:
        """Return a flat dictionary representation for CSV records."""

        return {
            "bandwidth_MBps": self.bandwidth_MBps,
            "rtt_ms": self.rtt_ms,
            "loss_rate": self.loss_rate,
        }


def create_environment_from_config(config: dict) -> NetworkEnvironment:
    """Build the default NetworkEnvironment from a configuration dictionary.

    Args:
        config: Experiment configuration containing a ``network`` section with
            ``bandwidth_MBps``, ``rtt_ms``, and ``loss_rate`` keys.

    Returns:
        NetworkEnvironment initialized from the default network settings.
    """

    network_config = config["network"]
    return NetworkEnvironment(
        bandwidth_MBps=float(network_config["bandwidth_MBps"]),
        rtt_ms=float(network_config["rtt_ms"]),
        loss_rate=float(network_config["loss_rate"]),
    )


def generate_environment_grid(
    *,
    bandwidth_values_MBps: Iterable[float],
    rtt_values_ms: Iterable[float],
    loss_rate_values: Iterable[float],
) -> list[NetworkEnvironment]:
    """Generate all bandwidth-RTT-loss combinations for experiment sweeps.

    Args:
        bandwidth_values_MBps: Candidate bandwidth values in MB/s.
        rtt_values_ms: Candidate RTT values in milliseconds.
        loss_rate_values: Candidate packet loss probabilities.

    Returns:
        A list of NetworkEnvironment instances in deterministic nested-loop
        order: bandwidth first, then RTT, then loss rate.
    """

    return [
        NetworkEnvironment(
            bandwidth_MBps=float(bandwidth_MBps),
            rtt_ms=float(rtt_ms),
            loss_rate=float(loss_rate),
        )
        for bandwidth_MBps, rtt_ms, loss_rate in product(
            bandwidth_values_MBps,
            rtt_values_ms,
            loss_rate_values,
        )
    ]


def generate_environment_grid_from_config(config: dict) -> list[NetworkEnvironment]:
    """Generate the full network parameter grid defined by config/default_config.py.

    Args:
        config: Experiment configuration containing ``network_sweeps``.

    Returns:
        Full Cartesian product of configured bandwidth, RTT, and loss-rate values.
    """

    network_sweeps = config["network_sweeps"]
    return generate_environment_grid(
        bandwidth_values_MBps=network_sweeps["bandwidth_MBps"],
        rtt_values_ms=network_sweeps["rtt_ms"],
        loss_rate_values=network_sweeps["loss_rates"],
    )
