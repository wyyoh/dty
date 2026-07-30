"""Application-layer delay/loss emulator for localhost tests.

The preferred way to emulate weak networks on Linux is still ``tc netem``.
This module is a portable fallback for Windows/macOS or restricted environments:
it delays outgoing fragment sends and randomly drops them before they reach the
socket layer. The sender then retransmits after timeout.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass


@dataclass
class ApplicationNetworkEmulator:
    """Portable application-layer weak-network emulator."""

    delay_ms: float = 0.0
    loss_rate: float = 0.0
    seed: int = 42

    def __post_init__(self) -> None:
        if self.delay_ms < 0:
            raise ValueError("delay_ms must be non-negative.")
        if not 0 <= self.loss_rate < 1:
            raise ValueError("loss_rate must be in [0, 1).")
        self._rng = random.Random(self.seed)

    def wait(self) -> None:
        """Apply configured one-way application-layer delay."""

        if self.delay_ms > 0:
            time.sleep(self.delay_ms / 1000)

    def should_drop(self) -> bool:
        """Return True when the current outgoing message should be dropped."""

        return self._rng.random() < self.loss_rate
