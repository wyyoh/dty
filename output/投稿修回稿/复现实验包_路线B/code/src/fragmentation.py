"""Fragmentation model for compressed payloads.

The fragmentation model is intentionally separated from RTT cost. This module
only calculates how many fragments are produced and how much metadata overhead
is introduced. RTT-related waiting time is handled by ``transmission.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


KB = 1024
MB = 1024 * KB


SUPPORTED_FRAGMENT_SIZES_BYTES = (
    4 * KB,
    16 * KB,
    64 * KB,
    256 * KB,
    1 * MB,
    4 * MB,
)


@dataclass(frozen=True)
class FragmentationResult:
    """Fragmentation statistics for one compressed payload.

    Attributes:
        payload_size_bytes: Size before fragmentation, typically compressed data.
        fragment_size_bytes: Target fragment size in bytes.
        fragment_count: Number of fragments after ceiling division.
        fragmentation_overhead_bytes: Metadata overhead introduced by fragments.
        fragmentation_time_seconds: Simulated local fragmentation time.
        total_transmitted_size_bytes: Payload plus fragmentation metadata.
    """

    payload_size_bytes: int
    fragment_size_bytes: int
    fragment_count: int
    fragmentation_overhead_bytes: int
    fragmentation_time_seconds: float
    total_transmitted_size_bytes: int

    @property
    def header_overhead_bytes(self) -> int:
        """Return metadata overhead using the previous framework field name."""

        return self.fragmentation_overhead_bytes

    @property
    def fragmentation_overhead(self) -> int:
        """Return metadata overhead using the paper's shorter name."""

        return self.fragmentation_overhead_bytes


class FragmentationModel:
    """Calculate fragment count and metadata overhead for supported sizes."""

    def __init__(
        self,
        metadata_cost_bytes: int = 32,
        fragmentation_cost_per_fragment_seconds: float = 0.00001,
        supported_fragment_sizes_bytes: tuple[int, ...] = SUPPORTED_FRAGMENT_SIZES_BYTES,
    ) -> None:
        """Initialize the fragmentation model.

        Args:
            metadata_cost_bytes: Metadata overhead charged to each fragment.
            fragmentation_cost_per_fragment_seconds: Simulated local processing
                cost for producing one fragment.
            supported_fragment_sizes_bytes: Candidate fragment sizes allowed in
                the paper experiment.
        """

        if metadata_cost_bytes < 0:
            raise ValueError("metadata_cost_bytes must be non-negative.")
        if fragmentation_cost_per_fragment_seconds < 0:
            raise ValueError("fragmentation_cost_per_fragment_seconds must be non-negative.")
        self.metadata_cost_bytes = metadata_cost_bytes
        self.fragmentation_cost_per_fragment_seconds = fragmentation_cost_per_fragment_seconds
        self.supported_fragment_sizes_bytes = supported_fragment_sizes_bytes

    def estimate(self, payload_size_bytes: int, fragment_size_bytes: int) -> FragmentationResult:
        """Estimate fragment count and metadata overhead.

        Args:
            payload_size_bytes: Compressed payload size in bytes.
            fragment_size_bytes: Fragment size in bytes. By default this must
                be one of 4 KB, 16 KB, 64 KB, 256 KB, 1 MB, or 4 MB.

        Returns:
            FragmentationResult with count, overhead, and total bytes.
        """

        if payload_size_bytes <= 0:
            raise ValueError("payload_size_bytes must be positive.")
        if fragment_size_bytes <= 0:
            raise ValueError("fragment_size_bytes must be positive.")
        if fragment_size_bytes not in self.supported_fragment_sizes_bytes:
            supported = ", ".join(str(size) for size in self.supported_fragment_sizes_bytes)
            raise ValueError(f"Unsupported fragment_size_bytes: {fragment_size_bytes}. Supported: {supported}")

        fragment_count = math.ceil(payload_size_bytes / fragment_size_bytes)
        fragmentation_overhead_bytes = fragment_count * self.metadata_cost_bytes
        fragmentation_time_seconds = fragment_count * self.fragmentation_cost_per_fragment_seconds
        total_transmitted_size_bytes = payload_size_bytes + fragmentation_overhead_bytes

        return FragmentationResult(
            payload_size_bytes=payload_size_bytes,
            fragment_size_bytes=fragment_size_bytes,
            fragment_count=fragment_count,
            fragmentation_overhead_bytes=fragmentation_overhead_bytes,
            fragmentation_time_seconds=fragmentation_time_seconds,
            total_transmitted_size_bytes=total_transmitted_size_bytes,
        )
