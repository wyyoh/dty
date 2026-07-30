"""Compression model used by ACFE and baseline methods.

The model follows the paper experiment setting with four discrete compression
levels. It is a deterministic simulation model rather than a real codec: each
level has a fixed compression ratio, a fixed startup cost, and a fixed CPU cost
per MB. The startup term is important for small-file experiments, where codec
initialization and dictionary setup can dominate the byte-proportional cost.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


BYTES_PER_MB = 1024 * 1024


@dataclass(frozen=True)
class CompressionProfile:
    """Static parameters for one compression level.

    Attributes:
        level: Compression level identifier.
        name: Human-readable description used in experiment logs.
        compression_ratio: Compressed size divided by original size.
        compression_cost_per_MB: Compression time cost in seconds per MB.
        startup_cost_seconds: Fixed compression startup cost in seconds.
    """

    level: int
    name: str
    compression_ratio: float
    compression_cost_per_MB: float
    startup_cost_seconds: float


@dataclass(frozen=True)
class CompressionResult:
    """Estimated output of applying one compression level.

    Attributes:
        level: Compression level used for this estimate.
        original_size_bytes: Input file size in bytes.
        compressed_size_bytes: Simulated compressed size in bytes.
        compression_ratio: Compressed size divided by original size.
        compression_time_seconds: Simulated compression time in seconds.
    """

    level: int
    original_size_bytes: int
    compressed_size_bytes: int
    compression_ratio: float
    compression_time_seconds: float

    @property
    def compression_time(self) -> float:
        """Return compression time in seconds using the paper's shorter name."""

        return self.compression_time_seconds


class CompressionModel:
    """Simulate compression size reduction and processing time.

    Supported levels:
        0: no compression, ratio 1.00, cost 0 s/MB.
        1: lightweight compression, ratio 0.85, cost 0.002 s/MB plus startup.
        2: medium compression, ratio 0.65, cost 0.006 s/MB plus startup.
        3: strong compression, ratio 0.45, cost 0.015 s/MB plus startup.
    """

    DEFAULT_PROFILES = {
        0: CompressionProfile(0, "none", 1.00, 0.000, 0.0000),
        1: CompressionProfile(1, "lightweight", 0.85, 0.002, 0.0002),
        2: CompressionProfile(2, "medium", 0.65, 0.006, 0.0020),
        3: CompressionProfile(3, "strong", 0.45, 0.015, 0.0080),
    }

    def __init__(self, profiles: dict[int, CompressionProfile] | None = None) -> None:
        """Initialize the compression model.

        Args:
            profiles: Optional custom level-to-profile mapping for calibrated
                experiments. When omitted, the paper's default simulation
                parameters are used.
        """

        self.profiles = profiles or self.DEFAULT_PROFILES

    @classmethod
    def from_corpus_calibration(
        cls, calibration_path: str | Path, file_type: str
    ) -> "CompressionModel":
        """Load one measured file-type profile from the corpus calibration."""

        calibration_path = Path(calibration_path)
        payload = json.loads(calibration_path.read_text(encoding="utf-8"))
        try:
            levels = payload["profiles"][file_type]["levels"]
        except KeyError as exc:
            available = ", ".join(sorted(payload.get("profiles", {})))
            raise ValueError(
                f"Unknown compression file_type {file_type!r}; available: {available}"
            ) from exc
        profiles: dict[int, CompressionProfile] = {}
        for level in range(4):
            row = levels[str(level)]
            profiles[level] = CompressionProfile(
                level=level,
                name=f"zlib-{file_type}-level-{level}",
                compression_ratio=float(row["compression_ratio"]),
                compression_cost_per_MB=float(row["compression_cost_per_MiB"]),
                startup_cost_seconds=0.0,
            )
        return cls(profiles)

    def get_profile(self, level: int) -> CompressionProfile:
        """Return the profile for a supported compression level.

        Args:
            level: Compression level identifier.

        Returns:
            CompressionProfile for the requested level.

        Raises:
            ValueError: If the level is not configured.
        """

        try:
            return self.profiles[level]
        except KeyError as exc:
            supported_levels = ", ".join(str(item) for item in sorted(self.profiles))
            raise ValueError(f"Unsupported compression level: {level}. Supported: {supported_levels}") from exc

    def estimate(self, original_size_bytes: int, level: int) -> CompressionResult:
        """Estimate compressed size and compression time for one level.

        Args:
            original_size_bytes: Original file size in bytes.
            level: Compression level in {0, 1, 2, 3}.

        Returns:
            CompressionResult containing ratio, compressed size, and time.
        """

        if original_size_bytes <= 0:
            raise ValueError("original_size_bytes must be positive.")

        profile = self.get_profile(level)
        original_size_MB = original_size_bytes / BYTES_PER_MB
        compressed_size_bytes = max(1, int(original_size_bytes * profile.compression_ratio))
        compression_time_seconds = (
            profile.startup_cost_seconds
            + original_size_MB * profile.compression_cost_per_MB
        )

        return CompressionResult(
            level=level,
            original_size_bytes=original_size_bytes,
            compressed_size_bytes=compressed_size_bytes,
            compression_ratio=profile.compression_ratio,
            compression_time_seconds=compression_time_seconds,
        )
