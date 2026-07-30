"""Independent zstd compression for each superblock."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Mapping

import zstandard


@dataclass(frozen=True, slots=True)
class CompressionResult:
    """Compressed bytes and measured local processing cost."""

    data: bytes
    original_size: int
    elapsed_s: float

    @property
    def ratio(self) -> float:
        return len(self.data) / max(self.original_size, 1)


class SuperBlockCompressor:
    """Map stable logical levels 0..3 to configurable zstd levels."""

    def __init__(self, level_map: Mapping[int, int]) -> None:
        normalized = {int(key): int(value) for key, value in level_map.items()}
        if set(normalized) != {0, 1, 2, 3} or normalized[0] != 0:
            raise ValueError("level_map must define logical levels 0..3 with level 0 disabled")
        self._levels = normalized

    def compress(self, data: bytes, logical_level: int) -> CompressionResult:
        """Compress one independent block; level 0 is an exact copy."""

        if logical_level not in self._levels:
            raise ValueError(f"unsupported logical compression level: {logical_level}")
        started = time.perf_counter()
        if logical_level == 0:
            output = bytes(data)
        else:
            output = zstandard.ZstdCompressor(level=self._levels[logical_level]).compress(data)
        return CompressionResult(output, len(data), time.perf_counter() - started)

    def decompress(self, data: bytes, logical_level: int, expected_size: int) -> CompressionResult:
        """Decompress one block with an explicit output limit."""

        if logical_level not in self._levels:
            raise ValueError(f"unsupported logical compression level: {logical_level}")
        if expected_size < 0:
            raise ValueError("expected_size must be non-negative")
        started = time.perf_counter()
        if logical_level == 0:
            output = bytes(data)
        else:
            output = zstandard.ZstdDecompressor().decompress(data, max_output_size=max(expected_size, 1))
        if len(output) != expected_size:
            raise ValueError(f"decompressed length mismatch: expected {expected_size}, got {len(output)}")
        return CompressionResult(output, len(data), time.perf_counter() - started)

