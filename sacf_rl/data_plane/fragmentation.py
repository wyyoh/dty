"""Deterministic logical fragmentation and strict reassembly."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from sacf_rl.common.config import ALLOWED_FRAGMENT_SIZES


@dataclass(frozen=True, slots=True)
class FragmentChunk:
    """One logical fragment before application protection."""

    sequence: int
    count: int
    payload: bytes


def fragment_bytes(data: bytes, fragment_size: int) -> tuple[FragmentChunk, ...]:
    """Split bytes; an empty payload is represented by one empty fragment."""

    if fragment_size not in ALLOWED_FRAGMENT_SIZES:
        raise ValueError(f"unsupported fragment_size: {fragment_size}")
    count = max(1, (len(data) + fragment_size - 1) // fragment_size)
    return tuple(
        FragmentChunk(index, count, data[index * fragment_size : (index + 1) * fragment_size])
        for index in range(count)
    )


def reassemble_fragments(chunks: Iterable[FragmentChunk], expected_count: int) -> bytes:
    """Reject missing, duplicate, inconsistent, or out-of-range fragments."""

    if expected_count < 1:
        raise ValueError("expected_count must be >= 1")
    by_sequence: dict[int, bytes] = {}
    for chunk in chunks:
        if chunk.count != expected_count:
            raise ValueError("fragment count mismatch")
        if not 0 <= chunk.sequence < expected_count:
            raise ValueError("fragment sequence out of range")
        if chunk.sequence in by_sequence:
            raise ValueError("duplicate fragment sequence")
        by_sequence[chunk.sequence] = chunk.payload
    missing = [index for index in range(expected_count) if index not in by_sequence]
    if missing:
        raise ValueError(f"missing fragment sequences: {missing[:8]}")
    return b"".join(by_sequence[index] for index in range(expected_count))

