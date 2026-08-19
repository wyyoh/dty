"""Byte-processing data plane for SACF-RL."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sacf_rl.data_plane.models import (
    ApplicationCryptoProfile,
    BlockConfig,
    TransportSecurityProfile,
)

if TYPE_CHECKING:
    from sacf_rl.data_plane.pipeline import LoopbackTransferEngine, LoopbackTransferReport

__all__ = [
    "ApplicationCryptoProfile",
    "BlockConfig",
    "LoopbackTransferEngine",
    "LoopbackTransferReport",
    "TransportSecurityProfile",
]


def __getattr__(name: str) -> object:
    """Load the pipeline lazily so the security package has no import-order cycle."""

    if name in {"LoopbackTransferEngine", "LoopbackTransferReport"}:
        from sacf_rl.data_plane.pipeline import LoopbackTransferEngine, LoopbackTransferReport

        return {
            "LoopbackTransferEngine": LoopbackTransferEngine,
            "LoopbackTransferReport": LoopbackTransferReport,
        }[name]
    raise AttributeError(name)
