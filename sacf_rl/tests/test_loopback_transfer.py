from __future__ import annotations

import os
from pathlib import Path

import pytest

from sacf_rl.common.hashing import sha256_file
from sacf_rl.data_plane.models import ApplicationCryptoProfile, BlockConfig
from sacf_rl.data_plane.pipeline import LoopbackTransferEngine


LEVELS = {0: 0, 1: 1, 2: 6, 3: 15}
FRAGMENT_SIZES = (4096, 16384, 65536, 262144, 1048576, 4194304)


@pytest.mark.parametrize("fragment_size", FRAGMENT_SIZES)
def test_loopback_supports_all_fragment_sizes(tmp_path: Path, fragment_size: int) -> None:
    source = tmp_path / f"source-{fragment_size}.bin"
    destination = tmp_path / f"destination-{fragment_size}.bin"
    source.write_bytes(os.urandom(1024 * 1024 + 17))
    engine = LoopbackTransferEngine(superblock_size=1048576, compression_levels=LEVELS)
    config = BlockConfig(0, fragment_size, ApplicationCryptoProfile.AES_256_GCM, 1)
    report = engine.transfer(
        source,
        destination,
        decision=lambda _block, _data: config,
        file_key=b"e" * 32,
        file_id=f"loopback-{fragment_size:07d}",
    )
    assert report.result.completed
    assert report.result.blocks_completed == 2
    assert sha256_file(source) == sha256_file(destination)


def test_configuration_changes_only_at_block_boundaries(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    destination = tmp_path / "destination.bin"
    source.write_bytes((b"compress-me" * 200000) + os.urandom(1000))
    engine = LoopbackTransferEngine(superblock_size=1048576, compression_levels=LEVELS)

    def decide(block_id: int, _data: bytes) -> BlockConfig:
        return BlockConfig(
            compression_id=block_id % 4,
            fragment_size=FRAGMENT_SIZES[block_id % len(FRAGMENT_SIZES)],
            crypto_profile=ApplicationCryptoProfile.AES_256_GCM,
            config_version=block_id + 1,
        )

    report = engine.transfer(source, destination, decision=decide, file_key=b"f" * 32, file_id="dynamic-file-0001")
    assert report.result.completed
    assert [block.config_version for block in report.blocks] == list(range(1, len(report.blocks) + 1))
    assert sha256_file(source) == sha256_file(destination)


def test_empty_file_round_trip(tmp_path: Path) -> None:
    source = tmp_path / "empty.bin"
    destination = tmp_path / "received.bin"
    source.write_bytes(b"")
    report = LoopbackTransferEngine(superblock_size=1048576, compression_levels=LEVELS).transfer(
        source,
        destination,
        file_key=b"z" * 32,
        file_id="empty-file-00001",
    )
    assert report.result.completed
    assert report.result.blocks_completed == 0
    assert destination.read_bytes() == b""


def test_changed_configuration_requires_version_increment(tmp_path: Path) -> None:
    source = tmp_path / "two-blocks.bin"
    source.write_bytes(os.urandom(1048577))
    engine = LoopbackTransferEngine(superblock_size=1048576, compression_levels=LEVELS)

    def decide(block_id: int, _data: bytes) -> BlockConfig:
        return BlockConfig(block_id, 65536, ApplicationCryptoProfile.AES_256_GCM, 1)

    with pytest.raises(ValueError, match="higher config_version"):
        engine.transfer(source, tmp_path / "out.bin", decision=decide, file_key=b"z" * 32, file_id="bad-version-0001")

