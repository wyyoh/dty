from __future__ import annotations

import os

import pytest

from sacf_rl.data_plane.compression import SuperBlockCompressor
from sacf_rl.data_plane.fragmentation import FragmentChunk, fragment_bytes, reassemble_fragments
from sacf_rl.data_plane.keys import KeyContext, NonceManager, NonceReuseError, NonceRollbackError


LEVELS = {0: 0, 1: 1, 2: 6, 3: 15}
FRAGMENT_SIZES = (4096, 16384, 65536, 262144, 1048576, 4194304)


@pytest.mark.parametrize("level", [0, 1, 2, 3])
def test_compression_levels_round_trip(level: int) -> None:
    source = (b"weak-network-safe-transfer\n" * 5000) + os.urandom(257)
    codec = SuperBlockCompressor(LEVELS)
    encoded = codec.compress(source, level)
    recovered = codec.decompress(encoded.data, level, len(source))
    assert recovered.data == source
    if level == 0:
        assert encoded.data == source


@pytest.mark.parametrize("size", FRAGMENT_SIZES)
def test_fragment_sizes_and_boundaries(size: int) -> None:
    source = os.urandom(size + 1)
    chunks = fragment_bytes(source, size)
    assert len(chunks) == 2
    assert chunks[0].payload == source[:size]
    assert chunks[1].payload == source[size:]
    assert reassemble_fragments(reversed(chunks), 2) == source


def test_empty_payload_is_one_recoverable_fragment() -> None:
    chunks = fragment_bytes(b"", 4096)
    assert chunks == (FragmentChunk(0, 1, b""),)
    assert reassemble_fragments(chunks, 1) == b""


def test_reassembly_rejects_duplicate_and_missing_fragments() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        reassemble_fragments([FragmentChunk(0, 2, b"a"), FragmentChunk(0, 2, b"a")], 2)
    with pytest.raises(ValueError, match="missing"):
        reassemble_fragments([FragmentChunk(0, 2, b"a")], 2)


def test_key_derivation_is_purpose_and_epoch_separated() -> None:
    context = KeyContext(b"k" * 32, "file-id-00000001")
    values = {
        context.derive(0, "enc", 32),
        context.derive(0, "auth", 32),
        context.derive(0, "nonce", 32),
        context.derive(1, "enc", 32),
    }
    assert len(values) == 4
    assert "kkkk" not in repr(context)


def test_nonce_retransmission_reuses_only_identical_ciphertext_input() -> None:
    manager = NonceManager(KeyContext(b"n" * 32, "file-id-00000002"))
    first = manager.allocate(epoch=0, block_id=0, fragment_sequence=0, plaintext=b"same", nonce_size=12)
    retransmit = manager.allocate(epoch=0, block_id=0, fragment_sequence=0, plaintext=b"same", nonce_size=12)
    assert retransmit == first
    assert manager.allocation_count == 1
    with pytest.raises(NonceReuseError):
        manager.allocate(epoch=0, block_id=0, fragment_sequence=0, plaintext=b"different", nonce_size=12)


def test_nonce_state_rejects_new_allocation_rollback() -> None:
    manager = NonceManager(KeyContext(b"n" * 32, "file-id-00000003"))
    manager.allocate(epoch=0, block_id=1, fragment_sequence=0, plaintext=b"later", nonce_size=16)
    with pytest.raises(NonceRollbackError):
        manager.allocate(epoch=0, block_id=0, fragment_sequence=0, plaintext=b"earlier", nonce_size=16)

