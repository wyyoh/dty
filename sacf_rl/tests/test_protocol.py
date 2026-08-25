from __future__ import annotations

import json

import pytest

from sacf_rl.data_plane.models import ApplicationCryptoProfile, TransportSecurityProfile
from sacf_rl.data_plane.protocol import (
    BlockReceipt,
    ConfigAck,
    ConfigUpdate,
    FileManifest,
    FragmentHeader,
    PROTOCOL_VERSION,
    ProtectedFrame,
    SuperBlockHeader,
    TransferResult,
)


DIGEST = "a" * 64
FILE_ID = "protocol-file-0001"


def test_all_control_messages_round_trip_canonically() -> None:
    messages = [
        FileManifest(PROTOCOL_VERSION, FILE_ID, 10, 1048576, 1, DIGEST, TransportSecurityProfile.TLS13),
        SuperBlockHeader(PROTOCOL_VERSION, FILE_ID, 0, 1, 1, 0, 10, 10, 0, 4096, ApplicationCryptoProfile.AES_256_GCM, 1, DIGEST),
        FragmentHeader(PROTOCOL_VERSION, FILE_ID, 0, 0, 1, 1, 0, 0, 4096, ApplicationCryptoProfile.AES_256_GCM, 10, 10, DIGEST),
        ConfigUpdate(PROTOCOL_VERSION, FILE_ID, 1, 0, 0, 4096, ApplicationCryptoProfile.AES_256_GCM, 0),
        ConfigAck(PROTOCOL_VERSION, FILE_ID, 1, 0, True, ""),
        BlockReceipt(PROTOCOL_VERSION, FILE_ID, 0, 1, True, 10, 1234, DIGEST, ""),
        TransferResult(PROTOCOL_VERSION, FILE_ID, True, 10, 1, DIGEST, DIGEST, ""),
    ]
    for message in messages:
        encoded = message.to_bytes()
        decoded = type(message).from_bytes(encoded)
        assert decoded == message
        assert encoded == type(message).from_bytes(encoded).to_bytes()


def test_parser_rejects_noncanonical_json_and_extra_fields() -> None:
    manifest = FileManifest(PROTOCOL_VERSION, FILE_ID, 10, 1048576, 1, DIGEST, TransportSecurityProfile.NONE)
    expanded = json.dumps(json.loads(manifest.to_bytes()), indent=2).encode("ascii")
    with pytest.raises(ValueError, match="canonical"):
        FileManifest.from_bytes(expanded)
    raw = json.loads(manifest.to_bytes())
    raw["unexpected"] = 1
    with pytest.raises(ValueError, match="fields"):
        FileManifest.from_bytes(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode("ascii"))


def test_protected_frame_rejects_truncation_and_trailing_data() -> None:
    header = FragmentHeader(PROTOCOL_VERSION, FILE_ID, 0, 0, 1, 1, 0, 0, 4096, ApplicationCryptoProfile.AES_256_GCM, 4, 4, DIGEST)
    frame = ProtectedFrame(header, b"n" * 12, b"t" * 16, b"data")
    encoded = frame.to_bytes()
    assert ProtectedFrame.from_bytes(encoded) == frame
    with pytest.raises(ValueError, match="length"):
        ProtectedFrame.from_bytes(encoded[:-1])
    with pytest.raises(ValueError, match="length"):
        ProtectedFrame.from_bytes(encoded + b"x")


def test_manifest_rejects_inconsistent_block_count() -> None:
    with pytest.raises(ValueError, match="block_count"):
        FileManifest(PROTOCOL_VERSION, FILE_ID, 1048577, 1048576, 1, DIGEST, TransportSecurityProfile.NONE)
