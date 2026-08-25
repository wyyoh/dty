"""Versioned canonical application protocol messages and frame envelopes."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re
import struct
from typing import Any, ClassVar, Mapping

from sacf_rl.common.config import ALLOWED_FRAGMENT_SIZES, ALLOWED_SUPERBLOCK_SIZES
from sacf_rl.data_plane.models import ApplicationCryptoProfile, TransportSecurityProfile


PROTOCOL_VERSION = 2
MAX_CONTROL_MESSAGE = 64 * 1024
MAX_FRAME_PAYLOAD = 8 * 1024 * 1024
MAX_FILE_SIZE = 1 << 50
MAX_FRAGMENT_COUNT = 1 << 20
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def _canonical(kind: str, payload: Mapping[str, Any]) -> bytes:
    value = {"type": kind, **payload}
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _decode(data: bytes, expected_type: str, fields: frozenset[str]) -> dict[str, Any]:
    if not isinstance(data, bytes) or not 1 <= len(data) <= MAX_CONTROL_MESSAGE:
        raise ValueError("invalid control message length")
    try:
        decoded = json.loads(data.decode("ascii"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid canonical JSON message") from exc
    if not isinstance(decoded, dict) or decoded.get("type") != expected_type:
        raise ValueError(f"expected message type {expected_type}")
    if set(decoded) != fields | {"type"}:
        raise ValueError("message fields do not match schema")
    if _canonical(expected_type, {key: decoded[key] for key in fields}) != data:
        raise ValueError("message is not in canonical serialization")
    return {key: decoded[key] for key in fields}


def _strict_int(value: Any, name: str, minimum: int = 0, maximum: int = (1 << 63) - 1) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer in [{minimum}, {maximum}]")
    return value


def _strict_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be boolean")
    return value


def _strict_text(value: Any, name: str, minimum: int = 0, maximum: int = 256) -> str:
    if not isinstance(value, str) or not minimum <= len(value.encode("utf-8")) <= maximum:
        raise ValueError(f"{name} has invalid UTF-8 length")
    return value


def _file_id(value: Any) -> str:
    return _strict_text(value, "file_id", 8, 128)


def _sha256(value: Any, name: str) -> str:
    text = _strict_text(value, name, 64, 64)
    if not _SHA256_PATTERN.fullmatch(text):
        raise ValueError(f"{name} must be a lowercase SHA-256 hex digest")
    return text


@dataclass(frozen=True, slots=True)
class FileManifest:
    """Immutable file metadata announced before block transfer."""

    TYPE: ClassVar[str] = "file_manifest"
    FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"version", "file_id", "file_size", "superblock_size", "block_count", "sha256", "transport_profile"}
    )

    version: int
    file_id: str
    file_size: int
    superblock_size: int
    block_count: int
    sha256: str
    transport_profile: TransportSecurityProfile

    def __post_init__(self) -> None:
        _strict_int(self.version, "version", PROTOCOL_VERSION, PROTOCOL_VERSION)
        _file_id(self.file_id)
        _strict_int(self.file_size, "file_size", 0, MAX_FILE_SIZE)
        if self.superblock_size not in ALLOWED_SUPERBLOCK_SIZES:
            raise ValueError("unsupported superblock_size")
        expected = math.ceil(self.file_size / self.superblock_size) if self.file_size else 0
        if self.block_count != expected:
            raise ValueError(f"block_count mismatch: expected {expected}")
        _sha256(self.sha256, "sha256")
        TransportSecurityProfile(self.transport_profile)

    def to_bytes(self) -> bytes:
        return _canonical(self.TYPE, {
            "version": self.version,
            "file_id": self.file_id,
            "file_size": self.file_size,
            "superblock_size": self.superblock_size,
            "block_count": self.block_count,
            "sha256": self.sha256,
            "transport_profile": self.transport_profile.value,
        })

    @classmethod
    def from_bytes(cls, data: bytes) -> "FileManifest":
        raw = _decode(data, cls.TYPE, cls.FIELDS)
        return cls(
            version=_strict_int(raw["version"], "version", PROTOCOL_VERSION, PROTOCOL_VERSION),
            file_id=_file_id(raw["file_id"]),
            file_size=_strict_int(raw["file_size"], "file_size", 0, MAX_FILE_SIZE),
            superblock_size=_strict_int(raw["superblock_size"], "superblock_size"),
            block_count=_strict_int(raw["block_count"], "block_count"),
            sha256=_sha256(raw["sha256"], "sha256"),
            transport_profile=TransportSecurityProfile(_strict_text(raw["transport_profile"], "transport_profile", 1, 32)),
        )


@dataclass(frozen=True, slots=True)
class SuperBlockHeader:
    """Lengths, configuration, and digest for one independent block."""

    TYPE: ClassVar[str] = "superblock_header"
    FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "version", "file_id", "block_id", "total_blocks", "config_version", "key_epoch",
            "plain_length", "compressed_length", "compression_id", "fragment_size",
            "crypto_profile", "fragment_count", "plain_sha256",
        }
    )

    version: int
    file_id: str
    block_id: int
    total_blocks: int
    config_version: int
    key_epoch: int
    plain_length: int
    compressed_length: int
    compression_id: int
    fragment_size: int
    crypto_profile: ApplicationCryptoProfile
    fragment_count: int
    plain_sha256: str

    def __post_init__(self) -> None:
        _strict_int(self.version, "version", PROTOCOL_VERSION, PROTOCOL_VERSION)
        _file_id(self.file_id)
        _strict_int(self.total_blocks, "total_blocks", 1)
        _strict_int(self.block_id, "block_id", 0, self.total_blocks - 1)
        _strict_int(self.config_version, "config_version", 1)
        _strict_int(self.key_epoch, "key_epoch", 0)
        _strict_int(self.plain_length, "plain_length", 0, max(ALLOWED_SUPERBLOCK_SIZES))
        _strict_int(self.compressed_length, "compressed_length", 0, MAX_FRAME_PAYLOAD * MAX_FRAGMENT_COUNT)
        _strict_int(self.compression_id, "compression_id", 0, 3)
        if self.fragment_size not in ALLOWED_FRAGMENT_SIZES:
            raise ValueError("unsupported fragment_size")
        ApplicationCryptoProfile(self.crypto_profile)
        _strict_int(self.fragment_count, "fragment_count", 1, MAX_FRAGMENT_COUNT)
        expected = max(1, math.ceil(self.compressed_length / self.fragment_size))
        if self.fragment_count != expected:
            raise ValueError(f"fragment_count mismatch: expected {expected}")
        _sha256(self.plain_sha256, "plain_sha256")

    def to_bytes(self) -> bytes:
        return _canonical(self.TYPE, {
            "version": self.version,
            "file_id": self.file_id,
            "block_id": self.block_id,
            "total_blocks": self.total_blocks,
            "config_version": self.config_version,
            "key_epoch": self.key_epoch,
            "plain_length": self.plain_length,
            "compressed_length": self.compressed_length,
            "compression_id": self.compression_id,
            "fragment_size": self.fragment_size,
            "crypto_profile": self.crypto_profile.value,
            "fragment_count": self.fragment_count,
            "plain_sha256": self.plain_sha256,
        })

    @classmethod
    def from_bytes(cls, data: bytes) -> "SuperBlockHeader":
        raw = _decode(data, cls.TYPE, cls.FIELDS)
        return cls(
            version=_strict_int(raw["version"], "version", PROTOCOL_VERSION, PROTOCOL_VERSION),
            file_id=_file_id(raw["file_id"]),
            block_id=_strict_int(raw["block_id"], "block_id"),
            total_blocks=_strict_int(raw["total_blocks"], "total_blocks", 1),
            config_version=_strict_int(raw["config_version"], "config_version", 1),
            key_epoch=_strict_int(raw["key_epoch"], "key_epoch"),
            plain_length=_strict_int(raw["plain_length"], "plain_length"),
            compressed_length=_strict_int(raw["compressed_length"], "compressed_length"),
            compression_id=_strict_int(raw["compression_id"], "compression_id", 0, 3),
            fragment_size=_strict_int(raw["fragment_size"], "fragment_size"),
            crypto_profile=ApplicationCryptoProfile(_strict_text(raw["crypto_profile"], "crypto_profile", 1, 32)),
            fragment_count=_strict_int(raw["fragment_count"], "fragment_count", 1, MAX_FRAGMENT_COUNT),
            plain_sha256=_sha256(raw["plain_sha256"], "plain_sha256"),
        )


@dataclass(frozen=True, slots=True)
class FragmentHeader:
    """Authenticated metadata for one logical protected fragment."""

    TYPE: ClassVar[str] = "fragment_header"
    FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "version", "file_id", "block_id", "sequence", "count", "config_version", "key_epoch",
            "compression_id", "fragment_size", "crypto_profile", "plain_block_length",
            "compressed_block_length", "block_sha256",
        }
    )

    version: int
    file_id: str
    block_id: int
    sequence: int
    count: int
    config_version: int
    key_epoch: int
    compression_id: int
    fragment_size: int
    crypto_profile: ApplicationCryptoProfile
    plain_block_length: int
    compressed_block_length: int
    block_sha256: str

    def __post_init__(self) -> None:
        _strict_int(self.version, "version", PROTOCOL_VERSION, PROTOCOL_VERSION)
        _file_id(self.file_id)
        _strict_int(self.block_id, "block_id")
        _strict_int(self.count, "count", 1, MAX_FRAGMENT_COUNT)
        _strict_int(self.sequence, "sequence", 0, self.count - 1)
        _strict_int(self.config_version, "config_version", 1)
        _strict_int(self.key_epoch, "key_epoch")
        _strict_int(self.compression_id, "compression_id", 0, 3)
        if self.fragment_size not in ALLOWED_FRAGMENT_SIZES:
            raise ValueError("unsupported fragment_size")
        ApplicationCryptoProfile(self.crypto_profile)
        _strict_int(self.plain_block_length, "plain_block_length", 0, max(ALLOWED_SUPERBLOCK_SIZES))
        _strict_int(self.compressed_block_length, "compressed_block_length")
        _sha256(self.block_sha256, "block_sha256")

    def to_bytes(self) -> bytes:
        return _canonical(self.TYPE, {
            "version": self.version,
            "file_id": self.file_id,
            "block_id": self.block_id,
            "sequence": self.sequence,
            "count": self.count,
            "config_version": self.config_version,
            "key_epoch": self.key_epoch,
            "compression_id": self.compression_id,
            "fragment_size": self.fragment_size,
            "crypto_profile": self.crypto_profile.value,
            "plain_block_length": self.plain_block_length,
            "compressed_block_length": self.compressed_block_length,
            "block_sha256": self.block_sha256,
        })

    def aad(self) -> bytes:
        """Return the exact canonical bytes authenticated by the cipher."""

        return self.to_bytes()

    @classmethod
    def from_bytes(cls, data: bytes) -> "FragmentHeader":
        raw = _decode(data, cls.TYPE, cls.FIELDS)
        return cls(
            version=_strict_int(raw["version"], "version", PROTOCOL_VERSION, PROTOCOL_VERSION),
            file_id=_file_id(raw["file_id"]),
            block_id=_strict_int(raw["block_id"], "block_id"),
            sequence=_strict_int(raw["sequence"], "sequence"),
            count=_strict_int(raw["count"], "count", 1, MAX_FRAGMENT_COUNT),
            config_version=_strict_int(raw["config_version"], "config_version", 1),
            key_epoch=_strict_int(raw["key_epoch"], "key_epoch"),
            compression_id=_strict_int(raw["compression_id"], "compression_id", 0, 3),
            fragment_size=_strict_int(raw["fragment_size"], "fragment_size"),
            crypto_profile=ApplicationCryptoProfile(_strict_text(raw["crypto_profile"], "crypto_profile", 1, 32)),
            plain_block_length=_strict_int(raw["plain_block_length"], "plain_block_length"),
            compressed_block_length=_strict_int(raw["compressed_block_length"], "compressed_block_length"),
            block_sha256=_sha256(raw["block_sha256"], "block_sha256"),
        )


@dataclass(frozen=True, slots=True)
class ConfigUpdate:
    """Configuration proposed for a future superblock boundary."""

    TYPE: ClassVar[str] = "config_update"
    FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"version", "file_id", "config_version", "effective_block_id", "compression_id", "fragment_size", "crypto_profile", "key_epoch"}
    )

    version: int
    file_id: str
    config_version: int
    effective_block_id: int
    compression_id: int
    fragment_size: int
    crypto_profile: ApplicationCryptoProfile
    key_epoch: int

    def __post_init__(self) -> None:
        _strict_int(self.version, "version", PROTOCOL_VERSION, PROTOCOL_VERSION)
        _file_id(self.file_id)
        _strict_int(self.config_version, "config_version", 1)
        _strict_int(self.effective_block_id, "effective_block_id")
        _strict_int(self.compression_id, "compression_id", 0, 3)
        if self.fragment_size not in ALLOWED_FRAGMENT_SIZES:
            raise ValueError("unsupported fragment_size")
        ApplicationCryptoProfile(self.crypto_profile)
        _strict_int(self.key_epoch, "key_epoch")

    def to_bytes(self) -> bytes:
        return _canonical(self.TYPE, {
            "version": self.version,
            "file_id": self.file_id,
            "config_version": self.config_version,
            "effective_block_id": self.effective_block_id,
            "compression_id": self.compression_id,
            "fragment_size": self.fragment_size,
            "crypto_profile": self.crypto_profile.value,
            "key_epoch": self.key_epoch,
        })

    @classmethod
    def from_bytes(cls, data: bytes) -> "ConfigUpdate":
        raw = _decode(data, cls.TYPE, cls.FIELDS)
        return cls(
            version=_strict_int(raw["version"], "version", PROTOCOL_VERSION, PROTOCOL_VERSION),
            file_id=_file_id(raw["file_id"]),
            config_version=_strict_int(raw["config_version"], "config_version", 1),
            effective_block_id=_strict_int(raw["effective_block_id"], "effective_block_id"),
            compression_id=_strict_int(raw["compression_id"], "compression_id", 0, 3),
            fragment_size=_strict_int(raw["fragment_size"], "fragment_size"),
            crypto_profile=ApplicationCryptoProfile(_strict_text(raw["crypto_profile"], "crypto_profile", 1, 32)),
            key_epoch=_strict_int(raw["key_epoch"], "key_epoch"),
        )


@dataclass(frozen=True, slots=True)
class ConfigAck:
    """Receiver acknowledgement of a configuration version."""

    TYPE: ClassVar[str] = "config_ack"
    FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"version", "file_id", "config_version", "effective_block_id", "accepted", "reason"}
    )

    version: int
    file_id: str
    config_version: int
    effective_block_id: int
    accepted: bool
    reason: str

    def __post_init__(self) -> None:
        _strict_int(self.version, "version", PROTOCOL_VERSION, PROTOCOL_VERSION)
        _file_id(self.file_id)
        _strict_int(self.config_version, "config_version", 1)
        _strict_int(self.effective_block_id, "effective_block_id")
        _strict_bool(self.accepted, "accepted")
        _strict_text(self.reason, "reason", 0, 256)

    def to_bytes(self) -> bytes:
        return _canonical(self.TYPE, {
            "version": self.version,
            "file_id": self.file_id,
            "config_version": self.config_version,
            "effective_block_id": self.effective_block_id,
            "accepted": self.accepted,
            "reason": self.reason,
        })

    @classmethod
    def from_bytes(cls, data: bytes) -> "ConfigAck":
        raw = _decode(data, cls.TYPE, cls.FIELDS)
        return cls(
            version=_strict_int(raw["version"], "version", PROTOCOL_VERSION, PROTOCOL_VERSION),
            file_id=_file_id(raw["file_id"]),
            config_version=_strict_int(raw["config_version"], "config_version", 1),
            effective_block_id=_strict_int(raw["effective_block_id"], "effective_block_id"),
            accepted=_strict_bool(raw["accepted"], "accepted"),
            reason=_strict_text(raw["reason"], "reason", 0, 256),
        )


@dataclass(frozen=True, slots=True)
class BlockReceipt:
    """Receiver-confirmed completion evidence for one superblock.

    The sender waits for this message before selecting the next action.  This
    creates an observable superblock boundary for closed-loop policies.
    ``processing_ns`` measures receiver-local decode, authentication,
    validation, write and flush work after all protected frames have arrived;
    it deliberately excludes network wait time.
    """

    TYPE: ClassVar[str] = "block_receipt"
    FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "version", "file_id", "block_id", "config_version", "accepted",
            "plain_bytes", "processing_ns", "block_sha256", "reason",
        }
    )

    version: int
    file_id: str
    block_id: int
    config_version: int
    accepted: bool
    plain_bytes: int
    processing_ns: int
    block_sha256: str
    reason: str

    def __post_init__(self) -> None:
        _strict_int(self.version, "version", PROTOCOL_VERSION, PROTOCOL_VERSION)
        _file_id(self.file_id)
        _strict_int(self.block_id, "block_id")
        _strict_int(self.config_version, "config_version", 1)
        _strict_bool(self.accepted, "accepted")
        _strict_int(self.plain_bytes, "plain_bytes", 0, max(ALLOWED_SUPERBLOCK_SIZES))
        _strict_int(self.processing_ns, "processing_ns")
        _sha256(self.block_sha256, "block_sha256")
        _strict_text(self.reason, "reason", 0, 256)
        if self.accepted and self.reason:
            raise ValueError("an accepted block receipt cannot contain a rejection reason")

    def to_bytes(self) -> bytes:
        return _canonical(self.TYPE, {
            "version": self.version,
            "file_id": self.file_id,
            "block_id": self.block_id,
            "config_version": self.config_version,
            "accepted": self.accepted,
            "plain_bytes": self.plain_bytes,
            "processing_ns": self.processing_ns,
            "block_sha256": self.block_sha256,
            "reason": self.reason,
        })

    @classmethod
    def from_bytes(cls, data: bytes) -> "BlockReceipt":
        raw = _decode(data, cls.TYPE, cls.FIELDS)
        return cls(
            version=_strict_int(raw["version"], "version", PROTOCOL_VERSION, PROTOCOL_VERSION),
            file_id=_file_id(raw["file_id"]),
            block_id=_strict_int(raw["block_id"], "block_id"),
            config_version=_strict_int(raw["config_version"], "config_version", 1),
            accepted=_strict_bool(raw["accepted"], "accepted"),
            plain_bytes=_strict_int(raw["plain_bytes"], "plain_bytes"),
            processing_ns=_strict_int(raw["processing_ns"], "processing_ns"),
            block_sha256=_sha256(raw["block_sha256"], "block_sha256"),
            reason=_strict_text(raw["reason"], "reason", 0, 256),
        )


@dataclass(frozen=True, slots=True)
class TransferResult:
    """End-to-end integrity and completion result."""

    TYPE: ClassVar[str] = "transfer_result"
    FIELDS: ClassVar[frozenset[str]] = frozenset(
        {"version", "file_id", "completed", "bytes_written", "blocks_completed", "source_sha256", "destination_sha256", "failure_reason"}
    )

    version: int
    file_id: str
    completed: bool
    bytes_written: int
    blocks_completed: int
    source_sha256: str
    destination_sha256: str
    failure_reason: str

    def __post_init__(self) -> None:
        _strict_int(self.version, "version", PROTOCOL_VERSION, PROTOCOL_VERSION)
        _file_id(self.file_id)
        _strict_bool(self.completed, "completed")
        _strict_int(self.bytes_written, "bytes_written", 0, MAX_FILE_SIZE)
        _strict_int(self.blocks_completed, "blocks_completed")
        _sha256(self.source_sha256, "source_sha256")
        _sha256(self.destination_sha256, "destination_sha256")
        _strict_text(self.failure_reason, "failure_reason", 0, 512)
        if self.completed and (self.source_sha256 != self.destination_sha256 or self.failure_reason):
            raise ValueError("completed result requires matching hashes and no failure reason")

    def to_bytes(self) -> bytes:
        return _canonical(self.TYPE, {
            "version": self.version,
            "file_id": self.file_id,
            "completed": self.completed,
            "bytes_written": self.bytes_written,
            "blocks_completed": self.blocks_completed,
            "source_sha256": self.source_sha256,
            "destination_sha256": self.destination_sha256,
            "failure_reason": self.failure_reason,
        })

    @classmethod
    def from_bytes(cls, data: bytes) -> "TransferResult":
        raw = _decode(data, cls.TYPE, cls.FIELDS)
        return cls(
            version=_strict_int(raw["version"], "version", PROTOCOL_VERSION, PROTOCOL_VERSION),
            file_id=_file_id(raw["file_id"]),
            completed=_strict_bool(raw["completed"], "completed"),
            bytes_written=_strict_int(raw["bytes_written"], "bytes_written"),
            blocks_completed=_strict_int(raw["blocks_completed"], "blocks_completed"),
            source_sha256=_sha256(raw["source_sha256"], "source_sha256"),
            destination_sha256=_sha256(raw["destination_sha256"], "destination_sha256"),
            failure_reason=_strict_text(raw["failure_reason"], "failure_reason", 0, 512),
        )


@dataclass(frozen=True, slots=True)
class ProtectedFrame:
    """Strict length-prefixed envelope for a protected fragment."""

    MAGIC: ClassVar[bytes] = b"SACF\x02"
    PREFIX: ClassVar[struct.Struct] = struct.Struct(">IHHQ")

    header: FragmentHeader
    nonce: bytes
    tag: bytes
    ciphertext: bytes

    def __post_init__(self) -> None:
        if len(self.nonce) > 32:
            raise ValueError("nonce is too long")
        if len(self.tag) > 64:
            raise ValueError("authentication tag is too long")
        if len(self.ciphertext) > MAX_FRAME_PAYLOAD:
            raise ValueError("ciphertext exceeds frame limit")

    def to_bytes(self) -> bytes:
        header_bytes = self.header.to_bytes()
        prefix = self.PREFIX.pack(len(header_bytes), len(self.nonce), len(self.tag), len(self.ciphertext))
        return self.MAGIC + prefix + header_bytes + self.nonce + self.tag + self.ciphertext

    @classmethod
    def from_bytes(cls, data: bytes) -> "ProtectedFrame":
        minimum = len(cls.MAGIC) + cls.PREFIX.size
        if len(data) < minimum or data[: len(cls.MAGIC)] != cls.MAGIC:
            raise ValueError("invalid protected frame magic or length")
        offset = len(cls.MAGIC)
        header_length, nonce_length, tag_length, ciphertext_length = cls.PREFIX.unpack_from(data, offset)
        if not 1 <= header_length <= MAX_CONTROL_MESSAGE:
            raise ValueError("invalid header length")
        if nonce_length > 32 or tag_length > 64 or ciphertext_length > MAX_FRAME_PAYLOAD:
            raise ValueError("protected frame field exceeds limit")
        expected = minimum + header_length + nonce_length + tag_length + ciphertext_length
        if len(data) != expected:
            raise ValueError("protected frame length mismatch or trailing data")
        offset = minimum
        header = FragmentHeader.from_bytes(data[offset : offset + header_length])
        offset += header_length
        nonce = data[offset : offset + nonce_length]
        offset += nonce_length
        tag = data[offset : offset + tag_length]
        offset += tag_length
        ciphertext = data[offset : offset + ciphertext_length]
        return cls(header=header, nonce=nonce, tag=tag, ciphertext=ciphertext)
