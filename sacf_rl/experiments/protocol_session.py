"""Application protocol session shared by TLS and QUIC stream transports."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import math
import os
from pathlib import Path
import secrets
from typing import Callable, Mapping

from sacf_rl.common.hashing import sha256_file
from sacf_rl.data_plane.keys import KeyContext
from sacf_rl.data_plane.models import ApplicationCryptoProfile, BlockConfig, TransportSecurityProfile
from sacf_rl.data_plane.pipeline import EncodedSuperBlock, SuperBlockProcessor
from sacf_rl.data_plane.protocol import (
    ConfigAck,
    ConfigUpdate,
    FileManifest,
    PROTOCOL_VERSION,
    ProtectedFrame,
    SuperBlockHeader,
    TransferResult,
)
from sacf_rl.experiments.wire import receive_async, receive_sync, send_async, send_sync


DecisionFunction = Callable[[int, bytes], BlockConfig]


@dataclass(frozen=True, slots=True)
class SenderSessionResult:
    manifest: FileManifest
    result: TransferResult
    bytes_framed: int
    blocks_sent: int
    last_config: BlockConfig | None


def default_decision(block_id: int, _data: bytes) -> BlockConfig:
    return BlockConfig(2, 65536, ApplicationCryptoProfile.AES_256_GCM, block_id + 1)


def _manifest(source: Path, superblock_size: int, file_id: str, transport: TransportSecurityProfile) -> FileManifest:
    size = source.stat().st_size
    return FileManifest(
        PROTOCOL_VERSION,
        file_id,
        size,
        superblock_size,
        math.ceil(size / superblock_size) if size else 0,
        sha256_file(source),
        transport,
    )


def _update(file_id: str, block_id: int, config: BlockConfig) -> ConfigUpdate:
    return ConfigUpdate(
        PROTOCOL_VERSION,
        file_id,
        config.config_version,
        block_id,
        config.compression_id,
        config.fragment_size,
        config.crypto_profile,
        config.key_epoch,
    )


def _validate_ack(payload: bytes, update: ConfigUpdate) -> None:
    ack = ConfigAck.from_bytes(payload)
    if (
        not ack.accepted
        or ack.file_id != update.file_id
        or ack.config_version != update.config_version
        or ack.effective_block_id != update.effective_block_id
    ):
        raise RuntimeError(f"configuration rejected: {ack.reason}")


def send_file_sync(
    stream: object,
    source: str | Path,
    *,
    superblock_size: int,
    compression_levels: Mapping[int, int],
    file_key: bytes,
    transport_profile: TransportSecurityProfile,
    decision: DecisionFunction = default_decision,
    file_id: str | None = None,
) -> SenderSessionResult:
    source_path = Path(source)
    actual_id = file_id or secrets.token_hex(16)
    manifest = _manifest(source_path, superblock_size, actual_id, transport_profile)
    processor = SuperBlockProcessor(compression_levels, KeyContext(file_key, actual_id))
    framed = send_sync(stream, b"M", manifest.to_bytes())
    last_config: BlockConfig | None = None
    with source_path.open("rb") as reader:
        for block_id in range(manifest.block_count):
            plaintext = reader.read(superblock_size)
            config = decision(block_id, plaintext)
            last_config = config
            update = _update(actual_id, block_id, config)
            framed += send_sync(stream, b"U", update.to_bytes())
            kind, payload = receive_sync(stream)
            if kind != b"A":
                raise ValueError("expected ConfigAck")
            _validate_ack(payload, update)
            encoded = processor.encode(
                plaintext,
                block_id=block_id,
                total_blocks=manifest.block_count,
                config=config,
                real_experiment=True,
            )
            framed += send_sync(stream, b"B", encoded.header.to_bytes())
            for frame in encoded.frames:
                framed += send_sync(stream, b"F", frame.to_bytes())
    framed += send_sync(stream, b"E", b"")
    kind, payload = receive_sync(stream)
    if kind != b"R":
        raise ValueError("expected TransferResult")
    result = TransferResult.from_bytes(payload)
    if not result.completed:
        raise IOError(result.failure_reason)
    return SenderSessionResult(manifest, result, framed, manifest.block_count, last_config)


def receive_file_sync(
    stream: object,
    destination: str | Path,
    *,
    compression_levels: Mapping[int, int],
    file_key: bytes,
    expected_transport: TransportSecurityProfile,
) -> TransferResult:
    kind, payload = receive_sync(stream)
    if kind != b"M":
        raise ValueError("expected FileManifest")
    manifest = FileManifest.from_bytes(payload)
    if manifest.transport_profile is not expected_transport:
        raise ValueError("manifest transport profile mismatch")
    processor = SuperBlockProcessor(compression_levels, KeyContext(file_key, manifest.file_id))
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination_path.with_name(destination_path.name + ".protocol.partial")
    try:
        with temporary.open("wb") as writer:
            for expected_block in range(manifest.block_count):
                kind, payload = receive_sync(stream)
                if kind != b"U":
                    raise ValueError("expected ConfigUpdate")
                update = ConfigUpdate.from_bytes(payload)
                accepted = update.file_id == manifest.file_id and update.effective_block_id == expected_block
                ack = ConfigAck(
                    PROTOCOL_VERSION,
                    manifest.file_id,
                    update.config_version,
                    update.effective_block_id,
                    accepted,
                    "" if accepted else "file or boundary mismatch",
                )
                send_sync(stream, b"A", ack.to_bytes())
                if not accepted:
                    raise ValueError(ack.reason)
                kind, payload = receive_sync(stream)
                if kind != b"B":
                    raise ValueError("expected SuperBlockHeader")
                header = SuperBlockHeader.from_bytes(payload)
                frames: list[ProtectedFrame] = []
                for _ in range(header.fragment_count):
                    kind, payload = receive_sync(stream)
                    if kind != b"F":
                        raise ValueError("expected protected fragment")
                    frames.append(ProtectedFrame.from_bytes(payload))
                recovered, _ = processor.decode(EncodedSuperBlock(header, tuple(frames), 0.0, 0.0), real_experiment=True)
                writer.write(recovered)
            kind, payload = receive_sync(stream)
            if kind != b"E" or payload:
                raise ValueError("expected empty end marker")
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, destination_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    destination_hash = sha256_file(destination_path)
    result = TransferResult(
        PROTOCOL_VERSION,
        manifest.file_id,
        destination_path.stat().st_size == manifest.file_size and destination_hash == manifest.sha256,
        destination_path.stat().st_size,
        manifest.block_count,
        manifest.sha256,
        destination_hash,
        "" if destination_hash == manifest.sha256 else "end-to-end SHA-256 mismatch",
    )
    send_sync(stream, b"R", result.to_bytes())
    return result


async def send_file_async(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    source: str | Path,
    *,
    superblock_size: int,
    compression_levels: Mapping[int, int],
    file_key: bytes,
    decision: DecisionFunction = default_decision,
    file_id: str | None = None,
) -> SenderSessionResult:
    source_path = Path(source)
    actual_id = file_id or secrets.token_hex(16)
    manifest = _manifest(source_path, superblock_size, actual_id, TransportSecurityProfile.QUIC_TLS13)
    processor = SuperBlockProcessor(compression_levels, KeyContext(file_key, actual_id))
    framed = await send_async(writer, b"M", manifest.to_bytes())
    last_config: BlockConfig | None = None
    with source_path.open("rb") as source_stream:
        for block_id in range(manifest.block_count):
            plaintext = source_stream.read(superblock_size)
            config = decision(block_id, plaintext)
            last_config = config
            update = _update(actual_id, block_id, config)
            framed += await send_async(writer, b"U", update.to_bytes())
            kind, payload = await receive_async(reader)
            if kind != b"A":
                raise ValueError("expected ConfigAck")
            _validate_ack(payload, update)
            encoded = processor.encode(
                plaintext,
                block_id=block_id,
                total_blocks=manifest.block_count,
                config=config,
                real_experiment=True,
            )
            framed += await send_async(writer, b"B", encoded.header.to_bytes())
            for frame in encoded.frames:
                framed += await send_async(writer, b"F", frame.to_bytes())
    framed += await send_async(writer, b"E", b"")
    kind, payload = await receive_async(reader)
    if kind != b"R":
        raise ValueError("expected TransferResult")
    result = TransferResult.from_bytes(payload)
    if not result.completed:
        raise IOError(result.failure_reason)
    return SenderSessionResult(manifest, result, framed, manifest.block_count, last_config)


async def receive_file_async(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    destination: str | Path,
    *,
    compression_levels: Mapping[int, int],
    file_key: bytes,
) -> TransferResult:
    kind, payload = await receive_async(reader)
    if kind != b"M":
        raise ValueError("expected FileManifest")
    manifest = FileManifest.from_bytes(payload)
    if manifest.transport_profile is not TransportSecurityProfile.QUIC_TLS13:
        raise ValueError("manifest transport profile mismatch")
    processor = SuperBlockProcessor(compression_levels, KeyContext(file_key, manifest.file_id))
    destination_path = Path(destination)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination_path.with_name(destination_path.name + ".quic.partial")
    try:
        with temporary.open("wb") as destination_stream:
            for expected_block in range(manifest.block_count):
                kind, payload = await receive_async(reader)
                if kind != b"U":
                    raise ValueError("expected ConfigUpdate")
                update = ConfigUpdate.from_bytes(payload)
                accepted = update.file_id == manifest.file_id and update.effective_block_id == expected_block
                ack = ConfigAck(PROTOCOL_VERSION, manifest.file_id, update.config_version, update.effective_block_id, accepted, "" if accepted else "file or boundary mismatch")
                await send_async(writer, b"A", ack.to_bytes())
                if not accepted:
                    raise ValueError(ack.reason)
                kind, payload = await receive_async(reader)
                if kind != b"B":
                    raise ValueError("expected SuperBlockHeader")
                header = SuperBlockHeader.from_bytes(payload)
                frames: list[ProtectedFrame] = []
                for _ in range(header.fragment_count):
                    kind, payload = await receive_async(reader)
                    if kind != b"F":
                        raise ValueError("expected protected fragment")
                    frames.append(ProtectedFrame.from_bytes(payload))
                recovered, _ = processor.decode(EncodedSuperBlock(header, tuple(frames), 0.0, 0.0), real_experiment=True)
                destination_stream.write(recovered)
            kind, payload = await receive_async(reader)
            if kind != b"E" or payload:
                raise ValueError("expected empty end marker")
            destination_stream.flush()
            os.fsync(destination_stream.fileno())
        os.replace(temporary, destination_path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    destination_hash = sha256_file(destination_path)
    result = TransferResult(
        PROTOCOL_VERSION,
        manifest.file_id,
        destination_path.stat().st_size == manifest.file_size and destination_hash == manifest.sha256,
        destination_path.stat().st_size,
        manifest.block_count,
        manifest.sha256,
        destination_hash,
        "" if destination_hash == manifest.sha256 else "end-to-end SHA-256 mismatch",
    )
    await send_async(writer, b"R", result.to_bytes())
    return result
