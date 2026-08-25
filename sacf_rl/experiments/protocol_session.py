"""Application protocol session shared by TLS and QUIC stream transports."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import secrets
import time
from typing import Callable, Mapping

from sacf_rl.common.hashing import sha256_file
from sacf_rl.data_plane.keys import KeyContext
from sacf_rl.data_plane.models import ApplicationCryptoProfile, BlockConfig, TransportSecurityProfile
from sacf_rl.data_plane.pipeline import EncodedSuperBlock, SuperBlockProcessor
from sacf_rl.data_plane.protocol import (
    BlockReceipt,
    ConfigAck,
    ConfigUpdate,
    FileManifest,
    PROTOCOL_VERSION,
    ProtectedFrame,
    SuperBlockHeader,
    TransferResult,
)
from sacf_rl.experiments.wire import receive_async, receive_sync, send_async, send_sync
from sacf_rl.security import SecurityPolicy, SecurityValidator, TransportSecurityEvidence


DecisionFunction = Callable[[int, bytes], BlockConfig]
TelemetryProbe = Callable[[], Mapping[str, object]]


@dataclass(frozen=True, slots=True)
class BlockSessionRecord:
    """Measured sender-side outcome at a receiver-confirmed block boundary."""

    block_id: int
    config: BlockConfig
    started_monotonic_ns: int
    completed_monotonic_ns: int
    duration_s: float
    bytes_framed: int
    receipt: BlockReceipt
    transport_metrics: Mapping[str, object]


BlockObserver = Callable[[BlockSessionRecord], None]


@dataclass(frozen=True, slots=True)
class SenderSessionResult:
    manifest: FileManifest
    result: TransferResult
    bytes_framed: int
    blocks_sent: int
    last_config: BlockConfig | None
    block_records: tuple[BlockSessionRecord, ...] = ()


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


def _validate_receipt(payload: bytes, update: ConfigUpdate, plaintext: bytes) -> BlockReceipt:
    receipt = BlockReceipt.from_bytes(payload)
    expected_hash = hashlib.sha256(plaintext).hexdigest()
    if (
        not receipt.accepted
        or receipt.file_id != update.file_id
        or receipt.block_id != update.effective_block_id
        or receipt.config_version != update.config_version
        or receipt.plain_bytes != len(plaintext)
        or receipt.block_sha256 != expected_hash
    ):
        raise RuntimeError(f"block receipt rejected or mismatched: {receipt.reason}")
    return receipt


def _config_from_update(update: ConfigUpdate) -> BlockConfig:
    return BlockConfig(
        update.compression_id,
        update.fragment_size,
        update.crypto_profile,
        update.config_version,
        update.key_epoch,
    )


def _config_from_header(header: SuperBlockHeader) -> BlockConfig:
    return BlockConfig(
        header.compression_id,
        header.fragment_size,
        header.crypto_profile,
        header.config_version,
        header.key_epoch,
    )


def _header_matches_update(header: SuperBlockHeader, update: ConfigUpdate) -> bool:
    return (
        header.file_id == update.file_id
        and header.block_id == update.effective_block_id
        and header.config_version == update.config_version
        and header.compression_id == update.compression_id
        and header.fragment_size == update.fragment_size
        and header.crypto_profile is update.crypto_profile
        and header.key_epoch == update.key_epoch
    )


def send_file_sync(
    stream: object,
    source: str | Path,
    *,
    superblock_size: int,
    compression_levels: Mapping[int, int],
    file_key: bytes,
    transport_profile: TransportSecurityProfile,
    security_policy: SecurityPolicy,
    transport_evidence: TransportSecurityEvidence,
    decision: DecisionFunction = default_decision,
    telemetry_probe: TelemetryProbe | None = None,
    on_block_complete: BlockObserver | None = None,
    file_id: str | None = None,
) -> SenderSessionResult:
    source_path = Path(source)
    requested_transport = TransportSecurityProfile(transport_profile)
    if (
        requested_transport is not TransportSecurityProfile.TLS13
        or transport_evidence.profile is not TransportSecurityProfile.TLS13
    ):
        raise ValueError("synchronous protocol sender requires TLS 1.3 transport evidence")
    validator = SecurityValidator()
    transport_evidence.require_channel(stream, endpoint_role="client")
    validator.require_transport(
        policy=security_policy,
        transport=transport_evidence,
        real_experiment=True,
    )
    actual_id = file_id or secrets.token_hex(16)
    manifest = _manifest(source_path, superblock_size, actual_id, requested_transport)
    processor = SuperBlockProcessor(compression_levels, KeyContext(file_key, actual_id))
    framed = send_sync(stream, b"M", manifest.to_bytes())
    last_config: BlockConfig | None = None
    block_records: list[BlockSessionRecord] = []
    with source_path.open("rb") as reader:
        for block_id in range(manifest.block_count):
            plaintext = reader.read(superblock_size)
            config = decision(block_id, plaintext)
            if not isinstance(config, BlockConfig):
                raise TypeError("decision function must return BlockConfig")
            validator.require_config(
                config,
                policy=security_policy,
                transport=transport_evidence,
                real_experiment=True,
            )
            # Policy inference is measured separately by PolicyRunner.  Start
            # the receiver-confirmed data-plane interval after the decision so
            # its rate/reward denominator matches the surrogate backend.
            # ``perf_counter_ns`` also avoids the coarse GetTickCount64 clock
            # exposed by monotonic_ns on some Windows/Python combinations.
            block_started_ns = time.perf_counter_ns()
            framed_before = framed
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
            kind, payload = receive_sync(stream)
            if kind != b"K":
                raise ValueError("expected BlockReceipt")
            receipt = _validate_receipt(payload, update, plaintext)
            metrics = {} if telemetry_probe is None else dict(telemetry_probe())
            block_completed_ns = time.perf_counter_ns()
            block_record = BlockSessionRecord(
                block_id=block_id,
                config=config,
                started_monotonic_ns=block_started_ns,
                completed_monotonic_ns=block_completed_ns,
                duration_s=(block_completed_ns - block_started_ns) / 1_000_000_000,
                bytes_framed=framed - framed_before,
                receipt=receipt,
                transport_metrics=metrics,
            )
            block_records.append(block_record)
            if on_block_complete is not None:
                on_block_complete(block_record)
    framed += send_sync(stream, b"E", b"")
    kind, payload = receive_sync(stream)
    if kind != b"R":
        raise ValueError("expected TransferResult")
    result = TransferResult.from_bytes(payload)
    if not result.completed:
        raise IOError(result.failure_reason)
    return SenderSessionResult(
        manifest,
        result,
        framed,
        manifest.block_count,
        last_config,
        tuple(block_records),
    )


def receive_file_sync(
    stream: object,
    destination: str | Path,
    *,
    compression_levels: Mapping[int, int],
    file_key: bytes,
    expected_transport: TransportSecurityProfile,
    security_policy: SecurityPolicy,
    transport_evidence: TransportSecurityEvidence,
) -> TransferResult:
    required_transport = TransportSecurityProfile(expected_transport)
    if (
        required_transport is not TransportSecurityProfile.TLS13
        or transport_evidence.profile is not TransportSecurityProfile.TLS13
    ):
        raise ValueError("synchronous protocol receiver requires TLS 1.3 transport evidence")
    validator = SecurityValidator()
    transport_evidence.require_channel(stream, endpoint_role="server")
    validator.require_transport(
        policy=security_policy,
        transport=transport_evidence,
        real_experiment=True,
    )
    kind, payload = receive_sync(stream)
    if kind != b"M":
        raise ValueError("expected FileManifest")
    manifest = FileManifest.from_bytes(payload)
    if manifest.transport_profile is not required_transport:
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
                config = _config_from_update(update)
                security = validator.evaluate_config(
                    config,
                    policy=security_policy,
                    transport=transport_evidence,
                    real_experiment=True,
                )
                accepted = (
                    update.file_id == manifest.file_id
                    and update.effective_block_id == expected_block
                    and security.legal
                )
                if update.file_id != manifest.file_id or update.effective_block_id != expected_block:
                    reason = "file or boundary mismatch"
                else:
                    reason = "" if security.legal else "security:" + ",".join(security.failures)
                ack = ConfigAck(
                    PROTOCOL_VERSION,
                    manifest.file_id,
                    update.config_version,
                    update.effective_block_id,
                    accepted,
                    reason,
                )
                send_sync(stream, b"A", ack.to_bytes())
                if not accepted:
                    raise ValueError(ack.reason)
                kind, payload = receive_sync(stream)
                if kind != b"B":
                    raise ValueError("expected SuperBlockHeader")
                header = SuperBlockHeader.from_bytes(payload)
                if not _header_matches_update(header, update):
                    raise ValueError("superblock header does not match accepted configuration")
                validator.require_config(
                    _config_from_header(header),
                    policy=security_policy,
                    transport=transport_evidence,
                    real_experiment=True,
                )
                frames: list[ProtectedFrame] = []
                for _ in range(header.fragment_count):
                    kind, payload = receive_sync(stream)
                    if kind != b"F":
                        raise ValueError("expected protected fragment")
                    frames.append(ProtectedFrame.from_bytes(payload))
                processing_started_ns = time.perf_counter_ns()
                recovered, _ = processor.decode(EncodedSuperBlock(header, tuple(frames), 0.0, 0.0), real_experiment=True)
                writer.write(recovered)
                writer.flush()
                receipt = BlockReceipt(
                    PROTOCOL_VERSION,
                    manifest.file_id,
                    expected_block,
                    header.config_version,
                    True,
                    len(recovered),
                    time.perf_counter_ns() - processing_started_ns,
                    hashlib.sha256(recovered).hexdigest(),
                    "",
                )
                send_sync(stream, b"K", receipt.to_bytes())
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
    security_policy: SecurityPolicy,
    transport_evidence: TransportSecurityEvidence,
    decision: DecisionFunction = default_decision,
    telemetry_probe: TelemetryProbe | None = None,
    on_block_complete: BlockObserver | None = None,
    file_id: str | None = None,
) -> SenderSessionResult:
    source_path = Path(source)
    if transport_evidence.profile is not TransportSecurityProfile.QUIC_TLS13:
        raise ValueError("QUIC sender requires QUIC TLS 1.3 security evidence")
    validator = SecurityValidator()
    transport_evidence.require_channel(writer, endpoint_role="client")
    validator.require_transport(
        policy=security_policy,
        transport=transport_evidence,
        real_experiment=True,
    )
    actual_id = file_id or secrets.token_hex(16)
    manifest = _manifest(source_path, superblock_size, actual_id, TransportSecurityProfile.QUIC_TLS13)
    processor = SuperBlockProcessor(compression_levels, KeyContext(file_key, actual_id))
    framed = await send_async(writer, b"M", manifest.to_bytes())
    last_config: BlockConfig | None = None
    block_records: list[BlockSessionRecord] = []
    with source_path.open("rb") as source_stream:
        for block_id in range(manifest.block_count):
            plaintext = source_stream.read(superblock_size)
            config = decision(block_id, plaintext)
            if not isinstance(config, BlockConfig):
                raise TypeError("decision function must return BlockConfig")
            validator.require_config(
                config,
                policy=security_policy,
                transport=transport_evidence,
                real_experiment=True,
            )
            # Keep policy inference outside the receiver-confirmed data-plane
            # interval, matching the synchronous and surrogate definitions.
            block_started_ns = time.perf_counter_ns()
            framed_before = framed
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
            kind, payload = await receive_async(reader)
            if kind != b"K":
                raise ValueError("expected BlockReceipt")
            receipt = _validate_receipt(payload, update, plaintext)
            metrics = {} if telemetry_probe is None else dict(telemetry_probe())
            block_completed_ns = time.perf_counter_ns()
            block_record = BlockSessionRecord(
                block_id=block_id,
                config=config,
                started_monotonic_ns=block_started_ns,
                completed_monotonic_ns=block_completed_ns,
                duration_s=(block_completed_ns - block_started_ns) / 1_000_000_000,
                bytes_framed=framed - framed_before,
                receipt=receipt,
                transport_metrics=metrics,
            )
            block_records.append(block_record)
            if on_block_complete is not None:
                on_block_complete(block_record)
    framed += await send_async(writer, b"E", b"")
    kind, payload = await receive_async(reader)
    if kind != b"R":
        raise ValueError("expected TransferResult")
    result = TransferResult.from_bytes(payload)
    if not result.completed:
        raise IOError(result.failure_reason)
    return SenderSessionResult(
        manifest,
        result,
        framed,
        manifest.block_count,
        last_config,
        tuple(block_records),
    )


async def receive_file_async(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    destination: str | Path,
    *,
    compression_levels: Mapping[int, int],
    file_key: bytes,
    security_policy: SecurityPolicy,
    transport_evidence: TransportSecurityEvidence,
) -> TransferResult:
    if transport_evidence.profile is not TransportSecurityProfile.QUIC_TLS13:
        raise ValueError("QUIC receiver requires QUIC TLS 1.3 security evidence")
    validator = SecurityValidator()
    transport_evidence.require_channel(writer, endpoint_role="server")
    validator.require_transport(
        policy=security_policy,
        transport=transport_evidence,
        real_experiment=True,
    )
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
                config = _config_from_update(update)
                security = validator.evaluate_config(
                    config,
                    policy=security_policy,
                    transport=transport_evidence,
                    real_experiment=True,
                )
                accepted = (
                    update.file_id == manifest.file_id
                    and update.effective_block_id == expected_block
                    and security.legal
                )
                if update.file_id != manifest.file_id or update.effective_block_id != expected_block:
                    reason = "file or boundary mismatch"
                else:
                    reason = "" if security.legal else "security:" + ",".join(security.failures)
                ack = ConfigAck(
                    PROTOCOL_VERSION,
                    manifest.file_id,
                    update.config_version,
                    update.effective_block_id,
                    accepted,
                    reason,
                )
                await send_async(writer, b"A", ack.to_bytes())
                if not accepted:
                    raise ValueError(ack.reason)
                kind, payload = await receive_async(reader)
                if kind != b"B":
                    raise ValueError("expected SuperBlockHeader")
                header = SuperBlockHeader.from_bytes(payload)
                if not _header_matches_update(header, update):
                    raise ValueError("superblock header does not match accepted configuration")
                validator.require_config(
                    _config_from_header(header),
                    policy=security_policy,
                    transport=transport_evidence,
                    real_experiment=True,
                )
                frames: list[ProtectedFrame] = []
                for _ in range(header.fragment_count):
                    kind, payload = await receive_async(reader)
                    if kind != b"F":
                        raise ValueError("expected protected fragment")
                    frames.append(ProtectedFrame.from_bytes(payload))
                processing_started_ns = time.perf_counter_ns()
                recovered, _ = processor.decode(EncodedSuperBlock(header, tuple(frames), 0.0, 0.0), real_experiment=True)
                destination_stream.write(recovered)
                destination_stream.flush()
                receipt = BlockReceipt(
                    PROTOCOL_VERSION,
                    manifest.file_id,
                    expected_block,
                    header.config_version,
                    True,
                    len(recovered),
                    time.perf_counter_ns() - processing_started_ns,
                    hashlib.sha256(recovered).hexdigest(),
                    "",
                )
                await send_async(writer, b"K", receipt.to_bytes())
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
