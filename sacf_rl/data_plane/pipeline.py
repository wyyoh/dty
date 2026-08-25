"""Independent superblock processing and hash-verified loopback transfer."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
import secrets
import time
from typing import Callable, Mapping

from sacf_rl.common.hashing import sha256_bytes, sha256_file
from sacf_rl.common.jsonlog import JsonEventLogger
from sacf_rl.data_plane.compression import SuperBlockCompressor
from sacf_rl.data_plane.crypto import ProtectedBytes, nonce_size_for, protect, unprotect
from sacf_rl.data_plane.fragmentation import FragmentChunk, fragment_bytes, reassemble_fragments
from sacf_rl.data_plane.keys import KeyContext, NonceManager
from sacf_rl.data_plane.models import ApplicationCryptoProfile, BlockConfig, TransportSecurityProfile
from sacf_rl.data_plane.protocol import (
    ConfigAck,
    ConfigUpdate,
    FileManifest,
    FragmentHeader,
    PROTOCOL_VERSION,
    ProtectedFrame,
    SuperBlockHeader,
    TransferResult,
)
from sacf_rl.security import SecurityPolicy, SecurityValidator, TransportSecurityEvidence


DecisionFunction = Callable[[int, bytes], BlockConfig]


@dataclass(frozen=True, slots=True)
class EncodedSuperBlock:
    """One independently recoverable block and its protected frames."""

    header: SuperBlockHeader
    frames: tuple[ProtectedFrame, ...]
    compression_elapsed_s: float
    processing_elapsed_s: float

    @property
    def wire_bytes(self) -> int:
        return len(self.header.to_bytes()) + sum(len(frame.to_bytes()) for frame in self.frames)


@dataclass(frozen=True, slots=True)
class BlockMetrics:
    """Measured local evidence for one actual byte-processing decision."""

    block_id: int
    config_version: int
    compression_id: int
    fragment_size: int
    crypto_profile: str
    plain_bytes: int
    compressed_bytes: int
    fragment_count: int
    wire_bytes: int
    compression_s: float
    encode_s: float
    decode_s: float

    def to_dict(self) -> dict[str, int | float | str]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class LoopbackTransferReport:
    """Protocol result and per-block evidence from a loopback execution."""

    manifest: FileManifest
    result: TransferResult
    blocks: tuple[BlockMetrics, ...]
    elapsed_s: float

    def to_dict(self) -> dict[str, object]:
        return {
            "manifest": {
                "file_id": self.manifest.file_id,
                "file_size": self.manifest.file_size,
                "superblock_size": self.manifest.superblock_size,
                "block_count": self.manifest.block_count,
                "sha256": self.manifest.sha256,
                "transport_profile": self.manifest.transport_profile.value,
            },
            "result": {
                "completed": self.result.completed,
                "bytes_written": self.result.bytes_written,
                "blocks_completed": self.result.blocks_completed,
                "source_sha256": self.result.source_sha256,
                "destination_sha256": self.result.destination_sha256,
                "failure_reason": self.result.failure_reason,
            },
            "blocks": [block.to_dict() for block in self.blocks],
            "elapsed_s": self.elapsed_s,
        }


class SuperBlockProcessor:
    """Encode and recover blocks while enforcing header and digest consistency."""

    def __init__(self, level_map: Mapping[int, int], key_context: KeyContext) -> None:
        self._compressor = SuperBlockCompressor(level_map)
        self._key_context = key_context
        self._nonces = NonceManager(key_context)

    def encode(
        self,
        plaintext: bytes,
        *,
        block_id: int,
        total_blocks: int,
        config: BlockConfig,
        real_experiment: bool,
    ) -> EncodedSuperBlock:
        """Compress, fragment, and protect one full independent superblock."""

        started = time.perf_counter()
        compressed = self._compressor.compress(plaintext, config.compression_id)
        chunks = fragment_bytes(compressed.data, config.fragment_size)
        block_digest = sha256_bytes(plaintext)
        header = SuperBlockHeader(
            version=PROTOCOL_VERSION,
            file_id=self._key_context.file_id,
            block_id=block_id,
            total_blocks=total_blocks,
            config_version=config.config_version,
            key_epoch=config.key_epoch,
            plain_length=len(plaintext),
            compressed_length=len(compressed.data),
            compression_id=config.compression_id,
            fragment_size=config.fragment_size,
            crypto_profile=config.crypto_profile,
            fragment_count=len(chunks),
            plain_sha256=block_digest,
        )
        frames: list[ProtectedFrame] = []
        for chunk in chunks:
            fragment_header = FragmentHeader(
                version=PROTOCOL_VERSION,
                file_id=self._key_context.file_id,
                block_id=block_id,
                sequence=chunk.sequence,
                count=chunk.count,
                config_version=config.config_version,
                key_epoch=config.key_epoch,
                compression_id=config.compression_id,
                fragment_size=config.fragment_size,
                crypto_profile=config.crypto_profile,
                plain_block_length=len(plaintext),
                compressed_block_length=len(compressed.data),
                block_sha256=block_digest,
            )
            nonce_size = nonce_size_for(config.crypto_profile)
            nonce = (
                self._nonces.allocate(
                    epoch=config.key_epoch,
                    block_id=block_id,
                    fragment_sequence=chunk.sequence,
                    plaintext=chunk.payload,
                    nonce_size=nonce_size,
                )
                if nonce_size
                else b""
            )
            protected = protect(
                config.crypto_profile,
                chunk.payload,
                fragment_header.aad(),
                self._key_context,
                config.key_epoch,
                nonce,
                real_experiment=real_experiment,
            )
            frames.append(ProtectedFrame(fragment_header, protected.nonce, protected.tag, protected.ciphertext))
        return EncodedSuperBlock(
            header=header,
            frames=tuple(frames),
            compression_elapsed_s=compressed.elapsed_s,
            processing_elapsed_s=time.perf_counter() - started,
        )

    def decode(self, encoded: EncodedSuperBlock, *, real_experiment: bool) -> tuple[bytes, float]:
        """Authenticate, decrypt, reassemble, decompress, and verify one block."""

        started = time.perf_counter()
        header = SuperBlockHeader.from_bytes(encoded.header.to_bytes())
        chunks: list[FragmentChunk] = []
        for frame in encoded.frames:
            parsed = ProtectedFrame.from_bytes(frame.to_bytes())
            fragment = parsed.header
            expected = (
                fragment.file_id == header.file_id
                and fragment.block_id == header.block_id
                and fragment.count == header.fragment_count
                and fragment.config_version == header.config_version
                and fragment.key_epoch == header.key_epoch
                and fragment.compression_id == header.compression_id
                and fragment.fragment_size == header.fragment_size
                and fragment.crypto_profile == header.crypto_profile
                and fragment.plain_block_length == header.plain_length
                and fragment.compressed_block_length == header.compressed_length
                and fragment.block_sha256 == header.plain_sha256
            )
            if not expected:
                raise ValueError("fragment metadata does not match superblock header")
            plaintext = unprotect(
                fragment.crypto_profile,
                ProtectedBytes(parsed.nonce, parsed.ciphertext, parsed.tag),
                fragment.aad(),
                self._key_context,
                fragment.key_epoch,
                real_experiment=real_experiment,
            )
            if len(plaintext) > fragment.fragment_size:
                raise ValueError("decrypted fragment exceeds declared logical size")
            chunks.append(FragmentChunk(fragment.sequence, fragment.count, plaintext))
        compressed = reassemble_fragments(chunks, header.fragment_count)
        if len(compressed) != header.compressed_length:
            raise ValueError("compressed block length mismatch")
        recovered = self._compressor.decompress(compressed, header.compression_id, header.plain_length).data
        if sha256_bytes(recovered) != header.plain_sha256:
            raise ValueError("superblock SHA-256 mismatch")
        return recovered, time.perf_counter() - started


class LoopbackTransferEngine:
    """Execute the full data path locally without claiming network measurements."""

    def __init__(
        self,
        *,
        superblock_size: int,
        compression_levels: Mapping[int, int],
        security_policy: SecurityPolicy,
        transport_profile: TransportSecurityProfile = TransportSecurityProfile.NONE,
        transport_evidence: TransportSecurityEvidence | None = None,
        real_experiment: bool = True,
    ) -> None:
        if superblock_size not in (1048576, 2097152, 4194304, 8388608):
            raise ValueError("superblock_size must be 1, 2, 4, or 8 MiB")
        self.superblock_size = superblock_size
        self.compression_levels = dict(compression_levels)
        self.transport_profile = TransportSecurityProfile(transport_profile)
        self.security_policy = security_policy
        self.transport_evidence = transport_evidence or TransportSecurityEvidence.none("loopback")
        if self.transport_evidence.profile is not self.transport_profile:
            raise ValueError("transport_profile must match transport security evidence")
        if self.transport_profile is not TransportSecurityProfile.NONE:
            raise ValueError("loopback cannot claim evidence from a TLS/QUIC channel")
        self.security_validator = SecurityValidator()
        self.real_experiment = real_experiment

    @staticmethod
    def _default_decision(block_id: int, _plaintext: bytes) -> BlockConfig:
        return BlockConfig(
            compression_id=2,
            fragment_size=65536,
            crypto_profile=ApplicationCryptoProfile.AES_256_GCM,
            config_version=block_id + 1,
            key_epoch=0,
        )

    def transfer(
        self,
        source: str | Path,
        destination: str | Path,
        *,
        decision: DecisionFunction | None = None,
        file_key: bytes | None = None,
        file_id: str | None = None,
        logger: JsonEventLogger | None = None,
    ) -> LoopbackTransferReport:
        """Transfer real bytes through all transforms and atomically publish output."""

        source_path = Path(source)
        destination_path = Path(destination)
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        if source_path.resolve() == destination_path.resolve():
            raise ValueError("source and destination must be different paths")
        self.security_validator.require_transport(
            policy=self.security_policy,
            transport=self.transport_evidence,
            real_experiment=self.real_experiment,
        )
        file_size = source_path.stat().st_size
        if file_size > 1 << 50:
            raise ValueError("source exceeds protocol file-size limit")
        source_digest = sha256_file(source_path)
        actual_file_id = file_id or secrets.token_hex(16)
        actual_key = bytes(file_key) if file_key is not None else secrets.token_bytes(32)
        key_context = KeyContext(actual_key, actual_file_id)
        processor = SuperBlockProcessor(self.compression_levels, key_context)
        block_count = math.ceil(file_size / self.superblock_size) if file_size else 0
        manifest = FileManifest(
            version=PROTOCOL_VERSION,
            file_id=actual_file_id,
            file_size=file_size,
            superblock_size=self.superblock_size,
            block_count=block_count,
            sha256=source_digest,
            transport_profile=self.transport_profile,
        )
        manifest = FileManifest.from_bytes(manifest.to_bytes())
        choose = decision or self._default_decision
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination_path.with_name(destination_path.name + ".sacf.partial")
        metrics: list[BlockMetrics] = []
        previous_config: BlockConfig | None = None
        started = time.perf_counter()
        try:
            with source_path.open("rb") as reader, temporary.open("wb") as writer:
                for block_id in range(block_count):
                    plaintext = reader.read(self.superblock_size)
                    if not plaintext:
                        raise IOError("source ended before declared file size")
                    config = choose(block_id, plaintext)
                    if not isinstance(config, BlockConfig):
                        raise TypeError("decision function must return BlockConfig")
                    self.security_validator.require_config(
                        config,
                        policy=self.security_policy,
                        transport=self.transport_evidence,
                        real_experiment=self.real_experiment,
                    )
                    if previous_config is not None:
                        if config.config_version < previous_config.config_version:
                            raise ValueError("config_version rolled back")
                        changed = (
                            config.compression_id,
                            config.fragment_size,
                            config.crypto_profile,
                            config.key_epoch,
                        ) != (
                            previous_config.compression_id,
                            previous_config.fragment_size,
                            previous_config.crypto_profile,
                            previous_config.key_epoch,
                        )
                        if changed and config.config_version <= previous_config.config_version:
                            raise ValueError("changed configuration requires a higher config_version")
                        if config.key_epoch < previous_config.key_epoch:
                            raise ValueError("key_epoch rolled back")
                    update = ConfigUpdate(
                        version=PROTOCOL_VERSION,
                        file_id=actual_file_id,
                        config_version=config.config_version,
                        effective_block_id=block_id,
                        compression_id=config.compression_id,
                        fragment_size=config.fragment_size,
                        crypto_profile=config.crypto_profile,
                        key_epoch=config.key_epoch,
                    )
                    update = ConfigUpdate.from_bytes(update.to_bytes())
                    ack = ConfigAck(
                        version=PROTOCOL_VERSION,
                        file_id=actual_file_id,
                        config_version=update.config_version,
                        effective_block_id=update.effective_block_id,
                        accepted=True,
                        reason="",
                    )
                    if not ConfigAck.from_bytes(ack.to_bytes()).accepted:
                        raise RuntimeError("receiver rejected configuration")

                    encoded = processor.encode(
                        plaintext,
                        block_id=block_id,
                        total_blocks=block_count,
                        config=config,
                        real_experiment=self.real_experiment,
                    )
                    wire_copy = EncodedSuperBlock(
                        header=SuperBlockHeader.from_bytes(encoded.header.to_bytes()),
                        frames=tuple(ProtectedFrame.from_bytes(frame.to_bytes()) for frame in encoded.frames),
                        compression_elapsed_s=encoded.compression_elapsed_s,
                        processing_elapsed_s=encoded.processing_elapsed_s,
                    )
                    recovered, decode_s = processor.decode(wire_copy, real_experiment=self.real_experiment)
                    writer.write(recovered)
                    block_metric = BlockMetrics(
                        block_id=block_id,
                        config_version=config.config_version,
                        compression_id=config.compression_id,
                        fragment_size=config.fragment_size,
                        crypto_profile=config.crypto_profile.value,
                        plain_bytes=len(plaintext),
                        compressed_bytes=encoded.header.compressed_length,
                        fragment_count=encoded.header.fragment_count,
                        wire_bytes=encoded.wire_bytes,
                        compression_s=encoded.compression_elapsed_s,
                        encode_s=encoded.processing_elapsed_s,
                        decode_s=decode_s,
                    )
                    metrics.append(block_metric)
                    if logger is not None:
                        logger.log("block_complete", **block_metric.to_dict())
                    previous_config = config
                if reader.read(1):
                    raise IOError("source grew while being transferred")
                writer.flush()
                os.fsync(writer.fileno())
            os.replace(temporary, destination_path)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

        destination_digest = sha256_file(destination_path)
        result = TransferResult(
            version=PROTOCOL_VERSION,
            file_id=actual_file_id,
            completed=destination_path.stat().st_size == file_size and destination_digest == source_digest,
            bytes_written=destination_path.stat().st_size,
            blocks_completed=len(metrics),
            source_sha256=source_digest,
            destination_sha256=destination_digest,
            failure_reason="" if destination_digest == source_digest else "end-to-end SHA-256 mismatch",
        )
        result = TransferResult.from_bytes(result.to_bytes())
        if not result.completed:
            raise IOError(result.failure_reason)
        elapsed = time.perf_counter() - started
        if logger is not None:
            logger.log(
                "transfer_complete",
                file_id=actual_file_id,
                bytes_written=result.bytes_written,
                blocks_completed=result.blocks_completed,
                source_sha256=result.source_sha256,
                destination_sha256=result.destination_sha256,
                elapsed_s=elapsed,
            )
        return LoopbackTransferReport(manifest, result, tuple(metrics), elapsed)
