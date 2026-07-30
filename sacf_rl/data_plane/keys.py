"""Purpose-separated per-file keys and monotonic nonce allocation."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import hmac
import struct


class NonceReuseError(RuntimeError):
    """Raised when one nonce coordinate is reused for different bytes."""


class NonceRollbackError(RuntimeError):
    """Raised when new allocation moves behind the sender's high-water mark."""


@dataclass(slots=True, repr=False)
class KeyContext:
    """Derive independent keys from a secret file key and public context."""

    file_key: bytes = field(repr=False)
    file_id: str

    def __post_init__(self) -> None:
        if len(self.file_key) < 16:
            raise ValueError("file_key must contain at least 128 bits")
        if not 8 <= len(self.file_id.encode("utf-8")) <= 128:
            raise ValueError("file_id UTF-8 length must be between 8 and 128 bytes")

    def derive(self, epoch: int, purpose: str, length: int) -> bytes:
        """HMAC-SHA256 counter KDF bound to file, epoch, and purpose."""

        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        if purpose not in {"enc", "auth", "nonce"}:
            raise ValueError(f"unsupported key purpose: {purpose}")
        if not 1 <= length <= 1024:
            raise ValueError("derived key length must be between 1 and 1024")
        context = (
            b"SACF-RL-KDF-v1\x00"
            + self.file_id.encode("utf-8")
            + b"\x00"
            + epoch.to_bytes(8, "big")
            + b"\x00"
            + purpose.encode("ascii")
        )
        output = bytearray()
        counter = 1
        while len(output) < length:
            output.extend(hmac.new(self.file_key, context + counter.to_bytes(4, "big"), hashlib.sha256).digest())
            counter += 1
        return bytes(output[:length])


class NonceManager:
    """Allocate deterministic unique nonces with retransmission-safe reuse."""

    def __init__(self, key_context: KeyContext) -> None:
        self._context = key_context
        self._allocations: dict[tuple[int, int, int, int], tuple[bytes, bytes]] = {}
        self._nonce_owners: dict[bytes, tuple[int, int, int, int]] = {}
        self._high_water: tuple[int, int, int] | None = None

    def allocate(
        self,
        *,
        epoch: int,
        block_id: int,
        fragment_sequence: int,
        plaintext: bytes,
        nonce_size: int,
    ) -> bytes:
        """Return the same nonce only for an identical immutable fragment."""

        if min(epoch, block_id, fragment_sequence) < 0:
            raise ValueError("nonce coordinates must be non-negative")
        if nonce_size not in (12, 16):
            raise ValueError("nonce_size must be 12 or 16 bytes")
        coordinate = (epoch, block_id, fragment_sequence, nonce_size)
        plaintext_digest = hashlib.sha256(plaintext).digest()
        existing = self._allocations.get(coordinate)
        if existing is not None:
            previous_digest, nonce = existing
            if not hmac.compare_digest(previous_digest, plaintext_digest):
                raise NonceReuseError("nonce coordinate reused for different plaintext")
            return nonce

        position = (epoch, block_id, fragment_sequence)
        if self._high_water is not None and position <= self._high_water:
            raise NonceRollbackError(
                f"new nonce position {position} does not exceed high-water mark {self._high_water}"
            )
        key = self._context.derive(epoch, "nonce", 32)
        material = (
            b"SACF-RL-NONCE-v1\x00"
            + self._context.file_id.encode("utf-8")
            + struct.pack(">QQQI", epoch, block_id, fragment_sequence, nonce_size)
        )
        nonce = hmac.new(key, material, hashlib.sha256).digest()[:nonce_size]
        owner = self._nonce_owners.get(nonce)
        if owner is not None and owner != coordinate:
            raise NonceReuseError("derived nonce collision")
        self._allocations[coordinate] = (plaintext_digest, nonce)
        self._nonce_owners[nonce] = coordinate
        self._high_water = position
        return nonce

    @property
    def allocation_count(self) -> int:
        return len(self._allocations)

