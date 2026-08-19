"""Explicit file-key sources for production transfers and reproducible tests."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import hmac
import secrets
from typing import Protocol


@dataclass(frozen=True, slots=True)
class KeyProvenance:
    """Machine-readable limits attached to generated key material."""

    mode: str
    predictable: bool
    production_eligible: bool
    security_claim_eligible: bool
    purpose: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True, slots=True, repr=False)
class ProvidedFileKey:
    """Secret key bytes paired with non-secret provenance metadata."""

    key: bytes
    provenance: KeyProvenance

    def __post_init__(self) -> None:
        if len(self.key) != 32:
            raise ValueError("file keys must contain exactly 256 bits")


class FileKeyProvider(Protocol):
    """Generate one file key without exposing it through metadata."""

    def provide(self, *, transfer_id: str) -> ProvidedFileKey: ...


class SecureRandomKeyProvider:
    """Production-capable provider backed by the operating-system CSPRNG."""

    def provide(self, *, transfer_id: str) -> ProvidedFileKey:
        if not transfer_id:
            raise ValueError("transfer_id must be non-empty")
        return ProvidedFileKey(
            key=secrets.token_bytes(32),
            provenance=KeyProvenance(
                mode="secure_random",
                predictable=False,
                production_eligible=True,
                security_claim_eligible=True,
                purpose="production_or_security_validation",
            ),
        )


class DeterministicTestKeyProvider:
    """Reproducible key source whose output is never security evidence."""

    def __init__(self, seed: int) -> None:
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self._seed = seed

    def provide(self, *, transfer_id: str) -> ProvidedFileKey:
        encoded_id = transfer_id.encode("utf-8")
        if not 1 <= len(encoded_id) <= 256:
            raise ValueError("transfer_id UTF-8 length must be in [1, 256]")
        # HMAC gives stable domain separation. The integer seed remains public
        # experiment metadata, so this construction intentionally has no secrecy.
        public_seed = self._seed.to_bytes(32, "big", signed=False)
        key = hmac.new(
            public_seed,
            b"SACF-RL-DETERMINISTIC-TEST-KEY-v1\x00" + encoded_id,
            hashlib.sha256,
        ).digest()
        return ProvidedFileKey(
            key=key,
            provenance=KeyProvenance(
                mode="deterministic_test_only",
                predictable=True,
                production_eligible=False,
                security_claim_eligible=False,
                purpose="reproducible_performance_test_only",
            ),
        )


def experiment_key_provider(mode: str, *, seed: int) -> FileKeyProvider:
    """Resolve a declared experiment key mode without silent fallback."""

    if mode == "deterministic_test_only":
        return DeterministicTestKeyProvider(seed)
    if mode == "secure_random":
        return SecureRandomKeyProvider()
    raise ValueError(f"unsupported experiment key mode: {mode}")
