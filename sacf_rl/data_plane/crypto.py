"""Application crypto profiles backed by named, truthfully reported libraries."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import importlib.util

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from sacf_rl.data_plane.keys import KeyContext
from sacf_rl.data_plane.models import ApplicationCryptoProfile


class CryptoUnavailableError(RuntimeError):
    """Raised when a selected profile lacks an approved backend."""


class AuthenticationError(ValueError):
    """Raised before plaintext is released when authentication fails."""


@dataclass(frozen=True, slots=True)
class ProtectedBytes:
    """Ciphertext plus explicit nonce and authentication tag."""

    nonce: bytes
    ciphertext: bytes
    tag: bytes


@dataclass(frozen=True, slots=True)
class CryptoAvailability:
    """Availability and experiment eligibility of one named profile."""

    available: bool
    authenticated: bool
    tag_bits: int
    real_experiment: bool
    reason: str


def _has_gmssl() -> bool:
    return importlib.util.find_spec("gmssl.sm4") is not None


def profile_availability(profile: ApplicationCryptoProfile) -> CryptoAvailability:
    """Return conservative backend status; no algorithm substitution occurs."""

    gmssl = _has_gmssl()
    sm3 = "sm3" in hashlib.algorithms_available
    values = {
        ApplicationCryptoProfile.NONE: CryptoAvailability(True, False, 0, True, "no application protection"),
        ApplicationCryptoProfile.SM4_CTR: CryptoAvailability(gmssl, False, 0, gmssl, "gmssl SM4 block primitive" if gmssl else "gmssl absent"),
        ApplicationCryptoProfile.SM4_CBC: CryptoAvailability(gmssl, False, 0, gmssl, "gmssl SM4-CBC" if gmssl else "gmssl absent"),
        ApplicationCryptoProfile.SM4_CBC_HMAC_SM3: CryptoAvailability(
            gmssl and sm3,
            True,
            256,
            gmssl and sm3,
            "Encrypt-then-MAC using gmssl SM4-CBC and OpenSSL SM3" if gmssl and sm3 else "SM4 or SM3 backend absent",
        ),
        ApplicationCryptoProfile.SM4_GCM: CryptoAvailability(
            False,
            True,
            128,
            False,
            "no vetted SM4-GCM library backend; hand-written GHASH is forbidden",
        ),
        ApplicationCryptoProfile.AES_256_GCM: CryptoAvailability(
            True,
            True,
            128,
            True,
            "cryptography AESGCM; explicitly not SM4",
        ),
        ApplicationCryptoProfile.MOCK_AEAD: CryptoAvailability(
            True,
            True,
            256,
            False,
            "deterministic test-only construction; excluded from real experiments",
        ),
    }
    return values[ApplicationCryptoProfile(profile)]


def nonce_size_for(profile: ApplicationCryptoProfile) -> int:
    """Return the nonce/IV length required by the named profile."""

    profile = ApplicationCryptoProfile(profile)
    if profile is ApplicationCryptoProfile.NONE:
        return 0
    if profile is ApplicationCryptoProfile.AES_256_GCM:
        return 12
    return 16


def _require_available(profile: ApplicationCryptoProfile, real_experiment: bool) -> None:
    status = profile_availability(profile)
    if not status.available:
        raise CryptoUnavailableError(f"{profile.value}: {status.reason}")
    if real_experiment and not status.real_experiment:
        raise CryptoUnavailableError(f"{profile.value} is excluded from real experiments: {status.reason}")


def _sm4_cbc(encrypt: bool, key: bytes, iv: bytes, data: bytes) -> bytes:
    if len(key) != 16 or len(iv) != 16:
        raise ValueError("SM4-CBC requires a 16-byte key and IV")
    if not encrypt and (not data or len(data) % 16):
        raise AuthenticationError("invalid SM4-CBC ciphertext length")
    from gmssl.sm4 import CryptSM4, SM4_DECRYPT, SM4_ENCRYPT

    cipher = CryptSM4()
    cipher.set_key(key, SM4_ENCRYPT if encrypt else SM4_DECRYPT)
    try:
        return bytes(cipher.crypt_cbc(iv, data))
    except (IndexError, TypeError, ValueError) as exc:
        raise AuthenticationError("SM4-CBC processing failed") from exc


def _sm4_ctr(key: bytes, nonce: bytes, data: bytes) -> bytes:
    if len(key) != 16 or len(nonce) != 16:
        raise ValueError("SM4-CTR requires a 16-byte key and counter nonce")
    from gmssl.sm4 import CryptSM4, SM4_ENCRYPT

    cipher = CryptSM4(padding_mode=-1)
    cipher.set_key(key, SM4_ENCRYPT)
    initial = int.from_bytes(nonce, "big")
    output = bytearray()
    for offset in range(0, len(data), 16):
        counter = ((initial + offset // 16) % (1 << 128)).to_bytes(16, "big")
        key_stream = bytes(cipher.crypt_ecb(counter))
        block = data[offset : offset + 16]
        output.extend(left ^ right for left, right in zip(block, key_stream[: len(block)], strict=True))
    return bytes(output)


def _mac_input(aad: bytes, nonce: bytes, ciphertext: bytes) -> bytes:
    return (
        len(aad).to_bytes(8, "big")
        + aad
        + len(nonce).to_bytes(2, "big")
        + nonce
        + len(ciphertext).to_bytes(8, "big")
        + ciphertext
    )


def _mock_stream(key: bytes, nonce: bytes, length: int) -> bytes:
    output = bytearray()
    counter = 0
    while len(output) < length:
        output.extend(hmac.new(key, b"MOCK-AEAD\x00" + nonce + counter.to_bytes(8, "big"), hashlib.sha256).digest())
        counter += 1
    return bytes(output[:length])


def protect(
    profile: ApplicationCryptoProfile,
    plaintext: bytes,
    aad: bytes,
    key_context: KeyContext,
    epoch: int,
    nonce: bytes,
    *,
    real_experiment: bool = False,
) -> ProtectedBytes:
    """Protect one immutable fragment with the explicitly named profile."""

    profile = ApplicationCryptoProfile(profile)
    _require_available(profile, real_experiment)
    if len(nonce) != nonce_size_for(profile):
        raise ValueError(f"{profile.value} requires a {nonce_size_for(profile)}-byte nonce")
    if profile is ApplicationCryptoProfile.NONE:
        return ProtectedBytes(b"", bytes(plaintext), b"")

    if profile is ApplicationCryptoProfile.SM4_CTR:
        ciphertext = _sm4_ctr(key_context.derive(epoch, "enc", 16), nonce, plaintext)
        return ProtectedBytes(nonce, ciphertext, b"")

    if profile in {ApplicationCryptoProfile.SM4_CBC, ApplicationCryptoProfile.SM4_CBC_HMAC_SM3}:
        ciphertext = _sm4_cbc(True, key_context.derive(epoch, "enc", 16), nonce, plaintext)
        if profile is ApplicationCryptoProfile.SM4_CBC:
            return ProtectedBytes(nonce, ciphertext, b"")
        mac_key = key_context.derive(epoch, "auth", 32)
        tag = hmac.new(mac_key, _mac_input(aad, nonce, ciphertext), digestmod="sm3").digest()
        return ProtectedBytes(nonce, ciphertext, tag)

    if profile is ApplicationCryptoProfile.AES_256_GCM:
        combined = AESGCM(key_context.derive(epoch, "enc", 32)).encrypt(nonce, plaintext, aad)
        return ProtectedBytes(nonce, combined[:-16], combined[-16:])

    if profile is ApplicationCryptoProfile.MOCK_AEAD:
        enc_key = key_context.derive(epoch, "enc", 32)
        stream = _mock_stream(enc_key, nonce, len(plaintext))
        ciphertext = bytes(left ^ right for left, right in zip(plaintext, stream, strict=True))
        tag = hmac.new(key_context.derive(epoch, "auth", 32), _mac_input(aad, nonce, ciphertext), hashlib.sha256).digest()
        return ProtectedBytes(nonce, ciphertext, tag)

    raise CryptoUnavailableError(f"{profile.value} has no approved implementation")


def unprotect(
    profile: ApplicationCryptoProfile,
    protected: ProtectedBytes,
    aad: bytes,
    key_context: KeyContext,
    epoch: int,
    *,
    real_experiment: bool = False,
) -> bytes:
    """Authenticate before decryption and release plaintext only on success."""

    profile = ApplicationCryptoProfile(profile)
    _require_available(profile, real_experiment)
    if len(protected.nonce) != nonce_size_for(profile):
        raise AuthenticationError("invalid nonce length")
    if profile is ApplicationCryptoProfile.NONE:
        if protected.tag:
            raise AuthenticationError("NONE profile must not carry a tag")
        return bytes(protected.ciphertext)

    if profile is ApplicationCryptoProfile.SM4_CTR:
        if protected.tag:
            raise AuthenticationError("SM4-CTR profile must not carry a tag")
        return _sm4_ctr(key_context.derive(epoch, "enc", 16), protected.nonce, protected.ciphertext)

    if profile is ApplicationCryptoProfile.SM4_CBC:
        if protected.tag:
            raise AuthenticationError("SM4-CBC profile must not carry a tag")
        return _sm4_cbc(False, key_context.derive(epoch, "enc", 16), protected.nonce, protected.ciphertext)

    if profile is ApplicationCryptoProfile.SM4_CBC_HMAC_SM3:
        expected = hmac.new(
            key_context.derive(epoch, "auth", 32),
            _mac_input(aad, protected.nonce, protected.ciphertext),
            digestmod="sm3",
        ).digest()
        if not hmac.compare_digest(expected, protected.tag):
            raise AuthenticationError("SM4-CBC-HMAC-SM3 authentication failed")
        return _sm4_cbc(False, key_context.derive(epoch, "enc", 16), protected.nonce, protected.ciphertext)

    if profile is ApplicationCryptoProfile.AES_256_GCM:
        if len(protected.tag) != 16:
            raise AuthenticationError("AES-256-GCM tag must be 128 bits")
        try:
            return AESGCM(key_context.derive(epoch, "enc", 32)).decrypt(
                protected.nonce,
                protected.ciphertext + protected.tag,
                aad,
            )
        except InvalidTag as exc:
            raise AuthenticationError("AES-256-GCM authentication failed") from exc

    if profile is ApplicationCryptoProfile.MOCK_AEAD:
        expected = hmac.new(
            key_context.derive(epoch, "auth", 32),
            _mac_input(aad, protected.nonce, protected.ciphertext),
            hashlib.sha256,
        ).digest()
        if not hmac.compare_digest(expected, protected.tag):
            raise AuthenticationError("MOCK_AEAD authentication failed")
        stream = _mock_stream(key_context.derive(epoch, "enc", 32), protected.nonce, len(protected.ciphertext))
        return bytes(left ^ right for left, right in zip(protected.ciphertext, stream, strict=True))

    raise CryptoUnavailableError(f"{profile.value} has no approved implementation")
