from __future__ import annotations

import pytest

from sacf_rl.data_plane.crypto import (
    AuthenticationError,
    CryptoUnavailableError,
    ProtectedBytes,
    nonce_size_for,
    profile_availability,
    protect,
    unprotect,
)
from sacf_rl.data_plane.keys import KeyContext
from sacf_rl.data_plane.models import ApplicationCryptoProfile


@pytest.mark.parametrize(
    "profile",
    [
        ApplicationCryptoProfile.NONE,
        ApplicationCryptoProfile.SM4_CTR,
        ApplicationCryptoProfile.SM4_CBC,
        ApplicationCryptoProfile.SM4_CBC_HMAC_SM3,
        ApplicationCryptoProfile.AES_256_GCM,
        ApplicationCryptoProfile.MOCK_AEAD,
    ],
)
def test_available_profiles_round_trip(profile: ApplicationCryptoProfile) -> None:
    context = KeyContext(b"secret-file-key" * 2, "crypto-file-0001")
    nonce = bytes(range(nonce_size_for(profile)))
    aad = b"canonical-fragment-header"
    plaintext = b"not block aligned" * 9
    encrypted = protect(profile, plaintext, aad, context, 0, nonce, real_experiment=False)
    assert unprotect(profile, encrypted, aad, context, 0, real_experiment=False) == plaintext


@pytest.mark.parametrize(
    "profile",
    [
        ApplicationCryptoProfile.SM4_CBC_HMAC_SM3,
        ApplicationCryptoProfile.AES_256_GCM,
        ApplicationCryptoProfile.MOCK_AEAD,
    ],
)
def test_authenticated_profiles_reject_ciphertext_tag_and_aad_tamper(profile: ApplicationCryptoProfile) -> None:
    context = KeyContext(b"secret-file-key" * 2, "crypto-file-0002")
    nonce = b"n" * nonce_size_for(profile)
    encrypted = protect(profile, b"payload", b"aad", context, 0, nonce)
    tampered_ciphertext = ProtectedBytes(
        encrypted.nonce,
        bytes([encrypted.ciphertext[0] ^ 1]) + encrypted.ciphertext[1:],
        encrypted.tag,
    )
    with pytest.raises(AuthenticationError):
        unprotect(profile, tampered_ciphertext, b"aad", context, 0)
    tampered_tag = ProtectedBytes(encrypted.nonce, encrypted.ciphertext, encrypted.tag[:-1] + bytes([encrypted.tag[-1] ^ 1]))
    with pytest.raises(AuthenticationError):
        unprotect(profile, tampered_tag, b"aad", context, 0)
    with pytest.raises(AuthenticationError):
        unprotect(profile, encrypted, b"other-aad", context, 0)


def test_aes_gcm_is_real_eligible_and_named_distinctly() -> None:
    status = profile_availability(ApplicationCryptoProfile.AES_256_GCM)
    assert status.available and status.real_experiment and status.authenticated
    assert "not SM4" in status.reason


def test_sm4_gcm_is_hard_unavailable() -> None:
    status = profile_availability(ApplicationCryptoProfile.SM4_GCM)
    assert not status.available
    with pytest.raises(CryptoUnavailableError, match="hand-written GHASH"):
        protect(
            ApplicationCryptoProfile.SM4_GCM,
            b"payload",
            b"aad",
            KeyContext(b"k" * 32, "crypto-file-0003"),
            0,
            b"n" * 16,
        )


def test_mock_profile_is_excluded_from_real_experiment() -> None:
    with pytest.raises(CryptoUnavailableError, match="excluded"):
        protect(
            ApplicationCryptoProfile.MOCK_AEAD,
            b"payload",
            b"aad",
            KeyContext(b"k" * 32, "crypto-file-0004"),
            0,
            b"n" * 16,
            real_experiment=True,
        )

