"""Shared data-plane enums and immutable configuration values."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from sacf_rl.common.config import ALLOWED_FRAGMENT_SIZES


class TransportSecurityProfile(str, Enum):
    """Connection-level security, outside the RL action space."""

    NONE = "NONE"
    TLS13 = "TLS13"
    QUIC_TLS13 = "QUIC_TLS13"


class ApplicationCryptoProfile(str, Enum):
    """Application-level object protection selected at block boundaries."""

    NONE = "NONE"
    SM4_CTR = "SM4_CTR"
    SM4_CBC = "SM4_CBC"
    SM4_CBC_HMAC_SM3 = "SM4_CBC_HMAC_SM3"
    SM4_GCM = "SM4_GCM"
    AES_256_GCM = "AES_256_GCM"
    MOCK_AEAD = "MOCK_AEAD"


AUTHENTICATED_PROFILES = frozenset(
    {
        ApplicationCryptoProfile.SM4_CBC_HMAC_SM3,
        ApplicationCryptoProfile.SM4_GCM,
        ApplicationCryptoProfile.AES_256_GCM,
        ApplicationCryptoProfile.MOCK_AEAD,
    }
)


@dataclass(frozen=True, slots=True)
class BlockConfig:
    """One legal data-plane configuration effective for a full superblock."""

    compression_id: int
    fragment_size: int
    crypto_profile: ApplicationCryptoProfile
    config_version: int
    key_epoch: int = 0

    def __post_init__(self) -> None:
        if self.compression_id not in (0, 1, 2, 3):
            raise ValueError(f"unsupported compression_id: {self.compression_id}")
        if self.fragment_size not in ALLOWED_FRAGMENT_SIZES:
            raise ValueError(f"unsupported fragment_size: {self.fragment_size}")
        if self.config_version < 1:
            raise ValueError("config_version must be >= 1")
        if self.key_epoch < 0:
            raise ValueError("key_epoch must be non-negative")

