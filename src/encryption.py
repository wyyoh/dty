"""Per-fragment SM4 security profiles for the Route-B ACFE model.

The model separates *security capabilities* from performance cost.  A mode is
first checked against a requirement vector; only compliant candidates should be
evaluated by the optimizer.  Encryption is applied independently to each
fragment, so IV/nonce, authentication tag, padding, and per-call startup costs
all couple the encryption choice to the fragmentation decision.

The default cost coefficients are explicit analytical-model assumptions.  They
are replaced by values from the calibration artifact when supplied by callers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping


BYTES_PER_MB = 1024 * 1024


@dataclass(frozen=True)
class SecurityRequirement:
    """Hard security constraints requested by a transfer."""

    requirement_id: str
    name: str
    confidentiality: bool = True
    integrity: bool = False
    authentication: bool = False
    peer_authentication: bool = False
    forward_secrecy: bool = False
    minimum_tag_bits: int = 0
    compression_permitted: bool = True


SECURITY_REQUIREMENTS: dict[str, SecurityRequirement] = {
    "CONF": SecurityRequirement("CONF", "confidentiality only"),
    "AEAD": SecurityRequirement(
        "AEAD", "authenticated encryption", integrity=True,
        authentication=True, minimum_tag_bits=128,
    ),
    "AEAD_FS": SecurityRequirement(
        "AEAD_FS", "authenticated encryption with forward secrecy",
        integrity=True, authentication=True, peer_authentication=True,
        forward_secrecy=True,
        minimum_tag_bits=128,
    ),
    "AEAD_NO_COMP": SecurityRequirement(
        "AEAD_NO_COMP", "AEAD with compression disabled for sensitive mixed content",
        integrity=True, authentication=True, minimum_tag_bits=128,
        compression_permitted=False,
    ),
}

LEGACY_REQUIREMENT_MAP = {1: "CONF", 2: "AEAD", 3: "AEAD_FS"}


def resolve_security_requirement(
    requirement: int | str | SecurityRequirement,
) -> SecurityRequirement:
    """Resolve legacy integer or named requirements to a capability vector."""

    if isinstance(requirement, SecurityRequirement):
        return requirement
    if isinstance(requirement, int):
        try:
            requirement = LEGACY_REQUIREMENT_MAP[requirement]
        except KeyError as exc:
            raise ValueError("security requirement integer must be one of {1, 2, 3}.") from exc
    try:
        return SECURITY_REQUIREMENTS[str(requirement)]
    except KeyError as exc:
        supported = ", ".join(SECURITY_REQUIREMENTS)
        raise ValueError(f"Unsupported security requirement: {requirement}. Supported: {supported}") from exc


@dataclass(frozen=True)
class SecurityCapabilities:
    """Security properties supplied by one candidate construction."""

    confidentiality: bool
    integrity: bool
    authentication: bool
    peer_authentication: bool
    forward_secrecy: bool
    tag_bits: int
    nonce_unique_required: bool = True

    def failure_reasons(self, requirement: SecurityRequirement) -> tuple[str, ...]:
        failures: list[str] = []
        for field_name in (
            "confidentiality",
            "integrity",
            "authentication",
            "peer_authentication",
            "forward_secrecy",
        ):
            if getattr(requirement, field_name) and not getattr(self, field_name):
                failures.append(field_name)
        if self.tag_bits < requirement.minimum_tag_bits:
            failures.append(f"tag_bits<{requirement.minimum_tag_bits}")
        return tuple(failures)

    def satisfies(self, requirement: SecurityRequirement) -> bool:
        return not self.failure_reasons(requirement)


@dataclass(frozen=True)
class EncryptionModeProfile:
    """Cost and wire-format profile of a per-fragment construction."""

    mode_name: str
    legacy_security_level: int
    encryption_cost_per_MB: float
    decryption_cost_per_MB: float
    startup_cost_per_fragment_seconds: float
    nonce_bytes_per_fragment: int
    tag_bytes_per_fragment: int
    block_size_bytes: int
    padded: bool
    capabilities: SecurityCapabilities
    handshake_round_trips: float = 0.0
    handshake_bytes: int = 0
    cost_source: str = "route_b_initial_model_assumption"

    @property
    def authenticated(self) -> bool:
        return self.capabilities.authentication


@dataclass(frozen=True)
class EncryptionResult:
    """Per-fragment encryption cost, expansion, and security outcome."""

    mode_name: str
    payload_size_bytes: int
    fragment_count: int
    ciphertext_size_bytes: int
    crypto_overhead_bytes: int
    encryption_time_seconds: float
    decryption_time_seconds: float
    security_level: int
    capabilities: SecurityCapabilities
    security_compliance: bool
    security_failure_reasons: tuple[str, ...]
    handshake_round_trips: float
    handshake_bytes: int
    cost_source: str

    @property
    def encryption_time(self) -> float:
        return self.encryption_time_seconds

    @property
    def authenticated(self) -> bool:
        return self.capabilities.authentication


class EncryptionModel:
    """Estimate independent encryption/authentication for every fragment."""

    DEFAULT_PROFILES: Mapping[str, EncryptionModeProfile] = {
        "SM4-CTR": EncryptionModeProfile(
            "SM4-CTR", 1, 0.0030, 0.0030, 0.000010, 16, 0, 1, False,
            SecurityCapabilities(True, False, False, False, False, 0),
        ),
        "SM4-CBC": EncryptionModeProfile(
            "SM4-CBC", 1, 0.0050, 0.0050, 0.000015, 16, 0, 16, True,
            SecurityCapabilities(True, False, False, False, False, 0),
        ),
        "SM4-CBC-HMAC-SM3": EncryptionModeProfile(
            "SM4-CBC-HMAC-SM3", 2, 0.0080, 0.0080, 0.000030, 16, 32, 16, True,
            SecurityCapabilities(True, True, True, False, False, 256),
        ),
        "SM4-GCM": EncryptionModeProfile(
            "SM4-GCM", 2, 0.0070, 0.0070, 0.000020, 12, 16, 1, False,
            SecurityCapabilities(True, True, True, False, False, 128),
        ),
        "TLS13-SM4-GCM-SM3": EncryptionModeProfile(
            "TLS13-SM4-GCM-SM3", 3, 0.0070, 0.0070, 0.000020, 12, 16, 1, False,
            SecurityCapabilities(True, True, True, True, True, 128),
            handshake_round_trips=1.0,
            handshake_bytes=2500,
        ),
    }

    def __init__(self, profiles: Mapping[str, EncryptionModeProfile] | None = None) -> None:
        self.profiles = dict(profiles or self.DEFAULT_PROFILES)

    @classmethod
    def from_calibration(cls, calibration_path: str | Path) -> "EncryptionModel":
        """Load measured cost coefficients while preserving security semantics.

        The calibration artifact may alter only performance coefficients.  Wire
        overhead and capability declarations remain code-controlled, preventing
        a benchmark file from silently weakening a security requirement.
        """

        calibration_path = Path(calibration_path)
        payload = json.loads(calibration_path.read_text(encoding="utf-8"))
        measured = payload.get("crypto_profiles")
        if not isinstance(measured, dict):
            raise ValueError("Calibration artifact must contain crypto_profiles.")
        profiles: dict[str, EncryptionModeProfile] = {}
        for mode_name, default in cls.DEFAULT_PROFILES.items():
            try:
                row = measured[mode_name]
            except KeyError as exc:
                raise ValueError(f"Calibration is missing mode {mode_name}.") from exc
            profiles[mode_name] = EncryptionModeProfile(
                mode_name=default.mode_name,
                legacy_security_level=default.legacy_security_level,
                encryption_cost_per_MB=float(row["encryption_cost_per_MB"]),
                decryption_cost_per_MB=float(row["decryption_cost_per_MB"]),
                startup_cost_per_fragment_seconds=float(
                    row["startup_cost_per_fragment_seconds"]
                ),
                nonce_bytes_per_fragment=default.nonce_bytes_per_fragment,
                tag_bytes_per_fragment=default.tag_bytes_per_fragment,
                block_size_bytes=default.block_size_bytes,
                padded=default.padded,
                capabilities=default.capabilities,
                handshake_round_trips=default.handshake_round_trips,
                handshake_bytes=default.handshake_bytes,
                cost_source=f"measured:{calibration_path.as_posix()}",
            )
        return cls(profiles=profiles)

    def get_profile(self, mode_name: str) -> EncryptionModeProfile:
        try:
            return self.profiles[mode_name]
        except KeyError as exc:
            supported = ", ".join(sorted(self.profiles))
            raise ValueError(f"Unsupported encryption mode: {mode_name}. Supported: {supported}") from exc

    def mode_failure_reasons(
        self, mode_name: str, requirement: int | str | SecurityRequirement,
    ) -> tuple[str, ...]:
        req = resolve_security_requirement(requirement)
        return self.get_profile(mode_name).capabilities.failure_reasons(req)

    def is_mode_compliant(
        self, mode_name: str, requirement: int | str | SecurityRequirement,
    ) -> bool:
        return not self.mode_failure_reasons(mode_name, requirement)

    @staticmethod
    def _padding_overhead(
        *, payload_size_bytes: int, fragment_count: int,
        fragment_size_bytes: int, block_size_bytes: int,
    ) -> int:
        if block_size_bytes <= 1:
            return 0
        remaining = payload_size_bytes
        overhead = 0
        for _ in range(fragment_count):
            current = min(fragment_size_bytes, remaining)
            remaining -= current
            overhead += block_size_bytes - (current % block_size_bytes)
        return overhead

    def estimate(
        self,
        payload_size_bytes: int,
        mode_name: str,
        required_security_level: int | str | SecurityRequirement = 1,
        *,
        fragment_count: int = 1,
        fragment_size_bytes: int | None = None,
    ) -> EncryptionResult:
        if payload_size_bytes <= 0:
            raise ValueError("payload_size_bytes must be positive.")
        if fragment_count <= 0:
            raise ValueError("fragment_count must be positive.")
        if fragment_size_bytes is None:
            fragment_size_bytes = payload_size_bytes
        if fragment_size_bytes <= 0:
            raise ValueError("fragment_size_bytes must be positive.")

        requirement = resolve_security_requirement(required_security_level)
        profile = self.get_profile(mode_name)
        padding_bytes = self._padding_overhead(
            payload_size_bytes=payload_size_bytes,
            fragment_count=fragment_count,
            fragment_size_bytes=fragment_size_bytes,
            block_size_bytes=profile.block_size_bytes if profile.padded else 1,
        )
        fixed_overhead = fragment_count * (
            profile.nonce_bytes_per_fragment + profile.tag_bytes_per_fragment
        )
        crypto_overhead = padding_bytes + fixed_overhead
        ciphertext_size = payload_size_bytes + crypto_overhead
        payload_MB = payload_size_bytes / BYTES_PER_MB
        startup = fragment_count * profile.startup_cost_per_fragment_seconds
        encryption_time = startup + payload_MB * profile.encryption_cost_per_MB
        decryption_time = startup + payload_MB * profile.decryption_cost_per_MB
        failures = profile.capabilities.failure_reasons(requirement)

        return EncryptionResult(
            mode_name=profile.mode_name,
            payload_size_bytes=payload_size_bytes,
            fragment_count=fragment_count,
            ciphertext_size_bytes=ciphertext_size,
            crypto_overhead_bytes=crypto_overhead,
            encryption_time_seconds=encryption_time,
            decryption_time_seconds=decryption_time,
            security_level=profile.legacy_security_level,
            capabilities=profile.capabilities,
            security_compliance=not failures,
            security_failure_reasons=failures,
            handshake_round_trips=profile.handshake_round_trips,
            handshake_bytes=profile.handshake_bytes,
            cost_source=profile.cost_source,
        )
