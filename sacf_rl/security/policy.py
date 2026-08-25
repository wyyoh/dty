"""Security capability vectors and one validator shared by every transfer path."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import asyncio
import ssl
from typing import Iterable, Mapping

from sacf_rl.data_plane.crypto import profile_availability
from sacf_rl.data_plane.models import ApplicationCryptoProfile, BlockConfig, TransportSecurityProfile


@dataclass(frozen=True, slots=True)
class SecurityCapabilities:
    """Security properties supplied by a layer or required by a policy.

    For a requirement vector, ``tag_bits`` is the minimum acceptable tag size.
    For a supplied vector, it is the effective authentication-tag size.
    """

    confidentiality: bool = False
    data_integrity: bool = False
    data_authentication: bool = False
    peer_authentication: bool = False
    forward_secrecy: bool = False
    tag_bits: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.tag_bits, int) or isinstance(self.tag_bits, bool) or self.tag_bits < 0:
            raise ValueError("tag_bits must be a non-negative integer")

    def combine(self, other: "SecurityCapabilities") -> "SecurityCapabilities":
        """Combine independently supplied application and transport capabilities."""

        return SecurityCapabilities(
            confidentiality=self.confidentiality or other.confidentiality,
            data_integrity=self.data_integrity or other.data_integrity,
            data_authentication=self.data_authentication or other.data_authentication,
            peer_authentication=self.peer_authentication or other.peer_authentication,
            forward_secrecy=self.forward_secrecy or other.forward_secrecy,
            tag_bits=max(self.tag_bits, other.tag_bits),
        )

    def missing(self, required: "SecurityCapabilities", *, prefix: str = "") -> tuple[str, ...]:
        """Return stable failure codes for requirements this vector does not meet."""

        failures: list[str] = []
        for name in (
            "confidentiality",
            "data_integrity",
            "data_authentication",
            "peer_authentication",
            "forward_secrecy",
        ):
            if getattr(required, name) and not getattr(self, name):
                failures.append(f"{prefix}{name}")
        if self.tag_bits < required.tag_bits:
            failures.append(f"{prefix}minimum_tag_bits")
        return tuple(failures)

    def to_dict(self) -> dict[str, bool | int]:
        return {
            "confidentiality": self.confidentiality,
            "data_integrity": self.data_integrity,
            "data_authentication": self.data_authentication,
            "peer_authentication": self.peer_authentication,
            "forward_secrecy": self.forward_secrecy,
            "tag_bits": self.tag_bits,
        }

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object], name: str) -> "SecurityCapabilities":
        expected = {
            "confidentiality", "data_integrity", "data_authentication",
            "peer_authentication", "forward_secrecy", "tag_bits",
        }
        unknown = set(raw) - expected
        if unknown:
            raise ValueError(f"{name} contains unknown fields: {sorted(unknown)}")
        values: dict[str, bool | int] = {}
        for field_name in expected - {"tag_bits"}:
            value = raw.get(field_name, False)
            if not isinstance(value, bool):
                raise ValueError(f"{name}.{field_name} must be boolean")
            values[field_name] = value
        tag_bits = raw.get("tag_bits", 0)
        if not isinstance(tag_bits, int) or isinstance(tag_bits, bool) or tag_bits < 0:
            raise ValueError(f"{name}.tag_bits must be a non-negative integer")
        values["tag_bits"] = tag_bits
        return cls(**values)  # type: ignore[arg-type]


_EVIDENCE_ISSUER = object()


def _tls_tag_bits(cipher_suite: str) -> int:
    if cipher_suite == "TLS_AES_128_CCM_8_SHA256":
        return 64
    if cipher_suite.startswith(("TLS_AES_", "TLS_CHACHA20_")):
        return 128
    raise ValueError(f"unsupported TLS 1.3 cipher suite: {cipher_suite}")


@dataclass(frozen=True, slots=True)
class TransportSecurityEvidence:
    """Observed connection security; a transport enum alone is never evidence."""

    profile: TransportSecurityProfile
    capabilities: SecurityCapabilities
    negotiated_protocol: str
    cipher_suite: str
    peer_identity_verified: bool
    forward_secrecy_verified: bool
    evidence_source: str
    endpoint_role: str
    test_only: bool = False
    _channel: object | None = field(default=None, repr=False, compare=False)
    _issuer: object | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        profile = TransportSecurityProfile(self.profile)
        if self._issuer is not _EVIDENCE_ISSUER:
            raise ValueError("transport evidence must be issued by a verified channel factory")
        if not self.evidence_source:
            raise ValueError("transport evidence_source must not be empty")
        if self.endpoint_role not in {"none", "client", "server", "test"}:
            raise ValueError("transport endpoint_role is invalid")
        if self.capabilities.peer_authentication and not self.peer_identity_verified:
            raise ValueError("peer authentication requires verified peer identity evidence")
        if self.capabilities.forward_secrecy and not self.forward_secrecy_verified:
            raise ValueError("forward secrecy requires explicit handshake evidence")
        if profile is TransportSecurityProfile.NONE and self.capabilities != SecurityCapabilities():
            raise ValueError("TransportSecurityProfile.NONE cannot claim security capabilities")
        if profile is TransportSecurityProfile.NONE and self._channel is not None:
            raise ValueError("TransportSecurityProfile.NONE cannot bind a secure channel")
        if profile is not TransportSecurityProfile.NONE and self._channel is None:
            raise ValueError("secure transport evidence must bind a live channel")
        if profile is TransportSecurityProfile.NONE and self.endpoint_role != "none":
            raise ValueError("TransportSecurityProfile.NONE requires endpoint_role='none'")
        if self.test_only and self.endpoint_role != "test":
            raise ValueError("test-only transport evidence requires endpoint_role='test'")

    @classmethod
    def none(cls, source: str) -> "TransportSecurityEvidence":
        return cls(
            profile=TransportSecurityProfile.NONE,
            capabilities=SecurityCapabilities(),
            negotiated_protocol="NONE",
            cipher_suite="NONE",
            peer_identity_verified=False,
            forward_secrecy_verified=False,
            evidence_source=source,
            endpoint_role="none",
            _issuer=_EVIDENCE_ISSUER,
        )

    @classmethod
    def from_tls_socket(
        cls,
        channel: ssl.SSLSocket,
        *,
        endpoint_role: str,
    ) -> "TransportSecurityEvidence":
        """Inspect a completed Python TLS socket and bind evidence to that socket."""

        if not isinstance(channel, ssl.SSLSocket):
            raise TypeError("TLS evidence requires an ssl.SSLSocket")
        if endpoint_role not in {"client", "server"}:
            raise ValueError("TLS endpoint_role must be client or server")
        negotiated = channel.version()
        if negotiated != "TLSv1.3":
            raise ValueError("TLS evidence requires an actual TLS 1.3 handshake")
        cipher = channel.cipher()
        cipher_suite = cipher[0] if cipher else ""
        tag_bits = _tls_tag_bits(cipher_suite)
        context = channel.context
        peer_certificate = channel.getpeercert()
        if endpoint_role == "client":
            peer_verified = bool(
                context.verify_mode == ssl.CERT_REQUIRED
                and context.check_hostname
                and channel.server_hostname
                and peer_certificate
            )
        else:
            peer_verified = bool(context.verify_mode == ssl.CERT_REQUIRED and peer_certificate)
        full_handshake = not bool(getattr(channel, "session_reused", False))
        return cls(
            profile=TransportSecurityProfile.TLS13,
            capabilities=SecurityCapabilities(
                confidentiality=True,
                data_integrity=True,
                data_authentication=True,
                peer_authentication=peer_verified,
                forward_secrecy=full_handshake,
                tag_bits=tag_bits,
            ),
            negotiated_protocol=negotiated,
            cipher_suite=cipher_suite,
            peer_identity_verified=peer_verified,
            forward_secrecy_verified=full_handshake,
            evidence_source=f"python-ssl-{endpoint_role}-verified-handshake",
            endpoint_role=endpoint_role,
            _channel=channel,
            _issuer=_EVIDENCE_ISSUER,
        )

    @classmethod
    def from_quic_stream(
        cls,
        writer: asyncio.StreamWriter,
        *,
        endpoint_role: str,
    ) -> "TransportSecurityEvidence":
        """Inspect a completed aioquic handshake and bind evidence to one stream."""

        if not isinstance(writer, asyncio.StreamWriter):
            raise TypeError("QUIC evidence requires an asyncio.StreamWriter")
        if endpoint_role not in {"client", "server"}:
            raise ValueError("QUIC endpoint_role must be client or server")
        transport = writer.transport
        protocol = getattr(transport, "protocol", None)
        try:
            from aioquic.asyncio.protocol import QuicConnectionProtocol
            from aioquic.quic.packet import QuicProtocolVersion
        except ImportError as exc:  # pragma: no cover - guarded by the QUIC feature boundary
            raise ImportError("aioquic is required to issue QUIC security evidence") from exc
        if not isinstance(protocol, QuicConnectionProtocol):
            raise TypeError("QUIC evidence requires an aioquic stream channel")
        quic = getattr(protocol, "_quic", None)
        tls = getattr(quic, "tls", None)
        if not bool(getattr(quic, "_handshake_complete", False)) or tls is None:
            raise ValueError("QUIC evidence requires a completed TLS 1.3 handshake")
        configuration = getattr(quic, "configuration", None)
        is_client = bool(getattr(configuration, "is_client", False))
        if is_client != (endpoint_role == "client"):
            raise ValueError("QUIC endpoint role does not match the live channel")
        schedule = getattr(tls, "key_schedule", None)
        suite = getattr(schedule, "cipher_suite", None)
        cipher_suite = getattr(suite, "name", "") if suite is not None else ""
        if not cipher_suite or not any(name in cipher_suite for name in ("GCM", "CHACHA20")):
            raise ValueError("QUIC handshake did not negotiate a supported AEAD cipher")
        version = getattr(quic, "_version", None)
        if version == QuicProtocolVersion.VERSION_1:
            negotiated = "QUICv1/TLS1.3"
        elif version == QuicProtocolVersion.VERSION_2:
            negotiated = "QUICv2/TLS1.3"
        else:
            raise ValueError("QUIC handshake did not negotiate a supported protocol version")
        peer_certificate = getattr(tls, "_peer_certificate", None)
        if endpoint_role == "client":
            peer_verified = bool(
                getattr(configuration, "verify_mode", None) == ssl.CERT_REQUIRED
                and getattr(configuration, "server_name", None)
                and peer_certificate is not None
            )
        else:
            peer_verified = bool(
                getattr(configuration, "verify_mode", None) == ssl.CERT_REQUIRED
                and peer_certificate is not None
            )
        full_handshake = not bool(getattr(tls, "session_resumed", False))
        return cls(
            profile=TransportSecurityProfile.QUIC_TLS13,
            capabilities=SecurityCapabilities(
                confidentiality=True,
                data_integrity=True,
                data_authentication=True,
                peer_authentication=peer_verified,
                forward_secrecy=full_handshake,
                tag_bits=128,
            ),
            negotiated_protocol=negotiated,
            cipher_suite=cipher_suite,
            peer_identity_verified=peer_verified,
            forward_secrecy_verified=full_handshake,
            evidence_source=f"aioquic-{endpoint_role}-verified-handshake",
            endpoint_role=endpoint_role,
            _channel=writer,
            _issuer=_EVIDENCE_ISSUER,
        )

    @classmethod
    def for_test_only(
        cls,
        *,
        profile: TransportSecurityProfile,
        capabilities: SecurityCapabilities,
        channel: object | None = None,
        source: str = "explicit-test-only-evidence",
    ) -> "TransportSecurityEvidence":
        """Create marked synthetic evidence that real execution always rejects."""

        profile = TransportSecurityProfile(profile)
        if profile is TransportSecurityProfile.NONE:
            raise ValueError("use TransportSecurityEvidence.none for NONE")
        return cls(
            profile=profile,
            capabilities=capabilities,
            negotiated_protocol="TEST-ONLY",
            cipher_suite="TEST-ONLY",
            peer_identity_verified=capabilities.peer_authentication,
            forward_secrecy_verified=capabilities.forward_secrecy,
            evidence_source=source,
            endpoint_role="test",
            test_only=True,
            _channel=channel or object(),
            _issuer=_EVIDENCE_ISSUER,
        )

    @classmethod
    def verified_tls13(cls, **_kwargs: object) -> "TransportSecurityEvidence":
        """Reject legacy unbound evidence construction."""

        raise ValueError("unbound TLS/QUIC evidence is forbidden; inspect a live channel instead")

    def require_channel(self, channel: object, *, endpoint_role: str) -> None:
        """Fail unless this evidence was issued for the exact live channel and role."""

        if self.profile is TransportSecurityProfile.NONE:
            return
        if self.test_only or self._channel is not channel or self.endpoint_role != endpoint_role:
            raise SecurityPolicyViolation("transport security evidence is not bound to this live channel")


_ALL_APPLICATION_PROFILES = frozenset(ApplicationCryptoProfile)
_ALL_TRANSPORT_PROFILES = frozenset(TransportSecurityProfile)


@dataclass(frozen=True, slots=True)
class SecurityPolicy:
    """Hard requirements and explicit profile allowlists for one transfer."""

    name: str
    required_combined: SecurityCapabilities
    required_application: SecurityCapabilities
    allowed_application_profiles: frozenset[ApplicationCryptoProfile]
    allowed_transport_profiles: frozenset[TransportSecurityProfile]
    allow_test_crypto: bool = False

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("security policy name must not be empty")
        if not self.allowed_application_profiles:
            raise ValueError("allowed_application_profiles must not be empty")
        if not self.allowed_transport_profiles:
            raise ValueError("allowed_transport_profiles must not be empty")
        for field_name in (
            "confidentiality", "data_integrity", "data_authentication",
            "peer_authentication", "forward_secrecy",
        ):
            if getattr(self.required_application, field_name) and not getattr(self.required_combined, field_name):
                raise ValueError(f"required_application.{field_name} exceeds required_combined")
        if self.required_application.tag_bits > self.required_combined.tag_bits:
            raise ValueError("required_application.tag_bits exceeds required_combined.tag_bits")

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> "SecurityPolicy":
        expected = {
            "name", "required_combined", "required_application",
            "allowed_application_profiles", "allowed_transport_profiles", "allow_test_crypto",
        }
        unknown = set(raw) - expected
        if unknown:
            raise ValueError(f"security_policy contains unknown fields: {sorted(unknown)}")
        name = raw.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("security_policy.name must be a non-empty string")
        combined_raw = raw.get("required_combined")
        application_raw = raw.get("required_application")
        if not isinstance(combined_raw, Mapping) or not isinstance(application_raw, Mapping):
            raise ValueError("security_policy requires capability mappings")

        def profiles(field_name: str, enum_type: type) -> frozenset[object]:
            values = raw.get(field_name)
            if not isinstance(values, list) or not values or not all(isinstance(value, str) for value in values):
                raise ValueError(f"security_policy.{field_name} must be a non-empty string list")
            if len(values) != len(set(values)):
                raise ValueError(f"security_policy.{field_name} contains duplicates")
            try:
                return frozenset(enum_type(value) for value in values)
            except ValueError as exc:
                raise ValueError(f"security_policy.{field_name} contains an unsupported profile") from exc

        allow_test_crypto = raw.get("allow_test_crypto", False)
        if not isinstance(allow_test_crypto, bool):
            raise ValueError("security_policy.allow_test_crypto must be boolean")
        return cls(
            name=name,
            required_combined=SecurityCapabilities.from_mapping(combined_raw, "required_combined"),
            required_application=SecurityCapabilities.from_mapping(application_raw, "required_application"),
            allowed_application_profiles=profiles(
                "allowed_application_profiles", ApplicationCryptoProfile
            ),  # type: ignore[arg-type]
            allowed_transport_profiles=profiles(
                "allowed_transport_profiles", TransportSecurityProfile
            ),  # type: ignore[arg-type]
            allow_test_crypto=allow_test_crypto,
        )

    def with_test_crypto(self, allowed: bool = True) -> "SecurityPolicy":
        return replace(self, allow_test_crypto=allowed)

    def for_receiving_endpoint(self) -> "SecurityPolicy":
        """Derive the receiver check for a server-authenticated client connection.

        TLS and QUIC authenticate the destination to the initiating sender by
        default.  Unless mutual authentication is configured, the receiving
        server must not claim that it authenticated the client.  It still
        enforces the exact application requirements, profile allowlists and all
        other transport capabilities from the originating policy.
        """

        combined = replace(
            self.required_combined,
            peer_authentication=self.required_application.peer_authentication,
        )
        return replace(
            self,
            name=f"{self.name}:receiving-endpoint",
            required_combined=combined,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "required_combined": self.required_combined.to_dict(),
            "required_application": self.required_application.to_dict(),
            "allowed_application_profiles": sorted(profile.value for profile in self.allowed_application_profiles),
            "allowed_transport_profiles": sorted(profile.value for profile in self.allowed_transport_profiles),
            "allow_test_crypto": self.allow_test_crypto,
        }

    @classmethod
    def application_only_test(
        cls,
        *,
        allowed_application_profiles: Iterable[ApplicationCryptoProfile] | None = None,
        allow_mock: bool = False,
        name: str = "application-only-test",
    ) -> "SecurityPolicy":
        required = SecurityCapabilities(
            confidentiality=True,
            data_integrity=True,
            data_authentication=True,
            tag_bits=128,
        )
        return cls(
            name=name,
            required_combined=required,
            required_application=required,
            allowed_application_profiles=frozenset(allowed_application_profiles or _ALL_APPLICATION_PROFILES),
            allowed_transport_profiles=_ALL_TRANSPORT_PROFILES,
            allow_test_crypto=allow_mock,
        )

    @classmethod
    def verified_transport_default(cls) -> "SecurityPolicy":
        return cls(
            name="verified-transport-default",
            required_combined=SecurityCapabilities(
                confidentiality=True,
                data_integrity=True,
                data_authentication=True,
                peer_authentication=True,
                forward_secrecy=True,
                tag_bits=128,
            ),
            required_application=SecurityCapabilities(
                confidentiality=True,
                data_integrity=True,
                data_authentication=True,
                tag_bits=128,
            ),
            allowed_application_profiles=_ALL_APPLICATION_PROFILES,
            allowed_transport_profiles=frozenset(
                {TransportSecurityProfile.TLS13, TransportSecurityProfile.QUIC_TLS13}
            ),
        )

    @classmethod
    def from_legacy_level(
        cls,
        level: int,
        minimum_tag_bits: int,
        allowed_application_profiles: Iterable[ApplicationCryptoProfile],
    ) -> "SecurityPolicy":
        """Expand schema-v1 integer levels into honest capability vectors."""

        if level not in (0, 1, 2, 3):
            raise ValueError("security_level must be 0..3")
        base = SecurityCapabilities()
        if level >= 1:
            base = replace(base, confidentiality=True)
        if level >= 2:
            base = replace(
                base,
                data_integrity=True,
                data_authentication=True,
                tag_bits=minimum_tag_bits,
            )
        combined = base
        if level == 3:
            combined = replace(base, peer_authentication=True, forward_secrecy=True)
        return cls(
            name=f"legacy-level-{level}-expanded",
            required_combined=combined,
            required_application=base,
            allowed_application_profiles=frozenset(allowed_application_profiles),
            allowed_transport_profiles=_ALL_TRANSPORT_PROFILES,
        )


def application_profile_capabilities(profile: ApplicationCryptoProfile) -> SecurityCapabilities:
    """Return semantic capabilities independently of runtime availability."""

    profile = ApplicationCryptoProfile(profile)
    if profile is ApplicationCryptoProfile.NONE:
        return SecurityCapabilities()
    if profile in {ApplicationCryptoProfile.SM4_CTR, ApplicationCryptoProfile.SM4_CBC}:
        return SecurityCapabilities(confidentiality=True)
    status = profile_availability(profile)
    return SecurityCapabilities(
        confidentiality=True,
        data_integrity=True,
        data_authentication=True,
        tag_bits=status.tag_bits,
    )


@dataclass(frozen=True, slots=True)
class SecurityDecision:
    legal: bool
    failures: tuple[str, ...]
    application_capabilities: SecurityCapabilities
    effective_capabilities: SecurityCapabilities


class SecurityPolicyViolation(ValueError):
    """Raised before an unsafe configuration reaches the data plane."""


class SecurityValidator:
    """The single security decision point used by shields and transfer engines."""

    def evaluate_profile(
        self,
        profile: ApplicationCryptoProfile,
        *,
        policy: SecurityPolicy,
        transport: TransportSecurityEvidence,
        real_experiment: bool,
        unavailable_profiles: frozenset[ApplicationCryptoProfile] = frozenset(),
    ) -> SecurityDecision:
        profile = ApplicationCryptoProfile(profile)
        status = profile_availability(profile)
        application = application_profile_capabilities(profile)
        effective = application.combine(transport.capabilities)
        failures: list[str] = []
        if transport.test_only and real_experiment:
            failures.append("test_transport_evidence")
        if profile not in policy.allowed_application_profiles:
            failures.append("application_profile_not_allowed")
        if transport.profile not in policy.allowed_transport_profiles:
            failures.append("transport_profile_not_allowed")
        if not status.available or profile in unavailable_profiles:
            failures.append("runtime_backend")
        if profile is ApplicationCryptoProfile.MOCK_AEAD and (real_experiment or not policy.allow_test_crypto):
            failures.append("mock_exclusion")
        failures.extend(application.missing(policy.required_application, prefix="application_"))
        failures.extend(effective.missing(policy.required_combined, prefix="combined_"))
        unique = tuple(dict.fromkeys(failures))
        return SecurityDecision(not unique, unique, application, effective)

    def evaluate_transport(
        self,
        *,
        policy: SecurityPolicy,
        transport: TransportSecurityEvidence,
        real_experiment: bool,
    ) -> tuple[str, ...]:
        """Validate facts that do not depend on a per-block application profile."""

        failures: list[str] = []
        if transport.test_only and real_experiment:
            failures.append("test_transport_evidence")
        if transport.profile not in policy.allowed_transport_profiles:
            failures.append("transport_profile_not_allowed")
        if policy.required_combined.peer_authentication and not transport.capabilities.peer_authentication:
            failures.append("combined_peer_authentication")
        if policy.required_combined.forward_secrecy and not transport.capabilities.forward_secrecy:
            failures.append("combined_forward_secrecy")
        return tuple(dict.fromkeys(failures))

    def require_transport(
        self,
        *,
        policy: SecurityPolicy,
        transport: TransportSecurityEvidence,
        real_experiment: bool,
    ) -> None:
        failures = self.evaluate_transport(
            policy=policy,
            transport=transport,
            real_experiment=real_experiment,
        )
        if failures:
            raise SecurityPolicyViolation("security policy rejected transport: " + ",".join(failures))

    def evaluate_config(
        self,
        config: BlockConfig,
        *,
        policy: SecurityPolicy,
        transport: TransportSecurityEvidence,
        real_experiment: bool,
        unavailable_profiles: frozenset[ApplicationCryptoProfile] = frozenset(),
    ) -> SecurityDecision:
        return self.evaluate_profile(
            config.crypto_profile,
            policy=policy,
            transport=transport,
            real_experiment=real_experiment,
            unavailable_profiles=unavailable_profiles,
        )

    def require_config(self, config: BlockConfig, **kwargs: object) -> None:
        decision = self.evaluate_config(config, **kwargs)  # type: ignore[arg-type]
        if not decision.legal:
            raise SecurityPolicyViolation("security policy rejected configuration: " + ",".join(decision.failures))
