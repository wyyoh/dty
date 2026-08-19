from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

from sacf_rl.data_plane.models import ApplicationCryptoProfile, BlockConfig, TransportSecurityProfile
from sacf_rl.security import (
    SecurityCapabilities,
    SecurityPolicy,
    SecurityValidator,
    TransportSecurityEvidence,
)


def tls_evidence() -> TransportSecurityEvidence:
    return TransportSecurityEvidence.for_test_only(
        profile=TransportSecurityProfile.TLS13,
        capabilities=SecurityCapabilities(
            confidentiality=True,
            data_integrity=True,
            data_authentication=True,
            peer_authentication=True,
            forward_secrecy=True,
            tag_bits=128,
        ),
    )


def test_security_package_imports_first_in_a_fresh_process() -> None:
    repository = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run(
        [sys.executable, "-c", "from sacf_rl.security import SecurityPolicy; print(SecurityPolicy.__name__)"],
        cwd=repository,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip() == "SecurityPolicy"


def test_level3_requires_verified_transport_in_addition_to_application_aead() -> None:
    policy = SecurityPolicy.from_legacy_level(3, 128, [ApplicationCryptoProfile.AES_256_GCM])
    config = BlockConfig(1, 65536, ApplicationCryptoProfile.AES_256_GCM, 1)
    validator = SecurityValidator()
    without_transport = validator.evaluate_config(
        config,
        policy=policy,
        transport=TransportSecurityEvidence.none("unit-test"),
        real_experiment=True,
    )
    assert not without_transport.legal
    assert "combined_peer_authentication" in without_transport.failures
    assert "combined_forward_secrecy" in without_transport.failures
    assert validator.evaluate_config(
        config,
        policy=policy,
        transport=tls_evidence(),
        real_experiment=False,
    ).legal


@pytest.mark.parametrize(
    "profile",
    [ApplicationCryptoProfile.NONE, ApplicationCryptoProfile.SM4_CTR, ApplicationCryptoProfile.SM4_CBC],
)
def test_application_only_policy_rejects_unauthenticated_profiles(profile: ApplicationCryptoProfile) -> None:
    decision = SecurityValidator().evaluate_profile(
        profile,
        policy=SecurityPolicy.application_only_test(),
        transport=TransportSecurityEvidence.none("unit-test"),
        real_experiment=True,
    )
    assert not decision.legal
    assert "application_data_authentication" in decision.failures
    assert "application_minimum_tag_bits" in decision.failures


def test_profile_and_transport_allowlists_are_hard_constraints() -> None:
    policy = SecurityPolicy(
        name="allowlist-test",
        required_combined=SecurityCapabilities(),
        required_application=SecurityCapabilities(),
        allowed_application_profiles=frozenset({ApplicationCryptoProfile.AES_256_GCM}),
        allowed_transport_profiles=frozenset({TransportSecurityProfile.TLS13}),
    )
    decision = SecurityValidator().evaluate_profile(
        ApplicationCryptoProfile.NONE,
        policy=policy,
        transport=TransportSecurityEvidence.none("unit-test"),
        real_experiment=True,
    )
    assert decision.failures == (
        "application_profile_not_allowed",
        "transport_profile_not_allowed",
    )


def test_none_transport_cannot_self_assert_peer_authentication() -> None:
    with pytest.raises(ValueError, match="verified channel factory"):
        TransportSecurityEvidence(
            profile=TransportSecurityProfile.NONE,
            capabilities=SecurityCapabilities(peer_authentication=True),
            negotiated_protocol="NONE",
            cipher_suite="NONE",
            peer_identity_verified=True,
            forward_secrecy_verified=False,
            evidence_source="forged",
            endpoint_role="none",
        )


def test_legacy_string_only_tls_evidence_is_rejected() -> None:
    with pytest.raises(ValueError, match="unbound"):
        TransportSecurityEvidence.verified_tls13(
            profile=TransportSecurityProfile.TLS13,
            negotiated_protocol="PLAINTEXT",
            cipher_suite="NONE",
            tag_bits=128,
            evidence_source="forged",
        )


def test_test_only_transport_evidence_is_rejected_for_real_execution() -> None:
    config = BlockConfig(1, 65536, ApplicationCryptoProfile.AES_256_GCM, 1)
    decision = SecurityValidator().evaluate_config(
        config,
        policy=SecurityPolicy.verified_transport_default(),
        transport=tls_evidence(),
        real_experiment=True,
    )
    assert not decision.legal
    assert "test_transport_evidence" in decision.failures


def test_mock_requires_both_test_policy_and_non_real_execution() -> None:
    validator = SecurityValidator()
    profile = ApplicationCryptoProfile.MOCK_AEAD
    transport = TransportSecurityEvidence.none("unit-test")
    assert not validator.evaluate_profile(
        profile,
        policy=SecurityPolicy.application_only_test(allow_mock=False),
        transport=transport,
        real_experiment=False,
    ).legal
    assert not validator.evaluate_profile(
        profile,
        policy=SecurityPolicy.application_only_test(allow_mock=True),
        transport=transport,
        real_experiment=True,
    ).legal
    assert validator.evaluate_profile(
        profile,
        policy=SecurityPolicy.application_only_test(allow_mock=True),
        transport=transport,
        real_experiment=False,
    ).legal
