from __future__ import annotations

import numpy as np
import pytest

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.safety import NoLegalActionError, SafetyContext, SafetyShield
from sacf_rl.data_plane.models import ApplicationCryptoProfile, TransportSecurityProfile
from sacf_rl.security import SecurityCapabilities, SecurityPolicy, TransportSecurityEvidence


@pytest.fixture
def codec() -> ActionCodec:
    return ActionCodec()


def context(codec: ActionCodec, **overrides: object) -> SafetyContext:
    fallback = codec.encode(1, 65536, ApplicationCryptoProfile.AES_256_GCM)
    values: dict[str, object] = {
        "security_policy": SecurityPolicy.application_only_test(),
        "transport_evidence": TransportSecurityEvidence.none("unit-test"),
        "allowed_compression_ids": frozenset({0, 1, 2, 3}),
        "at_superblock_boundary": True,
        "proposed_key_epoch": 0,
        "current_key_epoch": 0,
        "nonce_state_ok": True,
        "cooldown_blocks": 1,
        "blocks_since_switch": 1,
        "max_memory_mib": 256.0,
        "superblock_size": 4 * 1024 * 1024,
        "current_action_id": None,
        "fallback_action_id": fallback,
        "real_experiment": True,
        "transport_profile_locked": True,
    }
    values.update(overrides)
    return SafetyContext(**values)  # type: ignore[arg-type]


def test_security_backend_tag_and_mock_conditions(codec: ActionCodec) -> None:
    shield = SafetyShield(codec)
    none = codec.encode(1, 65536, ApplicationCryptoProfile.NONE)
    bare_cbc = codec.encode(1, 65536, ApplicationCryptoProfile.SM4_CBC)
    sm4_gcm = codec.encode(1, 65536, ApplicationCryptoProfile.SM4_GCM)
    mock = codec.encode(1, 65536, ApplicationCryptoProfile.MOCK_AEAD)
    assert "security_capability" in shield.evaluate(none, context(codec)).failed_conditions
    assert "minimum_tag_bits" in shield.evaluate(bare_cbc, context(codec)).failed_conditions
    assert "runtime_backend" in shield.evaluate(sm4_gcm, context(codec)).failed_conditions
    assert "mock_exclusion" in shield.evaluate(mock, context(codec)).failed_conditions


def test_compression_boundary_epoch_nonce_cooldown_memory_and_transport(codec: ActionCodec) -> None:
    shield = SafetyShield(codec)
    aes = codec.encode(2, 65536, ApplicationCryptoProfile.AES_256_GCM)
    assert "compression_policy" in shield.evaluate(aes, context(codec, allowed_compression_ids=frozenset({0, 1}))).failed_conditions
    assert "superblock_boundary" in shield.evaluate(aes, context(codec, at_superblock_boundary=False)).failed_conditions
    assert "key_epoch_monotonic" in shield.evaluate(aes, context(codec, current_key_epoch=2, proposed_key_epoch=1)).failed_conditions
    assert "nonce_state" in shield.evaluate(aes, context(codec, nonce_state_ok=False)).failed_conditions
    current = codec.encode(1, 65536, ApplicationCryptoProfile.AES_256_GCM)
    assert "switch_cooldown" in shield.evaluate(aes, context(codec, current_action_id=current, blocks_since_switch=0)).failed_conditions
    assert "memory_budget" in shield.evaluate(aes, context(codec, max_memory_mib=1.0)).failed_conditions
    assert "transport_scope" in shield.evaluate(aes, context(codec, transport_profile_locked=False)).failed_conditions


def test_action_schema_condition(codec: ActionCodec) -> None:
    result = SafetyShield(codec).evaluate(len(codec) + 5, context(codec))
    assert not result.legal
    assert result.failed_conditions == ("action_schema",)


def test_mask_retains_unavailable_ids_but_marks_them_false(codec: ActionCodec) -> None:
    result = SafetyShield(codec).legal_mask(context(codec))
    assert result.mask.shape == (len(codec),)
    assert result.mask.dtype == np.bool_
    assert not result.mask[codec.encode(1, 65536, ApplicationCryptoProfile.SM4_GCM)]
    assert result.mask[codec.encode(1, 65536, ApplicationCryptoProfile.AES_256_GCM)]


def test_zero_mask_tries_hard_safe_fallback_after_cooldown(codec: ActionCodec) -> None:
    shield = SafetyShield(codec)
    unavailable_current = codec.encode(1, 65536, ApplicationCryptoProfile.SM4_GCM)
    result = shield.legal_mask(
        context(codec, current_action_id=unavailable_current, cooldown_blocks=4, blocks_since_switch=0)
    )
    fallback = context(codec).fallback_action_id
    assert result.used_emergency_fallback
    assert np.count_nonzero(result.mask) == 1
    assert result.mask[fallback]


def test_zero_mask_aborts_when_fallback_is_not_hard_safe(codec: ActionCodec) -> None:
    with pytest.raises(NoLegalActionError, match="memory_budget"):
        SafetyShield(codec).legal_mask(context(codec, max_memory_mib=0.5))


def test_mock_can_only_be_legal_in_non_real_test_context(codec: ActionCodec) -> None:
    mock = codec.encode(1, 65536, ApplicationCryptoProfile.MOCK_AEAD)
    result = SafetyShield(codec).evaluate(
        mock,
        context(
            codec,
            real_experiment=False,
            security_policy=SecurityPolicy.application_only_test(allow_mock=True),
        ),
    )
    assert result.legal


def test_test_only_transport_evidence_is_masked_in_real_execution(codec: ActionCodec) -> None:
    aes = codec.encode(1, 65536, ApplicationCryptoProfile.AES_256_GCM)
    evidence = TransportSecurityEvidence.for_test_only(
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
    result = SafetyShield(codec).evaluate(
        aes,
        context(
            codec,
            security_policy=SecurityPolicy.verified_transport_default(),
            transport_evidence=evidence,
            real_experiment=True,
        ),
    )
    assert not result.legal
    assert "transport_scope" in result.failed_conditions
