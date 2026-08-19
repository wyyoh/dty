from __future__ import annotations

import pytest

from sacf_rl.data_plane.key_provider import (
    DeterministicTestKeyProvider,
    SecureRandomKeyProvider,
    experiment_key_provider,
)


def test_deterministic_test_keys_are_stable_and_explicitly_ineligible() -> None:
    first = DeterministicTestKeyProvider(17).provide(transfer_id="transfer-a")
    second = DeterministicTestKeyProvider(17).provide(transfer_id="transfer-a")
    different = DeterministicTestKeyProvider(17).provide(transfer_id="transfer-b")
    assert first.key == second.key
    assert first.key != different.key
    assert first.provenance.predictable is True
    assert first.provenance.production_eligible is False
    assert first.provenance.security_claim_eligible is False


def test_secure_random_keys_are_distinct_and_production_eligible() -> None:
    provider = SecureRandomKeyProvider()
    first = provider.provide(transfer_id="transfer-a")
    second = provider.provide(transfer_id="transfer-a")
    assert first.key != second.key
    assert first.provenance.predictable is False
    assert first.provenance.production_eligible is True
    assert first.provenance.security_claim_eligible is True


def test_key_provider_rejects_implicit_or_unknown_modes() -> None:
    provider = experiment_key_provider("deterministic_test_only", seed=3)
    assert isinstance(provider, DeterministicTestKeyProvider)
    with pytest.raises(ValueError, match="unsupported"):
        experiment_key_provider("auto", seed=3)
