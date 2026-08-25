from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import ACFETeacherPolicy, DecisionPolicy, load_baselines
from sacf_rl.control_plane.controller import ControllerMode, SafeController
from sacf_rl.control_plane.risk import BaselineReferenceTracker, RiskConfig, RiskGuard
from sacf_rl.control_plane.safety import SafetyContext, SafetyShield
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.data_plane.models import ApplicationCryptoProfile
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence


def telemetry(**overrides: object) -> TelemetrySnapshot:
    values: dict[str, object] = {
        "timestamp_s": 1.0,
        "backend": "simulated",
        "transport": "simulated",
        "block_id": 0,
        "file_size_bytes": 10_000_000,
        "bytes_sent": 1_000_000,
        "bytes_acked": 900_000,
        "goodput_bps": 5_000_000.0,
        "bandwidth_estimate_bps": 6_000_000.0,
        "srtt_ms": 100.0,
        "min_rtt_ms": 80.0,
        "loss_rate": 0.02,
        "cpu_percent": 30.0,
        "queue_delay_ms": 20.0,
        "compressibility": 0.6,
        "current_compression_id": 1,
        "current_fragment_size": 65536,
        "current_crypto_profile": "AES_256_GCM",
    }
    values.update(overrides)
    return TelemetrySnapshot(**values)  # type: ignore[arg-type]


def safety_context(codec: ActionCodec) -> SafetyContext:
    fallback = codec.encode(1, 65536, ApplicationCryptoProfile.AES_256_GCM)
    return SafetyContext(
        security_policy=SecurityPolicy.application_only_test(),
        transport_evidence=TransportSecurityEvidence.none("unit-test"),
        allowed_compression_ids=frozenset({0, 1, 2, 3}),
        at_superblock_boundary=True,
        proposed_key_epoch=0,
        current_key_epoch=0,
        nonce_state_ok=True,
        cooldown_blocks=0,
        blocks_since_switch=1,
        max_memory_mib=256,
        superblock_size=4 * 1024 * 1024,
        current_action_id=fallback,
        fallback_action_id=fallback,
        real_experiment=True,
    )


def baseline_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "baselines.yaml"


def test_all_baselines_return_legal_actions() -> None:
    codec = ActionCodec()
    mask = SafetyShield(codec).legal_mask(safety_context(codec)).mask
    policies = load_baselines(baseline_path(), codec)
    for policy in policies.values():
        action = policy.decide(telemetry(), mask, codec)
        assert codec.validate(action)
        assert mask[action]


def test_acfe_teacher_does_not_apply_loss_again_to_measured_goodput() -> None:
    codec = ActionCodec()
    action = codec.decode(codec.encode(1, 65536, ApplicationCryptoProfile.AES_256_GCM))
    teacher = ACFETeacherPolicy()
    clean = teacher.predicted_cost(action, telemetry(goodput_bps=5_000_000.0, loss_rate=0.0))
    lossy = teacher.predicted_cost(action, telemetry(goodput_bps=5_000_000.0, loss_rate=0.5))
    assert lossy == pytest.approx(clean)

    raw_clean = teacher.predicted_cost(action, telemetry(goodput_bps=None, loss_rate=0.0))
    raw_lossy = teacher.predicted_cost(action, telemetry(goodput_bps=None, loss_rate=0.5))
    assert raw_lossy > raw_clean


def test_risk_guard_requires_two_low_goodput_windows_and_counter_deltas() -> None:
    codec = ActionCodec()
    mask = SafetyShield(codec).legal_mask(safety_context(codec)).mask
    action = int(np.flatnonzero(mask)[0])
    guard = RiskGuard(RiskConfig(inference_timeout_ms=20))
    first = guard.assess(
        telemetry(goodput_bps=3_000_000.0), candidate_action_id=action, action_mask=mask, codec=codec,
        schema_valid=True, inference_ms=1, baseline_goodput_bps=5_000_000.0, ood_score=0, switches_last_8_blocks=0,
    )
    assert "sustained_goodput_degradation" not in first.reasons
    second = guard.assess(
        telemetry(goodput_bps=3_000_000.0), candidate_action_id=action, action_mask=mask, codec=codec,
        schema_valid=True, inference_ms=1, baseline_goodput_bps=5_000_000.0, ood_score=0, switches_last_8_blocks=0,
    )
    assert "sustained_goodput_degradation" in second.reasons
    timeout = guard.assess(
        telemetry(timeout_count=1), candidate_action_id=action, action_mask=mask, codec=codec,
        schema_valid=True, inference_ms=1, baseline_goodput_bps=None, ood_score=0, switches_last_8_blocks=0,
    )
    assert "transport_timeout_or_pto" in timeout.reasons
    repeated = guard.assess(
        telemetry(timeout_count=1), candidate_action_id=action, action_mask=mask, codec=codec,
        schema_valid=True, inference_ms=1, baseline_goodput_bps=None, ood_score=0, switches_last_8_blocks=0,
    )
    assert "transport_timeout_or_pto" not in repeated.reasons


def test_baseline_ewma_requires_two_context_matched_samples_and_honors_age() -> None:
    tracker = BaselineReferenceTracker(alpha=0.5, min_samples=2, max_age_blocks=2)
    action = 7
    first = telemetry(block_id=1, goodput_bps=4_000_000.0)
    assert tracker.update(first, baseline_action_id=action, executed_action_id=action)
    assert tracker.predict(first, action) is None
    second = telemetry(block_id=2, goodput_bps=6_000_000.0)
    assert tracker.update(second, baseline_action_id=action, executed_action_id=action)
    assert tracker.predict(second, action) == pytest.approx(5_000_000.0)
    assert tracker.describe(second, action)["samples"] == 2  # type: ignore[index]
    assert tracker.predict(telemetry(block_id=5), action) is None


def test_risk_guard_all_direct_triggers() -> None:
    codec = ActionCodec()
    mask = SafetyShield(codec).legal_mask(safety_context(codec)).mask
    action = int(np.flatnonzero(mask)[0])
    guard = RiskGuard()
    guard.assess(
        telemetry(srtt_ms=50, queue_delay_ms=10), candidate_action_id=action, action_mask=mask, codec=codec,
        schema_valid=True, inference_ms=1, baseline_goodput_bps=None, ood_score=0, switches_last_8_blocks=0,
    )
    result = guard.assess(
        telemetry(srtt_ms=200, queue_delay_ms=200, cpu_percent=95, authentication_failures=1),
        candidate_action_id=len(codec), action_mask=mask, codec=codec, schema_valid=False, inference_ms=100,
        baseline_goodput_bps=None, ood_score=99, switches_last_8_blocks=8,
    )
    assert set(result.reasons) == {
        "inference_timeout", "illegal_action_or_schema", "srtt_inflation", "cpu_pressure",
        "queue_growth", "processing_or_auth_failure", "out_of_distribution", "excessive_switching",
    }


class FixedPolicy:
    name = "fixed"

    def __init__(self, action_id: int, delay_s: float = 0.0) -> None:
        self.action_id = action_id
        self.delay_s = delay_s

    def decide(self, snapshot: TelemetrySnapshot, action_mask: np.ndarray, codec: ActionCodec) -> int:
        if self.delay_s:
            time.sleep(self.delay_s)
        return self.action_id


def test_shadow_logs_rl_choice_but_executes_baseline() -> None:
    codec = ActionCodec()
    context = safety_context(codec)
    baselines = load_baselines(baseline_path(), codec)
    mask = SafetyShield(codec).legal_mask(context).mask
    proposed = codec.encode(3, 4096, ApplicationCryptoProfile.AES_256_GCM)
    assert mask[proposed]
    controller = SafeController(codec, SafetyShield(codec), baselines["FCST"], mode=ControllerMode.SHADOW)
    decision = controller.decide(telemetry(), context, FixedPolicy(proposed))
    assert decision.proposed_action_id == proposed
    assert decision.executed_action_id == decision.baseline_action_id
    assert "shadow_executes_baseline" in decision.reasons


def test_guarded_controller_falls_back_on_inference_timeout() -> None:
    codec = ActionCodec()
    context = safety_context(codec)
    baseline = load_baselines(baseline_path(), codec)["FCST"]
    proposed = codec.encode(3, 4096, ApplicationCryptoProfile.AES_256_GCM)
    controller = SafeController(
        codec,
        SafetyShield(codec),
        baseline,
        mode=ControllerMode.GUARDED_RL,
        risk_guard=RiskGuard(RiskConfig(inference_timeout_ms=0.1)),
    )
    decision = controller.decide(telemetry(), context, FixedPolicy(proposed, delay_s=0.002))
    assert decision.fallback_used
    assert decision.executed_action_id == decision.baseline_action_id
    assert "inference_timeout" in decision.reasons


def test_rl_only_requires_explicit_test_scope() -> None:
    codec = ActionCodec()
    baseline = load_baselines(baseline_path(), codec)["FCST"]
    with pytest.raises(ValueError, match="test-only"):
        SafeController(codec, SafetyShield(codec), baseline, mode=ControllerMode.RL_ONLY)
