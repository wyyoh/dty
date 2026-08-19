from __future__ import annotations

from pathlib import Path
import hashlib

import numpy as np

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import load_baselines
from sacf_rl.control_plane.policy_runner import PolicyRunner
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.safety import SafetyShield
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.data_plane.protocol import BlockReceipt, PROTOCOL_VERSION
from sacf_rl.experiments.protocol_session import BlockSessionRecord
from sacf_rl.experiments.real_policy import RealPolicySessionBuilder
from sacf_rl.online.buffer import TrajectoryBuffer
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence


def snapshot(block_id: int, *, compression: int = 0, fragment: int = 65536, crypto: str = "NONE") -> TelemetrySnapshot:
    acknowledged = min(block_id * 1048576, 2097152)
    return TelemetrySnapshot(
        timestamp_s=float(block_id + 1),
        backend="tcp_tls13",
        transport="tcp_tls13",
        block_id=block_id,
        file_size_bytes=2097152,
        bytes_sent=acknowledged,
        bytes_acked=acknowledged,
        goodput_bps=8_000_000.0,
        bandwidth_estimate_bps=10_000_000.0,
        srtt_ms=40.0,
        loss_rate=0.01,
        current_compression_id=compression,
        current_fragment_size=fragment,
        current_crypto_profile=crypto,
        config_version=max(block_id, 1),
        blocks_since_switch=block_id,
    )


def build_runner(method: str, selector, buffer: TrajectoryBuffer | None = None) -> PolicyRunner:
    codec = ActionCodec()
    state_builder = StateBuilder()
    baseline_path = Path(__file__).resolve().parents[1] / "configs" / "baselines.yaml"
    evidence = TransportSecurityEvidence.none("policy-runner-unit-test")
    return PolicyRunner(
        method=method,
        initial_snapshot=snapshot(0),
        codec=codec,
        state_builder=state_builder,
        shield=SafetyShield(codec),
        security_policy=SecurityPolicy.application_only_test(),
        transport_evidence=evidence,
        baselines=load_baselines(baseline_path, codec),
        superblock_size=1048576,
        max_memory_mib=512.0,
        episode_id="real-transfer-1",
        scenario_id="tls-localhost-validation",
        network_profile="localhost-unshaped",
        seed=11,
        candidate_selector=selector,
        ood_detector=(
            OODDetector.fit(
                np.zeros((4, state_builder.observation_size), dtype=np.float32),
                state_schema_hash=state_builder.schema_hash,
                state_stats_hash=state_builder.stats_hash,
            )
            if method == "Guarded"
            else None
        ),
        trajectory_buffer=buffer,
        policy_version="test-policy",
    )


def last_legal(_observation: np.ndarray, mask: np.ndarray) -> int:
    return int(np.flatnonzero(mask)[-1])


def test_shadow_transition_assigns_reward_only_to_executed_baseline() -> None:
    buffer = TrajectoryBuffer()
    runner = build_runner("Shadow", last_legal, buffer)
    config = runner.decide(0, b"payload")
    decision = runner._pending.record  # type: ignore[union-attr]  # audit the pre-outcome record
    assert decision.executed_action_id == decision.baseline_action_id
    assert decision.proposed_action_id != decision.executed_action_id
    transition = runner.observe(
        snapshot(
            1,
            compression=config.compression_id,
            fragment=config.fragment_size,
            crypto=config.crypto_profile.value,
        ),
        duration_s=0.25,
        terminated=False,
    )
    assert transition.reward == -0.25
    assert transition.reward_action_id == transition.executed_action_id
    assert transition.proposed_action_id != transition.reward_action_id
    assert transition.guard_intervened is False
    assert len(buffer) == 1


def test_guarded_requires_a_context_matched_baseline_reference() -> None:
    runner = build_runner("Guarded", last_legal)
    runner.decide(0, b"payload")
    decision = runner._pending.record  # type: ignore[union-attr]
    assert decision.fallback_used is True
    assert decision.executed_action_id == decision.baseline_action_id
    assert "baseline_reference_unavailable" in decision.fallback_reasons


def test_runner_requires_receiver_outcome_before_next_decision() -> None:
    runner = build_runner("OfflinePPO", last_legal)
    runner.decide(0, b"payload")
    try:
        runner.decide(1, b"payload")
    except RuntimeError as exc:
        assert "receiver-confirmed" in str(exc)
    else:
        raise AssertionError("an open-loop second decision must be rejected")


def test_illegal_candidate_is_preserved_but_baseline_executes() -> None:
    invalid = lambda _observation, _mask: -7
    runner = build_runner("OfflinePPO", invalid)
    runner.decide(0, b"payload")
    decision = runner._pending.record  # type: ignore[union-attr]
    assert decision.proposed_action_id == -7
    assert decision.executed_action_id == decision.baseline_action_id
    assert decision.fallback_used
    assert "illegal_action_or_schema" in decision.fallback_reasons
    transition = runner.observe(snapshot(1), duration_s=0.1, terminated=True)
    assert transition.proposed_action_id == -7
    assert transition.invalid_actions == 1


def test_real_guarded_session_forwards_guard_events_to_registry_coordinator() -> None:
    state_builder = StateBuilder().freeze()
    detector = OODDetector(
        np.zeros(state_builder.observation_size),
        np.ones(state_builder.observation_size),
        threshold=1.0,
        state_schema_hash=state_builder.schema_hash,
        state_stats_hash=state_builder.stats_hash,
    )

    class FakePPO:
        @staticmethod
        def predict(_observation, *, action_masks, **_kwargs):
            return int(np.flatnonzero(action_masks)[-1]), None

    events: list[tuple[str, ...]] = []

    def handle_guard(reasons: tuple[str, ...]):
        events.append(reasons)
        return {"rolled_back": False, "reasons": list(reasons)}

    baseline_path = Path(__file__).resolve().parents[1] / "configs" / "baselines.yaml"
    builder = RealPolicySessionBuilder(
        method="Guarded",
        source_size=1,
        superblock_size=1048576,
        compressibility=0.5,
        entropy_bits=5.0,
        seed=17,
        backend="tcp_tls13",
        transport_name="tcp_tls13",
        security_policy=SecurityPolicy.application_only_test(),
        baseline_config_path=baseline_path,
        state_builder=state_builder,
        episode_id="guarded-real",
        scenario_id="guarded-real-scenario",
        ppo_model=FakePPO(),
        ood_detector=detector,
        guard_event_handler=handle_guard,
    )
    decide, observe = builder.create(
        TransportSecurityEvidence.none("guarded-real-test"),
        {},
    )
    config = decide(0, b"x")
    receipt = BlockReceipt(
        PROTOCOL_VERSION,
        "1" * 32,
        0,
        config.config_version,
        True,
        1,
        1,
        hashlib.sha256(b"x").hexdigest(),
        "",
    )
    observe(BlockSessionRecord(0, config, 1, 2, 0.001, 1, receipt, {}))
    assert events
    assert builder.guard_registry_events[0]["rolled_back"] is False


def test_successful_registry_rollback_latches_current_guarded_session_to_baseline() -> None:
    state_builder = StateBuilder().freeze()
    detector = OODDetector(
        np.zeros(state_builder.observation_size),
        np.ones(state_builder.observation_size),
        threshold=1.0,
        state_schema_hash=state_builder.schema_hash,
        state_stats_hash=state_builder.stats_hash,
    )

    class InvalidCandidate:
        def __init__(self) -> None:
            self.calls = 0

        def predict(self, _observation, *, action_masks, **_kwargs):
            self.calls += 1
            return -7, None

    candidate = InvalidCandidate()
    events: list[tuple[str, ...]] = []

    def handle_guard(reasons: tuple[str, ...]):
        events.append(reasons)
        return {"rolled_back": True, "reasons": list(reasons)}

    baseline_path = Path(__file__).resolve().parents[1] / "configs" / "baselines.yaml"
    builder = RealPolicySessionBuilder(
        method="Guarded",
        source_size=2 * 1048576,
        superblock_size=1048576,
        compressibility=0.5,
        entropy_bits=5.0,
        seed=17,
        backend="tcp_tls13",
        transport_name="tcp_tls13",
        security_policy=SecurityPolicy.application_only_test(),
        baseline_config_path=baseline_path,
        state_builder=state_builder,
        episode_id="guarded-rollback-real",
        scenario_id="guarded-rollback-real-scenario",
        ppo_model=candidate,
        ood_detector=detector,
        guard_event_handler=handle_guard,
    )
    decide, observe = builder.create(
        TransportSecurityEvidence.none("guarded-rollback-real-test"),
        {},
    )
    first_config = decide(0, b"x")
    first_receipt = BlockReceipt(
        PROTOCOL_VERSION,
        "1" * 32,
        0,
        first_config.config_version,
        True,
        1,
        1,
        hashlib.sha256(b"x").hexdigest(),
        "",
    )
    observe(BlockSessionRecord(0, first_config, 1, 2, 0.001, 1, first_receipt, {}))

    assert candidate.calls == 1
    assert len(events) == 1
    assert builder.guard_registry_events[0]["rolled_back"] is True

    decide(1, b"y")
    assert candidate.calls == 1
    assert builder.policy is not None
    second = builder.policy._pending.record  # type: ignore[union-attr]
    assert second.executed_action_id == second.baseline_action_id
    assert "active_candidate_rolled_back" in second.fallback_reasons
