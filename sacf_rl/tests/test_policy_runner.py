from __future__ import annotations

from pathlib import Path
import hashlib

import numpy as np

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import load_baselines
from sacf_rl.control_plane.policy_runner import PolicyRunner
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.safety import SafetyShield
from sacf_rl.control_plane.state import FEATURE_NAMES, StateBuilder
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


def test_stored_next_mask_matches_immediately_following_cooldown_decision() -> None:
    runner = build_runner("OfflinePPO", last_legal)
    first_config = runner.decide(0, b"first")
    first = runner.observe(
        snapshot(
            1,
            compression=first_config.compression_id,
            fragment=first_config.fragment_size,
            crypto=first_config.crypto_profile.value,
        ),
        duration_s=0.1,
        terminated=False,
    )

    runner.decide(1, b"second")
    pending = runner._pending  # type: ignore[assignment]
    assert pending is not None
    assert first.next_action_mask == tuple(bool(value) for value in pending.action_mask)
    assert first.next_observation == tuple(float(value) for value in pending.observation)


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


def test_real_session_keeps_non_equivalent_host_metrics_out_of_learning_state(
    monkeypatch,
) -> None:
    class FakeMemoryInfo:
        rss = 384 * 1024 * 1024

    class FakeProcess:
        @staticmethod
        def memory_info():
            return FakeMemoryInfo()

    monkeypatch.setattr(
        "sacf_rl.experiments.real_policy.psutil.cpu_percent",
        lambda *, interval: 73.5,
    )
    monkeypatch.setattr(
        "sacf_rl.experiments.real_policy.psutil.Process",
        lambda: FakeProcess(),
    )
    state_builder = StateBuilder().freeze()
    baseline_path = Path(__file__).resolve().parents[1] / "configs" / "baselines.yaml"
    builder = RealPolicySessionBuilder(
        method="FCST",
        source_size=1,
        superblock_size=1048576,
        compressibility=0.5,
        entropy_bits=5.0,
        seed=17,
        backend="tcp_tls13_netem",
        transport_name="tcp_tls13",
        security_policy=SecurityPolicy.application_only_test(),
        baseline_config_path=baseline_path,
        state_builder=state_builder,
        episode_id="real-telemetry-semantics",
        scenario_id="real-telemetry-semantics-scenario",
    )
    decide, observe = builder.create(
        TransportSecurityEvidence.none("real-telemetry-semantics-test"),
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
        250_000,
        hashlib.sha256(b"x").hexdigest(),
        "",
    )
    observe(BlockSessionRecord(0, config, 1, 12_500_000_001, 12.5, 1, receipt, {}))

    outcome = builder.outcome_snapshots[0]
    assert outcome.app_feedback_delay_ms is None
    assert outcome.cpu_percent is None
    assert outcome.memory_mib is None
    assert builder.runtime_audit_metrics == [
        {
            "block_id": 0,
            "receiver_confirmed_block_duration_s": 12.5,
            "host_cpu_percent": 73.5,
            "process_rss_mib": 384.0,
            "native_retransmissions_total": None,
            "retransmissions_delta": None,
            "retransmission_to_framed_packet_ratio": None,
            "learning_state_exclusions": [
                "app_feedback_delay_ms",
                "cpu_percent",
                "memory_mib",
            ],
        }
    ]
    assert builder.policy is not None
    transition = builder.policy.transitions[0]
    assert transition.duration_s == 12.5
    assert transition.reward == -12.5
    assert "app_feedback_delay_s" not in FEATURE_NAMES
    assert "cpu_fraction" not in FEATURE_NAMES
    assert "log_memory_mib" not in FEATURE_NAMES


def test_real_tcp_snapshot_uses_retransmission_deltas_and_keeps_native_rates_distinct() -> None:
    state_builder = StateBuilder().freeze()
    baseline_path = Path(__file__).resolve().parents[1] / "configs" / "baselines.yaml"
    builder = RealPolicySessionBuilder(
        method="FCST",
        source_size=6 * 1048576,
        superblock_size=1048576,
        compressibility=0.5,
        entropy_bits=5.0,
        seed=17,
        backend="tcp_tls13_netem",
        transport_name="tcp_tls13",
        security_policy=SecurityPolicy.application_only_test(),
        baseline_config_path=baseline_path,
        state_builder=state_builder,
        episode_id="real-retransmission-delta",
        scenario_id="real-retransmission-delta-scenario",
    )
    decide, observe = builder.create(
        TransportSecurityEvidence.none("real-retransmission-delta-test"),
        {
            "retransmissions": 10,
            "delivery_rate_bps": 999_999,
            "srtt_ms": 77,
            "cwnd_bytes": 88_000,
        },
    )
    assert builder.initial_snapshot is not None
    assert builder.initial_snapshot.retransmissions is None
    assert builder.initial_snapshot.bandwidth_estimate_bps is None
    assert builder.initial_snapshot.srtt_ms is None
    assert builder.initial_snapshot.cwnd_bytes is None
    assert builder.initial_transport_metrics["delivery_rate_bps"] == 999_999

    totals = (12, None, 15, 18, 1, 4)
    expected_deltas = (2, None, None, 3, None, 3)
    for block_id, (total, expected_delta) in enumerate(zip(totals, expected_deltas, strict=True)):
        config = decide(block_id, b"x")
        receipt = BlockReceipt(
            PROTOCOL_VERSION,
            "1" * 32,
            block_id,
            config.config_version,
            True,
            1,
            1,
            hashlib.sha256(b"x").hexdigest(),
            "",
        )
        observe(
            BlockSessionRecord(
                block_id,
                config,
                block_id * 10 + 1,
                block_id * 10 + 2,
                0.001,
                1400,
                receipt,
                {
                    **({} if total is None else {"retransmissions": total}),
                    "delivery_rate_bps": 111_000 + block_id,
                    "pacing_rate_bps": 222_000 + block_id,
                    "bytes_in_flight": 333 + block_id,
                    "srtt_ms": 40,
                    "min_rtt_ms": 20,
                    "rttvar_ms": 5,
                    "cwnd_bytes": 14_000,
                },
            )
        )
        snapshot_value = builder.outcome_snapshots[-1]
        assert snapshot_value.retransmissions == expected_delta
        assert snapshot_value.bandwidth_estimate_bps is None
        assert snapshot_value.delivery_rate_bps == 111_000 + block_id
        assert snapshot_value.pacing_rate_bps == 222_000 + block_id
        assert snapshot_value.bytes_in_flight == 333 + block_id

    assert [
        row["native_retransmissions_total"] for row in builder.runtime_audit_metrics
    ] == list(totals)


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
