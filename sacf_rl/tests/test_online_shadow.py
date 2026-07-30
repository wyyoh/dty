from __future__ import annotations

from pathlib import Path

import pytest

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.data_plane.models import ApplicationCryptoProfile
from sacf_rl.online.buffer import ShadowTrajectory, TrajectoryBuffer
from sacf_rl.online.gate import EvaluationGate, EvaluationMetrics
from sacf_rl.online.learner import AsyncShadowLearner
from sacf_rl.online.lifecycle import ShadowLifecycle
from sacf_rl.online.policy import ShadowModelPolicy
from sacf_rl.online.registry import CandidateRegistry, CandidateStatus


def telemetry(block_id: int = 0) -> TelemetrySnapshot:
    return TelemetrySnapshot(
        timestamp_s=float(block_id),
        backend="simulated",
        transport="simulated",
        block_id=block_id,
        file_size_bytes=10_000,
        bytes_sent=min(block_id * 1000, 10_000),
        bytes_acked=min(block_id * 1000, 10_000),
        goodput_bps=1_000_000,
        srtt_ms=100,
        loss_rate=0.01,
        current_compression_id=1,
        current_fragment_size=65536,
        current_crypto_profile="AES_256_GCM",
    )


def trajectory(index: int, *, state_builder: StateBuilder | None = None) -> ShadowTrajectory:
    codec = ActionCodec()
    builder = state_builder or StateBuilder()
    action = codec.encode(1, 65536, ApplicationCryptoProfile.AES_256_GCM)
    mask = tuple(action_id == action for action_id in codec.iter_ids())
    observation = tuple(float(value) for value in builder.build([telemetry(index)]))
    return ShadowTrajectory(
        timestamp_s=float(index),
        observation=observation,
        action_mask=mask,
        proposed_action_id=action,
        baseline_action_id=action,
        executed_action_id=action,
        reward=1.0,
        duration_s=0.5,
        completed=index % 2 == 0,
        network_profile="mixed_mobile",
        seed=100 + index,
        action_schema_hash=codec.schema_hash,
        state_schema_hash=builder.schema_hash,
    )


def metrics(
    *,
    median: float = 10.0,
    p95: float = 12.0,
    completion: float = 1.0,
    security: int = 0,
    invalid: int = 0,
    hashes: int = 0,
    auth: int = 0,
) -> EvaluationMetrics:
    return EvaluationMetrics(20, completion, median, p95, security, invalid, hashes, auth)


def test_trajectory_buffer_is_bounded_and_exports(tmp_path: Path) -> None:
    buffer = TrajectoryBuffer(capacity=3)
    for index in range(5):
        buffer.append(trajectory(index))
    assert len(buffer) == 3
    assert [record.seed for record in buffer.snapshot()] == [102, 103, 104]
    assert buffer.export_jsonl(tmp_path / "shadow.jsonl") == 3
    assert len((tmp_path / "shadow.jsonl").read_text(encoding="utf-8").splitlines()) == 3


def test_evaluation_gate_requires_zero_faults_and_non_inferiority() -> None:
    gate = EvaluationGate(max_median_degradation=0.02, max_p95_degradation=0.05)
    assert gate.evaluate(metrics(median=9.9, p95=12.1), metrics()).passed
    failed = gate.evaluate(
        metrics(median=10.5, p95=13.0, completion=0.95, security=1, invalid=1, hashes=1, auth=1),
        metrics(),
    )
    assert set(failed.reasons) == {
        "security_violation", "completion_rate_degradation", "median_completion_degradation",
        "p95_completion_degradation", "invalid_action", "hash_failure", "authentication_failure",
    }


def _register_approved(registry: CandidateRegistry, name: str) -> str:
    candidate_id, directory = registry.allocate_directory()
    (directory / "model.bin").write_bytes(name.encode("ascii"))
    registry.register_candidate(
        candidate_id,
        directory,
        action_schema_hash="a" * 64,
        state_schema_hash="b" * 64,
        metadata={"name": name},
    )
    registry.record_gate(candidate_id, EvaluationGate().evaluate(metrics(), metrics()))
    return candidate_id


def test_registry_requires_manual_promotion_and_rolls_back(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    first = _register_approved(registry, "first")
    with pytest.raises(PermissionError, match="manual_approval"):
        registry.promote(first)
    registry.promote(first, manual_approval=True)
    second = _register_approved(registry, "second")
    registry.promote(second, manual_approval=True)
    assert registry.active_id == second
    assert registry.rollback("guard degradation") == first
    assert registry.active_id == first
    assert registry.get(second).status is CandidateStatus.ROLLED_BACK


def test_async_learner_trains_registers_and_loads_candidate(tmp_path: Path) -> None:
    builder = StateBuilder()
    buffer = TrajectoryBuffer(capacity=16)
    for index in range(6):
        buffer.append(trajectory(index, state_builder=builder))
    registry = CandidateRegistry(tmp_path / "registry")
    with AsyncShadowLearner(buffer, registry, minimum_records=4) as learner:
        submitted = learner.submit()
        assert submitted is not None
        completed = learner.wait_completed(10)
        assert completed == submitted
        assert learner.last_error is None
    record = registry.get(submitted)
    assert record.status is CandidateStatus.CANDIDATE
    model_path = registry.root / record.model_dir / "shadow_model.pt"
    policy = ShadowModelPolicy(model_path, ActionCodec(), builder)
    codec = ActionCodec()
    action = codec.encode(1, 65536, ApplicationCryptoProfile.AES_256_GCM)
    mask = [False] * len(codec)
    mask[action] = True
    assert policy.decide(telemetry(), mask, codec) == action  # type: ignore[arg-type]


def test_lifecycle_gate_and_guarded_rollback(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    first = _register_approved(registry, "first")
    registry.promote(first, manual_approval=True)
    second_id, second_dir = registry.allocate_directory()
    (second_dir / "model.bin").write_bytes(b"second")
    registry.register_candidate(second_id, second_dir, action_schema_hash="a" * 64, state_schema_hash="b" * 64, metadata={})
    lifecycle = ShadowLifecycle(registry)
    assert lifecycle.evaluate_candidate(second_id, metrics(median=9.0), metrics()).passed
    lifecycle.promote(second_id, manual_approval=True)
    rollback = lifecycle.handle_guard(("sustained_goodput_degradation",))
    assert rollback.rolled_back
    assert rollback.previous_active_id == first

