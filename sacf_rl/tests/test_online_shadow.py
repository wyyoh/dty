from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import threading

import pytest

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import load_baselines
from sacf_rl.control_plane.policy_runner import PolicyRunner
from sacf_rl.control_plane.safety import SafetyShield
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.data_plane.models import ApplicationCryptoProfile
from sacf_rl.common.hashing import sha256_file
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH, RLTransition, TrajectoryBuffer
from sacf_rl.online.gate import EvaluationGate
from sacf_rl.online.learner import AsyncShadowLearner, train_conservative_offline_q
from sacf_rl.online.lifecycle import ShadowLifecycle
from sacf_rl.online.policy import ShadowModelPolicy
from sacf_rl.online.registry import CandidateRegistry, CandidateStatus
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence
from sacf_rl.tests.test_promotion_boundary import _approve, _bundle, _rows, _write_candidate
from sacf_rl.cli import main as cli_main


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


def trajectory(index: int, *, state_builder: StateBuilder | None = None) -> RLTransition:
    codec = ActionCodec()
    builder = state_builder or StateBuilder()
    action = codec.encode(1, 65536, ApplicationCryptoProfile.AES_256_GCM)
    mask = tuple(action_id == action for action_id in codec.iter_ids())
    observation = tuple(float(value) for value in builder.build([telemetry(index)]))
    next_observation = tuple(float(value) for value in builder.build([telemetry(index + 1)]))
    return RLTransition(
        episode_id=f"episode-{index // 3}",
        transition_id=index,
        scenario_id="mixed-mobile-test",
        timestamp_s=float(index),
        observation=observation,
        action_mask=mask,
        proposed_action_id=action,
        baseline_action_id=action,
        executed_action_id=action,
        behavior_policy_id="FCST",
        policy_version="baseline-v1",
        reward=-0.5,
        next_observation=next_observation,
        next_action_mask=mask,
        terminated=index % 3 == 2,
        truncated=False,
        duration_s=0.5,
        network_profile="mixed_mobile",
        seed=100 + index // 3,
        action_schema_hash=codec.schema_hash,
        state_schema_hash=builder.schema_hash,
        state_stats_hash=builder.stats_hash,
        reward_schema_hash=DURATION_REWARD_SCHEMA_HASH,
    )


def test_trajectory_buffer_is_bounded_and_exports(tmp_path: Path) -> None:
    buffer = TrajectoryBuffer(capacity=3)
    for index in range(5):
        buffer.append(trajectory(index))
    assert len(buffer) == 3
    assert [record.transition_id for record in buffer.snapshot()] == [2, 3, 4]
    assert buffer.export_jsonl(tmp_path / "shadow.jsonl") == 3
    assert len((tmp_path / "shadow.jsonl").read_text(encoding="utf-8").splitlines()) == 3
    loaded = TrajectoryBuffer.load_jsonl(tmp_path / "shadow.jsonl")
    assert loaded == buffer.snapshot()
    assert all(record.reward_action_id == record.executed_action_id for record in loaded)


def test_duration_reward_schema_rejects_tampered_jsonl(tmp_path: Path) -> None:
    record = trajectory(0)
    with pytest.raises(ValueError, match="must equal -duration_s"):
        replace(record, reward=-0.49)

    path = tmp_path / "tampered.jsonl"
    buffer = TrajectoryBuffer(capacity=1)
    buffer.append(record)
    buffer.export_jsonl(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["reward"] = -0.49
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid transition at line 1") as captured:
        TrajectoryBuffer.load_jsonl(path)
    assert captured.value.__cause__ is not None
    assert "must equal -duration_s" in str(captured.value.__cause__)


def test_shadow_reward_is_bound_only_to_executed_action() -> None:
    record = trajectory(0)
    codec = ActionCodec()
    alternative = codec.encode(2, 65536, ApplicationCryptoProfile.AES_256_GCM)
    mask = list(record.action_mask)
    mask[alternative] = True
    shadow = replace(
        record,
        proposed_action_id=alternative,
        action_mask=tuple(mask),
        fallback_reasons=("shadow_executes_baseline",),
    )
    assert shadow.proposed_action_id != shadow.executed_action_id
    assert shadow.reward_action_id == shadow.executed_action_id == shadow.baseline_action_id
    assert shadow.to_dict()["reward_action_id"] == shadow.executed_action_id


def test_guard_intervention_cannot_attribute_reward_to_candidate() -> None:
    record = trajectory(0)
    codec = ActionCodec()
    alternative = codec.encode(2, 65536, ApplicationCryptoProfile.AES_256_GCM)
    mask = list(record.action_mask)
    mask[alternative] = True
    guarded = replace(
        record,
        proposed_action_id=alternative,
        action_mask=tuple(mask),
        guard_intervened=True,
        fallback_reasons=("out_of_distribution",),
    )
    assert guarded.reward_action_id == guarded.baseline_action_id
    with pytest.raises(ValueError, match="guard intervention"):
        replace(guarded, executed_action_id=alternative)


def test_evaluation_gate_requires_zero_faults_and_non_inferiority(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, _ = _write_candidate(registry, "gate")
    record = registry.get(candidate_id)
    gate = EvaluationGate(max_median_degradation=0.02, max_p95_degradation=0.05)
    good = _bundle(registry, candidate_id)
    bindings = {
        "evidence_hash": good.evidence_hash,
        "expected_candidate_id": candidate_id,
        "expected_candidate_model_hash": record.candidate_model_hash,
        "expected_training_split_manifest_hash": record.split_manifest_hash,
        "expected_baseline_artifact_hash": str(registry.trusted_baseline_artifact_hash),
    }
    assert gate.evaluate(good, **bindings).passed
    bad_rows = _rows(median=10.5, p95=13.0, security=1, invalid=1, hashes=1, auth=1)
    bad_rows = (replace(bad_rows[0], completed=False),) + bad_rows[1:]
    bad = _bundle(registry, candidate_id, candidate_rows=bad_rows)
    failed = gate.evaluate(
        bad,
        **{**bindings, "evidence_hash": bad.evidence_hash},
    )
    assert set(failed.reasons) == {
        "security_violation", "completion_rate_degradation", "median_completion_degradation",
        "p95_completion_degradation", "invalid_action", "hash_failure", "authentication_failure",
        "candidate_completion_below_minimum",
    }


def test_evaluation_gate_rejects_unbound_evidence(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, _ = _write_candidate(registry, "bindings")
    bundle = _bundle(registry, candidate_id)
    decision = EvaluationGate().evaluate(
        bundle,
        evidence_hash="0" * 64,
        expected_candidate_id="different-candidate",
        expected_candidate_model_hash="e" * 64,
        expected_training_split_manifest_hash="f" * 64,
        expected_baseline_artifact_hash="a" * 64,
    )
    assert set(decision.reasons) >= {
        "evidence_hash_mismatch",
        "candidate_id_mismatch",
        "candidate_artifact_mismatch",
        "training_split_mismatch",
        "baseline_artifact_mismatch",
    }


def _register_approved(registry: CandidateRegistry, name: str) -> str:
    candidate_id, _ = _write_candidate(registry, name)
    _approve(registry, candidate_id)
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


def test_guarded_rollback_compare_and_swap_never_reverts_a_new_active_candidate(
    tmp_path: Path,
) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    first = _register_approved(registry, "cas-first")
    registry.promote(first, manual_approval=True)
    second = _register_approved(registry, "cas-second")
    registry.promote(second, manual_approval=True)
    with pytest.raises(RuntimeError, match="active candidate changed"):
        registry.rollback("stale guard event", expected_active_id=first)
    decision = ShadowLifecycle(registry).handle_guard(
        ("out_of_distribution",),
        expected_active_id=first,
    )
    assert not decision.rolled_back
    assert "active_candidate_changed" in decision.reasons
    assert registry.active_id == second
    assert registry.get(second).status is CandidateStatus.ACTIVE


def test_guarded_rollback_compare_and_swap_rejects_a_cleared_active_candidate(
    tmp_path: Path,
) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate = _register_approved(registry, "cas-cleared")
    registry.promote(candidate, manual_approval=True)
    assert registry.rollback("first guard", expected_active_id=candidate) is None
    assert registry.active_id is None
    with pytest.raises(RuntimeError, match="active candidate changed"):
        registry.rollback("stale guard", expected_active_id=candidate)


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
    assert record.metadata["trainer"] == "masked_discrete_conservative_q_learning"
    assert record.metadata["uses_reward"] is True
    assert record.metadata["unexecuted_proposals_used_for_reward_loss"] is False
    assert record.reward_schema_hash == DURATION_REWARD_SCHEMA_HASH
    assert record.metadata["training_groups"] == 1
    assert record.metadata["validation_groups"] == 1
    assert (registry.root / record.model_dir / "split_manifest.json").is_file()
    assert (registry.root / record.model_dir / "state_schema.json").is_file()
    assert (registry.root / record.model_dir / "ood_detector.json").is_file()
    assert (registry.root / record.model_dir / "model_freeze_manifest.json").is_file()
    assert record.metadata["provenance"]["git_commit"]
    assert len(record.metadata["provenance"]["config_hash"]) == 64
    assert record.metadata["learning_rate"] == 1e-3
    model_path = registry.root / record.model_dir / "offline_q_model.pt"
    policy = ShadowModelPolicy(
        model_path,
        ActionCodec(),
        builder,
        expected_candidate_model_hash=str(record.metadata["candidate_model_hash"]),
    )
    assert policy.policy_version == record.metadata["policy_version"]
    assert policy.ood_detector_path == (model_path.parent / "ood_detector.json").resolve()
    assert policy.ood_detector_hash == record.metadata["ood_detector_hash"]
    assert policy.ood_detector.candidate_model_hash == policy.candidate_model_hash
    assert policy.ood_detector.split_manifest_hash == record.metadata["split_manifest_hash"]
    codec = ActionCodec()
    action = codec.encode(1, 65536, ApplicationCryptoProfile.AES_256_GCM)
    mask = [False] * len(codec)
    mask[action] = True
    assert policy.decide(telemetry(), mask, codec) == action  # type: ignore[arg-type]

    baselines_path = Path(__file__).resolve().parents[1] / "configs" / "baselines.yaml"
    evidence = TransportSecurityEvidence.none("cql-policy-runner-test")
    runner = PolicyRunner(
        method="OfflineQ",
        initial_snapshot=telemetry(0),
        codec=codec,
        state_builder=builder,
        shield=SafetyShield(codec),
        security_policy=SecurityPolicy.application_only_test(),
        transport_evidence=evidence,
        baselines=load_baselines(baselines_path, codec),
        superblock_size=1048576,
        max_memory_mib=512.0,
        episode_id="cql-e2e",
        scenario_id="heldout-profile:seed-404",
        network_profile="heldout-profile",
        seed=404,
        candidate_selector=policy.select,
        policy_version=policy.policy_version,
        reward_schema_hash=policy.reward_schema_hash,
    )
    runner.decide(0, b"payload")
    transition = runner.observe(telemetry(1), duration_s=0.2, terminated=True)
    assert transition.policy_version == policy.policy_version
    assert transition.reward_schema_hash == DURATION_REWARD_SCHEMA_HASH


def test_offline_policy_rejects_tampered_bound_artifacts(tmp_path: Path) -> None:
    builder = StateBuilder()
    candidate_dir = tmp_path / "candidate"
    metadata = train_conservative_offline_q(
        [trajectory(index, state_builder=builder) for index in range(6)],
        candidate_dir,
        threading.Event(),
        epochs=1,
        state_builder=builder,
    )
    codec = ActionCodec()
    model_hash = str(metadata["candidate_model_hash"])
    with pytest.raises(ValueError, match="expected registry model hash"):
        ShadowModelPolicy(
            candidate_dir,
            codec,
            builder,
            expected_candidate_model_hash="0" * 64,
        )

    metadata_path = candidate_dir / "training_metadata.json"
    original_metadata = metadata_path.read_text(encoding="utf-8")
    tampered_metadata = json.loads(original_metadata)
    tampered_metadata["ood_binding"]["candidate_model_hash"] = "0" * 64
    metadata_path.write_text(json.dumps(tampered_metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="OOD metadata binding"):
        ShadowModelPolicy(candidate_dir, codec, builder, expected_candidate_model_hash=model_hash)
    metadata_path.write_text(original_metadata, encoding="utf-8")

    manifest_path = candidate_dir / "split_manifest.json"
    original_manifest = manifest_path.read_text(encoding="utf-8")
    tampered_manifest = json.loads(original_manifest)
    tampered_manifest["training_records"] += 1
    manifest_path.write_text(json.dumps(tampered_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="split manifest binding"):
        ShadowModelPolicy(candidate_dir, codec, builder, expected_candidate_model_hash=model_hash)
    manifest_path.write_text(original_manifest, encoding="utf-8")

    detector_path = candidate_dir / "ood_detector.json"
    tampered_detector = json.loads(detector_path.read_text(encoding="utf-8"))
    tampered_detector["threshold"] += 1.0
    detector_path.write_text(json.dumps(tampered_detector), encoding="utf-8")
    with pytest.raises(ValueError, match="format or hash mismatch"):
        ShadowModelPolicy(candidate_dir, codec, builder, expected_candidate_model_hash=model_hash)


def test_offline_learner_rejects_mixed_reward_schemas(tmp_path: Path) -> None:
    buffer = TrajectoryBuffer(capacity=8)
    buffer.append(trajectory(0))
    buffer.append(replace(trajectory(3), reward_schema_hash="f" * 64))
    registry = CandidateRegistry(tmp_path / "registry")
    with AsyncShadowLearner(buffer, registry, minimum_records=2) as learner:
        assert learner.submit() is not None
        assert learner.wait_completed(2) is None
        assert learner.last_error is not None
        assert "reward schemas" in learner.last_error


def test_lifecycle_gate_and_guarded_rollback(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    first = _register_approved(registry, "first")
    registry.promote(first, manual_approval=True)
    second_id, _ = _write_candidate(registry, "second")
    lifecycle = ShadowLifecycle(registry)
    bundle = _bundle(
        registry,
        second_id,
        candidate_rows=_rows(median=9.0, p95=11.0),
    )
    reference = lifecycle.import_evaluation_bundle(second_id, bundle)
    assert lifecycle.evaluate_candidate(second_id, reference).passed
    lifecycle.promote(second_id, manual_approval=True)
    rollback = lifecycle.handle_guard(("sustained_goodput_degradation",))
    assert rollback.rolled_back
    assert rollback.previous_active_id == first


def test_offline_gate_cli_requires_separate_evidence_bound_promotion(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, directory = _write_candidate(registry, "candidate")
    bundle_path = tmp_path / "evaluation-bundle.json"
    bundle_path.write_bytes(_bundle(registry, candidate_id).canonical_bytes)
    assert cli_main([
        "offline-gate",
        "--registry-root", str(registry.root),
        "--candidate-id", candidate_id,
        "--evaluation-bundle", str(bundle_path),
    ]) == 0
    approved = CandidateRegistry(registry.root).get(candidate_id)
    assert approved.status is CandidateStatus.APPROVED
    assert approved.evidence_hash is not None
    assert CandidateRegistry(registry.root).active_id is None
    with pytest.raises(SystemExit) as rejected:
        cli_main([
            "offline-promote",
            "--registry-root", str(registry.root),
            "--candidate-id", candidate_id,
            "--evidence-hash", "0" * 64,
        ])
    assert rejected.value.code == 2
    assert cli_main([
        "offline-promote",
        "--registry-root", str(registry.root),
        "--candidate-id", candidate_id,
        "--evidence-hash", approved.evidence_hash,
    ]) == 0
    assert CandidateRegistry(registry.root).active_id == candidate_id
    assert registry.get(candidate_id).candidate_model_hash == sha256_file(directory / "offline_q_model.pt")


def test_active_registry_rejects_post_registration_artifact_replacement(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id = _register_approved(registry, "immutable")
    registry.promote(candidate_id, manual_approval=True)
    model_path = registry.root / registry.get(candidate_id).model_dir / "offline_q_model.pt"
    model_path.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="model hash|changed after registration|model payload is unreadable"):
        registry.model_directory(require_active=True)
