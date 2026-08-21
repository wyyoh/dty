from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest
import numpy as np
import torch

from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.provenance import TrainingProvenance, freeze_model_directory
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH
from sacf_rl.online.evidence import (
    EvaluationBundle,
    EvaluationRow,
    canonical_group_id,
    canonical_split_manifest_hash,
)
from sacf_rl.online.gate import EvaluationMetrics
from sacf_rl.online.lifecycle import ShadowLifecycle
from sacf_rl.online.registry import (
    CANDIDATE_EVALUATION_DOMAIN,
    CANDIDATE_EVALUATION_SCOPE,
    CandidateRegistry,
    CandidateStatus,
)


def _group(profile: str, seed: int, episode: str, records: int = 1) -> dict[str, object]:
    return {
        "group_id": canonical_group_id(profile, seed, episode),
        "network_profile": profile,
        "seed": seed,
        "episode_id": episode,
        "records": records,
    }


def _write_candidate(
    registry: CandidateRegistry,
    name: str,
    *,
    bound_action_hash: str | None = None,
) -> tuple[str, Path]:
    candidate_id, directory = registry.allocate_directory()
    builder = StateBuilder().freeze()
    builder.save(directory / "state_schema.json")
    action_hash = bound_action_hash or ActionCodec().schema_hash
    hashes = {
        "action_schema_hash": action_hash,
        "state_schema_hash": builder.schema_hash,
        "state_stats_hash": builder.stats_hash,
        "reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
    }
    split: dict[str, object] = {
        "format_version": 1,
        "dataset_sha256": hashlib.sha256(f"dataset:{name}".encode()).hexdigest(),
        "seed": 7,
        "validation_fraction": 0.5,
        "group_fields": ["network_profile", "seed", "episode_id"],
        "training_records": 1,
        "validation_records": 1,
        "training_groups": [_group("train", 11, f"{name}-train")],
        "validation_groups": [_group("validation", 12, f"{name}-validation")],
        **hashes,
    }
    split_hash = canonical_split_manifest_hash(split)
    split["split_manifest_hash"] = split_hash
    (directory / "split_manifest.json").write_text(
        json.dumps(split, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    model_path = directory / "offline_q_model.pt"
    torch.save({
        "algorithm": "masked_discrete_cql",
        "state_dict": {},
        "observation_size": builder.observation_size,
        "action_count": len(ActionCodec()),
        "split_manifest_hash": split_hash,
        **hashes,
    }, model_path)
    model_hash = sha256_file(model_path)
    detector = OODDetector(
        np.zeros(builder.observation_size),
        np.ones(builder.observation_size),
        threshold=1.0,
        action_schema_hash=action_hash,
        state_schema_hash=builder.schema_hash,
        state_stats_hash=builder.stats_hash,
        split_manifest_hash=split_hash,
        candidate_model_hash=model_hash,
        reward_schema_hash=DURATION_REWARD_SCHEMA_HASH,
    )
    detector.save(directory / "ood_detector.json")
    provenance = TrainingProvenance(
        git_commit="a" * 40,
        git_commit_sha256=hashlib.sha256(b"test-git").hexdigest(),
        git_dirty=False,
        git_status_hash=hashlib.sha256(b"test-status").hexdigest(),
        config_hash=hashlib.sha256(f"test-config:{name}".encode()).hexdigest(),
        seed=7,
    )
    metadata: dict[str, object] = {
        "trainer": "masked_discrete_conservative_q_learning",
        "algorithm": "discrete_cql",
        "records": 2,
        "training_records": 1,
        "validation_records": 1,
        "training_groups": 1,
        "validation_groups": 1,
        "split_manifest_path": "split_manifest.json",
        "split_manifest_hash": split_hash,
        "state_builder_path": "state_schema.json",
        "candidate_model_hash": model_hash,
        "policy_version": f"cql:{model_hash}",
        "ood_detector_path": "ood_detector.json",
        "ood_detector_hash": detector.detector_hash,
        "ood_binding": {
            "detector_hash": detector.detector_hash,
            "action_schema_hash": action_hash,
            "state_schema_hash": builder.schema_hash,
            "state_stats_hash": builder.stats_hash,
            "split_manifest_hash": split_hash,
            "candidate_model_hash": model_hash,
            "reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
        },
        "provenance": provenance.to_dict(),
        "model_freeze_manifest_path": "model_freeze_manifest.json",
        **hashes,
    }
    (directory / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    freeze_model_directory(
        directory,
        algorithm="discrete_cql",
        primary_artifact="offline_q_model.pt",
        provenance=provenance,
        bindings={**hashes, "split_manifest_hash": split_hash},
    )
    registry.register_candidate(
        candidate_id,
        directory,
        action_schema_hash=action_hash,
        state_schema_hash=builder.schema_hash,
        state_stats_hash=builder.stats_hash,
        reward_schema_hash=DURATION_REWARD_SCHEMA_HASH,
        metadata=metadata,
    )
    return candidate_id, directory


def _rows(
    *,
    median: float,
    p95: float,
    profile: str = "promotion_holdout",
    seed: int = 9001,
    episode: str = "promotion-eval",
    security: int = 0,
    invalid: int = 0,
    hashes: int = 0,
    auth: int = 0,
) -> tuple[EvaluationRow, ...]:
    group_id = canonical_group_id(profile, seed, episode)
    durations = [median] * 18 + [p95] * 2
    return tuple(
        EvaluationRow(
            sample_id=f"sample-{index:02d}",
            condition_id=f"condition-{index:02d}",
            network_profile=profile,
            seed=seed,
            episode_id=episode,
            group_id=group_id,
            completed=True,
            completion_s=duration,
            security_violations=security if index == 0 else 0,
            invalid_actions=invalid if index == 0 else 0,
            hash_failures=hashes if index == 0 else 0,
            authentication_failures=auth if index == 0 else 0,
        )
        for index, duration in enumerate(durations)
    )


def _bundle(
    registry: CandidateRegistry,
    candidate_id: str,
    *,
    candidate_rows: tuple[EvaluationRow, ...] | None = None,
    baseline_rows: tuple[EvaluationRow, ...] | None = None,
    baseline_hash: str | None = None,
) -> EvaluationBundle:
    record = registry.get(candidate_id)
    return EvaluationBundle(
        candidate_id=candidate_id,
        candidate_model_hash=record.candidate_model_hash,
        candidate_split_manifest_hash=record.split_manifest_hash,
        baseline_artifact_hash=baseline_hash or str(registry.trusted_baseline_artifact_hash),
        evaluator_manifest_hash="1" * 64,
        config_manifest_hash="2" * 64,
        code_manifest_hash="3" * 64,
        run_manifest_hash="4" * 64,
        candidate_rows=candidate_rows or _rows(median=9.8, p95=11.8),
        baseline_rows=baseline_rows or _rows(median=10.0, p95=12.0),
    )


def _approve(registry: CandidateRegistry, candidate_id: str) -> str:
    reference = registry.import_evaluation_bundle(candidate_id, _bundle(registry, candidate_id))
    decision = registry.record_gate(candidate_id, reference)
    assert decision.passed
    return reference.evidence_hash


def test_candidate_evaluation_authorization_is_explicit_scoped_and_not_deployment(
    tmp_path: Path,
) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, directory = _write_candidate(registry, "evaluation-authorization")
    with pytest.raises(PermissionError, match="explicit_authorization"):
        registry.authorize_candidate_evaluation(
            candidate_id,
            execution_scope=CANDIDATE_EVALUATION_SCOPE,
            domain_label=CANDIDATE_EVALUATION_DOMAIN,
            transport="tls",
        )
    with pytest.raises(ValueError, match="held_out"):
        registry.authorize_candidate_evaluation(
            candidate_id,
            execution_scope=CANDIDATE_EVALUATION_SCOPE,
            domain_label="in_domain",
            transport="tls",
            explicit_authorization=True,
        )
    with pytest.raises(PermissionError, match="formal complete-matrix"):
        registry.authorize_candidate_evaluation(
            candidate_id,
            execution_scope=CANDIDATE_EVALUATION_SCOPE,
            domain_label=CANDIDATE_EVALUATION_DOMAIN,
            transport="tls",
            explicit_authorization=True,
        )

    from sacf_rl.online.learner import train_conservative_offline_q
    from sacf_rl.tests.formal_lineage_fixture import registered_formal_manifest_for_records
    from sacf_rl.tests.test_online_shadow import trajectory

    records = [trajectory(index) for index in range(6)]
    candidate_id, directory = registry.allocate_directory()
    metadata = train_conservative_offline_q(
        records,
        directory,
        threading.Event(),
        epochs=1,
        trajectory_manifest=registered_formal_manifest_for_records(
            records,
            tmp_path / "formal-training-source",
        ),
    )
    registry.register_candidate(
        candidate_id,
        directory,
        action_schema_hash=str(metadata["action_schema_hash"]),
        state_schema_hash=str(metadata["state_schema_hash"]),
        state_stats_hash=str(metadata["state_stats_hash"]),
        reward_schema_hash=str(metadata["reward_schema_hash"]),
        metadata=metadata,
    )
    authorization = registry.authorize_candidate_evaluation(
        candidate_id,
        execution_scope=CANDIDATE_EVALUATION_SCOPE,
        domain_label=CANDIDATE_EVALUATION_DOMAIN,
        transport="tls",
        explicit_authorization=True,
    )
    with pytest.raises(ValueError, match="active"):
        registry.model_directory(candidate_id, require_active=True)
    assert registry.candidate_evaluation_model_directory(
        authorization.authorization_hash,
        execution_scope=CANDIDATE_EVALUATION_SCOPE,
        domain_label=CANDIDATE_EVALUATION_DOMAIN,
        transport="tls",
    ) == directory.resolve()
    assert registry.load_candidate_evaluation_authorization(
        authorization.authorization_hash
    ) == authorization
    with pytest.raises(PermissionError, match="does not match"):
        registry.candidate_evaluation_model_directory(
            authorization,
            execution_scope=CANDIDATE_EVALUATION_SCOPE,
            domain_label=CANDIDATE_EVALUATION_DOMAIN,
            transport="quic",
        )
    _approve(registry, candidate_id)
    registry.promote(candidate_id, manual_approval=True)
    with pytest.raises(PermissionError, match="approved or active"):
        registry.candidate_evaluation_model_directory(
            authorization,
            execution_scope=CANDIDATE_EVALUATION_SCOPE,
            domain_label=CANDIDATE_EVALUATION_DOMAIN,
            transport="tls",
        )


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_metrics_reject_nonfinite_completion_times(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        EvaluationMetrics(20, 1.0, value, 12.0, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="finite"):
        EvaluationMetrics(20, 1.0, 10.0, value, 0, 0, 0, 0)


def test_metrics_require_integer_counts_and_monotonic_quantiles() -> None:
    with pytest.raises(ValueError, match="p95"):
        EvaluationMetrics(20, 1.0, 12.0, 10.0, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="integer"):
        EvaluationMetrics(20, 1.0, 10.0, 12.0, 0.0, 0, 0, 0)  # type: ignore[arg-type]


def test_joint_bundle_rejects_unpaired_and_duplicate_rows(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, _ = _write_candidate(registry, "paired")
    candidate = _rows(median=9.8, p95=11.8)
    baseline = _rows(median=10.0, p95=12.0)
    unpaired = (replace(baseline[0], sample_id="different-sample"),) + baseline[1:]
    with pytest.raises(ValueError, match="pairs differ"):
        _bundle(registry, candidate_id, candidate_rows=candidate, baseline_rows=unpaired)
    with pytest.raises(ValueError, match="duplicate"):
        _bundle(registry, candidate_id, candidate_rows=candidate[:-1] + (candidate[0],))
    with pytest.raises(ValueError, match="groups differ"):
        changed = replace(
            baseline[0],
            network_profile="other",
            group_id=canonical_group_id("other", baseline[0].seed, baseline[0].episode_id),
        )
        _bundle(registry, candidate_id, baseline_rows=(changed,) + baseline[1:])


def test_joint_bundle_rejects_boolean_version_and_non_row_values(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, _ = _write_candidate(registry, "strict-types")
    bundle = _bundle(registry, candidate_id)
    with pytest.raises(ValueError, match="format"):
        replace(bundle, format_version=True)
    with pytest.raises(ValueError, match="EvaluationRow"):
        replace(bundle, candidate_rows=(object(),) + bundle.candidate_rows[1:])  # type: ignore[arg-type]


def test_registry_recomputes_raw_metrics_and_records_content_addressed_evidence(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, _ = _write_candidate(registry, "good")
    reference = registry.import_evaluation_bundle(candidate_id, _bundle(registry, candidate_id))
    evidence_file = registry.root / reference.relative_path
    assert evidence_file.is_file()
    assert sha256_file(evidence_file) == reference.evidence_hash
    decision = ShadowLifecycle(registry).evaluate_candidate(candidate_id, reference)
    assert decision.passed
    assert decision.candidate.median_completion_s == pytest.approx(9.8)
    record = registry.get(candidate_id)
    assert record.status is CandidateStatus.APPROVED
    assert record.evidence_hash == reference.evidence_hash
    assert record.gate_config_hash == decision.gate_config_hash


def test_gate_rejects_paired_runs_when_both_policies_never_complete(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, _ = _write_candidate(registry, "all-failed")
    failed_rows = tuple(
        replace(row, completed=False, completion_s=0.0)
        for row in _rows(median=9.8, p95=11.8)
    )
    reference = registry.import_evaluation_bundle(
        candidate_id,
        _bundle(
            registry,
            candidate_id,
            candidate_rows=failed_rows,
            baseline_rows=failed_rows,
        ),
    )
    decision = registry.record_gate(candidate_id, reference)
    assert not decision.passed
    assert set(decision.reasons) >= {
        "baseline_completion_below_minimum",
        "candidate_completion_below_minimum",
    }


def test_gate_rejects_raw_candidate_faults(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, _ = _write_candidate(registry, "faults")
    bad_rows = _rows(median=10.5, p95=13.0, security=1, invalid=1, hashes=1, auth=1)
    reference = registry.import_evaluation_bundle(
        candidate_id,
        _bundle(registry, candidate_id, candidate_rows=bad_rows),
    )
    decision = registry.record_gate(candidate_id, reference)
    assert not decision.passed
    assert set(decision.reasons) >= {
        "security_violation",
        "median_completion_degradation",
        "p95_completion_degradation",
        "invalid_action",
        "hash_failure",
        "authentication_failure",
    }


def test_split_hash_is_recomputed_instead_of_trusting_embedded_value(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, directory = _write_candidate(registry, "split")
    split_path = directory / "split_manifest.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    split["training_records"] = 999
    split_path.write_text(json.dumps(split), encoding="utf-8")
    with pytest.raises(ValueError, match="split manifest hash|changed after registration"):
        registry.model_directory(candidate_id)


def test_registration_derives_schema_hashes_from_artifacts(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    with pytest.raises(ValueError, match="action_schema_hash binding mismatch"):
        _write_candidate(registry, "forged", bound_action_hash="f" * 64)


def test_evaluation_must_be_independent_of_model_development_groups(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, _ = _write_candidate(registry, "leakage")
    exact = _rows(
        median=9.8,
        p95=11.8,
        profile="train",
        seed=11,
        episode="leakage-train",
    )
    with pytest.raises(ValueError, match="overlap"):
        registry.import_evaluation_bundle(
            candidate_id,
            _bundle(registry, candidate_id, candidate_rows=exact, baseline_rows=exact),
        )
    coarse = _rows(
        median=9.8,
        p95=11.8,
        profile="train",
        seed=11,
        episode="renamed-evaluation-episode",
    )
    with pytest.raises(ValueError, match="network_profile/seed"):
        registry.import_evaluation_bundle(
            candidate_id,
            _bundle(registry, candidate_id, candidate_rows=coarse, baseline_rows=coarse),
        )


def test_baseline_is_pinned_outside_submitted_bundle(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, _ = _write_candidate(registry, "baseline")
    with pytest.raises(ValueError, match="pinned baseline"):
        registry.import_evaluation_bundle(
            candidate_id,
            _bundle(registry, candidate_id, baseline_hash="f" * 64),
        )


def test_record_gate_rejects_bare_metrics_and_active_regating(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, _ = _write_candidate(registry, "state")
    with pytest.raises(TypeError, match="EvidenceReference"):
        registry.record_gate(  # type: ignore[arg-type]
            candidate_id,
            EvaluationMetrics(20, 1.0, 9.0, 10.0, 0, 0, 0, 0),
        )
    evidence_hash = _approve(registry, candidate_id)
    registry.promote(candidate_id, manual_approval=True)
    with pytest.raises(ValueError, match="candidate or rejected"):
        registry.import_evaluation_bundle(candidate_id, _bundle(registry, candidate_id))
    with pytest.raises(ValueError, match="candidate or rejected"):
        registry.record_gate(candidate_id, evidence_hash)


def test_rollback_revalidates_predecessor_before_reactivation(tmp_path: Path) -> None:
    registry = CandidateRegistry(tmp_path / "registry")
    first, first_dir = _write_candidate(registry, "first")
    _approve(registry, first)
    registry.promote(first, manual_approval=True)
    second, _ = _write_candidate(registry, "second")
    _approve(registry, second)
    registry.promote(second, manual_approval=True)
    (first_dir / "offline_q_model.pt").write_bytes(b"tampered")
    assert registry.rollback("guard") is None
    assert registry.active_id is None
    assert registry.get(second).status is CandidateStatus.ROLLED_BACK


def test_v1_migration_clears_activation_and_quarantines_unbound_records(tmp_path: Path) -> None:
    root = tmp_path / "registry"
    root.mkdir()
    (root / "registry.json").write_text(json.dumps({
        "format_version": 1,
        "active_id": "legacy",
        "activation_history": ["legacy"],
        "candidates": {"legacy": {"candidate_id": "legacy", "status": "active"}},
    }), encoding="utf-8")
    registry = CandidateRegistry(root)
    assert registry.active_id is None
    payload = json.loads((root / "registry.json").read_text(encoding="utf-8"))
    assert payload["format_version"] == 3
    assert payload["candidates"] == {}
    assert "legacy" in payload["legacy_quarantine"]


def test_two_registry_instances_do_not_lose_concurrent_registrations(tmp_path: Path) -> None:
    root = tmp_path / "registry"
    first_registry = CandidateRegistry(root)
    second_registry = CandidateRegistry(root)
    first_id, first_dir = first_registry.allocate_directory()
    second_id, second_dir = second_registry.allocate_directory()

    # Build the artifact trees before racing only the registry transactions.
    def build(registry: CandidateRegistry, candidate_id: str, directory: Path, name: str) -> None:
        original_allocate = registry.allocate_directory
        registry.allocate_directory = lambda: (candidate_id, directory)  # type: ignore[method-assign]
        try:
            written_id, _ = _write_candidate(registry, name)
            assert written_id == candidate_id
        finally:
            registry.allocate_directory = original_allocate  # type: ignore[method-assign]

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(build, first_registry, first_id, first_dir, "concurrent-a"),
            executor.submit(build, second_registry, second_id, second_dir, "concurrent-b"),
        ]
        for future in futures:
            future.result()
    reopened = CandidateRegistry(root)
    assert reopened.get(first_id).candidate_id == first_id
    assert reopened.get(second_id).candidate_id == second_id
