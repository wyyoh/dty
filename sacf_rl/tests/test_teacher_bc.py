from __future__ import annotations

import json
from pathlib import Path

import pytest

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import ACFETeacherPolicy
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.rl.behavior_cloning import load_behavior_cloning, train_behavior_cloning
from sacf_rl.rl.dataset import collect_teacher_dataset, load_teacher_dataset
from sacf_rl.rl.env import SafeACFEnv
from sacf_rl.rl.network import load_network_profiles


def profiles_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "network_profiles.yaml"


def test_teacher_dataset_and_masked_behavior_cloning(tmp_path: Path) -> None:
    profile = load_network_profiles(profiles_path())["mixed_mobile"]

    def factory(seed: int) -> SafeACFEnv:
        return SafeACFEnv(
            network_profile=profile,
            file_size_bytes=3 * 1048576,
            superblock_size=1048576,
            seed=seed,
        )

    dataset_path = tmp_path / "teacher.jsonl"
    summary = collect_teacher_dataset(factory, ACFETeacherPolicy(), episodes=3, seed=100, output_path=dataset_path)
    assert summary.records == 9
    assert summary.security_violations == 0
    records = load_teacher_dataset(dataset_path)
    assert all(record.action_mask[record.teacher_action_id] for record in records)
    assert all(record.action_costs[record.teacher_action_id] is not None for record in records)
    assert [record.block_id for record in records] == [0, 1, 2] * 3

    state_builder = StateBuilder().freeze()
    state_stats_hash = state_builder.stats_hash
    metrics = train_behavior_cloning(
        dataset_path,
        tmp_path / "bc",
        epochs=3,
        batch_size=4,
        seed=100,
        state_stats_hash=state_stats_hash,
        state_builder=state_builder,
    )
    assert metrics.validation_legal_rate == 1.0
    assert 0.0 <= metrics.validation_accuracy <= 1.0
    assert metrics.validation_mean_predicted_cost is not None
    assert metrics.state_stats_hash == state_stats_hash
    assert len(metrics.model_sha256) == 64
    assert len(metrics.reward_schema_hash) == 64
    assert len(metrics.freeze_manifest_hash) == 64
    assert (tmp_path / "bc" / "model_freeze_manifest.json").is_file()
    assert (tmp_path / "bc" / "training_metadata.json").is_file()
    saved_builder = StateBuilder.load(tmp_path / "bc" / "state_schema.json")
    assert saved_builder.is_frozen
    assert saved_builder.stats_hash == state_stats_hash
    manifest = json.loads((tmp_path / "bc" / "split_manifest.json").read_text(encoding="utf-8"))
    training_groups = {group["group_id"] for group in manifest["training_groups"]}
    validation_groups = {group["group_id"] for group in manifest["validation_groups"]}
    assert training_groups.isdisjoint(validation_groups)
    assert {group["seed"] for group in manifest["training_groups"]}.isdisjoint(
        {group["seed"] for group in manifest["validation_groups"]}
    )
    repeated = train_behavior_cloning(
        dataset_path,
        tmp_path / "bc-repeat",
        epochs=1,
        batch_size=4,
        seed=100,
        state_stats_hash=state_stats_hash,
        state_builder=state_builder,
    )
    assert repeated.split_manifest_hash == metrics.split_manifest_hash
    network = load_behavior_cloning(
        tmp_path / "bc" / "bc_model.pt",
        codec=ActionCodec(),
        state_schema_hash=records[0].state_schema_hash,
        state_stats_hash=state_stats_hash,
    )
    assert network.training is False
    with pytest.raises(ValueError, match="normalization"):
        load_behavior_cloning(
            tmp_path / "bc" / "bc_model.pt",
            codec=ActionCodec(),
            state_schema_hash=records[0].state_schema_hash,
            state_stats_hash="0" * 64,
        )


def test_behavior_cloning_rejects_a_single_episode_group(tmp_path: Path) -> None:
    profile = load_network_profiles(profiles_path())["stable_good"]

    def factory(seed: int) -> SafeACFEnv:
        return SafeACFEnv(
            network_profile=profile,
            file_size_bytes=1048576,
            superblock_size=1048576,
            seed=seed,
        )

    dataset_path = tmp_path / "single-group.jsonl"
    collect_teacher_dataset(factory, ACFETeacherPolicy(), episodes=1, seed=7, output_path=dataset_path)
    with pytest.raises(ValueError, match="at least two episode/seed/network groups"):
        train_behavior_cloning(dataset_path, tmp_path / "bc", epochs=1, seed=7)
