from __future__ import annotations

import json
from pathlib import Path

import pytest
from torch import nn

from sacf_rl.control_plane.state import FEATURE_NAMES, StateBuilder
from sacf_rl.rl.env import SafeACFEnv
from sacf_rl.rl.network import load_network_profiles
from sacf_rl.rl.training import evaluate_maskable_ppo, load_maskable_ppo, train_maskable_ppo


def profiles_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "network_profiles.yaml"


def test_small_maskable_ppo_train_save_load_and_evaluate(tmp_path: Path) -> None:
    profile = load_network_profiles(profiles_path())["bandwidth_drop"]

    def make_env(seed: int = 321) -> SafeACFEnv:
        return SafeACFEnv(
            network_profile=profile,
            file_size_bytes=2 * 1048576,
            superblock_size=1048576,
            seed=seed,
        )

    model_dir = tmp_path / "ppo"
    result = train_maskable_ppo(
        lambda: make_env(321),
        model_dir,
        total_timesteps=32,
        seed=321,
        n_steps=8,
        batch_size=8,
        gamma=0.91,
        gae_lambda=0.83,
        policy_layers=(32, 16),
        n_envs=2,
        normalization_episodes=2,
    )
    assert Path(result.model_path).is_file()
    assert Path(result.metadata_path).is_file()
    assert len(result.model_sha256) == 64
    assert len(result.reward_schema_hash) == 64
    assert len(result.split_manifest_hash) == 64
    assert len(result.freeze_manifest_hash) == 64
    assert (model_dir / "model_freeze_manifest.json").is_file()
    probe = make_env(999)
    model, metadata = load_maskable_ppo(model_dir, probe)
    assert metadata["algorithm"] == "MaskablePPO"
    assert metadata["gamma"] == 0.91
    assert metadata["gae_lambda"] == 0.83
    assert metadata["policy_layers"] == [32, 16]
    assert metadata["n_envs"] == 2
    assert metadata["environment_seeds"] == [321, 322]
    assert metadata["normalization"]["fitted"] is True
    assert metadata["normalization"]["frozen"] is True
    assert metadata["model_sha256"] == result.model_sha256
    assert metadata["split_manifest_hash"] == result.split_manifest_hash
    assert metadata["ood_detector"]["candidate_model_hash"] == result.model_sha256
    assert probe.state_builder.is_fitted and probe.state_builder.is_frozen
    policy_widths = [
        layer.out_features
        for layer in model.policy.mlp_extractor.policy_net
        if isinstance(layer, nn.Linear)
    ]
    assert policy_widths == [32, 16]
    distribution = json.loads((model_dir / "action_distribution.json").read_text(encoding="utf-8"))
    assert distribution == metadata["action_distribution"]
    assert distribution["total_actions"] >= 32
    assert sum(distribution["counts"]) == distribution["total_actions"]
    state_schema = json.loads((model_dir / "state_schema.json").read_text(encoding="utf-8"))
    assert state_schema["fitted"] is True and state_schema["frozen"] is True
    assert any(abs(value) > 1e-9 for value in state_schema["mean"])
    episodes = evaluate_maskable_ppo(model, lambda seed: make_env(seed), seeds=[999, 1000])
    assert len(episodes) == 2
    assert sum(episode.security_violations for episode in episodes) == 0
    assert sum(episode.illegal_actions for episode in episodes) == 0

    mismatched_builder = StateBuilder(
        mean=[1.0] * len(FEATURE_NAMES),
        std=[1.0] * len(FEATURE_NAMES),
        fitted=True,
        frozen=True,
    )
    mismatched_env = SafeACFEnv(
        network_profile=profile,
        file_size_bytes=2 * 1048576,
        superblock_size=1048576,
        state_builder=mismatched_builder,
        seed=1001,
    )
    with pytest.raises(ValueError, match="normalization mismatch"):
        load_maskable_ppo(model_dir, mismatched_env)


def test_model_load_rejects_schema_hash_tamper(tmp_path: Path) -> None:
    profile = load_network_profiles(profiles_path())["stable_good"]
    model_dir = tmp_path / "ppo"
    train_maskable_ppo(
        lambda: SafeACFEnv(network_profile=profile, file_size_bytes=1048576, superblock_size=1048576),
        model_dir,
        total_timesteps=16,
        seed=8,
        n_steps=8,
        batch_size=4,
    )
    metadata_path = model_dir / "model_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["action_schema_hash"] = "0" * 64
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="action schema"):
        load_maskable_ppo(model_dir)


def test_ppo_validates_multi_environment_rollout_size(tmp_path: Path) -> None:
    profile = load_network_profiles(profiles_path())["stable_good"]
    with pytest.raises(ValueError, match=r"n_steps \* n_envs"):
        train_maskable_ppo(
            lambda: SafeACFEnv(
                network_profile=profile,
                file_size_bytes=1048576,
                superblock_size=1048576,
            ),
            tmp_path / "ppo",
            total_timesteps=8,
            n_steps=3,
            batch_size=4,
            n_envs=2,
        )
