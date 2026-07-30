from __future__ import annotations

import json
from pathlib import Path

import pytest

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
    result = train_maskable_ppo(lambda: make_env(321), model_dir, total_timesteps=32, seed=321, n_steps=16, batch_size=8)
    assert Path(result.model_path).is_file()
    assert Path(result.metadata_path).is_file()
    probe = make_env(999)
    model, metadata = load_maskable_ppo(model_dir, probe)
    assert metadata["algorithm"] == "MaskablePPO"
    episodes = evaluate_maskable_ppo(model, lambda seed: make_env(seed), seeds=[999, 1000])
    assert len(episodes) == 2
    assert sum(episode.security_violations for episode in episodes) == 0
    assert sum(episode.illegal_actions for episode in episodes) == 0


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

