"""MaskablePPO training, schema-bound checkpointing, loading, and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
import random
from typing import Callable, Sequence

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.vec_env import DummyVecEnv
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.utils import get_action_masks

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.rl.env import SafeACFEnv


EnvFactory = Callable[[], SafeACFEnv]


class JsonTrainingTrace(BaseCallback):
    """Write bounded per-step learning evidence without model internals or secrets."""

    def __init__(self, path: Path) -> None:
        super().__init__(verbose=0)
        self.path = path
        self._stream = None

    def _on_training_start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("w", encoding="utf-8", newline="\n")

    def _on_step(self) -> bool:
        if self._stream is None:
            raise RuntimeError("training trace stream is not open")
        record = {
            "timesteps": self.num_timesteps,
            "rewards": np.asarray(self.locals.get("rewards", [])).astype(float).tolist(),
            "dones": np.asarray(self.locals.get("dones", [])).astype(bool).tolist(),
            "actions": np.asarray(self.locals.get("actions", [])).astype(int).reshape(-1).tolist(),
        }
        self._stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        return True

    def _on_training_end(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model_path: str
    metadata_path: str
    total_timesteps: int
    seed: int
    action_schema_hash: str
    state_schema_hash: str


@dataclass(frozen=True, slots=True)
class EvaluationEpisode:
    episode: int
    seed: int
    reward: float
    elapsed_s: float
    blocks: int
    security_violations: int
    illegal_actions: int


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_maskable_ppo(
    env_factory: EnvFactory,
    output_dir: str | Path,
    *,
    total_timesteps: int,
    seed: int = 20260729,
    learning_rate: float = 3e-4,
    n_steps: int = 128,
    batch_size: int = 64,
) -> TrainingResult:
    """Train with masks at collection time and persist all compatibility metadata."""

    if total_timesteps < 1 or n_steps < 2 or batch_size < 2:
        raise ValueError("invalid PPO training sizes")
    if n_steps % batch_size != 0:
        raise ValueError("batch_size must divide n_steps for reproducible minibatches")
    _set_seeds(seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    vec_env = DummyVecEnv([env_factory])
    raw_env = vec_env.envs[0]
    if not isinstance(raw_env, SafeACFEnv):
        raise TypeError("env_factory must create SafeACFEnv")
    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        gamma=0.99,
        gae_lambda=0.95,
        policy_kwargs={"net_arch": [256, 128]},
        seed=seed,
        verbose=0,
        device="cpu",
    )
    trace = JsonTrainingTrace(output / "training_events.jsonl")
    checkpoint = CheckpointCallback(
        save_freq=max(n_steps, total_timesteps // 2),
        save_path=str(output / "checkpoints"),
        name_prefix="maskable_ppo",
    )
    model.learn(total_timesteps=total_timesteps, callback=[trace, checkpoint], progress_bar=False)
    model_path = output / "model"
    model.save(model_path)
    raw_env.codec.save(output / "action_schema.json")
    raw_env.state_builder.save(output / "state_schema.json")
    metadata = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "MaskablePPO",
        "total_timesteps": total_timesteps,
        "seed": seed,
        "learning_rate": learning_rate,
        "n_steps": n_steps,
        "batch_size": batch_size,
        "policy_layers": [256, 128],
        "action_schema_hash": raw_env.codec.schema_hash,
        "state_schema_hash": raw_env.state_builder.schema_hash,
        "state_stats_hash": raw_env.state_builder.stats_hash,
        "network_profile": raw_env.network_profile.name,
        "file_size_bytes": raw_env.file_size_bytes,
        "superblock_size": raw_env.superblock_size,
        "reward": asdict(raw_env.reward_config),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "gymnasium", "stable-baselines3", "sb3-contrib", "numpy")
        },
    }
    metadata_path = output / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    vec_env.close()
    return TrainingResult(
        model_path=str(model_path.with_suffix(".zip")),
        metadata_path=str(metadata_path),
        total_timesteps=total_timesteps,
        seed=seed,
        action_schema_hash=raw_env.codec.schema_hash,
        state_schema_hash=raw_env.state_builder.schema_hash,
    )


def load_maskable_ppo(model_dir: str | Path, env: SafeACFEnv | None = None) -> tuple[MaskablePPO, dict[str, object]]:
    """Refuse checkpoints whose stable actions, state features, or stats differ."""

    directory = Path(model_dir)
    metadata = json.loads((directory / "model_metadata.json").read_text(encoding="utf-8"))
    codec = ActionCodec.load_and_validate(directory / "action_schema.json")
    state_builder = StateBuilder.load(directory / "state_schema.json")
    if metadata.get("action_schema_hash") != codec.schema_hash:
        raise ValueError("model action schema mismatch")
    if metadata.get("state_schema_hash") != state_builder.schema_hash or metadata.get("state_stats_hash") != state_builder.stats_hash:
        raise ValueError("model state schema or normalization mismatch")
    if env is not None:
        if env.codec.schema_hash != codec.schema_hash or env.state_builder.schema_hash != state_builder.schema_hash:
            raise ValueError("evaluation environment schema mismatch")
    model = MaskablePPO.load(directory / "model", env=env, device="cpu")
    return model, metadata


def evaluate_maskable_ppo(
    model: MaskablePPO,
    env_factory: Callable[[int], SafeACFEnv],
    *,
    seeds: Sequence[int],
) -> list[EvaluationEpisode]:
    """Evaluate deterministically on explicit held-out seeds with fresh masks."""

    results: list[EvaluationEpisode] = []
    for episode, seed in enumerate(seeds):
        env = env_factory(seed)
        observation, _ = env.reset(seed=seed)
        terminated = False
        total_reward = 0.0
        elapsed_s = 0.0
        blocks = 0
        violations = 0
        illegal_actions = 0
        while not terminated:
            mask = env.action_masks()
            action, _state = model.predict(observation, deterministic=True, action_masks=mask)
            action_id = int(np.asarray(action).item())
            if not env.codec.validate(action_id) or not mask[action_id]:
                illegal_actions += 1
                raise RuntimeError("MaskablePPO predicted an illegal action")
            observation, reward, terminated, truncated, info = env.step(action_id)
            if truncated:
                raise RuntimeError("evaluation episode truncated")
            total_reward += float(reward)
            elapsed_s = float(info["elapsed_s"])
            violations += int(info["security_violations"])
            blocks += 1
        results.append(EvaluationEpisode(episode, seed, total_reward, elapsed_s, blocks, violations, illegal_actions))
        env.close()
    return results

