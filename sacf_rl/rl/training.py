"""MaskablePPO training, schema-bound checkpointing, loading, and evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
import math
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
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.provenance import (
    TrainingProvenance,
    atomic_write_json,
    canonical_json_hash,
    capture_training_provenance,
    freeze_model_directory,
    verify_model_freeze_manifest,
)
from sacf_rl.rl.env import SafeACFEnv


EnvFactory = Callable[[], SafeACFEnv]


class JsonTrainingTrace(BaseCallback):
    """Write bounded per-step learning evidence without model internals or secrets."""

    def __init__(self, path: Path, distribution_path: Path, action_count: int) -> None:
        super().__init__(verbose=0)
        self.path = path
        self.distribution_path = distribution_path
        self.action_count = action_count
        self._action_counts = np.zeros(action_count, dtype=np.int64)
        self._stream = None

    def _on_training_start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._stream = self.path.open("w", encoding="utf-8", newline="\n")

    def _on_step(self) -> bool:
        if self._stream is None:
            raise RuntimeError("training trace stream is not open")
        actions = np.asarray(self.locals.get("actions", [])).astype(int).reshape(-1)
        if actions.size and (np.any(actions < 0) or np.any(actions >= self.action_count)):
            raise RuntimeError("training callback observed an action outside the stable schema")
        if actions.size:
            self._action_counts += np.bincount(actions, minlength=self.action_count)
        infos = self.locals.get("infos", [])
        scenarios = [
            {
                "scenario_id": info.get("scenario_id"),
                "episode_seed": info.get("episode_seed"),
                "network_profile": info.get("network_profile"),
            }
            for info in infos
            if isinstance(info, dict)
        ]
        record = {
            "timesteps": self.num_timesteps,
            "rewards": np.asarray(self.locals.get("rewards", [])).astype(float).tolist(),
            "dones": np.asarray(self.locals.get("dones", [])).astype(bool).tolist(),
            "actions": actions.tolist(),
            "scenarios": scenarios,
        }
        self._stream.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        return True

    def _on_training_end(self) -> None:
        if self._stream is not None:
            self._stream.close()
            self._stream = None
        self.distribution_path.write_text(
            json.dumps(self.action_distribution, indent=2, sort_keys=True), encoding="utf-8"
        )

    @property
    def action_distribution(self) -> dict[str, object]:
        total = int(self._action_counts.sum())
        probabilities = (
            self._action_counts.astype(np.float64) / total if total else np.zeros(self.action_count, dtype=np.float64)
        )
        positive = probabilities[probabilities > 0]
        entropy = float(-np.sum(positive * np.log(positive))) if positive.size else 0.0
        dominant_action_id = int(np.argmax(self._action_counts)) if total else None
        return {
            "total_actions": total,
            "unique_actions": int(np.count_nonzero(self._action_counts)),
            "counts": self._action_counts.astype(int).tolist(),
            "probabilities": probabilities.tolist(),
            "dominant_action_id": dominant_action_id,
            "dominant_fraction": float(self._action_counts.max() / total) if total else 0.0,
            "entropy_nats": entropy,
            "normalized_entropy": entropy / math.log(self.action_count) if self.action_count > 1 else 0.0,
        }


@dataclass(frozen=True, slots=True)
class TrainingResult:
    model_path: str
    metadata_path: str
    total_timesteps: int
    seed: int
    action_schema_hash: str
    state_schema_hash: str
    state_stats_hash: str
    reward_schema_hash: str
    split_manifest_hash: str
    model_sha256: str
    freeze_manifest_hash: str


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


@dataclass(frozen=True, slots=True)
class NormalizationCalibration:
    builder: StateBuilder
    samples: int
    episodes: int


def calibrate_state_builder(
    env_factory: EnvFactory,
    *,
    seed: int,
    episodes: int,
) -> NormalizationCalibration:
    """Collect deterministic training-only telemetry, fit statistics, then freeze them."""

    if episodes < 1:
        raise ValueError("normalization_episodes must be positive")
    env = env_factory()
    if not isinstance(env, SafeACFEnv):
        raise TypeError("env_factory must create SafeACFEnv")
    snapshots = []
    rng = np.random.default_rng(seed ^ 0x5ACF)
    try:
        for episode in range(episodes):
            env.reset(seed=seed + episode)
            snapshots.append(env.latest_snapshot)
            terminated = False
            while not terminated:
                legal = np.flatnonzero(env.action_masks())
                if not legal.size:
                    raise RuntimeError("normalization rollout has no legal action")
                action_id = int(rng.choice(legal))
                _observation, _reward, terminated, truncated, _info = env.step(action_id)
                if truncated:
                    raise RuntimeError("normalization rollout was truncated")
                snapshots.append(env.latest_snapshot)
        builder = StateBuilder(history_length=env.state_builder.history_length)
        builder.fit(snapshots)
        builder.freeze()
        return NormalizationCalibration(builder, len(snapshots), episodes)
    finally:
        env.close()


def _bind_state_builder(env: SafeACFEnv, expected: StateBuilder) -> None:
    """Adopt model-owned stats only for a pristine builder; reject configured mismatches."""

    runtime = env.state_builder
    if runtime.schema_hash != expected.schema_hash:
        raise ValueError("evaluation environment state schema mismatch")
    if runtime.stats_hash != expected.stats_hash and (runtime.is_fitted or runtime.is_frozen):
        raise ValueError("evaluation environment normalization mismatch")
    env.state_builder = expected.clone(frozen=True)


def _collect_training_domain_observations(
    env_factory: EnvFactory,
    builder: StateBuilder,
    *,
    seed: int,
    episodes: int,
) -> np.ndarray:
    """Collect normalized states from training-domain rollouts for OOD calibration."""

    rows: list[np.ndarray] = []
    rng = np.random.default_rng(seed ^ 0x00D)
    for episode in range(episodes):
        env = env_factory()
        try:
            _bind_state_builder(env, builder)
            observation, _info = env.reset(seed=seed + 10_000 + episode)
            rows.append(np.asarray(observation, dtype=np.float64))
            terminated = False
            while not terminated:
                legal = np.flatnonzero(env.action_masks())
                action_id = int(rng.choice(legal))
                observation, _reward, terminated, truncated, _info = env.step(action_id)
                if truncated:
                    raise RuntimeError("OOD calibration rollout was truncated")
                rows.append(np.asarray(observation, dtype=np.float64))
        finally:
            env.close()
    if len(rows) < 4:
        raise RuntimeError("OOD calibration requires at least four training-domain states")
    return np.stack(rows)


def train_maskable_ppo(
    env_factory: EnvFactory,
    output_dir: str | Path,
    *,
    total_timesteps: int,
    seed: int = 20260729,
    learning_rate: float = 3e-4,
    n_steps: int = 128,
    batch_size: int = 64,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    policy_layers: Sequence[int] = (256, 128),
    n_envs: int = 1,
    normalization_episodes: int = 4,
    normalization_calibration: NormalizationCalibration | None = None,
    provenance: TrainingProvenance | None = None,
) -> TrainingResult:
    """Train with masks at collection time and persist all compatibility metadata."""

    if total_timesteps < 1 or n_steps < 2 or batch_size < 2 or n_envs < 1:
        raise ValueError("invalid PPO training sizes")
    if (n_steps * n_envs) % batch_size != 0:
        raise ValueError("batch_size must divide n_steps * n_envs for reproducible minibatches")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not 0 < gamma <= 1 or not 0 <= gae_lambda <= 1:
        raise ValueError("gamma and gae_lambda are outside valid ranges")
    layers = tuple(policy_layers)
    if not layers or any(not isinstance(width, int) or isinstance(width, bool) or width < 1 for width in layers):
        raise ValueError("policy_layers must contain positive integers")
    _set_seeds(seed)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    calibration = normalization_calibration or calibrate_state_builder(
        env_factory,
        seed=seed,
        episodes=normalization_episodes,
    )
    if not calibration.builder.is_fitted or not calibration.builder.is_frozen:
        raise ValueError("normalization calibration must be fitted and frozen")
    ood_observations = _collect_training_domain_observations(
        env_factory,
        calibration.builder,
        seed=seed,
        episodes=normalization_episodes,
    )
    ood_detector = OODDetector.fit(
        ood_observations,
        action_schema_hash=ActionCodec().schema_hash,
        state_schema_hash=calibration.builder.schema_hash,
        state_stats_hash=calibration.builder.stats_hash,
    )

    def normalized_factory(rank: int) -> EnvFactory:
        def factory() -> SafeACFEnv:
            env = env_factory()
            if not isinstance(env, SafeACFEnv):
                raise TypeError("env_factory must create SafeACFEnv")
            _bind_state_builder(env, calibration.builder)
            env.base_seed = seed + rank
            env.episode_seed_stride = n_envs
            env._reset_count = 0
            return env

        return factory

    environment_seeds = [seed + rank for rank in range(n_envs)]
    vec_env = DummyVecEnv([normalized_factory(rank) for rank in range(n_envs)])
    raw_env = vec_env.envs[0]
    if not isinstance(raw_env, SafeACFEnv):
        raise TypeError("env_factory must create SafeACFEnv")
    reward_schema_hash = canonical_json_hash(
        {
            "format_version": 1,
            "algorithm": "safe_acf_weighted_surrogate_reward",
            "hard_security_outside_reward": True,
            "weights": asdict(raw_env.reward_config),
        }
    )
    training_domain = (
        None if raw_env._scenario_sampler is None else raw_env._scenario_sampler.manifest()
    )
    training_config: dict[str, object] = {
        "algorithm": "MaskablePPO",
        "total_timesteps": total_timesteps,
        "seed": seed,
        "learning_rate": learning_rate,
        "n_steps": n_steps,
        "batch_size": batch_size,
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "policy_layers": list(layers),
        "n_envs": n_envs,
        "normalization_episodes": normalization_episodes,
        "environment_seeds": environment_seeds,
        "training_domain": training_domain,
        "action_schema_hash": raw_env.codec.schema_hash,
        "state_schema_hash": raw_env.state_builder.schema_hash,
        "state_stats_hash": raw_env.state_builder.stats_hash,
        "reward_schema_hash": reward_schema_hash,
    }
    resolved_provenance = provenance or capture_training_provenance(training_config, seed=seed)
    if resolved_provenance.config_hash != canonical_json_hash(training_config) or resolved_provenance.seed != seed:
        raise ValueError("PPO provenance does not match the training configuration")
    model = MaskablePPO(
        "MlpPolicy",
        vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        gamma=gamma,
        gae_lambda=gae_lambda,
        policy_kwargs={"net_arch": list(layers)},
        seed=seed,
        verbose=0,
        device="cpu",
    )
    trace = JsonTrainingTrace(
        output / "training_events.jsonl",
        output / "action_distribution.json",
        len(raw_env.codec),
    )
    checkpoint = CheckpointCallback(
        save_freq=max(max(n_steps, total_timesteps // 2) // n_envs, 1),
        save_path=str(output / "checkpoints"),
        name_prefix="maskable_ppo",
    )
    model.learn(total_timesteps=total_timesteps, callback=[trace, checkpoint], progress_bar=False)
    model_path = output / "model"
    model.save(model_path)
    model_file = model_path.with_suffix(".zip")
    model_hash = sha256_file(model_file)
    raw_env.codec.save(output / "action_schema.json")
    raw_env.state_builder.save(output / "state_schema.json")
    split_payload: dict[str, object] = {
        "format_version": 1,
        "partition_kind": "on_policy_training_seed_domain",
        "seed": seed,
        "environment_seeds": environment_seeds,
        "environment_seed_scheme": {
            "base_seed": seed,
            "rank_offset": "rank",
            "episode_stride": n_envs,
            "formula": "base_seed + rank + episode_index * n_envs",
        },
        "total_timesteps": total_timesteps,
        "training_domain": training_domain,
        "action_schema_hash": raw_env.codec.schema_hash,
        "state_schema_hash": raw_env.state_builder.schema_hash,
        "state_stats_hash": raw_env.state_builder.stats_hash,
        "reward_schema_hash": reward_schema_hash,
    }
    split_manifest_hash = canonical_json_hash(split_payload)
    split_payload["split_manifest_hash"] = split_manifest_hash
    atomic_write_json(output / "split_manifest.json", split_payload)
    bound_ood_detector = OODDetector(
        ood_detector.mean,
        ood_detector.scale,
        threshold=ood_detector.threshold,
        action_schema_hash=raw_env.codec.schema_hash,
        state_schema_hash=raw_env.state_builder.schema_hash,
        state_stats_hash=raw_env.state_builder.stats_hash,
        split_manifest_hash=split_manifest_hash,
        candidate_model_hash=model_hash,
        reward_schema_hash=reward_schema_hash,
    )
    bound_ood_detector.save(output / "ood_detector.json")
    metadata = {
        "format_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "algorithm": "MaskablePPO",
        "total_timesteps": total_timesteps,
        "seed": seed,
        "learning_rate": learning_rate,
        "n_steps": n_steps,
        "batch_size": batch_size,
        "gamma": gamma,
        "gae_lambda": gae_lambda,
        "policy_layers": list(layers),
        "n_envs": n_envs,
        "environment_seeds": environment_seeds,
        "environment_seed_scheme": {
            "base_seed": seed,
            "rank_offset": "rank",
            "episode_stride": n_envs,
            "formula": "base_seed + rank + episode_index * n_envs",
        },
        "normalization": {
            "episodes": calibration.episodes,
            "samples": calibration.samples,
            "fitted": raw_env.state_builder.is_fitted,
            "frozen": raw_env.state_builder.is_frozen,
        },
        "ood_detector": {
            "path": "ood_detector.json",
            "calibration_states": int(ood_observations.shape[0]),
            "threshold": bound_ood_detector.threshold,
            "detector_hash": bound_ood_detector.detector_hash,
            "action_schema_hash": raw_env.codec.schema_hash,
            "split_manifest_hash": split_manifest_hash,
            "candidate_model_hash": model_hash,
            "reward_schema_hash": reward_schema_hash,
        },
        "action_distribution": trace.action_distribution,
        "action_schema_hash": raw_env.codec.schema_hash,
        "state_schema_hash": raw_env.state_builder.schema_hash,
        "state_stats_hash": raw_env.state_builder.stats_hash,
        "reward_schema_hash": reward_schema_hash,
        "split_manifest_path": "split_manifest.json",
        "split_manifest_hash": split_manifest_hash,
        "model_path": model_file.name,
        "model_sha256": model_hash,
        "provenance": resolved_provenance.to_dict(),
        "training_config": training_config,
        "model_freeze_manifest_path": "model_freeze_manifest.json",
        "training_domain": training_domain,
        "last_sampled_scenario": (
            None if raw_env._scenario is None else raw_env._scenario.to_dict()
        ),
        "superblock_size": raw_env.superblock_size,
        "reward": asdict(raw_env.reward_config),
        "packages": {
            name: importlib.metadata.version(name)
            for name in ("torch", "gymnasium", "stable-baselines3", "sb3-contrib", "numpy")
        },
    }
    metadata_path = output / "model_metadata.json"
    atomic_write_json(metadata_path, metadata)
    freeze = freeze_model_directory(
        output,
        algorithm="MaskablePPO",
        primary_artifact=model_file.name,
        provenance=resolved_provenance,
        bindings={
            "action_schema_hash": raw_env.codec.schema_hash,
            "state_schema_hash": raw_env.state_builder.schema_hash,
            "state_stats_hash": raw_env.state_builder.stats_hash,
            "reward_schema_hash": reward_schema_hash,
            "split_manifest_hash": split_manifest_hash,
        },
    )
    vec_env.close()
    return TrainingResult(
        model_path=str(model_file),
        metadata_path=str(metadata_path),
        total_timesteps=total_timesteps,
        seed=seed,
        action_schema_hash=raw_env.codec.schema_hash,
        state_schema_hash=raw_env.state_builder.schema_hash,
        state_stats_hash=raw_env.state_builder.stats_hash,
        reward_schema_hash=reward_schema_hash,
        split_manifest_hash=split_manifest_hash,
        model_sha256=model_hash,
        freeze_manifest_hash=freeze.freeze_manifest_hash,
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
    if not state_builder.is_frozen:
        raise ValueError("model normalization statistics are not frozen")
    freeze = verify_model_freeze_manifest(directory)
    model_path = directory / "model.zip"
    if (
        freeze.algorithm != "MaskablePPO"
        or freeze.primary_artifact != model_path.name
        or metadata.get("model_sha256") != sha256_file(model_path)
        or metadata.get("model_freeze_manifest_path") != "model_freeze_manifest.json"
    ):
        raise ValueError("PPO model content hash or freeze identity mismatch")
    expected_bindings = {
        "action_schema_hash": codec.schema_hash,
        "state_schema_hash": state_builder.schema_hash,
        "state_stats_hash": state_builder.stats_hash,
        "reward_schema_hash": metadata.get("reward_schema_hash"),
        "split_manifest_hash": metadata.get("split_manifest_hash"),
    }
    if freeze.bindings != expected_bindings:
        raise ValueError("PPO freeze manifest schema binding mismatch")
    split_path = directory / "split_manifest.json"
    split = json.loads(split_path.read_text(encoding="utf-8"))
    if not isinstance(split, dict):
        raise ValueError("PPO split manifest is malformed")
    embedded_split_hash = split.pop("split_manifest_hash", None)
    if embedded_split_hash != canonical_json_hash(split) or embedded_split_hash != metadata.get("split_manifest_hash"):
        raise ValueError("PPO split manifest hash mismatch")
    ood_metadata = metadata.get("ood_detector")
    if not isinstance(ood_metadata, dict):
        raise ValueError("PPO OOD metadata is missing")
    detector = OODDetector.load(
        directory / "ood_detector.json",
        action_schema_hash=codec.schema_hash,
        state_schema_hash=state_builder.schema_hash,
        state_stats_hash=state_builder.stats_hash,
        split_manifest_hash=str(metadata["split_manifest_hash"]),
        candidate_model_hash=str(metadata["model_sha256"]),
        reward_schema_hash=str(metadata["reward_schema_hash"]),
        require_candidate_binding=True,
    )
    if ood_metadata.get("detector_hash") != detector.detector_hash:
        raise ValueError("PPO OOD detector content hash mismatch")
    if env is not None:
        if env.codec.schema_hash != codec.schema_hash:
            raise ValueError("evaluation environment action schema mismatch")
        _bind_state_builder(env, state_builder)
    model = MaskablePPO.load(model_path, env=env, device="cpu")
    model._sacf_state_builder = state_builder.clone(frozen=True)  # type: ignore[attr-defined]
    model._sacf_ood_detector = detector  # type: ignore[attr-defined]
    return model, metadata


def evaluate_maskable_ppo(
    model: MaskablePPO,
    env_factory: Callable[[int], SafeACFEnv],
    *,
    seeds: Sequence[int],
) -> list[EvaluationEpisode]:
    """Evaluate deterministically on explicit held-out seeds with fresh masks."""

    results: list[EvaluationEpisode] = []
    model_state_builder = getattr(model, "_sacf_state_builder", None)
    for episode, seed in enumerate(seeds):
        env = env_factory(seed)
        if model_state_builder is not None:
            _bind_state_builder(env, model_state_builder)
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
