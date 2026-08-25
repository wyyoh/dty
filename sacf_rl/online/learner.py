"""Asynchronous conservative offline-RL candidate training."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import queue
import random
import threading
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from sacf_rl.online.buffer import RLTransition, TrajectoryBuffer
from sacf_rl.online.registry import CandidateRegistry
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.provenance import (
    TrainingProvenance,
    atomic_write_json,
    canonical_json_hash,
    capture_training_provenance,
    freeze_model_directory,
)
from sacf_rl.rl.behavior_cloning import MaskedBehaviorCloningNetwork
from sacf_rl.online.trajectory_lineage import (
    FORMAL_TRAJECTORY_MANIFEST_FILENAME,
    trajectory_dataset_hash,
    validate_formal_export_manifest,
    validate_formal_export_source,
)


@dataclass(frozen=True, slots=True)
class TrainingRequest:
    candidate_id: str
    output_dir: Path
    records: tuple[RLTransition, ...]
    parent_id: str | None


OfflineRLTrainer = Callable[[Sequence[RLTransition], Path, threading.Event], dict[str, object]]

GroupKey = tuple[str, int, str]


def _group_key(record: RLTransition) -> GroupKey:
    return record.network_profile, record.seed, record.episode_id


def _group_descriptor(key: GroupKey, records: Sequence[RLTransition]) -> dict[str, object]:
    network_profile, seed, episode_id = key
    canonical = json.dumps(
        {"network_profile": network_profile, "seed": seed, "episode_id": episode_id},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "group_id": hashlib.sha256(canonical).hexdigest(),
        "network_profile": network_profile,
        "seed": seed,
        "episode_id": episode_id,
        "records": sum(_group_key(record) == key for record in records),
    }


def _split_by_group(
    records: Sequence[RLTransition],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[RLTransition], list[RLTransition], list[GroupKey], list[GroupKey]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be in (0, 1)")
    keys = sorted({_group_key(record) for record in records})
    if len(keys) < 2:
        raise ValueError("offline candidate requires at least two network/seed/episode groups")
    random.Random(seed).shuffle(keys)
    validation_count = min(max(1, int(round(len(keys) * validation_fraction))), len(keys) - 1)
    validation_keys = sorted(keys[:validation_count])
    training_keys = sorted(keys[validation_count:])
    validation_set = set(validation_keys)
    training = [record for record in records if _group_key(record) not in validation_set]
    validation = [record for record in records if _group_key(record) in validation_set]
    if not training or not validation:
        raise RuntimeError("grouped offline-RL split produced an empty partition")
    return training, validation, training_keys, validation_keys


def _dataset_hash(records: Sequence[RLTransition]) -> str:
    return trajectory_dataset_hash(records)


def _validated_tensors(
    records: Sequence[RLTransition],
) -> tuple[dict[str, str], tuple[torch.Tensor, ...]]:
    if not records:
        raise ValueError("offline candidate tensor partition is empty")
    hashes = {
        "action_schema_hash": {record.action_schema_hash for record in records},
        "state_schema_hash": {record.state_schema_hash for record in records},
        "state_stats_hash": {record.state_stats_hash for record in records},
        "reward_schema_hash": {record.reward_schema_hash for record in records},
    }
    if any(len(values) != 1 for values in hashes.values()):
        raise ValueError("offline transitions mix incompatible action/state/reward schemas or normalization statistics")
    if any(
        record.security_violations
        or record.invalid_actions
        or record.hash_failures
        or record.authentication_failures
        for record in records
    ):
        raise ValueError("unsafe or invalid transitions cannot train a candidate")
    action_counts = {len(record.action_mask) for record in records}
    observation_sizes = {len(record.observation) for record in records}
    if len(action_counts) != 1 or len(observation_sizes) != 1:
        raise ValueError("offline transitions use inconsistent tensor shapes")
    observations = torch.tensor([record.observation for record in records], dtype=torch.float32)
    masks = torch.tensor([record.action_mask for record in records], dtype=torch.bool)
    actions = torch.tensor([record.executed_action_id for record in records], dtype=torch.long)
    rewards = torch.tensor([record.reward for record in records], dtype=torch.float32)
    next_observations = torch.tensor([record.next_observation for record in records], dtype=torch.float32)
    next_masks = torch.tensor([record.next_action_mask for record in records], dtype=torch.bool)
    dones = torch.tensor(
        [record.terminated or record.truncated for record in records], dtype=torch.float32
    )
    resolved = {key: next(iter(values)) for key, values in hashes.items()}
    return resolved, (observations, masks, actions, rewards, next_observations, next_masks, dones)


def train_conservative_offline_q(
    records: Sequence[RLTransition],
    output_dir: Path,
    cancel: threading.Event,
    *,
    epochs: int = 40,
    learning_rate: float = 1e-3,
    gamma: float = 0.99,
    conservative_weight: float = 1.0,
    seed: int = 20260729,
    validation_fraction: float = 0.2,
    state_builder: StateBuilder | None = None,
    provenance: TrainingProvenance | None = None,
    trajectory_manifest: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Train masked discrete CQL from rewards of actions that actually ran.

    This is deliberately offline. Shadow proposals that were not executed are
    audit data and never appear as TD-loss actions or reward targets.
    """

    if epochs < 1 or learning_rate <= 0 or not 0 <= gamma <= 1 or conservative_weight < 0:
        raise ValueError("invalid conservative offline-RL hyperparameters")
    if len(records) < 2:
        raise ValueError("offline candidate requires at least two transitions")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    hashes, _all_tensors = _validated_tensors(records)
    resolved_builder = state_builder
    if resolved_builder is None:
        identity = StateBuilder().freeze()
        if identity.schema_hash != hashes["state_schema_hash"] or identity.stats_hash != hashes["state_stats_hash"]:
            raise ValueError("non-identity offline states require their frozen StateBuilder")
        resolved_builder = identity
    if (
        resolved_builder.schema_hash != hashes["state_schema_hash"]
        or resolved_builder.stats_hash != hashes["state_stats_hash"]
    ):
        raise ValueError("offline StateBuilder does not match transition normalization")
    resolved_builder = resolved_builder.clone(frozen=True)
    training_records, validation_records, training_keys, validation_keys = _split_by_group(
        records,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    training_hashes, tensors = _validated_tensors(training_records)
    validation_hashes, validation_tensors = _validated_tensors(validation_records)
    if training_hashes != hashes or validation_hashes != hashes:
        raise RuntimeError("offline split changed schema compatibility")
    dataset_hash = _dataset_hash(records)
    formal_lineage = (
        None
        if trajectory_manifest is None
        else validate_formal_export_manifest(trajectory_manifest, records=records)
    )
    if formal_lineage is not None:
        # The trainer is a public API as well as a CLI implementation detail.
        # Requiring the registered source tree here prevents callers from
        # minting a self-consistent synthetic manifest around arbitrary rows.
        validate_formal_export_source(formal_lineage)
    trajectory_manifest_hash = (
        None if formal_lineage is None else str(formal_lineage["manifest_hash"])
    )
    training_config: dict[str, object] = {
        "algorithm": "discrete_cql",
        "epochs": epochs,
        "learning_rate": learning_rate,
        "gamma": gamma,
        "conservative_weight": conservative_weight,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "dataset_sha256": dataset_hash,
        "formal_trajectory_export": formal_lineage is not None,
        "trajectory_manifest_hash": trajectory_manifest_hash,
        **hashes,
    }
    resolved_provenance = provenance or capture_training_provenance(training_config, seed=seed)
    if resolved_provenance.config_hash != canonical_json_hash(training_config) or resolved_provenance.seed != seed:
        raise ValueError("offline CQL provenance does not match the training configuration")
    observations, masks, actions, rewards, next_observations, next_masks, dones = tensors
    if observations.shape[0] + next_observations.shape[0] < 4:
        raise ValueError("offline CQL OOD calibration requires at least four training states")
    network = MaskedBehaviorCloningNetwork(observations.shape[1], masks.shape[1])
    target = MaskedBehaviorCloningNetwork(observations.shape[1], masks.shape[1])
    target.load_state_dict(network.state_dict())
    target.eval()
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    td_loss_function = nn.SmoothL1Loss()
    final_loss = final_td_loss = final_conservative_loss = 0.0
    for epoch in range(epochs):
        if cancel.is_set():
            raise RuntimeError("offline training cancelled")
        network.train()
        current_q = network(observations, masks)
        executed_q = current_q.gather(1, actions.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            next_q = target(next_observations, next_masks).max(dim=1).values
            target_q = rewards + gamma * (1.0 - dones) * next_q
        td_loss = td_loss_function(executed_q, target_q)
        conservative_loss = (torch.logsumexp(current_q, dim=1) - executed_q).mean()
        loss = td_loss + conservative_weight * conservative_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(network.parameters(), max_norm=10.0)
        optimizer.step()
        if (epoch + 1) % 5 == 0:
            target.load_state_dict(network.state_dict())
        final_loss = float(loss.item())
        final_td_loss = float(td_loss.item())
        final_conservative_loss = float(conservative_loss.item())

    network.eval()
    with torch.no_grad():
        predicted = network(observations, masks).argmax(dim=1)
        legal_rate = float(masks.gather(1, predicted.unsqueeze(1)).float().mean().item())
        executed_q_mean = float(
            network(observations, masks).gather(1, actions.unsqueeze(1)).mean().item()
        )
        (
            validation_observations,
            validation_masks,
            validation_actions,
            validation_rewards,
            validation_next_observations,
            validation_next_masks,
            validation_dones,
        ) = validation_tensors
        validation_q = network(validation_observations, validation_masks)
        validation_executed_q = validation_q.gather(1, validation_actions.unsqueeze(1)).squeeze(1)
        validation_next_q = network(validation_next_observations, validation_next_masks).max(dim=1).values
        validation_target_q = validation_rewards + gamma * (1.0 - validation_dones) * validation_next_q
        validation_td_loss = float(td_loss_function(validation_executed_q, validation_target_q).item())
        validation_predicted = validation_q.argmax(dim=1)
        validation_legal_rate = float(
            validation_masks.gather(1, validation_predicted.unsqueeze(1)).float().mean().item()
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_payload: dict[str, object] = {
        "format_version": 1,
        "dataset_sha256": dataset_hash,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "formal_trajectory_export": formal_lineage is not None,
        "trajectory_manifest_hash": trajectory_manifest_hash,
        "group_fields": ["network_profile", "seed", "episode_id"],
        "training_records": len(training_records),
        "validation_records": len(validation_records),
        "training_groups": [_group_descriptor(key, records) for key in training_keys],
        "validation_groups": [_group_descriptor(key, records) for key in validation_keys],
        **hashes,
    }
    split_manifest_hash = hashlib.sha256(
        json.dumps(manifest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest_payload["split_manifest_hash"] = split_manifest_hash
    atomic_write_json(output_dir / "split_manifest.json", manifest_payload)
    if formal_lineage is not None:
        atomic_write_json(
            output_dir / FORMAL_TRAJECTORY_MANIFEST_FILENAME,
            formal_lineage,
        )
    resolved_builder.save(output_dir / "state_schema.json")
    model_path = output_dir / "offline_q_model.pt"
    torch.save(
        {
            "algorithm": "masked_discrete_cql",
            "state_dict": network.state_dict(),
            "observation_size": observations.shape[1],
            "action_count": masks.shape[1],
            "split_manifest_hash": split_manifest_hash,
            "formal_trajectory_export": formal_lineage is not None,
            "trajectory_manifest_hash": trajectory_manifest_hash,
            **hashes,
        },
        model_path,
    )
    candidate_model_hash = sha256_file(model_path)
    ood_observations = np.concatenate(
        (
            observations.detach().cpu().numpy(),
            next_observations.detach().cpu().numpy(),
        ),
        axis=0,
    )
    ood_detector = OODDetector.fit(
        ood_observations,
        action_schema_hash=hashes["action_schema_hash"],
        state_schema_hash=hashes["state_schema_hash"],
        state_stats_hash=hashes["state_stats_hash"],
        split_manifest_hash=split_manifest_hash,
        candidate_model_hash=candidate_model_hash,
        reward_schema_hash=hashes["reward_schema_hash"],
    )
    ood_detector_path = output_dir / "ood_detector.json"
    ood_detector.save(ood_detector_path)
    ood_binding = {
        "detector_hash": ood_detector.detector_hash,
        "action_schema_hash": hashes["action_schema_hash"],
        "split_manifest_hash": split_manifest_hash,
        "candidate_model_hash": candidate_model_hash,
        "state_schema_hash": hashes["state_schema_hash"],
        "state_stats_hash": hashes["state_stats_hash"],
        "reward_schema_hash": hashes["reward_schema_hash"],
    }
    metadata: dict[str, object] = {
        "trainer": "masked_discrete_conservative_q_learning",
        "algorithm": "discrete_cql",
        "records": len(records),
        "training_records": len(training_records),
        "validation_records": len(validation_records),
        "training_groups": len(training_keys),
        "validation_groups": len(validation_keys),
        "epochs": epochs,
        "learning_rate": learning_rate,
        "seed": seed,
        "validation_fraction": validation_fraction,
        "gamma": gamma,
        "conservative_weight": conservative_weight,
        "final_loss": final_loss,
        "final_td_loss": final_td_loss,
        "final_conservative_loss": final_conservative_loss,
        "executed_q_mean": executed_q_mean,
        "training_legal_rate": legal_rate,
        "validation_td_loss": validation_td_loss,
        "validation_legal_rate": validation_legal_rate,
        "split_manifest_path": "split_manifest.json",
        "split_manifest_hash": split_manifest_hash,
        "state_builder_path": "state_schema.json",
        "candidate_model_hash": candidate_model_hash,
        "policy_version": f"cql:{candidate_model_hash}",
        "ood_detector_path": ood_detector_path.name,
        "ood_detector_hash": ood_detector.detector_hash,
        "ood_calibration_partition": "training_current_and_next_states",
        "ood_calibration_rows": int(ood_observations.shape[0]),
        "ood_binding": ood_binding,
        "reward_action_field": "executed_action_id",
        "uses_reward": True,
        "uses_next_state": True,
        "unexecuted_proposals_used_for_reward_loss": False,
        "dataset_sha256": dataset_hash,
        "formal_trajectory_export": formal_lineage is not None,
        "trajectory_manifest_path": (
            FORMAL_TRAJECTORY_MANIFEST_FILENAME if formal_lineage is not None else None
        ),
        "trajectory_manifest_hash": trajectory_manifest_hash,
        "provenance": resolved_provenance.to_dict(),
        "training_config": training_config,
        "model_freeze_manifest_path": "model_freeze_manifest.json",
        "behavior_policy_counts": {
            policy: sum(record.behavior_policy_id == policy for record in records)
            for policy in sorted({record.behavior_policy_id for record in records})
        },
        **hashes,
    }
    atomic_write_json(output_dir / "training_metadata.json", metadata)
    freeze_bindings = {
        "action_schema_hash": hashes["action_schema_hash"],
        "state_schema_hash": hashes["state_schema_hash"],
        "state_stats_hash": hashes["state_stats_hash"],
        "reward_schema_hash": hashes["reward_schema_hash"],
        "split_manifest_hash": split_manifest_hash,
    }
    if trajectory_manifest_hash is not None:
        freeze_bindings["trajectory_manifest_hash"] = trajectory_manifest_hash
    freeze_model_directory(
        output_dir,
        algorithm="discrete_cql",
        primary_artifact=model_path.name,
        provenance=resolved_provenance,
        bindings=freeze_bindings,
    )
    return metadata


class AsyncOfflineRLLearner:
    """Train one reward-driven candidate without blocking transfer threads."""

    def __init__(
        self,
        buffer: TrajectoryBuffer,
        registry: CandidateRegistry,
        *,
        minimum_records: int = 32,
        trainer: OfflineRLTrainer = train_conservative_offline_q,
    ) -> None:
        if minimum_records < 2:
            raise ValueError("minimum_records must be >= 2")
        self.buffer = buffer
        self.registry = registry
        self.minimum_records = minimum_records
        self.trainer = trainer
        self._requests: queue.Queue[TrainingRequest | None] = queue.Queue(maxsize=1)
        self._completed: queue.Queue[str] = queue.Queue(maxsize=16)
        self._stop = threading.Event()
        self._submit_lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, name="sacf-offline-rl-learner", daemon=True)
        self._started = False
        self.last_error: str | None = None

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._thread.start()

    def submit(self, *, parent_id: str | None = None) -> str | None:
        records = self.buffer.snapshot()
        if len(records) < self.minimum_records:
            return None
        with self._submit_lock:
            if self._requests.full():
                return None
            candidate_id, output_dir = self.registry.allocate_directory()
            self._requests.put_nowait(TrainingRequest(candidate_id, output_dir, records, parent_id))
            return candidate_id

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                request = self._requests.get(timeout=0.1)
            except queue.Empty:
                continue
            if request is None:
                break
            try:
                metadata = self.trainer(request.records, request.output_dir, self._stop)
                self.registry.register_candidate(
                    request.candidate_id,
                    request.output_dir,
                    action_schema_hash=str(metadata["action_schema_hash"]),
                    state_schema_hash=str(metadata["state_schema_hash"]),
                    state_stats_hash=str(metadata["state_stats_hash"]),
                    reward_schema_hash=str(metadata["reward_schema_hash"]),
                    metadata=metadata,
                    parent_id=request.parent_id,
                )
                try:
                    self._completed.put_nowait(request.candidate_id)
                except queue.Full:
                    pass
                self.last_error = None
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
            finally:
                self._requests.task_done()

    def wait_completed(self, timeout_s: float) -> str | None:
        try:
            return self._completed.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def stop(self, timeout_s: float = 5.0) -> None:
        self._stop.set()
        if self._started:
            try:
                self._requests.put_nowait(None)
            except queue.Full:
                pass
            self._thread.join(timeout=timeout_s)
            if self._thread.is_alive():
                raise TimeoutError("offline learner did not stop within timeout")

    def __enter__(self) -> "AsyncOfflineRLLearner":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.stop()


# Compatibility name for existing integrations. Its behavior is now CQL and
# metadata makes that explicit.
AsyncShadowLearner = AsyncOfflineRLLearner


def train_shadow_behavior_cloning(*args: object, **kwargs: object) -> dict[str, object]:
    """Fail loudly instead of silently training imitation under an RL label."""

    raise RuntimeError(
        "shadow behavior cloning was removed; use train_conservative_offline_q "
        "with complete RLTransition V3 records"
    )
