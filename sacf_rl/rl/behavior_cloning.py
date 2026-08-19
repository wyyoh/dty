"""Masked behavioral cloning with validation accuracy, legality, and cost."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.rl.dataset import TeacherRecord, load_teacher_dataset


class MaskedBehaviorCloningNetwork(nn.Module):
    """MLP logits with illegal actions removed before loss or inference."""

    def __init__(self, observation_size: int, action_count: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(observation_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_count),
        )

    def forward(self, observations: torch.Tensor, masks: torch.Tensor) -> torch.Tensor:
        logits = self.network(observations)
        return logits.masked_fill(~masks.bool(), -1e9)


@dataclass(frozen=True, slots=True)
class BCMetrics:
    training_records: int
    validation_records: int
    training_groups: int
    validation_groups: int
    validation_accuracy: float
    validation_legal_rate: float
    validation_cross_entropy: float
    validation_mean_predicted_cost: float | None
    action_schema_hash: str
    state_schema_hash: str
    state_stats_hash: str
    split_manifest_path: str
    split_manifest_hash: str
    seed: int


def _tensors(records: Sequence[TeacherRecord]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    observations = torch.tensor([record.observation for record in records], dtype=torch.float32)
    masks = torch.tensor([record.action_mask for record in records], dtype=torch.bool)
    actions = torch.tensor([record.teacher_action_id for record in records], dtype=torch.long)
    return observations, masks, actions


GroupKey = tuple[str, int, int]


def _group_key(record: TeacherRecord) -> GroupKey:
    return record.network_profile, record.seed, record.episode


def _group_descriptor(key: GroupKey, count: int) -> dict[str, object]:
    profile, seed, episode = key
    canonical = json.dumps(
        {"network_profile": profile, "seed": seed, "episode": episode},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "group_id": hashlib.sha256(canonical).hexdigest(),
        "network_profile": profile,
        "seed": seed,
        "episode": episode,
        "records": count,
    }


def _split_by_group(
    records: Sequence[TeacherRecord],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[TeacherRecord], list[TeacherRecord], list[GroupKey], list[GroupKey]]:
    grouped: dict[GroupKey, int] = {}
    for record in records:
        key = _group_key(record)
        grouped[key] = grouped.get(key, 0) + 1
    if len(grouped) < 2:
        raise ValueError("behavioral cloning requires at least two episode/seed/network groups")
    keys = sorted(grouped)
    random.Random(seed).shuffle(keys)
    validation_group_count = max(1, int(round(len(keys) * validation_fraction)))
    validation_group_count = min(validation_group_count, len(keys) - 1)
    validation_keys = sorted(keys[:validation_group_count])
    training_keys = sorted(keys[validation_group_count:])
    validation_set = set(validation_keys)
    validation = [record for record in records if _group_key(record) in validation_set]
    training = [record for record in records if _group_key(record) not in validation_set]
    if not training or not validation:
        raise RuntimeError("grouped behavioral-cloning split produced an empty partition")
    return training, validation, training_keys, validation_keys


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalization_hash(value: str | None) -> str:
    resolved = StateBuilder().stats_hash if value is None else value
    if len(resolved) != 64 or any(character not in "0123456789abcdef" for character in resolved.lower()):
        raise ValueError("state_stats_hash must be a SHA-256 hexadecimal digest")
    return resolved.lower()


def train_behavior_cloning(
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    validation_fraction: float = 0.2,
    seed: int = 20260729,
    state_stats_hash: str | None = None,
    state_builder: StateBuilder | None = None,
) -> BCMetrics:
    """Train on masked teacher labels and persist model plus schema metadata."""

    if epochs < 1 or batch_size < 1 or not 0 < validation_fraction < 1:
        raise ValueError("invalid behavioral cloning hyperparameters")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    dataset = Path(dataset_path)
    records = load_teacher_dataset(dataset)
    if state_builder is not None:
        if not state_builder.is_frozen:
            raise ValueError("behavioral-cloning StateBuilder must be frozen")
        if state_builder.schema_hash != records[0].state_schema_hash:
            raise ValueError("behavioral-cloning StateBuilder schema mismatch")
        if state_stats_hash is not None and state_builder.stats_hash != _normalization_hash(state_stats_hash):
            raise ValueError("behavioral-cloning StateBuilder statistics mismatch")
        resolved_stats_hash = state_builder.stats_hash
    else:
        resolved_stats_hash = _normalization_hash(state_stats_hash)
    training, validation, training_keys, validation_keys = _split_by_group(
        records,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    group_counts: dict[GroupKey, int] = {}
    for record in records:
        key = _group_key(record)
        group_counts[key] = group_counts.get(key, 0) + 1
    manifest_payload: dict[str, object] = {
        "format_version": 1,
        "dataset_name": dataset.name,
        "dataset_sha256": _sha256_file(dataset),
        "seed": seed,
        "validation_fraction": validation_fraction,
        "group_fields": ["network_profile", "seed", "episode"],
        "training_records": len(training),
        "validation_records": len(validation),
        "training_groups": [_group_descriptor(key, group_counts[key]) for key in training_keys],
        "validation_groups": [_group_descriptor(key, group_counts[key]) for key in validation_keys],
        "action_schema_hash": records[0].action_schema_hash,
        "state_schema_hash": records[0].state_schema_hash,
        "state_stats_hash": resolved_stats_hash,
    }
    manifest_hash = hashlib.sha256(
        json.dumps(manifest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    manifest_payload["split_manifest_hash"] = manifest_hash
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if state_builder is not None:
        state_builder.save(output / "state_schema.json")
    manifest_path = output / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest_payload, indent=2, sort_keys=True), encoding="utf-8")
    observation_size = len(records[0].observation)
    action_count = len(records[0].action_mask)
    network = MaskedBehaviorCloningNetwork(observation_size, action_count)
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    loss_function = nn.CrossEntropyLoss()
    train_observations, train_masks, train_actions = _tensors(training)
    loader = DataLoader(TensorDataset(train_observations, train_masks, train_actions), batch_size=batch_size, shuffle=True)
    network.train()
    for _ in range(epochs):
        for observations, masks, actions in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(network(observations, masks), actions)
            loss.backward()
            optimizer.step()

    validation_observations, validation_masks, validation_actions = _tensors(validation)
    network.eval()
    with torch.no_grad():
        logits = network(validation_observations, validation_masks)
        loss = float(loss_function(logits, validation_actions).item())
        predicted = logits.argmax(dim=1)
    accuracy = float((predicted == validation_actions).float().mean().item())
    legal = validation_masks.gather(1, predicted.unsqueeze(1)).squeeze(1)
    legal_rate = float(legal.float().mean().item())
    predicted_costs: list[float] = []
    for record, action in zip(validation, predicted.tolist(), strict=True):
        cost = record.action_costs[action]
        if cost is not None:
            predicted_costs.append(float(cost))

    metrics = BCMetrics(
        training_records=len(training),
        validation_records=len(validation),
        training_groups=len(training_keys),
        validation_groups=len(validation_keys),
        validation_accuracy=accuracy,
        validation_legal_rate=legal_rate,
        validation_cross_entropy=loss,
        validation_mean_predicted_cost=float(np.mean(predicted_costs)) if predicted_costs else None,
        action_schema_hash=records[0].action_schema_hash,
        state_schema_hash=records[0].state_schema_hash,
        state_stats_hash=resolved_stats_hash,
        split_manifest_path=str(manifest_path),
        split_manifest_hash=manifest_hash,
        seed=seed,
    )
    torch.save(
        {
            "state_dict": network.state_dict(),
            "observation_size": observation_size,
            "action_count": action_count,
            "action_schema_hash": metrics.action_schema_hash,
            "state_schema_hash": metrics.state_schema_hash,
            "state_stats_hash": metrics.state_stats_hash,
            "split_manifest_hash": metrics.split_manifest_hash,
            "state_builder_path": "state_schema.json" if state_builder is not None else None,
        },
        output / "bc_model.pt",
    )
    (output / "bc_metrics.json").write_text(json.dumps(asdict(metrics), indent=2, sort_keys=True), encoding="utf-8")
    return metrics


def load_behavior_cloning(
    model_path: str | Path,
    *,
    codec: ActionCodec,
    state_schema_hash: str,
    state_stats_hash: str | None = None,
) -> MaskedBehaviorCloningNetwork:
    """Load only when action and state schemas match the current runtime."""

    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    if payload["action_schema_hash"] != codec.schema_hash or payload["state_schema_hash"] != state_schema_hash:
        raise ValueError("behavioral-cloning schema mismatch")
    expected_stats_hash = _normalization_hash(state_stats_hash)
    if payload.get("state_stats_hash") != expected_stats_hash:
        raise ValueError("behavioral-cloning normalization mismatch")
    if payload["action_count"] != len(codec):
        raise ValueError("behavioral-cloning action count mismatch")
    network = MaskedBehaviorCloningNetwork(payload["observation_size"], payload["action_count"])
    network.load_state_dict(payload["state_dict"])
    network.eval()
    return network


def load_behavior_cloning_state_builder(model_path: str | Path) -> StateBuilder:
    """Load the frozen normalization statistics stored beside a BC model."""

    path = Path(model_path).with_name("state_schema.json")
    if not path.is_file():
        raise ValueError("behavioral-cloning artifact is missing state_schema.json")
    builder = StateBuilder.load(path)
    if not builder.is_frozen:
        raise ValueError("behavioral-cloning normalization statistics are not frozen")
    return builder


def initialize_ppo_from_behavior_cloning(ppo_model: object, bc_network: MaskedBehaviorCloningNetwork) -> int:
    """Optionally copy shape-compatible policy layers; return the copied tensor count."""

    policy = getattr(ppo_model, "policy", None)
    extractor = getattr(policy, "mlp_extractor", None)
    policy_net = getattr(extractor, "policy_net", None)
    action_net = getattr(policy, "action_net", None)
    if policy_net is None or action_net is None:
        raise TypeError("ppo_model does not expose a compatible actor network")
    source_layers = [module for module in bc_network.network if isinstance(module, nn.Linear)]
    target_layers = [module for module in policy_net if isinstance(module, nn.Linear)] + [action_net]
    copied = 0
    with torch.no_grad():
        for source, target in zip(source_layers, target_layers, strict=False):
            if source.weight.shape == target.weight.shape and source.bias.shape == target.bias.shape:
                target.weight.copy_(source.weight)
                target.bias.copy_(source.bias)
                copied += 2
    return copied
