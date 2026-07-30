"""Masked behavioral cloning with validation accuracy, legality, and cost."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sacf_rl.control_plane.actions import ActionCodec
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
    validation_accuracy: float
    validation_legal_rate: float
    validation_cross_entropy: float
    validation_mean_predicted_cost: float | None
    action_schema_hash: str
    state_schema_hash: str
    seed: int


def _tensors(records: Sequence[TeacherRecord]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    observations = torch.tensor([record.observation for record in records], dtype=torch.float32)
    masks = torch.tensor([record.action_mask for record in records], dtype=torch.bool)
    actions = torch.tensor([record.teacher_action_id for record in records], dtype=torch.long)
    return observations, masks, actions


def train_behavior_cloning(
    dataset_path: str | Path,
    output_dir: str | Path,
    *,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 1e-3,
    validation_fraction: float = 0.2,
    seed: int = 20260729,
) -> BCMetrics:
    """Train on masked teacher labels and persist model plus schema metadata."""

    if epochs < 1 or batch_size < 1 or not 0 < validation_fraction < 1:
        raise ValueError("invalid behavioral cloning hyperparameters")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    records = load_teacher_dataset(dataset_path)
    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    validation_count = max(1, int(round(len(records) * validation_fraction)))
    if validation_count >= len(records):
        validation_count = len(records) - 1
    if validation_count < 1:
        raise ValueError("behavioral cloning requires at least two records")
    validation = [records[index] for index in indices[:validation_count]]
    training = [records[index] for index in indices[validation_count:]]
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
        validation_accuracy=accuracy,
        validation_legal_rate=legal_rate,
        validation_cross_entropy=loss,
        validation_mean_predicted_cost=float(np.mean(predicted_costs)) if predicted_costs else None,
        action_schema_hash=records[0].action_schema_hash,
        state_schema_hash=records[0].state_schema_hash,
        seed=seed,
    )
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": network.state_dict(),
            "observation_size": observation_size,
            "action_count": action_count,
            "action_schema_hash": metrics.action_schema_hash,
            "state_schema_hash": metrics.state_schema_hash,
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
) -> MaskedBehaviorCloningNetwork:
    """Load only when action and state schemas match the current runtime."""

    payload = torch.load(model_path, map_location="cpu", weights_only=True)
    if payload["action_schema_hash"] != codec.schema_hash or payload["state_schema_hash"] != state_schema_hash:
        raise ValueError("behavioral-cloning schema mismatch")
    if payload["action_count"] != len(codec):
        raise ValueError("behavioral-cloning action count mismatch")
    network = MaskedBehaviorCloningNetwork(payload["observation_size"], payload["action_count"])
    network.load_state_dict(payload["state_dict"])
    network.eval()
    return network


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
