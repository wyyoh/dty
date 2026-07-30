"""Schema-validated inference adapter for trained shadow candidates."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np
import torch

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.rl.behavior_cloning import MaskedBehaviorCloningNetwork


class ShadowModelPolicy:
    """Maintain K snapshots and emit only a caller-supplied legal action."""

    name = "ShadowCandidate"

    def __init__(self, model_path: str | Path, codec: ActionCodec, state_builder: StateBuilder) -> None:
        payload = torch.load(model_path, map_location="cpu", weights_only=True)
        if payload["action_schema_hash"] != codec.schema_hash:
            raise ValueError("shadow model action schema mismatch")
        if payload["state_schema_hash"] != state_builder.schema_hash:
            raise ValueError("shadow model state schema mismatch")
        if payload["observation_size"] != state_builder.observation_size or payload["action_count"] != len(codec):
            raise ValueError("shadow model tensor shape mismatch")
        self.codec = codec
        self.state_builder = state_builder
        self.network = MaskedBehaviorCloningNetwork(payload["observation_size"], payload["action_count"])
        self.network.load_state_dict(payload["state_dict"])
        self.network.eval()
        self._history: deque[TelemetrySnapshot] = deque(maxlen=state_builder.history_length)

    def reset(self) -> None:
        self._history.clear()

    def decide(self, snapshot: TelemetrySnapshot, action_mask: np.ndarray, codec: ActionCodec) -> int:
        if codec.schema_hash != self.codec.schema_hash:
            raise ValueError("runtime codec differs from shadow model")
        mask = np.asarray(action_mask, dtype=np.bool_)
        if mask.shape != (len(codec),) or not np.any(mask):
            raise ValueError("invalid shadow action mask")
        self._history.append(snapshot)
        observation = self.state_builder.build(list(self._history))
        with torch.no_grad():
            logits = self.network(
                torch.from_numpy(observation).unsqueeze(0),
                torch.from_numpy(mask).unsqueeze(0),
            )
            action = int(logits.argmax(dim=1).item())
        if not mask[action]:
            raise RuntimeError("shadow network emitted an illegal action after masking")
        return action

