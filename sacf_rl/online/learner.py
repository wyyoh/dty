"""Cancellable asynchronous shadow candidate training on a bounded request queue."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import queue
import threading
from typing import Callable, Sequence

import numpy as np
import torch
from torch import nn

from sacf_rl.online.buffer import ShadowTrajectory, TrajectoryBuffer
from sacf_rl.online.registry import CandidateRegistry
from sacf_rl.rl.behavior_cloning import MaskedBehaviorCloningNetwork


@dataclass(frozen=True, slots=True)
class TrainingRequest:
    candidate_id: str
    output_dir: Path
    records: tuple[ShadowTrajectory, ...]
    parent_id: str | None


ShadowTrainer = Callable[[Sequence[ShadowTrajectory], Path, threading.Event], dict[str, object]]


def train_shadow_behavior_cloning(
    records: Sequence[ShadowTrajectory],
    output_dir: Path,
    cancel: threading.Event,
) -> dict[str, object]:
    """Train an actual masked policy to imitate safely executed shadow actions."""

    if len(records) < 2:
        raise ValueError("shadow candidate requires at least two trajectories")
    action_hashes = {record.action_schema_hash for record in records}
    state_hashes = {record.state_schema_hash for record in records}
    if len(action_hashes) != 1 or len(state_hashes) != 1:
        raise ValueError("shadow records mix incompatible schemas")
    if any(
        record.security_violations
        or record.invalid_actions
        or record.hash_failures
        or record.authentication_failures
        for record in records
    ):
        raise ValueError("unsafe or invalid trajectories cannot train a candidate")
    observations = torch.tensor([record.observation for record in records], dtype=torch.float32)
    masks = torch.tensor([record.action_mask for record in records], dtype=torch.bool)
    actions = torch.tensor([record.executed_action_id for record in records], dtype=torch.long)
    network = MaskedBehaviorCloningNetwork(observations.shape[1], masks.shape[1])
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    loss_function = nn.CrossEntropyLoss()
    network.train()
    final_loss = 0.0
    for _ in range(10):
        if cancel.is_set():
            raise RuntimeError("shadow training cancelled")
        optimizer.zero_grad(set_to_none=True)
        loss = loss_function(network(observations, masks), actions)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())
    network.eval()
    with torch.no_grad():
        predicted = network(observations, masks).argmax(dim=1)
        accuracy = float((predicted == actions).float().mean().item())
        legal_rate = float(masks.gather(1, predicted.unsqueeze(1)).float().mean().item())
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": network.state_dict(),
            "observation_size": observations.shape[1],
            "action_count": masks.shape[1],
            "action_schema_hash": next(iter(action_hashes)),
            "state_schema_hash": next(iter(state_hashes)),
        },
        output_dir / "shadow_model.pt",
    )
    metadata = {
        "trainer": "masked_shadow_behavior_cloning",
        "records": len(records),
        "final_loss": final_loss,
        "training_accuracy": accuracy,
        "training_legal_rate": legal_rate,
        "action_schema_hash": next(iter(action_hashes)),
        "state_schema_hash": next(iter(state_hashes)),
    }
    (output_dir / "training_metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )
    return metadata


class AsyncShadowLearner:
    """Train one candidate at a time while transfer threads continue unblocked."""

    def __init__(
        self,
        buffer: TrajectoryBuffer,
        registry: CandidateRegistry,
        *,
        minimum_records: int = 32,
        trainer: ShadowTrainer = train_shadow_behavior_cloning,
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
        self._thread = threading.Thread(target=self._run, name="sacf-shadow-learner", daemon=True)
        self._started = False
        self.last_error: str | None = None

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._thread.start()

    def submit(self, *, parent_id: str | None = None) -> str | None:
        """Snapshot current records and enqueue without blocking transfer execution."""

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
                raise TimeoutError("shadow learner did not stop within timeout")

    def __enter__(self) -> "AsyncShadowLearner":
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.stop()

