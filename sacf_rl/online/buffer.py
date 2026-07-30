"""Thread-safe bounded shadow trajectory storage with cancellation-aware waits."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import threading
import time


@dataclass(frozen=True, slots=True)
class ShadowTrajectory:
    timestamp_s: float
    observation: tuple[float, ...]
    action_mask: tuple[bool, ...]
    proposed_action_id: int
    baseline_action_id: int
    executed_action_id: int
    reward: float
    duration_s: float
    completed: bool
    network_profile: str
    seed: int
    action_schema_hash: str
    state_schema_hash: str
    security_violations: int = 0
    invalid_actions: int = 0
    hash_failures: int = 0
    authentication_failures: int = 0

    def __post_init__(self) -> None:
        if not self.observation or not self.action_mask:
            raise ValueError("trajectory observation and action mask must be non-empty")
        for action in (self.proposed_action_id, self.baseline_action_id, self.executed_action_id):
            if not 0 <= action < len(self.action_mask):
                raise ValueError("trajectory action is outside mask schema")
        if not self.action_mask[self.executed_action_id]:
            raise ValueError("executed action must be legal")
        if min(
            self.timestamp_s,
            self.duration_s,
            self.seed,
            self.security_violations,
            self.invalid_actions,
            self.hash_failures,
            self.authentication_failures,
        ) < 0:
            raise ValueError("trajectory counters and times must be non-negative")

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["observation"] = list(self.observation)
        value["action_mask"] = list(self.action_mask)
        return value


class TrajectoryBuffer:
    """Keep only the newest N records and never block indefinitely."""

    def __init__(self, capacity: int = 10000) -> None:
        if capacity < 1:
            raise ValueError("trajectory capacity must be positive")
        self.capacity = capacity
        self._records: deque[ShadowTrajectory] = deque(maxlen=capacity)
        self._condition = threading.Condition()

    def append(self, record: ShadowTrajectory) -> None:
        with self._condition:
            self._records.append(record)
            self._condition.notify_all()

    def __len__(self) -> int:
        with self._condition:
            return len(self._records)

    def snapshot(self, limit: int | None = None) -> tuple[ShadowTrajectory, ...]:
        with self._condition:
            records = tuple(self._records)
        return records if limit is None else records[-limit:]

    def wait_for(
        self,
        minimum_records: int,
        *,
        timeout_s: float,
        cancel: threading.Event | None = None,
    ) -> tuple[ShadowTrajectory, ...] | None:
        if minimum_records < 1 or timeout_s < 0:
            raise ValueError("minimum_records must be positive and timeout non-negative")
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while len(self._records) < minimum_records:
                if cancel is not None and cancel.is_set():
                    return None
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(timeout=min(remaining, 0.1))
            return tuple(self._records)

    def export_jsonl(self, path: str | Path) -> int:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        records = self.snapshot()
        with output.open("w", encoding="utf-8", newline="\n") as stream:
            for record in records:
                stream.write(json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":")) + "\n")
        return len(records)

