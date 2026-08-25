"""Thread-safe storage for complete, reward-bearing offline-RL transitions."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import threading
import time


TRANSITION_VERSION = 3

DURATION_REWARD_SCHEMA: dict[str, object] = {
    "version": 1,
    "name": "receiver_confirmed_negative_duration",
    "formula": "reward=-duration_s",
    "unit": "seconds",
}
DURATION_REWARD_SCHEMA_HASH = hashlib.sha256(
    json.dumps(DURATION_REWARD_SCHEMA, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()


@dataclass(frozen=True, slots=True)
class RLTransition:
    """One observed transition; reward always belongs to ``executed_action_id``.

    A Shadow proposal is retained for audit and off-policy evaluation only. It
    is never treated as the action that generated ``reward`` unless it was
    actually executed.
    """

    episode_id: str
    transition_id: int
    scenario_id: str
    timestamp_s: float
    observation: tuple[float, ...]
    action_mask: tuple[bool, ...]
    proposed_action_id: int
    baseline_action_id: int
    executed_action_id: int
    behavior_policy_id: str
    policy_version: str
    reward: float
    next_observation: tuple[float, ...]
    next_action_mask: tuple[bool, ...]
    terminated: bool
    truncated: bool
    duration_s: float
    network_profile: str
    seed: int
    action_schema_hash: str
    state_schema_hash: str
    state_stats_hash: str
    reward_schema_hash: str
    behavior_log_probability: float | None = None
    value_estimate: float | None = None
    guard_intervened: bool = False
    fallback_reasons: tuple[str, ...] = ()
    security_violations: int = 0
    invalid_actions: int = 0
    hash_failures: int = 0
    authentication_failures: int = 0
    version: int = TRANSITION_VERSION

    def __post_init__(self) -> None:
        if self.version != TRANSITION_VERSION:
            raise ValueError("unsupported transition version")
        if (
            not self.episode_id
            or not self.scenario_id
            or not self.network_profile
            or not self.behavior_policy_id
            or not self.policy_version
        ):
            raise ValueError("transition identity and behavior-policy fields must be non-empty")
        if not self.observation or not self.next_observation:
            raise ValueError("transition observations must be non-empty")
        if len(self.observation) != len(self.next_observation):
            raise ValueError("current and next observations use different schemas")
        if not self.action_mask or len(self.action_mask) != len(self.next_action_mask):
            raise ValueError("current and next action masks must share a non-empty schema")
        if not isinstance(self.proposed_action_id, int) or isinstance(self.proposed_action_id, bool):
            raise ValueError("proposed action ID must be an integer audit value")
        for action in (self.baseline_action_id, self.executed_action_id):
            if not 0 <= action < len(self.action_mask):
                raise ValueError("transition action is outside mask schema")
        if not self.action_mask[self.executed_action_id]:
            raise ValueError("executed action must be legal")
        if not (self.terminated or self.truncated) and not any(self.next_action_mask):
            raise ValueError("non-terminal transition requires a legal next action")
        if self.guard_intervened and self.executed_action_id != self.baseline_action_id:
            raise ValueError("guard intervention must execute the recorded baseline action")
        hashes = (
            self.action_schema_hash,
            self.state_schema_hash,
            self.state_stats_hash,
            self.reward_schema_hash,
        )
        if not all(
            isinstance(value, str)
            and len(value) == 64
            and all(character in "0123456789abcdef" for character in value.lower())
            for value in hashes
        ):
            raise ValueError("transition schema hashes must be SHA-256 hexadecimal digests")
        numeric = (
            self.timestamp_s,
            self.duration_s,
            self.reward,
            *self.observation,
            *self.next_observation,
        )
        if not all(math.isfinite(float(value)) for value in numeric):
            raise ValueError("transition contains non-finite numeric values")
        if self.reward_schema_hash == DURATION_REWARD_SCHEMA_HASH and not math.isclose(
            float(self.reward),
            -float(self.duration_s),
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ValueError("duration reward must equal -duration_s")
        for optional in (self.behavior_log_probability, self.value_estimate):
            if optional is not None and not math.isfinite(optional):
                raise ValueError("transition policy statistics must be finite when present")
        if min(
            self.transition_id,
            self.timestamp_s,
            self.duration_s,
            self.seed,
            self.security_violations,
            self.invalid_actions,
            self.hash_failures,
            self.authentication_failures,
        ) < 0:
            raise ValueError("transition counters and times must be non-negative")

    @property
    def completed(self) -> bool:
        """Compatibility view for reports; terminal success excludes truncation."""

        return self.terminated and not self.truncated

    @property
    def reward_action_id(self) -> int:
        """Make the reward/action attribution explicit to downstream trainers."""

        return self.executed_action_id

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        for key in ("observation", "next_observation", "action_mask", "next_action_mask", "fallback_reasons"):
            value[key] = list(value[key])  # type: ignore[index]
        value["reward_action_id"] = self.reward_action_id
        return value

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "RLTransition":
        value = dict(raw)
        value.pop("reward_action_id", None)
        for key in ("observation", "next_observation", "action_mask", "next_action_mask", "fallback_reasons"):
            value[key] = tuple(value.get(key, ()))
        return cls(**value)  # type: ignore[arg-type]


# Import-compatible name. The record is now a complete V3 transition and is
# trained with conservative offline RL, not behavior cloning.
ShadowTrajectory = RLTransition


class TrajectoryBuffer:
    """Keep only the newest N transitions and never block indefinitely."""

    def __init__(self, capacity: int = 10000) -> None:
        if capacity < 1:
            raise ValueError("trajectory capacity must be positive")
        self.capacity = capacity
        self._records: deque[RLTransition] = deque(maxlen=capacity)
        self._condition = threading.Condition()

    def append(self, record: RLTransition) -> None:
        with self._condition:
            self._records.append(record)
            self._condition.notify_all()

    def __len__(self) -> int:
        with self._condition:
            return len(self._records)

    def snapshot(self, limit: int | None = None) -> tuple[RLTransition, ...]:
        with self._condition:
            records = tuple(self._records)
        return records if limit is None else records[-limit:]

    def wait_for(
        self,
        minimum_records: int,
        *,
        timeout_s: float,
        cancel: threading.Event | None = None,
    ) -> tuple[RLTransition, ...] | None:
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

    @staticmethod
    def load_jsonl(path: str | Path) -> tuple[RLTransition, ...]:
        records: list[RLTransition] = []
        with Path(path).open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                try:
                    raw = json.loads(line)
                    if not isinstance(raw, dict):
                        raise ValueError("record root is not an object")
                    records.append(RLTransition.from_dict(raw))
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise ValueError(f"invalid transition at line {line_number}") from exc
        return tuple(records)
