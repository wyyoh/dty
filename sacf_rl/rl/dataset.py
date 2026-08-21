"""Schema-bound teacher trajectory collection and strict JSONL loading."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np

from sacf_rl.control_plane.baselines import ACFETeacherPolicy, DecisionPolicy
from sacf_rl.rl.env import SafeACFEnv


TEACHER_DATASET_VERSION = 1


@dataclass(frozen=True, slots=True)
class TeacherRecord:
    version: int
    episode: int
    seed: int
    network_profile: str
    block_id: int
    observation: list[float]
    action_mask: list[bool]
    teacher_action_id: int
    reward: float
    duration_s: float
    terminated: bool
    action_costs: list[float | None]
    action_schema_hash: str
    state_schema_hash: str

    @classmethod
    def from_dict(cls, raw: dict[str, object]) -> "TeacherRecord":
        record = cls(**raw)  # type: ignore[arg-type]
        if record.version != TEACHER_DATASET_VERSION:
            raise ValueError("unsupported teacher dataset version")
        if not record.action_mask[record.teacher_action_id]:
            raise ValueError("teacher action is illegal in recorded mask")
        if len(record.action_mask) != len(record.action_costs):
            raise ValueError("action mask/cost length mismatch")
        if len(record.observation) == 0 or not all(math.isfinite(value) for value in record.observation):
            raise ValueError("teacher observation contains invalid values")
        return record


@dataclass(frozen=True, slots=True)
class TeacherDatasetSummary:
    records: int
    episodes: int
    mean_reward: float
    mean_duration_s: float
    security_violations: int
    output_path: str


EnvFactory = Callable[[int], SafeACFEnv]


def collect_teacher_dataset(
    env_factory: EnvFactory,
    teacher: DecisionPolicy,
    *,
    episodes: int,
    seed: int,
    output_path: str | Path,
) -> TeacherDatasetSummary:
    """Execute the teacher against current masks and write auditable transitions."""

    if episodes < 1:
        raise ValueError("episodes must be positive")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rewards: list[float] = []
    durations: list[float] = []
    security_violations = 0
    record_count = 0
    metadata: dict[str, object] | None = None
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for episode in range(episodes):
            episode_seed = seed + episode
            env = env_factory(episode_seed)
            observation, reset_info = env.reset(seed=episode_seed)
            metadata = reset_info
            terminated = False
            while not terminated:
                mask = env.action_masks()
                snapshot = env.latest_snapshot
                action = int(teacher.decide(snapshot, mask.copy(), env.codec))
                costs: list[float | None] = [None] * len(env.codec)
                if isinstance(teacher, ACFETeacherPolicy):
                    for legal_id in np.flatnonzero(mask):
                        costs[int(legal_id)] = float(teacher.predicted_cost(env.codec.decode(int(legal_id)), snapshot))
                next_observation, reward, terminated, truncated, info = env.step(action)
                if truncated:
                    raise RuntimeError("teacher collection does not permit truncated episodes")
                executed_block_id = int(snapshot.block_id)
                boundary_block_id = int(info["snapshot"]["block_id"])
                if boundary_block_id != executed_block_id + 1:
                    raise RuntimeError("teacher outcome violated the block-boundary contract")
                record = TeacherRecord(
                    version=TEACHER_DATASET_VERSION,
                    episode=episode,
                    seed=episode_seed,
                    network_profile=env.network_profile.name,
                    # TeacherRecord.block_id identifies the action's executed
                    # superblock.  The outcome snapshot is the next decision
                    # boundary and is therefore exactly one greater.
                    block_id=executed_block_id,
                    observation=observation.astype(np.float32).tolist(),
                    action_mask=mask.tolist(),
                    teacher_action_id=action,
                    reward=float(reward),
                    duration_s=float(info["duration_s"]),
                    terminated=terminated,
                    action_costs=costs,
                    action_schema_hash=env.codec.schema_hash,
                    state_schema_hash=env.state_builder.schema_hash,
                )
                stream.write(json.dumps(asdict(record), sort_keys=True, separators=(",", ":")) + "\n")
                record_count += 1
                rewards.append(float(reward))
                durations.append(float(info["duration_s"]))
                security_violations += int(info["security_violations"])
                observation = next_observation
            env.close()
    if metadata is None:
        raise RuntimeError("teacher collection produced no metadata")
    meta = {
        "version": TEACHER_DATASET_VERSION,
        "records": record_count,
        "episodes": episodes,
        "seed": seed,
        "teacher": teacher.name,
        "action_schema_hash": metadata["action_schema_hash"],
        "state_schema_hash": metadata["state_schema_hash"],
        "security_violations": security_violations,
    }
    output.with_suffix(output.suffix + ".meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8"
    )
    return TeacherDatasetSummary(
        records=record_count,
        episodes=episodes,
        mean_reward=float(np.mean(rewards)),
        mean_duration_s=float(np.mean(durations)),
        security_violations=security_violations,
        output_path=str(output),
    )


def load_teacher_dataset(path: str | Path) -> list[TeacherRecord]:
    """Load all records and reject mixed schemas or malformed masks."""

    records: list[TeacherRecord] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("record root is not an object")
                records.append(TeacherRecord.from_dict(raw))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise ValueError(f"invalid teacher record at line {line_number}") from exc
    if not records:
        raise ValueError("teacher dataset is empty")
    action_hashes = {record.action_schema_hash for record in records}
    state_hashes = {record.state_schema_hash for record in records}
    if len(action_hashes) != 1 or len(state_hashes) != 1:
        raise ValueError("teacher dataset mixes incompatible schemas")
    return records
