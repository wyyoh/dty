"""Canonical, paired raw evidence for offline-policy promotion.

The promotion boundary accepts one joint bundle.  Aggregate metrics are never
trusted input: they are derived from the paired candidate and baseline rows by
the standard gate.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence


EVALUATION_BUNDLE_FORMAT = 1
MINIMUM_EVALUATION_ROWS = 20


def is_sha256(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def canonical_json_bytes(value: object) -> bytes:
    """Return the sole byte representation used for content addressing."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _reject_nonfinite_json(value: str) -> object:
    raise ValueError(f"non-finite JSON value is forbidden: {value}")


def strict_json_object(data: bytes, *, artifact: str) -> dict[str, object]:
    try:
        raw = json.loads(data.decode("utf-8"), parse_constant=_reject_nonfinite_json)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{artifact} is not valid UTF-8 JSON") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"{artifact} root must be an object")
    return raw


def canonical_split_manifest_hash(manifest: Mapping[str, object]) -> str:
    """Hash a split manifest without trusting its embedded digest."""

    payload = dict(manifest)
    payload.pop("split_manifest_hash", None)
    return hashlib.sha256(canonical_json_bytes(payload)).hexdigest()


def canonical_group_id(network_profile: str, seed: int, episode_id: str) -> str:
    return hashlib.sha256(canonical_json_bytes({
        "network_profile": network_profile,
        "seed": seed,
        "episode_id": episode_id,
    })).hexdigest()


@dataclass(frozen=True, slots=True)
class ValidatedSplitGroups:
    training_ids: frozenset[str]
    validation_ids: frozenset[str]
    training_leakage_keys: frozenset[tuple[str, int]]
    validation_leakage_keys: frozenset[tuple[str, int]]


def validated_split_groups(manifest: Mapping[str, object]) -> ValidatedSplitGroups:
    """Validate the learner's group split and return its leakage domains."""

    if manifest.get("format_version") != 1:
        raise ValueError("unsupported candidate split manifest format")
    if manifest.get("group_fields") != ["network_profile", "seed", "episode_id"]:
        raise ValueError("candidate split manifest group_fields are unsupported")
    if not is_sha256(manifest.get("dataset_sha256")):
        raise ValueError("candidate split manifest dataset_sha256 is invalid")
    embedded = manifest.get("split_manifest_hash")
    computed = canonical_split_manifest_hash(manifest)
    if embedded != computed:
        raise ValueError("candidate split manifest canonical hash mismatch")

    def parse_partition(
        name: str,
        *,
        require_nonempty: bool,
    ) -> tuple[frozenset[str], frozenset[tuple[str, int]], int]:
        raw_groups = manifest.get(name)
        if not isinstance(raw_groups, list) or (require_nonempty and not raw_groups):
            raise ValueError(f"candidate split manifest requires {name}")
        identifiers: set[str] = set()
        leakage_keys: set[tuple[str, int]] = set()
        record_total = 0
        for raw in raw_groups:
            if not isinstance(raw, dict):
                raise ValueError(f"candidate split {name} entries must be objects")
            expected_fields = {"group_id", "network_profile", "seed", "episode_id", "records"}
            if not expected_fields.issubset(raw):
                raise ValueError(f"candidate split {name} entry is incomplete")
            group_id = raw.get("group_id")
            network_profile = raw.get("network_profile")
            seed = raw.get("seed")
            episode_id = raw.get("episode_id")
            records = raw.get("records")
            if (
                not is_sha256(group_id)
                or not isinstance(network_profile, str)
                or not network_profile
                or type(seed) is not int
                or not isinstance(episode_id, str)
                or not episode_id
                or type(records) is not int
                or records < 1
            ):
                raise ValueError(f"candidate split {name} entry has invalid fields")
            if group_id != canonical_group_id(network_profile, seed, episode_id):
                raise ValueError(f"candidate split {name} group_id is not canonical")
            if group_id in identifiers:
                raise ValueError(f"candidate split {name} contains duplicate groups")
            identifiers.add(str(group_id))
            leakage_keys.add((network_profile, seed))
            record_total += records
        return frozenset(identifiers), frozenset(leakage_keys), record_total

    training, training_leakage, training_records = parse_partition("training_groups", require_nonempty=True)
    validation, validation_leakage, validation_records = parse_partition("validation_groups", require_nonempty=True)
    if (
        manifest.get("training_records") != training_records
        or manifest.get("validation_records") != validation_records
    ):
        raise ValueError("candidate split manifest record totals are inconsistent")
    if training & validation:
        raise ValueError("candidate training and validation groups overlap")
    return ValidatedSplitGroups(training, validation, training_leakage, validation_leakage)


@dataclass(frozen=True, slots=True)
class EvaluationRow:
    """One raw transfer outcome for one policy under a paired condition."""

    sample_id: str
    condition_id: str
    network_profile: str
    seed: int
    episode_id: str
    group_id: str
    completed: bool
    completion_s: float
    security_violations: int
    invalid_actions: int
    hash_failures: int
    authentication_failures: int

    def __post_init__(self) -> None:
        for name in ("sample_id", "condition_id", "network_profile", "episode_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"evaluation row {name} must be non-empty")
        if type(self.seed) is not int:
            raise ValueError("evaluation row seed must be an integer")
        if not is_sha256(self.group_id):
            raise ValueError("evaluation row group_id must be a SHA-256 digest")
        if self.group_id != canonical_group_id(self.network_profile, self.seed, self.episode_id):
            raise ValueError("evaluation row group_id is not canonical")
        if type(self.completed) is not bool:
            raise ValueError("evaluation row completed must be boolean")
        if type(self.completion_s) not in (int, float) or isinstance(self.completion_s, bool):
            raise ValueError("evaluation row completion_s must be numeric")
        completion = float(self.completion_s)
        if not math.isfinite(completion) or completion < 0:
            raise ValueError("evaluation row completion_s must be finite and non-negative")
        object.__setattr__(self, "completion_s", completion)
        for name in (
            "security_violations",
            "invalid_actions",
            "hash_failures",
            "authentication_failures",
        ):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"evaluation row {name} must be a non-negative integer")

    @property
    def pair_key(self) -> tuple[str, str]:
        return self.sample_id, self.condition_id

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "condition_id": self.condition_id,
            "network_profile": self.network_profile,
            "seed": self.seed,
            "episode_id": self.episode_id,
            "group_id": self.group_id,
            "completed": self.completed,
            "completion_s": self.completion_s,
            "security_violations": self.security_violations,
            "invalid_actions": self.invalid_actions,
            "hash_failures": self.hash_failures,
            "authentication_failures": self.authentication_failures,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "EvaluationRow":
        required = {
            "sample_id", "condition_id", "network_profile", "seed", "episode_id",
            "group_id", "completed", "completion_s",
            "security_violations", "invalid_actions", "hash_failures", "authentication_failures",
        }
        if set(raw) != required:
            raise ValueError("evaluation row fields do not match the canonical schema")
        return cls(**{name: raw[name] for name in required})  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class EvaluationBundle:
    """One content-addressed candidate/baseline paired evaluation."""

    candidate_id: str
    candidate_model_hash: str
    candidate_split_manifest_hash: str
    baseline_artifact_hash: str
    evaluator_manifest_hash: str
    config_manifest_hash: str
    code_manifest_hash: str
    run_manifest_hash: str
    candidate_rows: tuple[EvaluationRow, ...]
    baseline_rows: tuple[EvaluationRow, ...]
    format_version: int = EVALUATION_BUNDLE_FORMAT

    def __post_init__(self) -> None:
        if type(self.format_version) is not int or self.format_version != EVALUATION_BUNDLE_FORMAT:
            raise ValueError("unsupported evaluation bundle format")
        if (
            not isinstance(self.candidate_id, str)
            or not self.candidate_id
            or "/" in self.candidate_id
            or "\\" in self.candidate_id
        ):
            raise ValueError("evaluation bundle candidate_id is invalid")
        for name in (
            "candidate_model_hash",
            "candidate_split_manifest_hash",
            "baseline_artifact_hash",
            "evaluator_manifest_hash",
            "config_manifest_hash",
            "code_manifest_hash",
            "run_manifest_hash",
        ):
            if not is_sha256(getattr(self, name)):
                raise ValueError(f"evaluation bundle {name} must be a SHA-256 digest")

        candidate_unsorted = tuple(self.candidate_rows)
        baseline_unsorted = tuple(self.baseline_rows)
        if not all(isinstance(row, EvaluationRow) for row in candidate_unsorted):
            raise ValueError("evaluation bundle candidate rows must be EvaluationRow values")
        if not all(isinstance(row, EvaluationRow) for row in baseline_unsorted):
            raise ValueError("evaluation bundle baseline rows must be EvaluationRow values")
        candidate = tuple(sorted(candidate_unsorted, key=lambda row: row.pair_key))
        baseline = tuple(sorted(baseline_unsorted, key=lambda row: row.pair_key))
        if min(len(candidate), len(baseline)) < MINIMUM_EVALUATION_ROWS:
            raise ValueError(f"evaluation bundle requires at least {MINIMUM_EVALUATION_ROWS} paired rows")

        def index(rows: Sequence[EvaluationRow], name: str) -> dict[tuple[str, str], EvaluationRow]:
            indexed: dict[tuple[str, str], EvaluationRow] = {}
            for row in rows:
                if row.pair_key in indexed:
                    raise ValueError(f"evaluation bundle {name} contains duplicate sample/condition pairs")
                indexed[row.pair_key] = row
            return indexed

        candidate_index = index(candidate, "candidate")
        baseline_index = index(baseline, "baseline")
        if candidate_index.keys() != baseline_index.keys():
            raise ValueError("candidate and baseline sample/condition pairs differ")
        if any(
            row.group_id != baseline_index[key].group_id
            for key, row in candidate_index.items()
        ):
            raise ValueError("candidate and baseline evaluation groups differ")
        object.__setattr__(self, "candidate_rows", candidate)
        object.__setattr__(self, "baseline_rows", baseline)

    @property
    def evaluation_group_ids(self) -> frozenset[str]:
        return frozenset(row.group_id for row in self.candidate_rows)

    @property
    def evaluation_leakage_keys(self) -> frozenset[tuple[str, int]]:
        return frozenset((row.network_profile, row.seed) for row in self.candidate_rows)

    def assert_independent_holdout(self, split: ValidatedSplitGroups) -> None:
        exact_overlap = self.evaluation_group_ids & (split.training_ids | split.validation_ids)
        if exact_overlap:
            raise ValueError(f"evaluation groups overlap model-development groups: {sorted(exact_overlap)}")
        leakage_overlap = self.evaluation_leakage_keys & (
            split.training_leakage_keys | split.validation_leakage_keys
        )
        if leakage_overlap:
            raise ValueError(
                "evaluation network_profile/seed groups overlap model-development groups: "
                f"{sorted(leakage_overlap)}"
            )

    def to_dict(self) -> dict[str, object]:
        return {
            "format_version": self.format_version,
            "candidate_id": self.candidate_id,
            "candidate_model_hash": self.candidate_model_hash,
            "candidate_split_manifest_hash": self.candidate_split_manifest_hash,
            "baseline_artifact_hash": self.baseline_artifact_hash,
            "evaluator_manifest_hash": self.evaluator_manifest_hash,
            "config_manifest_hash": self.config_manifest_hash,
            "code_manifest_hash": self.code_manifest_hash,
            "run_manifest_hash": self.run_manifest_hash,
            "candidate_rows": [row.to_dict() for row in self.candidate_rows],
            "baseline_rows": [row.to_dict() for row in self.baseline_rows],
        }

    @property
    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    @property
    def evidence_hash(self) -> str:
        return hashlib.sha256(self.canonical_bytes).hexdigest()

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "EvaluationBundle":
        required = {
            "format_version", "candidate_id", "candidate_model_hash",
            "candidate_split_manifest_hash", "baseline_artifact_hash",
            "evaluator_manifest_hash", "config_manifest_hash", "code_manifest_hash",
            "run_manifest_hash", "candidate_rows", "baseline_rows",
        }
        if set(raw) != required:
            raise ValueError("evaluation bundle fields do not match the canonical schema")
        candidate_rows = raw.get("candidate_rows")
        baseline_rows = raw.get("baseline_rows")
        if not isinstance(candidate_rows, list) or not isinstance(baseline_rows, list):
            raise ValueError("evaluation bundle rows must be arrays")
        if not all(isinstance(row, dict) for row in (*candidate_rows, *baseline_rows)):
            raise ValueError("evaluation bundle rows must be objects")
        return cls(
            format_version=raw["format_version"],  # type: ignore[arg-type]
            candidate_id=raw["candidate_id"],  # type: ignore[arg-type]
            candidate_model_hash=raw["candidate_model_hash"],  # type: ignore[arg-type]
            candidate_split_manifest_hash=raw["candidate_split_manifest_hash"],  # type: ignore[arg-type]
            baseline_artifact_hash=raw["baseline_artifact_hash"],  # type: ignore[arg-type]
            evaluator_manifest_hash=raw["evaluator_manifest_hash"],  # type: ignore[arg-type]
            config_manifest_hash=raw["config_manifest_hash"],  # type: ignore[arg-type]
            code_manifest_hash=raw["code_manifest_hash"],  # type: ignore[arg-type]
            run_manifest_hash=raw["run_manifest_hash"],  # type: ignore[arg-type]
            candidate_rows=tuple(EvaluationRow.from_dict(row) for row in candidate_rows),
            baseline_rows=tuple(EvaluationRow.from_dict(row) for row in baseline_rows),
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> "EvaluationBundle":
        return cls.from_dict(strict_json_object(data, artifact="evaluation bundle"))

    @classmethod
    def load(cls, path: str | Path) -> "EvaluationBundle":
        return cls.from_bytes(Path(path).read_bytes())


@dataclass(frozen=True, slots=True)
class EvidenceReference:
    """Opaque reference to a registry-owned content-addressed bundle."""

    evidence_hash: str
    relative_path: str

    def __post_init__(self) -> None:
        if not is_sha256(self.evidence_hash):
            raise ValueError("evidence reference hash must be a SHA-256 digest")
        expected = f"evidence/{self.evidence_hash}/bundle.json"
        if self.relative_path != expected:
            raise ValueError("evidence reference path is not canonical")
