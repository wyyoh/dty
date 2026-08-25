"""Content-addressed provenance and atomic model-freeze manifests.

The freeze manifest is the final write in a training transaction.  It binds
the executable model and every supporting file to the training configuration,
seed, source revision, and schema identities used by the runtime.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from typing import Mapping
import uuid

from sacf_rl.common.hashing import sha256_bytes, sha256_file


MODEL_FREEZE_FORMAT_VERSION = 1
MODEL_FREEZE_FILENAME = "model_freeze_manifest.json"
_BINDING_FIELDS = (
    "action_schema_hash",
    "state_schema_hash",
    "state_stats_hash",
    "reward_schema_hash",
    "split_manifest_hash",
)
_OPTIONAL_BINDING_FIELDS = ("trajectory_manifest_hash",)


def _canonical_binding_names(bindings: Mapping[str, object]) -> tuple[str, ...]:
    names = set(bindings)
    required = set(_BINDING_FIELDS)
    allowed = required | set(_OPTIONAL_BINDING_FIELDS)
    if not required.issubset(names) or not names.issubset(allowed):
        raise ValueError("model freeze bindings do not match the canonical schema")
    return tuple(
        name
        for name in (*_BINDING_FIELDS, *_OPTIONAL_BINDING_FIELDS)
        if name in names
    )


def canonical_json_bytes(value: object) -> bytes:
    """Encode one JSON value using the repository's content-addressing form."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def canonical_json_hash(value: object) -> str:
    return sha256_bytes(canonical_json_bytes(value))


def is_sha256(value: object) -> bool:
    return bool(
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def atomic_write_json(path: str | Path, payload: object) -> None:
    """Durably replace a JSON file without exposing a partial manifest."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
        allow_nan=False,
    ).encode("utf-8")
    temporary = destination.parent / f".{destination.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        if os.name != "nt":
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True, slots=True)
class TrainingProvenance:
    """Reproducibility identity captured before training starts."""

    git_commit: str
    git_commit_sha256: str
    git_dirty: bool
    git_status_hash: str
    config_hash: str
    seed: int

    def __post_init__(self) -> None:
        if (
            len(self.git_commit) not in {40, 64}
            or self.git_commit != self.git_commit.lower()
            or any(character not in "0123456789abcdef" for character in self.git_commit)
        ):
            raise ValueError("git_commit must be a full hexadecimal Git object ID")
        for name in ("git_commit_sha256", "git_status_hash", "config_hash"):
            if not is_sha256(getattr(self, name)):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest")
        if type(self.git_dirty) is not bool or type(self.seed) is not int:
            raise ValueError("training provenance dirty flag or seed is invalid")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def capture_training_provenance(
    config: Mapping[str, object],
    *,
    seed: int,
    repository: str | Path | None = None,
) -> TrainingProvenance:
    """Bind a canonical training config to the current Git commit and status."""

    if type(seed) is not int:
        raise ValueError("training seed must be an integer")
    start = Path.cwd() if repository is None else Path(repository)

    def git(*arguments: str) -> bytes:
        try:
            return subprocess.run(
                ["git", "-C", str(start), *arguments],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            ).stdout
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError("model training requires an accessible Git worktree") from exc

    raw_commit = git("rev-parse", "HEAD").strip().lower()
    if len(raw_commit) not in {40, 64} or any(character not in b"0123456789abcdef" for character in raw_commit):
        raise RuntimeError("Git HEAD is not a full hexadecimal object identity")
    # Git commonly emits a 40-hex SHA-1 object ID.  Bind its literal bytes
    # through SHA-256 so every public provenance field has one digest width.
    commit_digest = sha256_bytes(b"git-object-id-v1\0" + raw_commit)
    status = git("status", "--porcelain=v1", "--untracked-files=all")
    return TrainingProvenance(
        git_commit=raw_commit.decode("ascii"),
        git_commit_sha256=commit_digest,
        git_dirty=bool(status),
        git_status_hash=sha256_bytes(b"git-status-v1\0" + status),
        config_hash=canonical_json_hash(dict(config)),
        seed=seed,
    )


def _snapshot_files(directory: Path) -> tuple[dict[str, object], ...]:
    root = directory.resolve()
    entries: list[dict[str, object]] = []
    for path in sorted(root.rglob("*"), key=lambda value: value.relative_to(root).as_posix()):
        if path.name == MODEL_FREEZE_FILENAME:
            continue
        is_junction = bool(getattr(path, "is_junction", lambda: False)())
        if path.is_symlink() or is_junction:
            raise ValueError("model artifact directories cannot contain links or junctions")
        if not path.is_file():
            continue
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            raise ValueError("model artifact path escapes its directory")
        entries.append(
            {
                "path": path.relative_to(root).as_posix(),
                "size": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    if not entries:
        raise ValueError("model artifact directory is empty")
    return tuple(entries)


@dataclass(frozen=True, slots=True)
class ModelFreezeManifest:
    format_version: int
    algorithm: str
    primary_artifact: str
    primary_artifact_sha256: str
    created_utc: str
    provenance: dict[str, object]
    bindings: dict[str, str]
    artifacts: tuple[dict[str, object], ...]
    artifact_set_hash: str
    freeze_manifest_hash: str

    def to_dict(self, *, include_hash: bool = True) -> dict[str, object]:
        payload: dict[str, object] = {
            "format_version": self.format_version,
            "algorithm": self.algorithm,
            "primary_artifact": self.primary_artifact,
            "primary_artifact_sha256": self.primary_artifact_sha256,
            "created_utc": self.created_utc,
            "provenance": dict(self.provenance),
            "bindings": dict(self.bindings),
            "artifacts": [dict(entry) for entry in self.artifacts],
            "artifact_set_hash": self.artifact_set_hash,
        }
        if include_hash:
            payload["freeze_manifest_hash"] = self.freeze_manifest_hash
        return payload


def freeze_model_directory(
    directory: str | Path,
    *,
    algorithm: str,
    primary_artifact: str,
    provenance: TrainingProvenance,
    bindings: Mapping[str, str],
) -> ModelFreezeManifest:
    """Atomically publish a complete, content-addressed artifact set."""

    root = Path(directory).resolve()
    if not root.is_dir() or not algorithm.strip():
        raise ValueError("model freeze requires an existing directory and algorithm")
    primary = root / Path(primary_artifact)
    if Path(primary_artifact).is_absolute() or not primary.is_file() or not primary.resolve().is_relative_to(root):
        raise ValueError("primary artifact must be a file inside the model directory")
    binding_names = _canonical_binding_names(bindings)
    normalized_bindings = {name: str(bindings[name]).lower() for name in binding_names}
    if any(not is_sha256(value) for value in normalized_bindings.values()):
        raise ValueError("model freeze bindings must be lowercase SHA-256 digests")
    entries = _snapshot_files(root)
    primary_entry = next((entry for entry in entries if entry["path"] == Path(primary_artifact).as_posix()), None)
    if primary_entry is None:
        raise ValueError("primary artifact is absent from the freeze snapshot")
    payload: dict[str, object] = {
        "format_version": MODEL_FREEZE_FORMAT_VERSION,
        "algorithm": algorithm,
        "primary_artifact": Path(primary_artifact).as_posix(),
        "primary_artifact_sha256": primary_entry["sha256"],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": provenance.to_dict(),
        "bindings": normalized_bindings,
        "artifacts": [dict(entry) for entry in entries],
        "artifact_set_hash": canonical_json_hash(entries),
    }
    freeze_hash = canonical_json_hash(payload)
    payload["freeze_manifest_hash"] = freeze_hash
    atomic_write_json(root / MODEL_FREEZE_FILENAME, payload)
    return ModelFreezeManifest(
        format_version=MODEL_FREEZE_FORMAT_VERSION,
        algorithm=algorithm,
        primary_artifact=Path(primary_artifact).as_posix(),
        primary_artifact_sha256=str(primary_entry["sha256"]),
        created_utc=str(payload["created_utc"]),
        provenance=provenance.to_dict(),
        bindings=normalized_bindings,
        artifacts=entries,
        artifact_set_hash=str(payload["artifact_set_hash"]),
        freeze_manifest_hash=freeze_hash,
    )


def verify_model_freeze_manifest(directory: str | Path) -> ModelFreezeManifest:
    """Fail closed if any frozen file, provenance field, or binding changed."""

    root = Path(directory).resolve()
    path = root / MODEL_FREEZE_FILENAME
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError("model freeze manifest is missing or invalid") from exc
    required = {
        "format_version",
        "algorithm",
        "primary_artifact",
        "primary_artifact_sha256",
        "created_utc",
        "provenance",
        "bindings",
        "artifacts",
        "artifact_set_hash",
        "freeze_manifest_hash",
    }
    if not isinstance(raw, dict) or set(raw) != required or raw.get("format_version") != MODEL_FREEZE_FORMAT_VERSION:
        raise ValueError("model freeze manifest fields or version are invalid")
    provenance_raw = raw.get("provenance")
    bindings_raw = raw.get("bindings")
    artifacts_raw = raw.get("artifacts")
    if not isinstance(provenance_raw, dict) or not isinstance(bindings_raw, dict) or not isinstance(artifacts_raw, list):
        raise ValueError("model freeze manifest collections are malformed")
    provenance = TrainingProvenance(**provenance_raw)  # type: ignore[arg-type]
    try:
        _canonical_binding_names(bindings_raw)
    except ValueError as exc:
        raise ValueError("model freeze manifest bindings are invalid") from exc
    if any(not is_sha256(value) for value in bindings_raw.values()):
        raise ValueError("model freeze manifest bindings are invalid")
    entries = _snapshot_files(root)
    if artifacts_raw != [dict(entry) for entry in entries] or raw.get("artifact_set_hash") != canonical_json_hash(entries):
        raise ValueError("model artifact set changed after freeze")
    primary_artifact = raw.get("primary_artifact")
    if not isinstance(primary_artifact, str):
        raise ValueError("model freeze primary artifact is invalid")
    primary_entry = next((entry for entry in entries if entry["path"] == primary_artifact), None)
    if primary_entry is None or primary_entry["sha256"] != raw.get("primary_artifact_sha256"):
        raise ValueError("model freeze primary artifact hash mismatch")
    hash_payload = dict(raw)
    embedded_hash = hash_payload.pop("freeze_manifest_hash")
    if embedded_hash != canonical_json_hash(hash_payload):
        raise ValueError("model freeze manifest canonical hash mismatch")
    return ModelFreezeManifest(
        format_version=MODEL_FREEZE_FORMAT_VERSION,
        algorithm=str(raw["algorithm"]),
        primary_artifact=primary_artifact,
        primary_artifact_sha256=str(raw["primary_artifact_sha256"]),
        created_utc=str(raw["created_utc"]),
        provenance=provenance.to_dict(),
        bindings={str(key): str(value) for key, value in bindings_raw.items()},
        artifacts=entries,
        artifact_set_hash=str(raw["artifact_set_hash"]),
        freeze_manifest_hash=str(embedded_hash),
    )
