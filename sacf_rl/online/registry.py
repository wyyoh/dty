"""Transactional candidate registry and trusted promotion evidence store."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import threading
from typing import Iterator, Mapping
import uuid

from sacf_rl.common.hashing import sha256_bytes
from sacf_rl.common.provenance import (
    atomic_write_json,
    canonical_json_hash,
    verify_model_freeze_manifest,
)
from sacf_rl.online.evidence import (
    EvidenceReference,
    EvaluationBundle,
    ValidatedSplitGroups,
    canonical_json_bytes,
    canonical_split_manifest_hash,
    is_sha256,
    strict_json_object,
    validated_split_groups,
)
from sacf_rl.online.gate import EvaluationGate, GateDecision
from sacf_rl.online.trajectory_lineage import (
    FORMAL_TRAJECTORY_MANIFEST_FILENAME,
    validate_formal_export_manifest,
    validate_formal_export_source,
)


REGISTRY_FORMAT_VERSION = 3


def trusted_fcst_baseline_artifact_hash() -> str:
    """Hash the built-in FCST implementation, action space, and baseline config."""

    package_root = Path(__file__).resolve().parents[1]
    relative_paths = (
        "control_plane/actions.py",
        "control_plane/baselines.py",
        "configs/baselines.yaml",
    )
    digest = hashlib.sha256(b"sacf-rl:trusted-fcst-baseline:v1\0")
    for relative in relative_paths:
        encoded_path = relative.encode("utf-8")
        data = (package_root / relative).read_bytes()
        digest.update(len(encoded_path).to_bytes(4, "big"))
        digest.update(encoded_path)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


class CandidateStatus(str, Enum):
    CANDIDATE = "candidate"
    APPROVED = "approved"
    ACTIVE = "active"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"


@dataclass(frozen=True, slots=True)
class CandidateRecord:
    candidate_id: str
    model_dir: str
    status: CandidateStatus
    parent_id: str | None
    action_schema_hash: str
    state_schema_hash: str
    state_stats_hash: str
    reward_schema_hash: str
    candidate_model_hash: str
    split_manifest_hash: str
    artifact_manifest_hash: str
    created_utc: str
    metadata: dict[str, object]
    gate: dict[str, object] | None
    evidence_hash: str | None
    gate_config_hash: str | None
    rollback_reason: str | None


CANDIDATE_EVALUATION_SCOPE = "linux_three_namespace_netem"
CANDIDATE_EVALUATION_DOMAIN = "held_out"
CANDIDATE_EVALUATION_PURPOSE = "candidate_evaluation_only"
CANDIDATE_EVALUATION_TRANSPORTS = frozenset({"tls", "quic"})


@dataclass(frozen=True, slots=True)
class CandidateEvaluationAuthorization:
    """Tamper-evident, evaluation-only access to one inactive candidate."""

    candidate_id: str
    candidate_model_hash: str
    artifact_manifest_hash: str
    split_manifest_hash: str
    reward_schema_hash: str
    trajectory_manifest_hash: str
    policy_version: str
    execution_scope: str
    domain_label: str
    transport: str
    purpose: str
    issued_utc: str
    authorization_hash: str

    def unsigned_dict(self) -> dict[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_model_hash": self.candidate_model_hash,
            "artifact_manifest_hash": self.artifact_manifest_hash,
            "split_manifest_hash": self.split_manifest_hash,
            "reward_schema_hash": self.reward_schema_hash,
            "trajectory_manifest_hash": self.trajectory_manifest_hash,
            "policy_version": self.policy_version,
            "execution_scope": self.execution_scope,
            "domain_label": self.domain_label,
            "transport": self.transport,
            "purpose": self.purpose,
            "issued_utc": self.issued_utc,
        }

    def __post_init__(self) -> None:
        for name in (
            "candidate_model_hash",
            "artifact_manifest_hash",
            "split_manifest_hash",
            "reward_schema_hash",
            "trajectory_manifest_hash",
            "authorization_hash",
        ):
            if not is_sha256(getattr(self, name)):
                raise ValueError(f"candidate evaluation {name} is invalid")
        if (
            not self.candidate_id
            or self.policy_version != f"cql:{self.candidate_model_hash}"
            or self.execution_scope != CANDIDATE_EVALUATION_SCOPE
            or self.domain_label != CANDIDATE_EVALUATION_DOMAIN
            or self.transport not in CANDIDATE_EVALUATION_TRANSPORTS
            or self.purpose != CANDIDATE_EVALUATION_PURPOSE
            or self.authorization_hash != sha256_bytes(canonical_json_bytes(self.unsigned_dict()))
        ):
            raise ValueError("candidate evaluation authorization is malformed or changed")

    def to_dict(self) -> dict[str, object]:
        return {**self.unsigned_dict(), "authorization_hash": self.authorization_hash}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "CandidateEvaluationAuthorization":
        required = {
            "candidate_id",
            "candidate_model_hash",
            "artifact_manifest_hash",
            "split_manifest_hash",
            "reward_schema_hash",
            "trajectory_manifest_hash",
            "policy_version",
            "execution_scope",
            "domain_label",
            "transport",
            "purpose",
            "issued_utc",
            "authorization_hash",
        }
        if set(raw) != required:
            raise ValueError("candidate evaluation authorization fields are not canonical")
        return cls(**{name: raw[name] for name in required})  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class _ArtifactBindings:
    candidate_model_hash: str
    split_manifest_hash: str
    artifact_manifest_hash: str
    action_schema_hash: str
    state_schema_hash: str
    state_stats_hash: str
    reward_schema_hash: str
    split_groups: ValidatedSplitGroups
    trajectory_manifest_hash: str | None
    trajectory_manifest: Mapping[str, object] | None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def _portable_exclusive_lock(path: Path) -> Iterator[None]:
    """Hold one byte of a cross-process lock file on Windows or POSIX."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
            os.fsync(stream.fileno())
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


class CandidateRegistry:
    """Own candidate records, immutable evidence, promotion, and rollback."""

    def __init__(
        self,
        root: str | Path,
        *,
        test_only_trusted_baseline_artifact_hash: str | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "registry.json"
        self.lock_path = self.root / ".registry.lock"
        self._lock = threading.RLock()
        self._gate = EvaluationGate()
        trusted_baseline_artifact_hash = (
            trusted_fcst_baseline_artifact_hash()
            if test_only_trusted_baseline_artifact_hash is None
            else test_only_trusted_baseline_artifact_hash
        )
        if not is_sha256(trusted_baseline_artifact_hash):
            raise ValueError("test-only trusted baseline artifact hash must be a SHA-256 digest")
        with self._guard():
            if not self.path.exists():
                payload = self._new_payload(trusted_baseline_artifact_hash)
                self._write_unlocked(payload)
            else:
                raw = self._read_any_unlocked()
                payload, migrated = self._migrate_unlocked(raw, trusted_baseline_artifact_hash)
                pinned = payload.get("trusted_baseline_artifact_hash")
                if trusted_baseline_artifact_hash is not None:
                    if pinned is None:
                        payload["trusted_baseline_artifact_hash"] = trusted_baseline_artifact_hash
                        migrated = True
                    elif pinned != trusted_baseline_artifact_hash:
                        raise ValueError("trusted baseline artifact hash differs from the pinned registry value")
                self._validate_invariants(payload)
                if migrated:
                    self._write_unlocked(payload)

    @staticmethod
    def _new_payload(baseline_hash: str | None) -> dict[str, object]:
        return {
            "format_version": REGISTRY_FORMAT_VERSION,
            "active_id": None,
            "activation_history": [],
            "trusted_baseline_artifact_hash": baseline_hash,
            "candidates": {},
            "legacy_quarantine": {},
        }

    @contextmanager
    def _guard(self) -> Iterator[None]:
        with self._lock:
            with _portable_exclusive_lock(self.lock_path):
                yield

    def _read_any_unlocked(self) -> dict[str, object]:
        try:
            raw = json.loads(
                self.path.read_text(encoding="utf-8"),
                parse_constant=lambda value: (_ for _ in ()).throw(
                    ValueError(f"registry contains non-finite JSON: {value}")
                ),
            )
        except json.JSONDecodeError as exc:
            raise ValueError("candidate registry is not valid JSON") from exc
        if not isinstance(raw, dict):
            raise ValueError("candidate registry root must be an object")
        return raw

    def _read_unlocked(self) -> dict[str, object]:
        payload = self._read_any_unlocked()
        if payload.get("format_version") != REGISTRY_FORMAT_VERSION:
            raise ValueError("candidate registry requires migration before use")
        self._validate_invariants(payload)
        return payload

    def _migrate_unlocked(
        self,
        raw: dict[str, object],
        baseline_hash: str,
    ) -> tuple[dict[str, object], bool]:
        version = raw.get("format_version")
        if version == REGISTRY_FORMAT_VERSION:
            return raw, False
        if version not in {1, 2}:
            raise ValueError(f"unsupported candidate registry format: {version!r}")

        migrated = self._new_payload(baseline_hash)
        migrated["migration"] = {
            "from_format_version": version,
            "migrated_utc": _utc_now(),
            "security_action": "cleared active/gate state; re-evaluation is required",
        }
        old_candidates = raw.get("candidates")
        if not isinstance(old_candidates, dict):
            old_candidates = {}
        if version == 1:
            migrated["legacy_quarantine"] = old_candidates
            return migrated, True

        candidates: dict[str, object] = {}
        for candidate_id, value in old_candidates.items():
            if not isinstance(value, dict):
                continue
            record = dict(value)
            record["status"] = CandidateStatus.CANDIDATE.value
            record["gate"] = None
            record["evidence_hash"] = None
            record["gate_config_hash"] = None
            record["rollback_reason"] = None
            candidates[str(candidate_id)] = record
        migrated["candidates"] = candidates
        return migrated, True

    def _write_unlocked(self, payload: dict[str, object]) -> None:
        self._validate_invariants(payload)
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ).encode("utf-8")
        temporary = self.root / f".registry.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            if os.name != "nt":
                directory_fd = os.open(self.root, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _validate_invariants(payload: Mapping[str, object]) -> None:
        if payload.get("format_version") != REGISTRY_FORMAT_VERSION:
            raise ValueError("candidate registry format invariant failed")
        candidates = payload.get("candidates")
        history = payload.get("activation_history")
        baseline_hash = payload.get("trusted_baseline_artifact_hash")
        if not isinstance(candidates, dict) or not isinstance(history, list):
            raise ValueError("candidate registry collections are malformed")
        if baseline_hash is not None and not is_sha256(baseline_hash):
            raise ValueError("candidate registry baseline hash is malformed")
        active_id = payload.get("active_id")
        active_records: list[str] = []
        for candidate_id, raw in candidates.items():
            if not isinstance(candidate_id, str) or not isinstance(raw, dict):
                raise ValueError("candidate registry record is malformed")
            if raw.get("candidate_id") != candidate_id:
                raise ValueError("candidate registry key and record ID differ")
            try:
                status = CandidateStatus(str(raw.get("status")))
            except ValueError as exc:
                raise ValueError("candidate registry status is malformed") from exc
            if status is CandidateStatus.ACTIVE:
                active_records.append(candidate_id)
            evidence_hash = raw.get("evidence_hash")
            gate_config_hash = raw.get("gate_config_hash")
            gate = raw.get("gate")
            if evidence_hash is not None and not is_sha256(evidence_hash):
                raise ValueError("candidate evidence hash is malformed")
            if gate_config_hash is not None and not is_sha256(gate_config_hash):
                raise ValueError("candidate gate config hash is malformed")
            if status in {CandidateStatus.APPROVED, CandidateStatus.ACTIVE, CandidateStatus.ROLLED_BACK}:
                if (
                    not isinstance(gate, dict)
                    or gate.get("passed") is not True
                    or not is_sha256(evidence_hash)
                    or not is_sha256(gate_config_hash)
                    or gate.get("evidence_hash") != evidence_hash
                    or gate.get("gate_config_hash") != gate_config_hash
                ):
                    raise ValueError("approved candidate lacks a valid gate binding")
            if status is CandidateStatus.REJECTED and (
                not isinstance(gate, dict) or gate.get("passed") is not False
            ):
                raise ValueError("rejected candidate lacks a failed gate decision")
        if active_id is None:
            if active_records:
                raise ValueError("ACTIVE candidate exists without active_id")
        elif (
            not isinstance(active_id, str)
            or active_id not in candidates
            or active_records != [active_id]
        ):
            raise ValueError("active_id and ACTIVE candidate are inconsistent")
        if not all(isinstance(candidate_id, str) for candidate_id in history):
            raise ValueError("candidate activation history is malformed")

    @staticmethod
    def _snapshot_files(directory: Path) -> dict[str, bytes]:
        root = directory.resolve()

        def paths() -> list[tuple[str, Path]]:
            result: list[tuple[str, Path]] = []
            for path in sorted(root.rglob("*"), key=lambda item: item.relative_to(root).as_posix()):
                is_junction = bool(getattr(path, "is_junction", lambda: False)())
                if path.is_symlink() or is_junction:
                    raise ValueError("candidate artifacts must not contain links or junctions")
                if path.is_file():
                    if not path.resolve().is_relative_to(root):
                        raise ValueError("candidate artifact path escapes its directory")
                    result.append((path.relative_to(root).as_posix(), path))
            return result

        selected = paths()
        if not selected:
            raise ValueError("candidate artifact directory is empty")
        snapshot: dict[str, bytes] = {}
        for relative, path in selected:
            before = path.stat(follow_symlinks=False)
            with path.open("rb") as stream:
                opened_before = os.fstat(stream.fileno())
                data = stream.read()
                opened_after = os.fstat(stream.fileno())
            after = path.stat(follow_symlinks=False)
            identities = (
                (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns),
                (opened_before.st_dev, opened_before.st_ino, opened_before.st_size, opened_before.st_mtime_ns),
                (opened_after.st_dev, opened_after.st_ino, opened_after.st_size, opened_after.st_mtime_ns),
                (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns),
            )
            if len(set(identities)) != 1 or len(data) != before.st_size:
                raise ValueError("candidate artifact changed while being read")
            snapshot[relative] = data
        if [relative for relative, _ in selected] != [relative for relative, _ in paths()]:
            raise ValueError("candidate artifact directory changed while being read")
        return snapshot

    @staticmethod
    def _state_hashes(state_bytes: bytes) -> tuple[str, str]:
        from sacf_rl.control_plane.state import FEATURE_NAMES, STATE_SCHEMA_VERSION, StateBuilder

        raw = strict_json_object(state_bytes, artifact="candidate state schema")
        if raw.get("version") != STATE_SCHEMA_VERSION or tuple(raw.get("features", ())) != FEATURE_NAMES:
            raise ValueError("candidate state schema version or feature order mismatch")
        try:
            builder = StateBuilder(
                raw["history_length"],  # type: ignore[arg-type]
                raw["mean"],  # type: ignore[arg-type]
                raw["std"],  # type: ignore[arg-type]
                fitted=bool(raw.get("fitted", True)),
                frozen=bool(raw.get("frozen", True)),
            )
        except (KeyError, TypeError) as exc:
            raise ValueError("candidate state schema is incomplete") from exc
        if not builder.is_frozen:
            raise ValueError("candidate state normalization must be frozen")
        if raw.get("schema_hash") != builder.schema_hash or raw.get("stats_hash") != builder.stats_hash:
            raise ValueError("candidate state schema or normalization hash mismatch")
        return builder.schema_hash, builder.stats_hash

    @classmethod
    def _validate_candidate_artifacts(
        cls,
        directory: Path,
        metadata: Mapping[str, object],
    ) -> _ArtifactBindings:
        snapshot = cls._snapshot_files(directory)
        required = {
            "offline_q_model.pt",
            "ood_detector.json",
            "split_manifest.json",
            "state_schema.json",
            "training_metadata.json",
            "model_freeze_manifest.json",
        }
        if not required.issubset(snapshot):
            raise ValueError("candidate is missing model, OOD, split, state, metadata, or freeze artifacts")

        persisted_metadata = strict_json_object(
            snapshot["training_metadata.json"],
            artifact="candidate training metadata",
        )
        if dict(metadata) != persisted_metadata:
            raise ValueError("registered metadata differs from training_metadata.json")

        model_bytes = snapshot["offline_q_model.pt"]
        candidate_model_hash = sha256_bytes(model_bytes)
        try:
            import torch

            model = torch.load(io.BytesIO(model_bytes), map_location="cpu", weights_only=True)
        except Exception as exc:
            raise ValueError("candidate model payload is unreadable") from exc
        if not isinstance(model, dict) or model.get("algorithm") != "masked_discrete_cql":
            raise ValueError("candidate model is not a supported conservative offline-Q artifact")

        from sacf_rl.control_plane.actions import ActionCodec
        from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH

        action_schema_hash = ActionCodec().schema_hash
        state_schema_hash, state_stats_hash = cls._state_hashes(snapshot["state_schema.json"])
        reward_schema_hash = DURATION_REWARD_SCHEMA_HASH
        derived = {
            "action_schema_hash": action_schema_hash,
            "state_schema_hash": state_schema_hash,
            "state_stats_hash": state_stats_hash,
            "reward_schema_hash": reward_schema_hash,
        }
        for name, value in derived.items():
            if model.get(name) != value or metadata.get(name) != value:
                raise ValueError(f"candidate {name} binding mismatch")
        if metadata.get("candidate_model_hash") != candidate_model_hash:
            raise ValueError("candidate model hash does not match training metadata")
        if metadata.get("algorithm") != "discrete_cql":
            raise ValueError("candidate training metadata algorithm mismatch")
        if metadata.get("state_builder_path") != "state_schema.json":
            raise ValueError("candidate state schema path is not canonical")
        if metadata.get("split_manifest_path") != "split_manifest.json":
            raise ValueError("candidate split manifest path is not canonical")

        split = strict_json_object(snapshot["split_manifest.json"], artifact="candidate split manifest")
        split_manifest_hash = canonical_split_manifest_hash(split)
        if (
            split.get("split_manifest_hash") != split_manifest_hash
            or metadata.get("split_manifest_hash") != split_manifest_hash
            or model.get("split_manifest_hash") != split_manifest_hash
        ):
            raise ValueError("candidate split manifest hash mismatch")
        for name, value in derived.items():
            if split.get(name) != value:
                raise ValueError(f"candidate split {name} binding mismatch")
        split_groups = validated_split_groups(split)

        trajectory_manifest_hash: str | None = None
        trajectory_manifest: Mapping[str, object] | None = None
        formal_lineage = metadata.get("formal_trajectory_export")
        if formal_lineage is True:
            if metadata.get("trajectory_manifest_path") != FORMAL_TRAJECTORY_MANIFEST_FILENAME:
                raise ValueError("candidate formal trajectory manifest path is not canonical")
            if FORMAL_TRAJECTORY_MANIFEST_FILENAME not in snapshot:
                raise ValueError("candidate formal trajectory manifest is missing")
            trajectory_manifest = strict_json_object(
                snapshot[FORMAL_TRAJECTORY_MANIFEST_FILENAME],
                artifact="candidate formal trajectory manifest",
            )
            try:
                trajectory_manifest = validate_formal_export_manifest(trajectory_manifest)
            except ValueError as exc:
                raise ValueError("candidate formal trajectory lineage is invalid") from exc
            trajectory_manifest_hash = str(trajectory_manifest["manifest_hash"])
            trajectory_bindings = trajectory_manifest.get("bindings")
            training_config = metadata.get("training_config")
            provenance = metadata.get("provenance")
            if (
                metadata.get("trajectory_manifest_hash") != trajectory_manifest_hash
                or metadata.get("dataset_sha256") != trajectory_manifest.get("dataset_sha256")
                or metadata.get("records") != trajectory_manifest.get("record_count")
                or trajectory_bindings != derived
                or split.get("formal_trajectory_export") is not True
                or split.get("trajectory_manifest_hash") != trajectory_manifest_hash
                or model.get("formal_trajectory_export") is not True
                or model.get("trajectory_manifest_hash") != trajectory_manifest_hash
                or not isinstance(training_config, dict)
                or training_config.get("formal_trajectory_export") is not True
                or training_config.get("trajectory_manifest_hash") != trajectory_manifest_hash
                or training_config.get("dataset_sha256") != trajectory_manifest.get("dataset_sha256")
                or not isinstance(provenance, dict)
                or provenance.get("config_hash") != canonical_json_hash(training_config)
            ):
                raise ValueError("candidate training artifacts differ from formal trajectory lineage")
        elif formal_lineage is False or formal_lineage is None:
            if (
                FORMAL_TRAJECTORY_MANIFEST_FILENAME in snapshot
                or metadata.get("trajectory_manifest_path") is not None
                or metadata.get("trajectory_manifest_hash") is not None
            ):
                raise ValueError("candidate compatibility training has unexpected formal lineage")
        else:
            raise ValueError("candidate formal trajectory export flag is malformed")

        expected_freeze_bindings = {**derived, "split_manifest_hash": split_manifest_hash}
        if trajectory_manifest_hash is not None:
            expected_freeze_bindings["trajectory_manifest_hash"] = trajectory_manifest_hash
        freeze = verify_model_freeze_manifest(directory)
        if (
            freeze.algorithm != "discrete_cql"
            or freeze.primary_artifact != "offline_q_model.pt"
            or freeze.primary_artifact_sha256 != candidate_model_hash
            or freeze.bindings != expected_freeze_bindings
            or metadata.get("provenance") != freeze.provenance
            or metadata.get("model_freeze_manifest_path") != "model_freeze_manifest.json"
        ):
            raise ValueError("candidate model freeze manifest binding mismatch")

        from sacf_rl.control_plane.risk import OODDetector

        ood_binding = metadata.get("ood_binding")
        expected_ood_binding = {
            "detector_hash": metadata.get("ood_detector_hash"),
            "split_manifest_hash": split_manifest_hash,
            "candidate_model_hash": candidate_model_hash,
            **derived,
        }
        if metadata.get("ood_detector_path") != "ood_detector.json" or ood_binding != expected_ood_binding:
            raise ValueError("candidate OOD metadata binding mismatch")
        detector = OODDetector.load(
            directory / "ood_detector.json",
            action_schema_hash=action_schema_hash,
            state_schema_hash=state_schema_hash,
            state_stats_hash=state_stats_hash,
            split_manifest_hash=split_manifest_hash,
            candidate_model_hash=candidate_model_hash,
            reward_schema_hash=reward_schema_hash,
            require_candidate_binding=True,
        )
        if metadata.get("ood_detector_hash") != detector.detector_hash:
            raise ValueError("candidate OOD detector content hash mismatch")

        entries = [
            {"path": path, "size": len(data), "sha256": sha256_bytes(data)}
            for path, data in sorted(snapshot.items())
        ]
        artifact_manifest_hash = sha256_bytes(canonical_json_bytes(entries))
        return _ArtifactBindings(
            candidate_model_hash=candidate_model_hash,
            split_manifest_hash=split_manifest_hash,
            artifact_manifest_hash=artifact_manifest_hash,
            action_schema_hash=action_schema_hash,
            state_schema_hash=state_schema_hash,
            state_stats_hash=state_stats_hash,
            reward_schema_hash=reward_schema_hash,
            split_groups=split_groups,
            trajectory_manifest_hash=trajectory_manifest_hash,
            trajectory_manifest=trajectory_manifest,
        )

    def allocate_directory(self) -> tuple[str, Path]:
        candidate_id = uuid.uuid4().hex
        path = self.root / "candidates" / candidate_id
        path.mkdir(parents=True, exist_ok=False)
        return candidate_id, path

    def register_candidate(
        self,
        candidate_id: str,
        model_dir: str | Path,
        *,
        action_schema_hash: str,
        state_schema_hash: str,
        state_stats_hash: str | None = None,
        reward_schema_hash: str | None = None,
        metadata: dict[str, object],
        parent_id: str | None = None,
    ) -> CandidateRecord:
        if not isinstance(candidate_id, str) or not candidate_id or "/" in candidate_id or "\\" in candidate_id:
            raise ValueError("candidate ID is invalid")
        resolved = Path(model_dir).resolve()
        expected_directory = (self.root / "candidates" / candidate_id).resolve()
        if not resolved.is_dir() or resolved != expected_directory:
            raise ValueError("candidate model_dir must be its allocated registry directory")
        with self._guard():
            payload = self._read_unlocked()
            candidates = payload["candidates"]
            if not isinstance(candidates, dict) or candidate_id in candidates:
                raise ValueError("candidate ID already exists or registry is malformed")
            bindings = self._validate_candidate_artifacts(resolved, metadata)
            supplied = {
                "action_schema_hash": action_schema_hash,
                "state_schema_hash": state_schema_hash,
                "state_stats_hash": state_stats_hash,
                "reward_schema_hash": reward_schema_hash,
            }
            derived = {
                "action_schema_hash": bindings.action_schema_hash,
                "state_schema_hash": bindings.state_schema_hash,
                "state_stats_hash": bindings.state_stats_hash,
                "reward_schema_hash": bindings.reward_schema_hash,
            }
            for name, expected in derived.items():
                value = supplied[name]
                if value is not None and value != expected:
                    raise ValueError(f"supplied {name} differs from candidate artifacts")
            if parent_id is not None and parent_id not in candidates:
                raise ValueError("candidate parent_id is not registered")
            record: dict[str, object] = {
                "candidate_id": candidate_id,
                "model_dir": resolved.relative_to(self.root).as_posix(),
                "status": CandidateStatus.CANDIDATE.value,
                "parent_id": parent_id,
                **derived,
                "candidate_model_hash": bindings.candidate_model_hash,
                "split_manifest_hash": bindings.split_manifest_hash,
                "artifact_manifest_hash": bindings.artifact_manifest_hash,
                "created_utc": _utc_now(),
                "metadata": dict(metadata),
                "gate": None,
                "evidence_hash": None,
                "gate_config_hash": None,
                "rollback_reason": None,
            }
            candidates[candidate_id] = record
            self._write_unlocked(payload)
            return self._record(record)

    @staticmethod
    def _record(raw: Mapping[str, object]) -> CandidateRecord:
        return CandidateRecord(
            candidate_id=str(raw["candidate_id"]),
            model_dir=str(raw["model_dir"]),
            status=CandidateStatus(str(raw["status"])),
            parent_id=None if raw.get("parent_id") is None else str(raw["parent_id"]),
            action_schema_hash=str(raw["action_schema_hash"]),
            state_schema_hash=str(raw["state_schema_hash"]),
            state_stats_hash=str(raw["state_stats_hash"]),
            reward_schema_hash=str(raw["reward_schema_hash"]),
            candidate_model_hash=str(raw["candidate_model_hash"]),
            split_manifest_hash=str(raw["split_manifest_hash"]),
            artifact_manifest_hash=str(raw["artifact_manifest_hash"]),
            created_utc=str(raw["created_utc"]),
            metadata=dict(raw.get("metadata") or {}),
            gate=None if raw.get("gate") is None else dict(raw["gate"]),  # type: ignore[arg-type]
            evidence_hash=None if raw.get("evidence_hash") is None else str(raw["evidence_hash"]),
            gate_config_hash=None if raw.get("gate_config_hash") is None else str(raw["gate_config_hash"]),
            rollback_reason=None if raw.get("rollback_reason") is None else str(raw["rollback_reason"]),
        )

    def get(self, candidate_id: str) -> CandidateRecord:
        with self._guard():
            candidates = self._read_unlocked()["candidates"]
            if not isinstance(candidates, dict) or candidate_id not in candidates:
                raise KeyError(candidate_id)
            return self._record(candidates[candidate_id])  # type: ignore[arg-type]

    def _validate_record_artifacts_unlocked(
        self,
        raw: Mapping[str, object],
    ) -> tuple[Path, _ArtifactBindings]:
        path = (self.root / str(raw["model_dir"])).resolve()
        if not path.is_dir() or not path.is_relative_to(self.root / "candidates"):
            raise ValueError("registered candidate model directory is missing or unsafe")
        metadata = raw.get("metadata")
        if not isinstance(metadata, dict):
            raise ValueError("registered candidate metadata is malformed")
        bindings = self._validate_candidate_artifacts(path, metadata)
        expected = {
            "candidate_model_hash": bindings.candidate_model_hash,
            "split_manifest_hash": bindings.split_manifest_hash,
            "artifact_manifest_hash": bindings.artifact_manifest_hash,
            "action_schema_hash": bindings.action_schema_hash,
            "state_schema_hash": bindings.state_schema_hash,
            "state_stats_hash": bindings.state_stats_hash,
            "reward_schema_hash": bindings.reward_schema_hash,
        }
        if any(raw.get(name) != value for name, value in expected.items()):
            raise ValueError("registered candidate artifacts changed after registration")
        return path, bindings

    def authorize_candidate_evaluation(
        self,
        candidate_id: str,
        *,
        execution_scope: str,
        domain_label: str,
        transport: str,
        explicit_authorization: bool = False,
    ) -> CandidateEvaluationAuthorization:
        """Authorize one inactive candidate only for controlled held-out evaluation."""

        if explicit_authorization is not True:
            raise PermissionError("candidate evaluation requires explicit_authorization=True")
        if execution_scope != CANDIDATE_EVALUATION_SCOPE:
            raise ValueError("candidate evaluation requires linux_three_namespace_netem")
        if domain_label != CANDIDATE_EVALUATION_DOMAIN:
            raise ValueError("candidate evaluation requires the held_out domain")
        if transport not in CANDIDATE_EVALUATION_TRANSPORTS:
            raise ValueError("candidate evaluation transport must be real TLS or QUIC")
        with self._guard():
            payload = self._read_unlocked()
            candidates = payload["candidates"]
            if not isinstance(candidates, dict) or candidate_id not in candidates:
                raise KeyError(candidate_id)
            raw = candidates[candidate_id]
            if not isinstance(raw, dict):
                raise ValueError("candidate registry record is malformed")
            if raw.get("status") not in {
                CandidateStatus.CANDIDATE.value,
                CandidateStatus.REJECTED.value,
            } or payload.get("active_id") == candidate_id:
                raise PermissionError("only an inactive candidate or rejected model may be evaluated")
            _, bindings = self._validate_record_artifacts_unlocked(raw)
            if bindings.trajectory_manifest_hash is None:
                raise PermissionError(
                    "candidate evaluation requires formal complete-matrix trajectory lineage"
                )
            if bindings.trajectory_manifest is None:
                raise PermissionError("candidate formal trajectory lineage is unavailable")
            try:
                validate_formal_export_source(bindings.trajectory_manifest)
            except ValueError as exc:
                raise PermissionError(
                    "candidate formal trajectory source evidence is unavailable or changed"
                ) from exc
            unsigned: dict[str, object] = {
                "candidate_id": candidate_id,
                "candidate_model_hash": bindings.candidate_model_hash,
                "artifact_manifest_hash": bindings.artifact_manifest_hash,
                "split_manifest_hash": bindings.split_manifest_hash,
                "reward_schema_hash": bindings.reward_schema_hash,
                "trajectory_manifest_hash": bindings.trajectory_manifest_hash,
                "policy_version": f"cql:{bindings.candidate_model_hash}",
                "execution_scope": execution_scope,
                "domain_label": domain_label,
                "transport": transport,
                "purpose": CANDIDATE_EVALUATION_PURPOSE,
                "issued_utc": _utc_now(),
            }
            authorization = CandidateEvaluationAuthorization(
                **unsigned,  # type: ignore[arg-type]
                authorization_hash=sha256_bytes(canonical_json_bytes(unsigned)),
            )
            authorization_path = self._candidate_evaluation_authorization_path(
                authorization.authorization_hash
            )
            if authorization_path.is_file():
                existing = self.load_candidate_evaluation_authorization(
                    authorization.authorization_hash
                )
                if existing != authorization:
                    raise ValueError("content-addressed evaluation authorization collision")
            else:
                atomic_write_json(authorization_path, authorization.to_dict())
            return authorization

    def _candidate_evaluation_authorization_path(self, authorization_hash: str) -> Path:
        if not is_sha256(authorization_hash):
            raise ValueError("candidate evaluation authorization hash is invalid")
        return self.root / "evaluation_authorizations" / f"{authorization_hash}.json"

    def load_candidate_evaluation_authorization(
        self,
        authorization_hash: str,
    ) -> CandidateEvaluationAuthorization:
        """Load a registry-owned capability in another evaluator process."""

        path = self._candidate_evaluation_authorization_path(authorization_hash)
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(
            self.root / "evaluation_authorizations"
        ):
            raise ValueError("registry-owned candidate evaluation authorization is missing or unsafe")
        raw = strict_json_object(path.read_bytes(), artifact="candidate evaluation authorization")
        authorization = CandidateEvaluationAuthorization.from_dict(raw)
        if authorization.authorization_hash != authorization_hash:
            raise ValueError("candidate evaluation authorization path and content differ")
        return authorization

    def candidate_evaluation_model_directory(
        self,
        authorization: CandidateEvaluationAuthorization | str,
        *,
        execution_scope: str,
        domain_label: str,
        transport: str,
    ) -> Path:
        """Resolve a candidate through the evaluation capability, never deployment."""

        if isinstance(authorization, str):
            authorization = self.load_candidate_evaluation_authorization(authorization)
        if not isinstance(authorization, CandidateEvaluationAuthorization):
            raise TypeError("candidate evaluation requires a typed or registry-owned authorization")
        # Reconstructing validates the authorization hash even if a caller used
        # object.__setattr__ or crossed a serialization boundary.
        authorization = CandidateEvaluationAuthorization.from_dict(authorization.to_dict())
        if (
            execution_scope != authorization.execution_scope
            or domain_label != authorization.domain_label
            or transport != authorization.transport
        ):
            raise PermissionError("candidate evaluation authorization does not match this run")
        with self._guard():
            payload = self._read_unlocked()
            candidates = payload["candidates"]
            raw = candidates.get(authorization.candidate_id) if isinstance(candidates, dict) else None
            if not isinstance(raw, dict):
                raise KeyError(authorization.candidate_id)
            if raw.get("status") not in {
                CandidateStatus.CANDIDATE.value,
                CandidateStatus.REJECTED.value,
            } or payload.get("active_id") == authorization.candidate_id:
                raise PermissionError("evaluation authorization cannot resolve an approved or active model")
            path, bindings = self._validate_record_artifacts_unlocked(raw)
            if bindings.trajectory_manifest_hash is None:
                raise PermissionError("candidate formal trajectory lineage is no longer valid")
            if bindings.trajectory_manifest is None:
                raise PermissionError("candidate formal trajectory lineage is unavailable")
            try:
                validate_formal_export_source(bindings.trajectory_manifest)
            except ValueError as exc:
                raise PermissionError(
                    "candidate formal trajectory source evidence is unavailable or changed"
                ) from exc
            current = {
                "candidate_model_hash": bindings.candidate_model_hash,
                "artifact_manifest_hash": bindings.artifact_manifest_hash,
                "split_manifest_hash": bindings.split_manifest_hash,
                "reward_schema_hash": bindings.reward_schema_hash,
                "trajectory_manifest_hash": bindings.trajectory_manifest_hash,
            }
            if any(getattr(authorization, name) != value for name, value in current.items()):
                raise ValueError("candidate artifacts differ from the evaluation authorization")
            return path

    def model_directory(self, candidate_id: str | None = None, *, require_active: bool = False) -> Path:
        """Resolve and revalidate a registry-contained candidate directory."""

        with self._guard():
            payload = self._read_unlocked()
            resolved_id = payload.get("active_id") if candidate_id is None else candidate_id
            if resolved_id is None:
                raise ValueError("candidate registry has no active candidate")
            candidates = payload["candidates"]
            if not isinstance(candidates, dict) or resolved_id not in candidates:
                raise KeyError(str(resolved_id))
            raw = candidates[resolved_id]
            if not isinstance(raw, dict):
                raise ValueError("candidate registry record is malformed")
            if require_active and (
                raw.get("status") != CandidateStatus.ACTIVE.value
                or payload.get("active_id") != resolved_id
            ):
                raise ValueError("candidate must be the active registry candidate before execution")
            path, _ = self._validate_record_artifacts_unlocked(raw)
            return path

    @property
    def active_id(self) -> str | None:
        with self._guard():
            value = self._read_unlocked().get("active_id")
            return None if value is None else str(value)

    @property
    def trusted_baseline_artifact_hash(self) -> str | None:
        with self._guard():
            value = self._read_unlocked().get("trusted_baseline_artifact_hash")
            return None if value is None else str(value)

    def _evidence_path(self, evidence_hash: str) -> Path:
        if not is_sha256(evidence_hash):
            raise ValueError("evidence hash must be a SHA-256 digest")
        return self.root / "evidence" / evidence_hash / "bundle.json"

    def _load_evidence_unlocked(self, evidence_hash: str) -> EvaluationBundle:
        path = self._evidence_path(evidence_hash)
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(self.root / "evidence"):
            raise ValueError("registry-owned evaluation evidence is missing or unsafe")
        data = path.read_bytes()
        bundle = EvaluationBundle.from_bytes(data)
        if data != bundle.canonical_bytes or sha256_bytes(data) != evidence_hash:
            raise ValueError("registry-owned evaluation evidence changed after import")
        return bundle

    def _store_evidence_unlocked(self, bundle: EvaluationBundle) -> EvidenceReference:
        evidence_hash = bundle.evidence_hash
        path = self._evidence_path(evidence_hash)
        if path.exists():
            existing = self._load_evidence_unlocked(evidence_hash)
            if existing.canonical_bytes != bundle.canonical_bytes:
                raise ValueError("content-addressed evidence collision")
        else:
            evidence_root = self.root / "evidence"
            evidence_root.mkdir(parents=True, exist_ok=True)
            staging = evidence_root / f".staging-{uuid.uuid4().hex}"
            staging.mkdir(parents=False, exist_ok=False)
            try:
                staged_file = staging / "bundle.json"
                with staged_file.open("xb") as stream:
                    stream.write(bundle.canonical_bytes)
                    stream.flush()
                    os.fsync(stream.fileno())
                target = path.parent
                os.replace(staging, target)
                if os.name != "nt":
                    path.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
                    directory_fd = os.open(evidence_root, os.O_RDONLY)
                    try:
                        os.fsync(directory_fd)
                    finally:
                        os.close(directory_fd)
            finally:
                staged_file = staging / "bundle.json"
                if staged_file.exists():
                    staged_file.unlink()
                if staging.exists():
                    staging.rmdir()
        return EvidenceReference(evidence_hash, f"evidence/{evidence_hash}/bundle.json")

    @staticmethod
    def _evidence_hash(value: str | EvidenceReference) -> str:
        if isinstance(value, EvidenceReference):
            return value.evidence_hash
        if not isinstance(value, str) or not is_sha256(value):
            raise TypeError("gate requires a registry-owned EvidenceReference or evidence hash")
        return value

    @staticmethod
    def _assert_bundle_bindings(
        candidate_id: str,
        raw: Mapping[str, object],
        bindings: _ArtifactBindings,
        baseline_hash: object,
        bundle: EvaluationBundle,
    ) -> None:
        if not is_sha256(baseline_hash):
            raise ValueError("registry has no pinned trusted baseline artifact")
        if bundle.candidate_id != candidate_id:
            raise ValueError("evaluation bundle candidate_id mismatch")
        if bundle.candidate_model_hash != bindings.candidate_model_hash:
            raise ValueError("evaluation bundle candidate model mismatch")
        if bundle.candidate_split_manifest_hash != bindings.split_manifest_hash:
            raise ValueError("evaluation bundle split manifest mismatch")
        if bundle.baseline_artifact_hash != baseline_hash:
            raise ValueError("evaluation bundle baseline artifact is not the pinned baseline")
        if raw.get("candidate_model_hash") != bindings.candidate_model_hash:
            raise ValueError("candidate registry model binding mismatch")
        bundle.assert_independent_holdout(bindings.split_groups)

    def import_evaluation_bundle(
        self,
        candidate_id: str,
        source: str | Path | EvaluationBundle,
    ) -> EvidenceReference:
        """Canonicalize and copy a joint bundle into registry-owned storage."""

        bundle = source if isinstance(source, EvaluationBundle) else EvaluationBundle.load(source)
        with self._guard():
            payload = self._read_unlocked()
            candidates = payload["candidates"]
            if not isinstance(candidates, dict) or candidate_id not in candidates:
                raise KeyError(candidate_id)
            raw = candidates[candidate_id]
            if not isinstance(raw, dict):
                raise ValueError("candidate registry record is malformed")
            if raw.get("status") not in {CandidateStatus.CANDIDATE.value, CandidateStatus.REJECTED.value}:
                raise ValueError("only candidate or rejected records may import new gate evidence")
            _, bindings = self._validate_record_artifacts_unlocked(raw)
            self._assert_bundle_bindings(
                candidate_id,
                raw,
                bindings,
                payload.get("trusted_baseline_artifact_hash"),
                bundle,
            )
            return self._store_evidence_unlocked(bundle)

    def record_gate(
        self,
        candidate_id: str,
        evidence: str | EvidenceReference,
    ) -> GateDecision:
        """Run the sole standard gate over one registry-owned evidence reference."""

        evidence_hash = self._evidence_hash(evidence)
        with self._guard():
            payload = self._read_unlocked()
            candidates = payload["candidates"]
            if not isinstance(candidates, dict) or candidate_id not in candidates:
                raise KeyError(candidate_id)
            raw = candidates[candidate_id]
            if not isinstance(raw, dict):
                raise ValueError("candidate registry record is malformed")
            if raw.get("status") not in {CandidateStatus.CANDIDATE.value, CandidateStatus.REJECTED.value}:
                raise ValueError("only candidate or rejected records may be evaluated")
            _, bindings = self._validate_record_artifacts_unlocked(raw)
            bundle = self._load_evidence_unlocked(evidence_hash)
            baseline_hash = payload.get("trusted_baseline_artifact_hash")
            self._assert_bundle_bindings(candidate_id, raw, bindings, baseline_hash, bundle)
            decision = self._gate.evaluate(
                bundle,
                evidence_hash=evidence_hash,
                expected_candidate_id=candidate_id,
                expected_candidate_model_hash=bindings.candidate_model_hash,
                expected_training_split_manifest_hash=bindings.split_manifest_hash,
                expected_baseline_artifact_hash=str(baseline_hash),
            )
            raw["gate"] = decision.to_dict()
            raw["evidence_hash"] = evidence_hash
            raw["gate_config_hash"] = decision.gate_config_hash
            raw["status"] = (
                CandidateStatus.APPROVED.value if decision.passed else CandidateStatus.REJECTED.value
            )
            raw["rollback_reason"] = None
            self._write_unlocked(payload)
            return decision

    def _validate_approved_unlocked(
        self,
        candidate_id: str,
        raw: Mapping[str, object],
        baseline_hash: object,
    ) -> None:
        if raw.get("status") != CandidateStatus.APPROVED.value:
            raise ValueError("candidate is not approved")
        gate = raw.get("gate")
        evidence_hash = raw.get("evidence_hash")
        if (
            not isinstance(gate, dict)
            or gate.get("passed") is not True
            or raw.get("gate_config_hash") != self._gate.config_hash
            or gate.get("gate_config_hash") != self._gate.config_hash
            or gate.get("evidence_hash") != evidence_hash
            or not is_sha256(evidence_hash)
        ):
            raise ValueError("candidate approval gate is missing, stale, or inconsistent")
        _, bindings = self._validate_record_artifacts_unlocked(raw)
        bundle = self._load_evidence_unlocked(str(evidence_hash))
        self._assert_bundle_bindings(candidate_id, raw, bindings, baseline_hash, bundle)

    def promote(self, candidate_id: str, *, manual_approval: bool = False) -> CandidateRecord:
        if manual_approval is not True:
            raise PermissionError("candidate promotion requires explicit manual_approval=True")
        with self._guard():
            payload = self._read_unlocked()
            candidates = payload["candidates"]
            if not isinstance(candidates, dict) or candidate_id not in candidates:
                raise KeyError(candidate_id)
            raw = candidates[candidate_id]
            if not isinstance(raw, dict):
                raise ValueError("candidate registry record is malformed")
            self._validate_approved_unlocked(
                candidate_id,
                raw,
                payload.get("trusted_baseline_artifact_hash"),
            )
            previous = payload.get("active_id")
            if previous is not None:
                previous_raw = candidates.get(previous)
                if not isinstance(previous_raw, dict) or previous_raw.get("status") != CandidateStatus.ACTIVE.value:
                    raise ValueError("registry active predecessor is inconsistent")
                previous_raw["status"] = CandidateStatus.APPROVED.value
            raw["status"] = CandidateStatus.ACTIVE.value
            payload["active_id"] = candidate_id
            history = payload["activation_history"]
            if not isinstance(history, list):
                raise ValueError("registry activation history is malformed")
            history.append(candidate_id)
            self._write_unlocked(payload)
            return self._record(raw)

    def rollback(
        self,
        reason: str,
        *,
        expected_active_id: str | None = None,
    ) -> str | None:
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("rollback reason must be non-empty")
        with self._guard():
            payload = self._read_unlocked()
            candidates = payload["candidates"]
            history = payload["activation_history"]
            active = payload.get("active_id")
            if expected_active_id is not None and active != expected_active_id:
                raise RuntimeError(
                    "active candidate changed before guarded rollback could commit"
                )
            if not isinstance(candidates, dict) or not isinstance(history, list) or active is None:
                return None
            active_raw = candidates.get(active)
            if not isinstance(active_raw, dict) or active_raw.get("status") != CandidateStatus.ACTIVE.value:
                raise ValueError("registry active candidate is inconsistent")
            active_raw["status"] = CandidateStatus.ROLLED_BACK.value
            active_raw["rollback_reason"] = reason.strip()
            previous: str | None = None
            for candidate_id in reversed(history):
                if candidate_id == active:
                    continue
                candidate = candidates.get(candidate_id)
                if not isinstance(candidate, dict) or candidate.get("status") != CandidateStatus.APPROVED.value:
                    continue
                try:
                    self._validate_approved_unlocked(
                        candidate_id,
                        candidate,
                        payload.get("trusted_baseline_artifact_hash"),
                    )
                except (OSError, ValueError):
                    continue
                previous = candidate_id
                break
            payload["active_id"] = previous
            if previous is not None:
                candidates[previous]["status"] = CandidateStatus.ACTIVE.value
                history.append(previous)
            self._write_unlocked(payload)
            return previous
