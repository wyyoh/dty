"""Schema-validated inference adapter for conservative offline-RL candidates."""

from __future__ import annotations

from collections import deque
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

from sacf_rl.common.hashing import sha256_bytes
from sacf_rl.common.provenance import verify_model_freeze_manifest
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.rl.behavior_cloning import MaskedBehaviorCloningNetwork


def _load_json_object(path: Path, artifact_name: str) -> dict[str, object]:
    if not path.is_file():
        raise ValueError(f"offline candidate {artifact_name} is missing")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"offline candidate {artifact_name} root must be an object")
    return raw


def _resolve_relative_artifact(directory: Path, value: object, artifact_name: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"offline candidate {artifact_name} path is invalid")
    relative = Path(value)
    if relative.is_absolute():
        raise ValueError(f"offline candidate {artifact_name} path must be relative")
    root = directory.resolve()
    resolved = (root / relative).resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError(f"offline candidate {artifact_name} path escapes or is missing")
    return resolved


def _split_manifest_hash(manifest: dict[str, object]) -> str:
    payload = dict(manifest)
    payload.pop("split_manifest_hash", None)
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value.lower())
    )


class OfflineQPolicy:
    """Maintain K snapshots and select the highest-valued legal action."""

    name = "OfflineCQLCandidate"

    @classmethod
    def from_candidate_evaluation(
        cls,
        registry: object,
        authorization: object,
        *,
        execution_scope: str,
        domain_label: str,
        transport: str,
        codec: ActionCodec,
        state_builder: StateBuilder | None = None,
    ) -> "OfflineQPolicy":
        """Load an inactive model only through the registry's evaluation capability."""

        from sacf_rl.online.registry import (
            CandidateEvaluationAuthorization,
            CandidateRegistry,
        )

        if not isinstance(registry, CandidateRegistry) or not isinstance(
            authorization, (CandidateEvaluationAuthorization, str)
        ):
            raise TypeError("candidate evaluation requires registry-owned authorization")
        resolved_authorization = (
            registry.load_candidate_evaluation_authorization(authorization)
            if isinstance(authorization, str)
            else authorization
        )
        directory = registry.candidate_evaluation_model_directory(
            resolved_authorization,
            execution_scope=execution_scope,
            domain_label=domain_label,
            transport=transport,
        )
        return cls(
            directory,
            codec,
            state_builder,
            expected_reward_schema_hash=resolved_authorization.reward_schema_hash,
            expected_candidate_model_hash=resolved_authorization.candidate_model_hash,
        )

    def __init__(
        self,
        model_path: str | Path,
        codec: ActionCodec,
        state_builder: StateBuilder | None = None,
        *,
        expected_reward_schema_hash: str | None = None,
        expected_candidate_model_hash: str | None = None,
    ) -> None:
        supplied = Path(model_path)
        directory = supplied if supplied.is_dir() else supplied.parent
        path = directory / "offline_q_model.pt" if supplied.is_dir() else supplied
        artifact_builder = StateBuilder.load(directory / "state_schema.json")
        if not artifact_builder.is_frozen:
            raise ValueError("offline candidate normalization statistics are not frozen")
        if state_builder is not None and (
            state_builder.schema_hash != artifact_builder.schema_hash
            or state_builder.stats_hash != artifact_builder.stats_hash
        ):
            raise ValueError("offline candidate runtime normalization mismatch")
        resolved_builder = artifact_builder if state_builder is None else state_builder.clone(frozen=True)
        model_bytes = path.read_bytes()
        candidate_model_hash = sha256_bytes(model_bytes)
        if (
            expected_candidate_model_hash is not None
            and candidate_model_hash != expected_candidate_model_hash
        ):
            raise ValueError("offline candidate does not match the expected registry model hash")
        payload = torch.load(io.BytesIO(model_bytes), map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            raise ValueError("offline candidate model payload must be an object")
        if payload.get("algorithm") != "masked_discrete_cql":
            raise ValueError("candidate is not a supported conservative offline-RL model")
        if payload["action_schema_hash"] != codec.schema_hash:
            raise ValueError("offline model action schema mismatch")
        if payload["state_schema_hash"] != resolved_builder.schema_hash:
            raise ValueError("offline model state schema mismatch")
        if payload.get("state_stats_hash") != resolved_builder.stats_hash:
            raise ValueError("offline model normalization statistics mismatch")
        if expected_reward_schema_hash is not None and payload.get("reward_schema_hash") != expected_reward_schema_hash:
            raise ValueError("offline model reward schema mismatch")
        if payload["observation_size"] != resolved_builder.observation_size or payload["action_count"] != len(codec):
            raise ValueError("offline model tensor shape mismatch")
        self.codec = codec
        self.state_builder = resolved_builder
        self.reward_schema_hash = str(payload["reward_schema_hash"])
        self.candidate_model_hash = candidate_model_hash
        self.candidate_hash = candidate_model_hash
        self.policy_version = f"cql:{self.candidate_hash}"
        metadata_path = directory / "training_metadata.json"
        metadata = _load_json_object(metadata_path, "training metadata")
        split_manifest_hash = payload.get("split_manifest_hash")
        if not _is_sha256(split_manifest_hash) or not _is_sha256(payload.get("reward_schema_hash")):
            raise ValueError("offline candidate model binding hash is invalid")
        expected_metadata = {
            "algorithm": "discrete_cql",
            "candidate_model_hash": self.candidate_model_hash,
            "policy_version": self.policy_version,
            "split_manifest_hash": split_manifest_hash,
            "action_schema_hash": codec.schema_hash,
            "state_schema_hash": resolved_builder.schema_hash,
            "state_stats_hash": resolved_builder.stats_hash,
            "reward_schema_hash": self.reward_schema_hash,
        }
        if any(metadata.get(key) != value for key, value in expected_metadata.items()):
            raise ValueError("offline candidate training metadata binding mismatch")
        if metadata.get("state_builder_path") != "state_schema.json":
            raise ValueError("offline candidate StateBuilder path mismatch")

        split_manifest_path = _resolve_relative_artifact(
            directory,
            metadata.get("split_manifest_path"),
            "split manifest",
        )
        split_manifest = _load_json_object(split_manifest_path, "split manifest")
        computed_split_hash = _split_manifest_hash(split_manifest)
        if (
            split_manifest.get("split_manifest_hash") != computed_split_hash
            or computed_split_hash != split_manifest_hash
            or any(
                split_manifest.get(key) != expected_metadata[key]
                for key in (
                    "action_schema_hash",
                    "state_schema_hash",
                    "state_stats_hash",
                    "reward_schema_hash",
                )
            )
        ):
            raise ValueError("offline candidate split manifest binding mismatch")

        ood_detector_path = _resolve_relative_artifact(
            directory,
            metadata.get("ood_detector_path"),
            "OOD detector",
        )
        ood_binding = metadata.get("ood_binding")
        expected_ood_binding = {
            "detector_hash": metadata.get("ood_detector_hash"),
            "action_schema_hash": codec.schema_hash,
            "split_manifest_hash": split_manifest_hash,
            "candidate_model_hash": self.candidate_model_hash,
            "state_schema_hash": resolved_builder.schema_hash,
            "state_stats_hash": resolved_builder.stats_hash,
            "reward_schema_hash": self.reward_schema_hash,
        }
        if ood_binding != expected_ood_binding:
            raise ValueError("offline candidate OOD metadata binding mismatch")
        ood_detector = OODDetector.load(
            ood_detector_path,
            action_schema_hash=codec.schema_hash,
            state_schema_hash=resolved_builder.schema_hash,
            state_stats_hash=resolved_builder.stats_hash,
            split_manifest_hash=str(split_manifest_hash),
            candidate_model_hash=self.candidate_model_hash,
            reward_schema_hash=self.reward_schema_hash,
            require_candidate_binding=True,
        )
        if metadata.get("ood_detector_hash") != ood_detector.detector_hash:
            raise ValueError("offline candidate OOD detector hash mismatch")
        freeze = verify_model_freeze_manifest(directory)
        expected_freeze_bindings = {
            "action_schema_hash": codec.schema_hash,
            "state_schema_hash": resolved_builder.schema_hash,
            "state_stats_hash": resolved_builder.stats_hash,
            "reward_schema_hash": self.reward_schema_hash,
            "split_manifest_hash": str(split_manifest_hash),
        }
        trajectory_manifest_hash = metadata.get("trajectory_manifest_hash")
        if trajectory_manifest_hash is not None:
            expected_freeze_bindings["trajectory_manifest_hash"] = str(
                trajectory_manifest_hash
            )
        if (
            freeze.algorithm != "discrete_cql"
            or freeze.primary_artifact != path.name
            or freeze.primary_artifact_sha256 != candidate_model_hash
            or freeze.bindings != expected_freeze_bindings
            or metadata.get("provenance") != freeze.provenance
        ):
            raise ValueError("offline candidate freeze manifest binding mismatch")
        self.training_metadata = metadata
        self.split_manifest_path = split_manifest_path
        self.split_manifest_hash = computed_split_hash
        self.ood_detector_path = ood_detector_path
        self.ood_detector_hash = ood_detector.detector_hash
        self.ood_detector = ood_detector
        self.network = MaskedBehaviorCloningNetwork(payload["observation_size"], payload["action_count"])
        self.network.load_state_dict(payload["state_dict"])
        self.network.eval()
        self._history: deque[TelemetrySnapshot] = deque(maxlen=resolved_builder.history_length)

    def reset(self) -> None:
        self._history.clear()

    def decide(self, snapshot: TelemetrySnapshot, action_mask: np.ndarray, codec: ActionCodec) -> int:
        if codec.schema_hash != self.codec.schema_hash:
            raise ValueError("runtime codec differs from offline model")
        mask = np.asarray(action_mask, dtype=np.bool_)
        if mask.shape != (len(codec),) or not np.any(mask):
            raise ValueError("invalid offline action mask")
        self._history.append(snapshot)
        observation = self.state_builder.build(list(self._history))
        return self.select(observation, mask)

    def select(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        """Select from an already-built runtime state used by PolicyRunner."""

        value = np.asarray(observation, dtype=np.float32)
        mask = np.asarray(action_mask, dtype=np.bool_)
        if value.shape != (self.state_builder.observation_size,):
            raise ValueError("offline candidate observation shape mismatch")
        if mask.shape != (len(self.codec),) or not np.any(mask):
            raise ValueError("invalid offline action mask")
        with torch.no_grad():
            logits = self.network(
                torch.from_numpy(value).unsqueeze(0),
                torch.from_numpy(mask).unsqueeze(0),
            )
            action = int(logits.argmax(dim=1).item())
        if not mask[action]:
            raise RuntimeError("offline Q network emitted an illegal action after masking")
        return action


# Existing callers can keep the old import while metadata and runtime behavior
# remain explicit about the conservative offline-RL algorithm.
ShadowModelPolicy = OfflineQPolicy
