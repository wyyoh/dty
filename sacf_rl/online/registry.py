"""Atomic local candidate registry with manual promotion and rollback history."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import json
import os
from pathlib import Path
import threading
import uuid

from sacf_rl.online.gate import GateDecision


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
    created_utc: str
    metadata: dict[str, object]
    gate: dict[str, object] | None
    rollback_reason: str | None


class CandidateRegistry:
    """Keep model paths relative to the artifact root and mutate atomically."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "registry.json"
        self._lock = threading.RLock()
        if not self.path.exists():
            self._write({"format_version": 1, "active_id": None, "activation_history": [], "candidates": {}})

    def _read(self) -> dict[str, object]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _write(self, payload: dict[str, object]) -> None:
        temporary = self.path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        os.replace(temporary, self.path)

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
        metadata: dict[str, object],
        parent_id: str | None = None,
    ) -> CandidateRecord:
        resolved = Path(model_dir).resolve()
        if not resolved.is_dir() or not resolved.is_relative_to(self.root):
            raise ValueError("candidate model_dir must exist inside registry root")
        with self._lock:
            payload = self._read()
            candidates = payload["candidates"]
            if not isinstance(candidates, dict) or candidate_id in candidates:
                raise ValueError("candidate ID already exists or registry is malformed")
            record = {
                "candidate_id": candidate_id,
                "model_dir": resolved.relative_to(self.root).as_posix(),
                "status": CandidateStatus.CANDIDATE.value,
                "parent_id": parent_id,
                "action_schema_hash": action_schema_hash,
                "state_schema_hash": state_schema_hash,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "metadata": metadata,
                "gate": None,
                "rollback_reason": None,
            }
            candidates[candidate_id] = record
            self._write(payload)
            return self._record(record)

    @staticmethod
    def _record(raw: dict[str, object]) -> CandidateRecord:
        return CandidateRecord(
            candidate_id=str(raw["candidate_id"]),
            model_dir=str(raw["model_dir"]),
            status=CandidateStatus(str(raw["status"])),
            parent_id=None if raw.get("parent_id") is None else str(raw["parent_id"]),
            action_schema_hash=str(raw["action_schema_hash"]),
            state_schema_hash=str(raw["state_schema_hash"]),
            created_utc=str(raw["created_utc"]),
            metadata=dict(raw.get("metadata") or {}),
            gate=None if raw.get("gate") is None else dict(raw["gate"]),  # type: ignore[arg-type]
            rollback_reason=None if raw.get("rollback_reason") is None else str(raw["rollback_reason"]),
        )

    def get(self, candidate_id: str) -> CandidateRecord:
        with self._lock:
            raw = self._read()["candidates"]
            if not isinstance(raw, dict) or candidate_id not in raw:
                raise KeyError(candidate_id)
            return self._record(raw[candidate_id])  # type: ignore[arg-type]

    @property
    def active_id(self) -> str | None:
        with self._lock:
            value = self._read().get("active_id")
            return None if value is None else str(value)

    def record_gate(self, candidate_id: str, decision: GateDecision) -> CandidateRecord:
        with self._lock:
            payload = self._read()
            candidates = payload["candidates"]
            if not isinstance(candidates, dict) or candidate_id not in candidates:
                raise KeyError(candidate_id)
            record = candidates[candidate_id]
            record["gate"] = decision.to_dict()
            record["status"] = CandidateStatus.APPROVED.value if decision.passed else CandidateStatus.REJECTED.value
            self._write(payload)
            return self._record(record)

    def promote(self, candidate_id: str, *, manual_approval: bool = False) -> CandidateRecord:
        if not manual_approval:
            raise PermissionError("candidate promotion requires explicit manual_approval=True")
        with self._lock:
            payload = self._read()
            candidates = payload["candidates"]
            if not isinstance(candidates, dict) or candidate_id not in candidates:
                raise KeyError(candidate_id)
            record = candidates[candidate_id]
            if record["status"] != CandidateStatus.APPROVED.value:
                raise ValueError("only gate-approved candidates can be promoted")
            previous = payload.get("active_id")
            if previous is not None and previous in candidates:
                candidates[previous]["status"] = CandidateStatus.APPROVED.value
            record["status"] = CandidateStatus.ACTIVE.value
            payload["active_id"] = candidate_id
            history = payload["activation_history"]
            if not isinstance(history, list):
                raise ValueError("registry activation history is malformed")
            history.append(candidate_id)
            self._write(payload)
            return self._record(record)

    def rollback(self, reason: str) -> str | None:
        if not reason:
            raise ValueError("rollback reason must be non-empty")
        with self._lock:
            payload = self._read()
            candidates = payload["candidates"]
            history = payload["activation_history"]
            active = payload.get("active_id")
            if not isinstance(candidates, dict) or not isinstance(history, list) or active is None:
                return None
            candidates[active]["status"] = CandidateStatus.ROLLED_BACK.value
            candidates[active]["rollback_reason"] = reason
            previous: str | None = None
            for candidate_id in reversed(history[:-1]):
                if candidate_id in candidates and candidates[candidate_id]["status"] in {
                    CandidateStatus.APPROVED.value,
                    CandidateStatus.ACTIVE.value,
                }:
                    previous = candidate_id
                    break
            payload["active_id"] = previous
            if previous is not None:
                candidates[previous]["status"] = CandidateStatus.ACTIVE.value
                history.append(previous)
            self._write(payload)
            return previous

