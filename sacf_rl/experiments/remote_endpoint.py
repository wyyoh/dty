"""One-shot TLS/QUIC endpoints for Linux namespace/netem experiments."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import queue
import re
import secrets
import socket
import ssl
import threading
import time
from typing import Any, Sequence

import numpy as np

from sacf_rl.common.config import load_project_config
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.data_plane.models import TransportSecurityProfile
from sacf_rl.experiments.protocol_session import receive_file_async, receive_file_sync, send_file_async, send_file_sync
from sacf_rl.experiments.real_policy import (
    REAL_LEARNING_TELEMETRY_SEMANTICS,
    RealPolicySessionBuilder,
)
from sacf_rl.experiments.telemetry_adapters import (
    PINNED_AIOQUIC_VERSION,
    quic_read_only_snapshot,
    require_pinned_aioquic,
    tcp_info_snapshot,
)
from sacf_rl.experiments.tls_transfer import _client_context, _server_context
from sacf_rl.online.buffer import TrajectoryBuffer
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence


_SHA256_HEX = re.compile(r"^[0-9a-f]{64}$")
_SCENARIO_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,160}$")
_HASH_DOMAIN = re.compile(r"^[A-Za-z0-9_.:-]{1,96}$")
_SCENARIO_REFERENCE_FIELDS = (
    "scenario_id",
    "condition_hash",
    "condition_hash_domain",
    "netem_schedule_hash",
    "netem_schedule_hash_domain",
    "domain_label",
    "comparison_seed",
)


def _read_key_argument(args: argparse.Namespace) -> bytes:
    path = getattr(args, "key_file", None)
    descriptor = getattr(args, "key_fd", None)
    if (path is None) == (descriptor is None):
        raise ValueError("exactly one of key_file or key_fd is required")
    key = os.pread(int(descriptor), 32, 0) if descriptor is not None else Path(path).read_bytes()
    if len(key) != 32:
        raise ValueError("key source must contain exactly 32 raw bytes")
    return key


def _scenario_payload(args: argparse.Namespace) -> dict[str, object]:
    values = {field: getattr(args, field, None) for field in _SCENARIO_REFERENCE_FIELDS}
    if any(value is None for value in values.values()):
        raise ValueError("complete scenario evidence is required for a remote endpoint")
    scenario_id = str(values["scenario_id"])
    condition_hash = str(values["condition_hash"]).lower()
    schedule_hash = str(values["netem_schedule_hash"]).lower()
    condition_domain = str(values["condition_hash_domain"])
    schedule_domain = str(values["netem_schedule_hash_domain"])
    domain_label = str(values["domain_label"])
    comparison_seed = values["comparison_seed"]
    if not _SCENARIO_ID.fullmatch(scenario_id):
        raise ValueError("scenario_id contains unsupported characters or length")
    if not _SHA256_HEX.fullmatch(condition_hash) or not _SHA256_HEX.fullmatch(schedule_hash):
        raise ValueError("condition and netem schedule hashes must be SHA-256 hex digests")
    if not _HASH_DOMAIN.fullmatch(condition_domain) or not _HASH_DOMAIN.fullmatch(schedule_domain):
        raise ValueError("scenario hash domains contain unsupported characters or length")
    if not domain_label or len(domain_label) > 96:
        raise ValueError("scenario domain_label must be a non-empty short string")
    if (
        not isinstance(comparison_seed, int)
        or isinstance(comparison_seed, bool)
        or not 1 <= comparison_seed <= 2_147_483_647
    ):
        raise ValueError("scenario comparison_seed must be in 1..2147483647")
    return {
        "scenario_id": scenario_id,
        "condition_hash": condition_hash,
        "condition_hash_domain": condition_domain,
        "netem_schedule_hash": schedule_hash,
        "netem_schedule_hash_domain": schedule_domain,
        "domain_label": domain_label,
        "comparison_seed": comparison_seed,
    }


def _candidate_evaluation_authorization_hash(args: argparse.Namespace) -> str | None:
    value = getattr(args, "candidate_evaluation_authorization_hash", None)
    if value is None:
        return None
    normalized = str(value).lower()
    if not _SHA256_HEX.fullmatch(normalized):
        raise ValueError("candidate evaluation authorization hash must be SHA-256 hex")
    return normalized


def _candidate_evaluation_request(
    args: argparse.Namespace,
    *,
    transport: str,
) -> tuple[bool, str | None, str]:
    """Validate the endpoint's explicit, evaluation-only candidate request."""

    mode = bool(getattr(args, "candidate_evaluation", False))
    authorization_hash = _candidate_evaluation_authorization_hash(args)
    registry_transport = {
        "tcp_tls13": "tls",
        "quic_v1_tls13": "quic",
    }.get(transport)
    if registry_transport is None:
        raise ValueError(f"unsupported candidate evaluation transport: {transport}")
    if authorization_hash is not None and not mode:
        raise PermissionError(
            "candidate evaluation authorization requires explicit --candidate-evaluation mode"
        )
    if not mode:
        return False, None, registry_transport
    if authorization_hash is None:
        raise PermissionError(
            "--candidate-evaluation requires --candidate-evaluation-authorization-hash"
        )
    if getattr(args, "execution_scope", None) != "linux_three_namespace_netem":
        raise PermissionError(
            "candidate evaluation requires execution_scope=linux_three_namespace_netem"
        )
    scenario = _scenario_payload(args)
    if scenario["domain_label"] != "held_out":
        raise PermissionError("candidate evaluation requires domain_label=held_out")
    if getattr(args, "candidate_registry_root", None) is None or getattr(
        args, "candidate_id", None
    ) is None:
        raise PermissionError(
            "candidate evaluation requires --candidate-registry-root and --candidate-id"
        )
    if getattr(args, "method", None) not in {"OfflineQ", "Shadow", "Guarded"}:
        raise PermissionError(
            "candidate evaluation is restricted to registry-backed OfflineQ, Shadow, or Guarded"
        )
    if bool(getattr(args, "auto_rollback_active_candidate", False)):
        raise PermissionError("candidate evaluation cannot enable deployment rollback")
    return True, authorization_hash, registry_transport


def _write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _write_result(path: Path, payload: dict[str, object]) -> None:
    _write_json_atomic(path, payload)


def _write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _export_trajectory_atomic(session: RealPolicySessionBuilder, path: Path) -> int:
    records = () if session.trajectory_buffer is None else session.trajectory_buffer.snapshot()
    _write_text_atomic(path, _serialize_trajectory(records))
    return len(records)


def _serialize_trajectory(records: Sequence[Any]) -> str:
    return "".join(
        json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":")) + "\n"
        for record in records
    )


def _write_qlog_atomic(path: Path, logger: Any) -> None:
    payload = logger.to_dict()
    if not isinstance(payload, dict):
        raise TypeError("aioquic qlog root must be an object")
    _write_json_atomic(path, payload)


class _CheckpointWriter:
    """Persist immutable block snapshots off the measured transfer path."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.persistence_s = 0.0
        self.enqueue_s = 0.0
        self.completed_writes = 0
        self._error: BaseException | None = None
        self._closed = False
        self._queue: queue.Queue[tuple[dict[str, object], str, dict[str, object] | None, dict[str, object]] | None] = queue.Queue(maxsize=4)
        self._thread = threading.Thread(
            target=self._worker,
            name=f"sacf-checkpoint-{os.getpid()}",
            daemon=True,
        )
        self._thread.start()

    def _worker(self) -> None:
        while True:
            task = self._queue.get()
            try:
                if task is None:
                    return
                if self._error is not None:
                    continue
                block_payload, trajectory_text, qlog_payload, partial_payload = task
                started = time.perf_counter()
                block_id = int(block_payload["block_id"])
                checkpoint_dir = Path(self.args.result_json).parent / "block_checkpoints"
                _write_json_atomic(
                    checkpoint_dir / f"block-{block_id:08d}.json",
                    block_payload,
                )
                _write_text_atomic(self.args.trajectory_jsonl, trajectory_text)
                if qlog_payload is not None:
                    _write_json_atomic(self.args.qlog, qlog_payload)
                # The consolidated partial result is the commit marker and is
                # replaced only after its component artifacts are durable.
                _write_result(self.args.result_json, partial_payload)
                self.persistence_s += time.perf_counter() - started
                self.completed_writes += 1
            except BaseException as exc:  # surfaced synchronously by flush/close
                if self._error is None:
                    self._error = exc
            finally:
                self._queue.task_done()

    def submit(
        self,
        *,
        block_payload: dict[str, object],
        trajectory_text: str,
        qlog_payload: dict[str, object] | None,
        partial_payload: dict[str, object],
    ) -> None:
        if self._closed:
            raise RuntimeError("checkpoint writer is closed")
        if self._error is not None:
            raise RuntimeError("checkpoint persistence failed") from self._error
        started = time.perf_counter()
        while True:
            try:
                self._queue.put(
                    (block_payload, trajectory_text, qlog_payload, partial_payload),
                    timeout=0.1,
                )
                break
            except queue.Full:
                if self._error is not None:
                    raise RuntimeError("checkpoint persistence failed") from self._error
        self.enqueue_s += time.perf_counter() - started

    def flush(self) -> None:
        self._queue.join()
        if self._error is not None:
            raise RuntimeError("checkpoint persistence failed") from self._error

    def close(self) -> None:
        if self._closed:
            self.flush()
            return
        self.flush()
        self._closed = True
        self._queue.put(None)
        self._thread.join(timeout=30)
        if self._thread.is_alive():
            raise TimeoutError("checkpoint writer did not terminate")


def _block_record_payload(record: Any) -> dict[str, object]:
    return {
        "block_id": record.block_id,
        "config": asdict(record.config),
        "started_monotonic_ns": record.started_monotonic_ns,
        "completed_monotonic_ns": record.completed_monotonic_ns,
        "duration_s": record.duration_s,
        "bytes_framed": record.bytes_framed,
        "receipt": {
            "version": record.receipt.version,
            "accepted": record.receipt.accepted,
            "file_id": record.receipt.file_id,
            "block_id": record.receipt.block_id,
            "config_version": record.receipt.config_version,
            "plain_bytes": record.receipt.plain_bytes,
            "processing_ns": record.receipt.processing_ns,
            "block_sha256": record.receipt.block_sha256,
            "reason": record.receipt.reason,
        },
        "transport_metrics": dict(record.transport_metrics),
    }


def _tls_runtime_evidence(evidence: TransportSecurityEvidence) -> dict[str, object]:
    return {
        "implementation": "python_ssl",
        "openssl_version": ssl.OPENSSL_VERSION,
        "negotiated_protocol": evidence.negotiated_protocol,
    }


def _quic_runtime_evidence(protocol: object) -> dict[str, object]:
    from aioquic.quic.packet import QuicProtocolVersion

    installed = require_pinned_aioquic()
    quic = getattr(protocol, "_quic", None)
    negotiated = getattr(quic, "_version", None)
    if negotiated != QuicProtocolVersion.VERSION_1:
        raise RuntimeError(f"QUIC v1 pin violated by negotiated version {negotiated!r}")
    configuration = getattr(quic, "configuration", None)
    supported = [int(value) for value in getattr(configuration, "supported_versions", ())]
    if supported != [int(QuicProtocolVersion.VERSION_1)]:
        raise RuntimeError(f"QUIC supported-version set is not v1-only: {supported!r}")
    return {
        "implementation": "aioquic",
        "aioquic_version": installed,
        "pinned_aioquic_version": PINNED_AIOQUIC_VERSION,
        "version_pin_enforced": True,
        "configured_supported_versions": supported,
        "negotiated_version": int(negotiated),
        "negotiated_version_hex": f"0x{int(negotiated):08x}",
        "negotiated_version_name": "VERSION_1",
        "negotiated_protocol": "QUICv1/TLS1.3",
    }


def _failure_envelope(
    args: argparse.Namespace,
    exc: BaseException,
    *,
    role: str,
    transport: str,
    scenario: dict[str, object] | None = None,
    additions: dict[str, object] | None = None,
) -> None:
    path = Path(args.result_json)
    existing: dict[str, object] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except (OSError, json.JSONDecodeError):
            existing = {}
    if scenario is None:
        try:
            scenario = _scenario_payload(args)
        except (AttributeError, TypeError, ValueError):
            scenario = None
    existing.update({
        "evidence_schema_version": 2,
        "status": "failed",
        "partial": bool(existing.get("completed_blocks", 0)),
        "recoverable_evidence": True,
        "endpoint_role": role,
        "transport": transport,
        "failure": {
            "exception_type": type(exc).__name__,
            "message": str(exc),
            "failed_monotonic_ns": time.perf_counter_ns(),
            "failed_wall_time_ns": time.time_ns(),
        },
    })
    if scenario is not None:
        existing["scenario"] = scenario
    execution_scope = getattr(args, "execution_scope", None)
    if execution_scope is not None:
        existing["execution_scope"] = execution_scope
    qlog = getattr(args, "qlog", None)
    if qlog is not None and Path(qlog).is_file():
        existing["qlog_path"] = str(qlog)
    try:
        authorization_hash = _candidate_evaluation_authorization_hash(args)
    except ValueError:
        authorization_hash = None
    if authorization_hash is not None:
        existing["candidate_evaluation_authorization_hash"] = authorization_hash
    existing["candidate_evaluation"] = bool(
        getattr(args, "candidate_evaluation", False)
    )
    if additions:
        existing.update(additions)
    _write_result(path, existing)


def _signal_server_ready(args: argparse.Namespace) -> None:
    path = getattr(args, "server_ready_file", None)
    if path is not None:
        _write_json_atomic(
            path,
            {
                "server_ready_monotonic_ns": time.perf_counter_ns(),
                "server_ready_wall_time_ns": time.time_ns(),
            },
        )


def _security_evidence_payload(
    evidence: TransportSecurityEvidence,
    transport_runtime: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "profile": evidence.profile.value,
        "capabilities": evidence.capabilities.to_dict(),
        "negotiated_protocol": evidence.negotiated_protocol,
        "cipher_suite": evidence.cipher_suite,
        "peer_identity_verified": evidence.peer_identity_verified,
        "forward_secrecy_verified": evidence.forward_secrecy_verified,
        "evidence_source": evidence.evidence_source,
        "endpoint_role": evidence.endpoint_role,
        "test_only": evidence.test_only,
    }
    if transport_runtime is not None:
        payload["transport_runtime"] = dict(transport_runtime)
        if transport_runtime.get("negotiated_version") is not None:
            payload["negotiated_quic_version"] = transport_runtime["negotiated_version"]
            payload["negotiated_quic_version_name"] = transport_runtime.get(
                "negotiated_version_name"
            )
    return payload


def _load_client_models(
    *,
    method: str,
    ppo_model_dir: Path | None,
    bc_model_path: Path | None,
    candidate_registry_root: Path | None,
    candidate_id: str | None,
    ood_detector_path: Path | None,
    candidate_evaluation: bool = False,
    candidate_evaluation_authorization_hash: str | None = None,
    execution_scope: str | None = None,
    domain_label: str | None = None,
    registry_transport: str | None = None,
) -> tuple[object | None, object | None, object | None, StateBuilder, OODDetector | None]:
    if (candidate_registry_root is None) != (candidate_id is None):
        raise ValueError(
            "--candidate-registry-root and --candidate-id must be supplied together"
        )
    if candidate_evaluation_authorization_hash is not None and not candidate_evaluation:
        raise PermissionError(
            "candidate evaluation authorization cannot be used outside explicit evaluation mode"
        )
    if candidate_evaluation:
        if candidate_evaluation_authorization_hash is None:
            raise PermissionError("candidate evaluation authorization hash is required")
        if not _SHA256_HEX.fullmatch(candidate_evaluation_authorization_hash):
            raise ValueError("candidate evaluation authorization hash must be SHA-256 hex")
        if execution_scope != "linux_three_namespace_netem" or domain_label != "held_out":
            raise PermissionError(
                "candidate evaluation requires the held-out Linux three-namespace scope"
            )
        if registry_transport not in {"tls", "quic"}:
            raise PermissionError("candidate evaluation requires real TLS or QUIC transport")
        if candidate_registry_root is None or candidate_id is None:
            raise PermissionError("candidate evaluation requires a registry-owned candidate")
        if method not in {"OfflineQ", "Shadow", "Guarded"}:
            raise PermissionError("candidate evaluation requires a registry-backed method")

    ppo_model = None
    bc_model = None
    cql_policy = None
    state_builder = StateBuilder().freeze()
    if ppo_model_dir is not None:
        from sacf_rl.rl.training import load_maskable_ppo

        ppo_model, _metadata = load_maskable_ppo(ppo_model_dir)
        state_builder = ppo_model._sacf_state_builder.clone(frozen=True)  # type: ignore[attr-defined]
    if candidate_registry_root is not None:
        from sacf_rl.control_plane.actions import ActionCodec
        from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH
        from sacf_rl.online.policy import OfflineQPolicy
        from sacf_rl.online.registry import CandidateRegistry

        assert candidate_id is not None
        registry = CandidateRegistry(candidate_registry_root)
        if candidate_evaluation:
            assert candidate_evaluation_authorization_hash is not None
            assert execution_scope is not None
            assert domain_label is not None
            assert registry_transport is not None
            authorization = registry.load_candidate_evaluation_authorization(
                candidate_evaluation_authorization_hash
            )
            if authorization.candidate_id != candidate_id:
                raise PermissionError(
                    "candidate evaluation authorization belongs to another candidate"
                )
            if authorization.reward_schema_hash != DURATION_REWARD_SCHEMA_HASH:
                raise ValueError(
                    "candidate evaluation authorization uses an incompatible reward schema"
                )
            cql_policy = OfflineQPolicy.from_candidate_evaluation(
                registry,
                authorization,
                execution_scope=execution_scope,
                domain_label=domain_label,
                transport=registry_transport,
                codec=ActionCodec(),
                state_builder=state_builder if ppo_model is not None else None,
            )
            expected_candidate_model_hash = authorization.candidate_model_hash
        else:
            cql_model_dir = registry.model_directory(candidate_id, require_active=True)
            record = registry.get(candidate_id)
            expected_candidate_model_hash = record.candidate_model_hash
            if not _SHA256_HEX.fullmatch(expected_candidate_model_hash):
                raise ValueError("active registry candidate has an invalid model hash")

            cql_policy = OfflineQPolicy(
                cql_model_dir,
                ActionCodec(),
                state_builder if ppo_model is not None else None,
                expected_reward_schema_hash=DURATION_REWARD_SCHEMA_HASH,
                expected_candidate_model_hash=expected_candidate_model_hash,
            )
        if cql_policy.candidate_hash != expected_candidate_model_hash:
            raise ValueError("offline candidate model hash differs from the registry selection")
        state_builder = cql_policy.state_builder.clone(frozen=True)
    if bc_model_path is not None:
        from sacf_rl.control_plane.actions import ActionCodec
        from sacf_rl.rl.behavior_cloning import (
            load_behavior_cloning,
            load_behavior_cloning_state_builder,
        )

        bc_state_builder = load_behavior_cloning_state_builder(bc_model_path)
        if ppo_model is None and cql_policy is None:
            state_builder = bc_state_builder
        elif (
            bc_state_builder.schema_hash != state_builder.schema_hash
            or bc_state_builder.stats_hash != state_builder.stats_hash
        ):
            raise ValueError("behavioral-cloning normalization differs from the active policy")
        bc_model = load_behavior_cloning(
            bc_model_path,
            codec=ActionCodec(),
            state_schema_hash=state_builder.schema_hash,
            state_stats_hash=state_builder.stats_hash,
        )
    detector = None
    if cql_policy is not None and ood_detector_path is None:
        detector = cql_policy.ood_detector
    else:
        if ood_detector_path is None and ppo_model_dir is not None:
            candidate = ppo_model_dir / "ood_detector.json"
            ood_detector_path = candidate if candidate.is_file() else None
    if detector is None and ood_detector_path is not None:
        detector = OODDetector.load(
            ood_detector_path,
            state_schema_hash=state_builder.schema_hash,
            state_stats_hash=state_builder.stats_hash,
        )
        if (
            cql_policy is not None
            and detector.detector_hash != cql_policy.ood_detector_hash
        ):
            raise ValueError(
                "explicit OOD detector differs from the active registry candidate binding"
            )
    if method == "OfflinePPO" and ppo_model is None:
        raise ValueError("OfflinePPO requires --ppo-model-dir")
    if method == "OfflineQ" and cql_policy is None:
        raise ValueError("OfflineQ requires --candidate-registry-root and --candidate-id")
    if method in {"Shadow", "Guarded"} and ppo_model is None and cql_policy is None:
        raise ValueError(
            f"{method} requires --ppo-model-dir or an active candidate registry"
        )
    if method == "BC" and bc_model is None:
        raise ValueError("BC requires --bc-model-path")
    if method == "Guarded" and detector is None:
        raise ValueError("Guarded requires a calibrated OOD detector")
    return ppo_model, bc_model, cql_policy, state_builder, detector


def _barrier_paths(args: argparse.Namespace) -> tuple[Path | None, Path | None]:
    ready = getattr(args, "ready_file", None)
    start = getattr(args, "start_file", None)
    if (ready is None) != (start is None):
        raise ValueError("--ready-file and --start-file must be supplied together")
    return ready, start


def _transfer_barrier_paths(args: argparse.Namespace) -> tuple[Path | None, Path | None]:
    ready = getattr(args, "transfer_ready_file", None)
    start = getattr(args, "transfer_start_file", None)
    if (ready is None) != (start is None):
        raise ValueError("--transfer-ready-file and --transfer-start-file must be supplied together")
    return ready, start


def _signal_ready_sync(args: argparse.Namespace) -> dict[str, object]:
    ready, start = _barrier_paths(args)
    if ready is None or start is None:
        return {}
    ready.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(
        ready,
        {
            "client_ready_monotonic_ns": time.perf_counter_ns(),
            "client_ready_wall_time_ns": time.time_ns(),
        },
    )
    deadline = time.monotonic() + args.timeout_s
    while not start.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("netem scheduler did not release the transfer-start barrier")
        time.sleep(0.01)
    payload = json.loads(start.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("invalid netem transfer-start barrier")
    if payload.get("error"):
        raise RuntimeError(f"netem scheduler failed before transfer: {payload['error']}")
    return payload


async def _signal_ready_async(args: argparse.Namespace) -> dict[str, object]:
    ready, start = _barrier_paths(args)
    if ready is None or start is None:
        return {}
    ready.parent.mkdir(parents=True, exist_ok=True)
    _write_json_atomic(
        ready,
        {
            "client_ready_monotonic_ns": time.perf_counter_ns(),
            "client_ready_wall_time_ns": time.time_ns(),
        },
    )
    deadline = time.monotonic() + args.timeout_s
    while not start.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("netem scheduler did not release the transfer-start barrier")
        await asyncio.sleep(0.01)
    payload = json.loads(start.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("invalid netem transfer-start barrier")
    if payload.get("error"):
        raise RuntimeError(f"netem scheduler failed before transfer: {payload['error']}")
    return payload


def _signal_transfer_start_sync(args: argparse.Namespace) -> dict[str, object]:
    ready, start = _transfer_barrier_paths(args)
    if ready is None or start is None:
        return {}
    _write_json_atomic(
        ready,
        {
            "client_session_ready_monotonic_ns": time.perf_counter_ns(),
            "client_session_ready_wall_time_ns": time.time_ns(),
        },
    )
    deadline = time.monotonic() + args.timeout_s
    while not start.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("netem scheduler did not release the file-transfer barrier")
        time.sleep(0.01)
    payload = json.loads(start.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("invalid netem file-transfer barrier")
    if payload.get("error"):
        raise RuntimeError(f"netem scheduler failed before file transfer: {payload['error']}")
    return payload


async def _signal_transfer_start_async(args: argparse.Namespace) -> dict[str, object]:
    ready, start = _transfer_barrier_paths(args)
    if ready is None or start is None:
        return {}
    _write_json_atomic(
        ready,
        {
            "client_session_ready_monotonic_ns": time.perf_counter_ns(),
            "client_session_ready_wall_time_ns": time.time_ns(),
        },
    )
    deadline = time.monotonic() + args.timeout_s
    while not start.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("netem scheduler did not release the file-transfer barrier")
        await asyncio.sleep(0.01)
    payload = json.loads(start.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("invalid netem file-transfer barrier")
    if payload.get("error"):
        raise RuntimeError(f"netem scheduler failed before file transfer: {payload['error']}")
    return payload


def _partial_client_payload(
    *,
    args: argparse.Namespace,
    session: RealPolicySessionBuilder,
    evidence: TransportSecurityEvidence,
    block_records: Sequence[Any],
    scenario: dict[str, object],
    timing: dict[str, object],
    transport_runtime: dict[str, object],
    qlog_path: str | None,
    trajectory_count: int,
) -> dict[str, object]:
    if session.policy is None or session.initial_snapshot is None:
        raise RuntimeError("cannot checkpoint an uninitialized client policy session")
    completed_plain_bytes = sum(record.receipt.plain_bytes for record in block_records)
    return {
        "evidence_schema_version": 2,
        "status": "partial",
        "partial": True,
        "recoverable_evidence": True,
        "completed_blocks": len(block_records),
        "last_completed_block_id": (
            None if not block_records else block_records[-1].block_id
        ),
        "completed_plain_bytes": completed_plain_bytes,
        "security_evidence": _security_evidence_payload(evidence, transport_runtime),
        "transport_runtime": dict(transport_runtime),
        "pre_telemetry": session.initial_snapshot.to_dict(),
        "pre_transport_metrics": dict(session.initial_transport_metrics),
        "block_records": [_block_record_payload(record) for record in block_records],
        "decisions": [asdict(record) for record in session.policy.decisions],
        "transitions": [record.to_dict() for record in session.policy.transitions],
        "outcome_snapshots": [snapshot.to_dict() for snapshot in session.outcome_snapshots],
        "runtime_audit_metrics": [dict(row) for row in session.runtime_audit_metrics],
        "learning_state_telemetry_semantics": dict(REAL_LEARNING_TELEMETRY_SEMANTICS),
        "trajectory_path": str(args.trajectory_jsonl),
        "trajectory_count": trajectory_count,
        "qlog_path": qlog_path,
        "execution_scope": args.execution_scope,
        "scenario": scenario,
        "network_profile": session.network_profile,
        "policy_version": session.policy.policy_version,
        "candidate_model_hash": (
            None if session.cql_policy is None else session.cql_policy.candidate_hash
        ),
        "candidate_id": getattr(args, "candidate_id", None),
        "candidate_evaluation_authorization_hash": (
            _candidate_evaluation_authorization_hash(args)
        ),
        "candidate_evaluation": bool(getattr(args, "candidate_evaluation", False)),
        "reward_schema_hash": session.policy.reward_schema_hash,
        "ablation": getattr(session, "ablation_evidence", None) or None,
        "guard_registry_events": session.guard_registry_events,
        "timing": timing,
    }


def _checkpoint_observer(
    *,
    args: argparse.Namespace,
    session: RealPolicySessionBuilder,
    evidence: TransportSecurityEvidence,
    delegate: Any,
    scenario: dict[str, object],
    timing: dict[str, object],
    transport_runtime: dict[str, object],
    qlog_logger: Any | None = None,
) -> tuple[Any, list[Any], _CheckpointWriter]:
    completed_records: list[Any] = []
    writer = _CheckpointWriter(args)
    qlog_path = str(args.qlog) if qlog_logger is not None else None

    def checkpoint(record: Any) -> None:
        completed_records.append(record)
        try:
            delegate(record)
        finally:
            trajectory_records = (
                ()
                if session.trajectory_buffer is None
                else session.trajectory_buffer.snapshot()
            )
            partial_payload = _partial_client_payload(
                args=args,
                session=session,
                evidence=evidence,
                block_records=completed_records,
                scenario=scenario,
                timing=timing,
                transport_runtime=transport_runtime,
                qlog_path=qlog_path,
                trajectory_count=len(trajectory_records),
            )
            block_payload = {
                "evidence_schema_version": 2,
                "status": "block_complete",
                "block_id": record.block_id,
                "block_record": _block_record_payload(record),
                "decision": (
                    None
                    if not session.policy.decisions
                    else asdict(session.policy.decisions[-1])
                ),
                "transition": (
                    None
                    if not session.policy.transitions
                    else session.policy.transitions[-1].to_dict()
                ),
                "outcome_snapshot": (
                    None
                    if not session.outcome_snapshots
                    else session.outcome_snapshots[-1].to_dict()
                ),
                "security_evidence": _security_evidence_payload(
                    evidence,
                    transport_runtime,
                ),
                "transport_runtime": dict(transport_runtime),
                "pre_transport_metrics": dict(session.initial_transport_metrics),
                "scenario": scenario,
                "timing": dict(timing),
                "candidate_evaluation_authorization_hash": (
                    _candidate_evaluation_authorization_hash(args)
                ),
                "candidate_evaluation": bool(
                    getattr(args, "candidate_evaluation", False)
                ),
                "ablation": getattr(session, "ablation_evidence", None) or None,
            }
            qlog_payload = None if qlog_logger is None else qlog_logger.to_dict()
            if qlog_payload is not None and not isinstance(qlog_payload, dict):
                raise TypeError("aioquic qlog root must be an object")
            writer.submit(
                block_payload=block_payload,
                trajectory_text=_serialize_trajectory(trajectory_records),
                qlog_payload=qlog_payload,
                partial_payload=partial_payload,
            )

    return checkpoint, completed_records, writer


def _client_payload(
    *,
    sender: Any,
    session: RealPolicySessionBuilder,
    elapsed_s: float,
    handshake_s: float,
    evidence: TransportSecurityEvidence,
    final_metrics: dict[str, object],
    trajectory_path: Path,
    execution_scope: str,
    scenario: dict[str, object],
    timing: dict[str, object],
    candidate_id: str | None = None,
    candidate_evaluation_authorization_hash: str | None = None,
    qlog_path: str | None = None,
    transport_runtime: dict[str, object] | None = None,
    checkpoint_persistence_s: float = 0.0,
    checkpoint_enqueue_s: float = 0.0,
    client_process_cpu_time_s: float | None = None,
) -> dict[str, object]:
    if session.policy is None:
        raise RuntimeError("client policy session was not created")
    if session.initial_snapshot is None:
        raise RuntimeError("client policy session omitted pre-transfer telemetry")
    trajectory_count = _export_trajectory_atomic(session, trajectory_path)
    runtime = {} if transport_runtime is None else dict(transport_runtime)
    return {
        "evidence_schema_version": 2,
        "status": "ok" if sender.result.completed else "failed",
        "partial": False,
        "recoverable_evidence": True,
        "completed_blocks": sender.blocks_sent,
        "elapsed_s": elapsed_s,
        "wall_elapsed_s": elapsed_s,
        "checkpoint_persistence_s": checkpoint_persistence_s,
        "checkpoint_enqueue_s": checkpoint_enqueue_s,
        "elapsed_measurement": "wall_elapsed_with_async_checkpoint_enqueue",
        "client_process_cpu_time_s": client_process_cpu_time_s,
        "cpu_time_measurement": "process_time_during_transfer",
        "handshake_s": handshake_s,
        "bytes_framed": sender.bytes_framed,
        "blocks": sender.blocks_sent,
        "result": {
            "completed": sender.result.completed,
            "bytes_written": sender.result.bytes_written,
            "source_sha256": sender.result.source_sha256,
            "destination_sha256": sender.result.destination_sha256,
        },
        "security_evidence": _security_evidence_payload(evidence, runtime),
        "transport_runtime": runtime,
        "final_transport_metrics": final_metrics,
        "pre_telemetry": session.initial_snapshot.to_dict(),
        "pre_transport_metrics": dict(session.initial_transport_metrics),
        "block_records": [_block_record_payload(record) for record in sender.block_records],
        "decisions": [asdict(record) for record in session.policy.decisions],
        "transitions": [record.to_dict() for record in session.policy.transitions],
        "outcome_snapshots": [snapshot.to_dict() for snapshot in session.outcome_snapshots],
        "runtime_audit_metrics": [dict(row) for row in session.runtime_audit_metrics],
        "learning_state_telemetry_semantics": dict(REAL_LEARNING_TELEMETRY_SEMANTICS),
        "trajectory_path": str(trajectory_path),
        "trajectory_count": trajectory_count,
        "qlog_path": qlog_path,
        "execution_scope": execution_scope,
        "scenario": scenario,
        "network_profile": session.network_profile,
        "policy_version": session.policy.policy_version,
        "candidate_model_hash": (
            None if session.cql_policy is None else session.cql_policy.candidate_hash
        ),
        "candidate_id": candidate_id,
        "candidate_evaluation_authorization_hash": candidate_evaluation_authorization_hash,
        "candidate_evaluation": candidate_evaluation_authorization_hash is not None,
        "reward_schema_hash": session.policy.reward_schema_hash,
        "ablation": getattr(session, "ablation_evidence", None) or None,
        "guard_registry_events": session.guard_registry_events,
        "timing": timing,
    }


def tls_server(args: argparse.Namespace) -> int:
    scenario: dict[str, object] | None = None
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        scenario = _scenario_payload(args)
        project = load_project_config(args.config)
        policy = project.security_policy.for_receiving_endpoint()
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind((args.bind, args.port))
        listener.listen(1)
        listener.settimeout(args.timeout_s)
        context = _server_context(args.certificate, args.private_key)
        _signal_server_ready(args)
        connection, _address = listener.accept()
        with connection, context.wrap_socket(connection, server_side=True) as secure:
            evidence = TransportSecurityEvidence.from_tls_socket(
                secure,
                endpoint_role="server",
            )
            result = receive_file_sync(
                secure,
                args.destination,
                compression_levels=project.compression_levels,
                file_key=_read_key_argument(args),
                expected_transport=TransportSecurityProfile.TLS13,
                security_policy=policy,
                transport_evidence=evidence,
            )
        runtime = _tls_runtime_evidence(evidence)
        payload = {
            "evidence_schema_version": 2,
            "status": "ok" if result.completed else "failed",
            "partial": False,
            "recoverable_evidence": True,
            "result": asdict(result),
            "security_evidence": _security_evidence_payload(evidence, runtime),
            "transport_runtime": runtime,
            "execution_scope": args.execution_scope,
            "scenario": scenario,
        }
        _write_result(args.result_json, payload)
        print(json.dumps(payload, sort_keys=True))
        return 0
    except BaseException as exc:
        _failure_envelope(
            args,
            exc,
            role="server",
            transport="tcp_tls13",
            scenario=scenario,
        )
        raise
    finally:
        listener.close()


def _policy_builder(
    args: argparse.Namespace,
    *,
    backend: str,
    transport: str,
    security_policy: SecurityPolicy,
) -> RealPolicySessionBuilder:
    candidate_evaluation, authorization_hash, registry_transport = (
        _candidate_evaluation_request(args, transport=transport)
    )
    scenario = _scenario_payload(args)
    ppo, bc, cql, state_builder, detector = _load_client_models(
        method=args.method,
        ppo_model_dir=args.ppo_model_dir,
        bc_model_path=args.bc_model_path,
        candidate_registry_root=getattr(args, "candidate_registry_root", None),
        candidate_id=getattr(args, "candidate_id", None),
        ood_detector_path=args.ood_detector_path,
        candidate_evaluation=candidate_evaluation,
        candidate_evaluation_authorization_hash=authorization_hash,
        execution_scope=args.execution_scope,
        domain_label=str(scenario["domain_label"]),
        registry_transport=registry_transport,
    )
    from sacf_rl.ablations.runtime import (
        runtime_from_environment,
        validate_ablation_invocation_binding,
    )
    from sacf_rl.control_plane.actions import ActionCodec

    ablation_runtime = runtime_from_environment(state_builder, ActionCodec())
    supplied_ablation = {
        "ablation_spec_hash": getattr(args, "ablation_spec_hash", None),
        "ablation_variant": getattr(args, "ablation_variant", None),
        "ablation_reference": getattr(args, "ablation_reference", None),
        "ablation_invocation_hash": getattr(args, "ablation_invocation_hash", None),
    }
    supplied_values = tuple(supplied_ablation.values())
    ablation_evidence: dict[str, object] | None = None
    if ablation_runtime is None:
        if any(value is not None for value in supplied_values):
            raise PermissionError("ablation CLI binding was supplied without an authorized spec")
    else:
        if any(value is None for value in supplied_values):
            raise PermissionError("deployable ablation requires a complete task-bound CLI binding")
        task_key = getattr(args, "task_key", None)
        if not isinstance(task_key, str) or not _SHA256_HEX.fullmatch(task_key):
            raise PermissionError("deployable ablation requires the frozen task key")
        ablation_evidence = validate_ablation_invocation_binding(
            ablation_runtime.spec,
            task_key=task_key,
            scenario_reference=scenario,
            supplied=supplied_ablation,
        )
    if ablation_runtime is not None:
        ablation_runtime.validate_invocation(
            runtime_method=args.method,
            cql_loaded=cql is not None,
            ppo_loaded=ppo is not None,
            execution_scope=args.execution_scope,
        )
    trajectory_buffer = TrajectoryBuffer(capacity=max(1, (args.source.stat().st_size + args.superblock_size - 1) // args.superblock_size))
    package_root = Path(__file__).resolve().parents[1]
    guard_event_handler = None
    if getattr(args, "auto_rollback_active_candidate", False):
        registry_root = getattr(args, "candidate_registry_root", None)
        candidate_id = getattr(args, "candidate_id", None)
        if args.method != "Guarded" or registry_root is None or candidate_id is None:
            raise ValueError(
                "automatic rollback requires Guarded with an active candidate registry"
            )
        from sacf_rl.online.lifecycle import ShadowLifecycle
        from sacf_rl.online.registry import CandidateRegistry

        lifecycle = ShadowLifecycle(CandidateRegistry(registry_root))

        def guard_event_handler(reasons: tuple[str, ...]) -> dict[str, object]:
            decision = lifecycle.handle_guard(
                reasons,
                expected_active_id=candidate_id,
            )
            return {
                "rolled_back": decision.rolled_back,
                "active_after": decision.previous_active_id,
                "reasons": list(decision.reasons),
                "expected_active_id": candidate_id,
            }

    return RealPolicySessionBuilder(
        method=args.method,
        source_size=args.source.stat().st_size,
        superblock_size=args.superblock_size,
        compressibility=args.compressibility,
        entropy_bits=args.entropy_bits,
        seed=args.seed,
        backend=backend,
        transport_name=transport,
        security_policy=security_policy,
        baseline_config_path=package_root / "configs" / "baselines.yaml",
        state_builder=state_builder,
        episode_id=args.run_id,
        scenario_id=str(scenario["scenario_id"]),
        network_profile=getattr(args, "network_profile", None),
        ppo_model=ppo,
        bc_model=bc,
        cql_policy=cql,
        ood_detector=detector,
        trajectory_buffer=trajectory_buffer,
        guard_event_handler=guard_event_handler,
        observation_transform=(
            None if ablation_runtime is None else ablation_runtime.transform_observation
        ),
        action_mask_transform=(
            None if ablation_runtime is None else ablation_runtime.transform_action_mask
        ),
        ablation_metadata=(
            None if ablation_runtime is None else ablation_runtime.metadata
        ),
        ablation_evidence=ablation_evidence,
    )


def tls_client(args: argparse.Namespace) -> int:
    scenario: dict[str, object] | None = None
    timing: dict[str, object] = {}
    runtime: dict[str, object] | None = None
    raw: socket.socket | None = None
    checkpoint_writer: _CheckpointWriter | None = None
    try:
        _candidate_evaluation_authorization_hash(args)
        project = load_project_config(args.config)
        scenario = _scenario_payload(args)
        session = _policy_builder(
            args,
            backend="tcp_tls13_netem",
            transport="tcp_tls13",
            security_policy=project.security_policy,
        )
        raw = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        raw.settimeout(args.timeout_s)
        timing = _signal_ready_sync(args)
        timing.update({
            "client_handshake_start_monotonic_ns": time.perf_counter_ns(),
            "client_handshake_start_wall_time_ns": time.time_ns(),
        })
        started = time.perf_counter()
        raw.connect((args.host, args.port))
        with _client_context(args.certificate).wrap_socket(
            raw,
            server_hostname=args.server_name,
        ) as secure:
            raw = None  # ownership transferred to SSLSocket
            handshake_s = time.perf_counter() - started
            timing.update({
                "client_handshake_end_monotonic_ns": time.perf_counter_ns(),
                "client_handshake_end_wall_time_ns": time.time_ns(),
            })
            evidence = TransportSecurityEvidence.from_tls_socket(
                secure,
                endpoint_role="client",
            )
            runtime = _tls_runtime_evidence(evidence)
            initial_metrics = tcp_info_snapshot(secure)
            decision, observer = session.create(evidence, initial_metrics)
            checkpoint, _completed_records, checkpoint_writer = _checkpoint_observer(
                args=args,
                session=session,
                evidence=evidence,
                delegate=observer,
                scenario=scenario,
                timing=timing,
                transport_runtime=runtime,
            )
            timing.update(_signal_transfer_start_sync(args))
            timing.update({
                "client_transfer_start_monotonic_ns": time.perf_counter_ns(),
                "client_transfer_start_wall_time_ns": time.time_ns(),
            })
            transfer_started = time.perf_counter()
            transfer_cpu_started = time.process_time()
            sender = send_file_sync(
                secure,
                args.source,
                superblock_size=args.superblock_size,
                compression_levels=project.compression_levels,
                file_key=_read_key_argument(args),
                transport_profile=TransportSecurityProfile.TLS13,
                security_policy=project.security_policy,
                transport_evidence=evidence,
                decision=decision,
                telemetry_probe=lambda: tcp_info_snapshot(secure),
                on_block_complete=checkpoint,
                file_id=args.run_id,
            )
            elapsed_s = time.perf_counter() - transfer_started
            client_process_cpu_time_s = time.process_time() - transfer_cpu_started
            timing.update({
                "client_transfer_end_monotonic_ns": time.perf_counter_ns(),
                "client_transfer_end_wall_time_ns": time.time_ns(),
            })
            final_metrics = {str(key): value for key, value in tcp_info_snapshot(secure).items()}
        checkpoint_writer.close()
        payload = _client_payload(
            sender=sender,
            session=session,
            elapsed_s=elapsed_s,
            handshake_s=handshake_s,
            evidence=evidence,
            final_metrics=final_metrics,
            trajectory_path=args.trajectory_jsonl,
            execution_scope=args.execution_scope,
            scenario=scenario,
            timing=timing,
            candidate_id=getattr(args, "candidate_id", None),
            candidate_evaluation_authorization_hash=(
                _candidate_evaluation_authorization_hash(args)
            ),
            transport_runtime=runtime,
            checkpoint_persistence_s=checkpoint_writer.persistence_s,
            checkpoint_enqueue_s=checkpoint_writer.enqueue_s,
            client_process_cpu_time_s=client_process_cpu_time_s,
        )
        _write_result(args.result_json, payload)
        print(json.dumps(payload, sort_keys=True))
        return 0
    except BaseException as exc:
        checkpoint_error: str | None = None
        if checkpoint_writer is not None:
            try:
                checkpoint_writer.close()
            except BaseException as checkpoint_exc:
                checkpoint_error = f"{type(checkpoint_exc).__name__}: {checkpoint_exc}"
        additions: dict[str, object] = {}
        if runtime is not None:
            additions["transport_runtime"] = runtime
        if checkpoint_writer is not None:
            additions["checkpoint_persistence_s"] = checkpoint_writer.persistence_s
            additions["checkpoint_enqueue_s"] = checkpoint_writer.enqueue_s
        if checkpoint_error is not None:
            additions["checkpoint_failure"] = checkpoint_error
        _failure_envelope(
            args,
            exc,
            role="client",
            transport="tcp_tls13",
            scenario=scenario,
            additions=additions or None,
        )
        raise
    finally:
        if raw is not None:
            raw.close()


async def _quic_server(args: argparse.Namespace) -> dict[str, object]:
    from aioquic.asyncio import serve
    from aioquic.quic.configuration import QuicConfiguration
    from aioquic.quic.packet import QuicProtocolVersion

    require_pinned_aioquic()
    _candidate_evaluation_authorization_hash(args)
    project = load_project_config(args.config)
    policy = project.security_policy.for_receiving_endpoint()
    loop = asyncio.get_running_loop()
    result_future: asyncio.Future[Any] = loop.create_future()
    configuration = QuicConfiguration(
        is_client=False,
        alpn_protocols=["sacf-rl/2"],
        supported_versions=[QuicProtocolVersion.VERSION_1],
    )
    configuration.load_cert_chain(str(args.certificate), str(args.private_key))

    async def receiver(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            evidence = TransportSecurityEvidence.from_quic_stream(
                writer,
                endpoint_role="server",
            )
            runtime = _quic_runtime_evidence(getattr(writer.transport, "protocol", None))
            result = await receive_file_async(
                reader,
                writer,
                args.destination,
                compression_levels=project.compression_levels,
                file_key=_read_key_argument(args),
                security_policy=policy,
                transport_evidence=evidence,
            )
            if not result_future.done():
                result_future.set_result((result, evidence, runtime))
        except BaseException as exc:
            if not result_future.done():
                result_future.set_exception(exc)
        finally:
            writer.close()

    def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        asyncio.create_task(receiver(reader, writer))

    server = await serve(args.bind, args.port, configuration=configuration, stream_handler=handler)
    _signal_server_ready(args)
    try:
        result, evidence, runtime = await asyncio.wait_for(result_future, timeout=args.timeout_s)
    finally:
        server.close()
    return {
        "evidence_schema_version": 2,
        "status": "ok" if result.completed else "failed",
        "partial": False,
        "recoverable_evidence": True,
        "result": asdict(result),
        "security_evidence": _security_evidence_payload(evidence, runtime),
        "transport_runtime": runtime,
        "execution_scope": args.execution_scope,
        "scenario": _scenario_payload(args),
    }


def quic_server(args: argparse.Namespace) -> int:
    try:
        payload = asyncio.run(_quic_server(args))
        _write_result(args.result_json, payload)
        print(json.dumps(payload, sort_keys=True))
        return 0
    except BaseException as exc:
        _failure_envelope(args, exc, role="server", transport="quic_v1_tls13")
        raise


async def _quic_client(args: argparse.Namespace) -> dict[str, object]:
    from aioquic.asyncio import connect
    from aioquic.quic.configuration import QuicConfiguration
    from aioquic.quic.logger import QuicLogger
    from aioquic.quic.packet import QuicProtocolVersion

    require_pinned_aioquic()
    _candidate_evaluation_authorization_hash(args)
    project = load_project_config(args.config)
    scenario = _scenario_payload(args)
    logger = QuicLogger()
    configuration = QuicConfiguration(
        is_client=True,
        alpn_protocols=["sacf-rl/2"],
        quic_logger=logger,
        supported_versions=[QuicProtocolVersion.VERSION_1],
    )
    configuration.verify_mode = ssl.CERT_REQUIRED
    configuration.load_verify_locations(cafile=str(args.certificate))
    configuration.server_name = args.server_name
    session = _policy_builder(
        args,
        backend="quic_tls13_netem",
        transport="quic_v1_tls13",
        security_policy=project.security_policy,
    )
    timing = await _signal_ready_async(args)
    timing.update({
        "client_handshake_start_monotonic_ns": time.perf_counter_ns(),
        "client_handshake_start_wall_time_ns": time.time_ns(),
    })
    started = time.perf_counter()
    checkpoint_writer: _CheckpointWriter | None = None
    try:
        async with connect(args.host, args.port, configuration=configuration, wait_connected=True) as protocol:
            handshake_s = time.perf_counter() - started
            timing.update({
                "client_handshake_end_monotonic_ns": time.perf_counter_ns(),
                "client_handshake_end_wall_time_ns": time.time_ns(),
            })
            reader, writer = await protocol.create_stream()
            evidence = TransportSecurityEvidence.from_quic_stream(
                writer,
                endpoint_role="client",
            )
            runtime = _quic_runtime_evidence(protocol)
            _write_qlog_atomic(args.qlog, logger)
            decision, observer = session.create(evidence, quic_read_only_snapshot(protocol))
            checkpoint, _completed_records, checkpoint_writer = _checkpoint_observer(
                args=args,
                session=session,
                evidence=evidence,
                delegate=observer,
                scenario=scenario,
                timing=timing,
                transport_runtime=runtime,
                qlog_logger=logger,
            )
            timing.update(await _signal_transfer_start_async(args))
            timing.update({
                "client_transfer_start_monotonic_ns": time.perf_counter_ns(),
                "client_transfer_start_wall_time_ns": time.time_ns(),
            })
            transfer_started = time.perf_counter()
            transfer_cpu_started = time.process_time()
            sender = await send_file_async(
                reader,
                writer,
                args.source,
                superblock_size=args.superblock_size,
                compression_levels=project.compression_levels,
                file_key=_read_key_argument(args),
                security_policy=project.security_policy,
                transport_evidence=evidence,
                decision=decision,
                telemetry_probe=lambda: quic_read_only_snapshot(protocol),
                on_block_complete=checkpoint,
                file_id=args.run_id,
            )
            elapsed_s = time.perf_counter() - transfer_started
            client_process_cpu_time_s = time.process_time() - transfer_cpu_started
            timing.update({
                "client_transfer_end_monotonic_ns": time.perf_counter_ns(),
                "client_transfer_end_wall_time_ns": time.time_ns(),
            })
            final_metrics = {
                str(key): value for key, value in quic_read_only_snapshot(protocol).items()
            }
            writer.close()
    finally:
        try:
            if checkpoint_writer is not None:
                checkpoint_writer.close()
        finally:
            _write_qlog_atomic(args.qlog, logger)
    assert checkpoint_writer is not None
    return _client_payload(
        sender=sender,
        session=session,
        elapsed_s=elapsed_s,
        handshake_s=handshake_s,
        evidence=evidence,
        final_metrics=final_metrics,
        trajectory_path=args.trajectory_jsonl,
        execution_scope=args.execution_scope,
        scenario=scenario,
        timing=timing,
        candidate_id=getattr(args, "candidate_id", None),
        candidate_evaluation_authorization_hash=(
            _candidate_evaluation_authorization_hash(args)
        ),
        qlog_path=str(args.qlog),
        transport_runtime=runtime,
        checkpoint_persistence_s=checkpoint_writer.persistence_s,
        checkpoint_enqueue_s=checkpoint_writer.enqueue_s,
        client_process_cpu_time_s=client_process_cpu_time_s,
    )


def quic_client(args: argparse.Namespace) -> int:
    try:
        payload = asyncio.run(_quic_client(args))
        _write_result(args.result_json, payload)
        print(json.dumps(payload, sort_keys=True))
        return 0
    except BaseException as exc:
        _failure_envelope(args, exc, role="client", transport="quic_v1_tls13")
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m sacf_rl.experiments.remote_endpoint")
    sub = parser.add_subparsers(dest="command", required=True)

    def scenario_arguments(item: argparse.ArgumentParser) -> None:
        item.add_argument("--scenario-id", required=True)
        item.add_argument("--condition-hash", required=True)
        item.add_argument("--condition-hash-domain", required=True)
        item.add_argument("--netem-schedule-hash", required=True)
        item.add_argument("--netem-schedule-hash-domain", required=True)
        item.add_argument("--domain-label", required=True)
        item.add_argument("--comparison-seed", type=int, required=True)

    def common_server(name: str, handler: Any) -> None:
        item = sub.add_parser(name)
        item.add_argument("--bind", default="0.0.0.0")
        item.add_argument("--port", type=int, default=4433)
        item.add_argument("--destination", type=Path, required=True)
        item.add_argument("--certificate", type=Path, required=True)
        item.add_argument("--private-key", type=Path, required=True)
        key = item.add_mutually_exclusive_group(required=True)
        key.add_argument("--key-file", type=Path)
        key.add_argument("--key-fd", type=int)
        item.add_argument("--result-json", type=Path, required=True)
        item.add_argument("--server-ready-file", type=Path)
        item.add_argument("--config", type=Path)
        item.add_argument("--timeout-s", type=float, default=300.0)
        item.add_argument(
            "--execution-scope",
            choices=("remote_unshaped_validation", "linux_three_namespace_netem"),
            default="remote_unshaped_validation",
        )
        scenario_arguments(item)
        item.set_defaults(handler=handler)

    def common_client(name: str, handler: Any) -> None:
        item = sub.add_parser(name)
        item.add_argument("--host", required=True)
        item.add_argument("--port", type=int, default=4433)
        item.add_argument("--server-name", default="localhost")
        item.add_argument("--source", type=Path, required=True)
        item.add_argument("--certificate", type=Path, required=True)
        key = item.add_mutually_exclusive_group(required=True)
        key.add_argument("--key-file", type=Path)
        key.add_argument("--key-fd", type=int)
        item.add_argument("--result-json", type=Path, required=True)
        item.add_argument("--trajectory-jsonl", type=Path, required=True)
        item.add_argument("--config", type=Path)
        item.add_argument("--method", required=True)
        item.add_argument("--run-id", required=True)
        item.add_argument("--task-key")
        item.add_argument("--ablation-spec-hash")
        item.add_argument("--ablation-variant")
        item.add_argument("--ablation-reference")
        item.add_argument("--ablation-invocation-hash")
        item.add_argument("--seed", type=int, required=True)
        item.add_argument("--superblock-size", type=int, required=True)
        item.add_argument("--compressibility", type=float, required=True)
        item.add_argument("--entropy-bits", type=float, required=True)
        item.add_argument("--ppo-model-dir", type=Path)
        item.add_argument("--bc-model-path", type=Path)
        item.add_argument("--candidate-registry-root", type=Path)
        item.add_argument("--candidate-id")
        item.add_argument("--candidate-evaluation", action="store_true")
        item.add_argument("--candidate-evaluation-authorization-hash")
        item.add_argument("--ood-detector-path", type=Path)
        item.add_argument("--auto-rollback-active-candidate", action="store_true")
        item.add_argument("--network-profile", default="remote_unshaped")
        item.add_argument("--ready-file", type=Path)
        item.add_argument("--start-file", type=Path)
        item.add_argument("--transfer-ready-file", type=Path)
        item.add_argument("--transfer-start-file", type=Path)
        item.add_argument("--timeout-s", type=float, default=300.0)
        item.add_argument(
            "--execution-scope",
            choices=("remote_unshaped_validation", "linux_three_namespace_netem"),
            default="remote_unshaped_validation",
        )
        scenario_arguments(item)
        item.set_defaults(handler=handler)

    common_server("tls-server", tls_server)
    common_server("quic-server", quic_server)
    common_client("tls-client", tls_client)
    common_client("quic-client", quic_client)
    quic = sub.choices["quic-client"]
    quic.add_argument("--qlog", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.handler(args))


if __name__ == "__main__":
    raise SystemExit(main())
