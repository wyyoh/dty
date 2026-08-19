"""One-shot TLS/QUIC endpoints for Linux namespace/netem experiments."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import re
import secrets
import socket
import ssl
import time
from typing import Any, Sequence

import numpy as np

from sacf_rl.common.config import load_project_config
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.data_plane.models import TransportSecurityProfile
from sacf_rl.experiments.protocol_session import receive_file_async, receive_file_sync, send_file_async, send_file_sync
from sacf_rl.experiments.real_policy import RealPolicySessionBuilder
from sacf_rl.experiments.telemetry_adapters import (
    quic_read_only_snapshot,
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


def _security_evidence_payload(evidence: TransportSecurityEvidence) -> dict[str, object]:
    return {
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


def _load_client_models(
    *,
    method: str,
    ppo_model_dir: Path | None,
    bc_model_path: Path | None,
    candidate_registry_root: Path | None,
    candidate_id: str | None,
    ood_detector_path: Path | None,
) -> tuple[object | None, object | None, object | None, StateBuilder, OODDetector | None]:
    if (candidate_registry_root is None) != (candidate_id is None):
        raise ValueError(
            "--candidate-registry-root and --candidate-id must be supplied together"
        )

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
    qlog_path: str | None = None,
) -> dict[str, object]:
    if session.policy is None:
        raise RuntimeError("client policy session was not created")
    if session.initial_snapshot is None:
        raise RuntimeError("client policy session omitted pre-transfer telemetry")
    trajectory_count = (
        session.trajectory_buffer.export_jsonl(trajectory_path)
        if session.trajectory_buffer is not None
        else 0
    )
    return {
        "status": "ok" if sender.result.completed else "failed",
        "elapsed_s": elapsed_s,
        "handshake_s": handshake_s,
        "bytes_framed": sender.bytes_framed,
        "blocks": sender.blocks_sent,
        "result": {
            "completed": sender.result.completed,
            "bytes_written": sender.result.bytes_written,
            "source_sha256": sender.result.source_sha256,
            "destination_sha256": sender.result.destination_sha256,
        },
        "security_evidence": _security_evidence_payload(evidence),
        "final_transport_metrics": final_metrics,
        "pre_telemetry": session.initial_snapshot.to_dict(),
        "block_records": [
            {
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
            for record in sender.block_records
        ],
        "decisions": [asdict(record) for record in session.policy.decisions],
        "transitions": [record.to_dict() for record in session.policy.transitions],
        "outcome_snapshots": [snapshot.to_dict() for snapshot in session.outcome_snapshots],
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
        "reward_schema_hash": session.policy.reward_schema_hash,
        "guard_registry_events": session.guard_registry_events,
        "timing": timing,
    }


def tls_server(args: argparse.Namespace) -> int:
    project = load_project_config(args.config)
    policy = project.security_policy.for_receiving_endpoint()
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((args.bind, args.port))
    listener.listen(1)
    listener.settimeout(args.timeout_s)
    context = _server_context(args.certificate, args.private_key)
    _signal_server_ready(args)
    try:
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
    finally:
        listener.close()
    payload = {
        "status": "ok" if result.completed else "failed",
        "result": asdict(result),
        "security_evidence": _security_evidence_payload(evidence),
        "scenario": _scenario_payload(args),
    }
    _write_result(args.result_json, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0


def _policy_builder(
    args: argparse.Namespace,
    *,
    backend: str,
    transport: str,
    security_policy: SecurityPolicy,
) -> RealPolicySessionBuilder:
    ppo, bc, cql, state_builder, detector = _load_client_models(
        method=args.method,
        ppo_model_dir=args.ppo_model_dir,
        bc_model_path=args.bc_model_path,
        candidate_registry_root=getattr(args, "candidate_registry_root", None),
        candidate_id=getattr(args, "candidate_id", None),
        ood_detector_path=args.ood_detector_path,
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
        scenario_id=str(_scenario_payload(args)["scenario_id"]),
        network_profile=getattr(args, "network_profile", None),
        ppo_model=ppo,
        bc_model=bc,
        cql_policy=cql,
        ood_detector=detector,
        trajectory_buffer=trajectory_buffer,
        guard_event_handler=guard_event_handler,
    )


def tls_client(args: argparse.Namespace) -> int:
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
    with _client_context(args.certificate).wrap_socket(raw, server_hostname=args.server_name) as secure:
        handshake_s = time.perf_counter() - started
        timing.update({
            "client_handshake_end_monotonic_ns": time.perf_counter_ns(),
            "client_handshake_end_wall_time_ns": time.time_ns(),
        })
        evidence = TransportSecurityEvidence.from_tls_socket(
            secure,
            endpoint_role="client",
        )
        initial_metrics = tcp_info_snapshot(secure)
        decision, observer = session.create(evidence, initial_metrics)
        timing.update(_signal_transfer_start_sync(args))
        timing.update({
            "client_transfer_start_monotonic_ns": time.perf_counter_ns(),
            "client_transfer_start_wall_time_ns": time.time_ns(),
        })
        transfer_started = time.perf_counter()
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
            on_block_complete=observer,
            file_id=args.run_id,
        )
        elapsed_s = time.perf_counter() - transfer_started
        final_metrics = {str(key): value for key, value in tcp_info_snapshot(secure).items()}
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
    )
    _write_result(args.result_json, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0


async def _quic_server(args: argparse.Namespace) -> dict[str, object]:
    from aioquic.asyncio import serve
    from aioquic.quic.configuration import QuicConfiguration

    project = load_project_config(args.config)
    policy = project.security_policy.for_receiving_endpoint()
    loop = asyncio.get_running_loop()
    result_future: asyncio.Future[Any] = loop.create_future()
    configuration = QuicConfiguration(is_client=False, alpn_protocols=["sacf-rl/2"])
    configuration.load_cert_chain(str(args.certificate), str(args.private_key))

    async def receiver(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            evidence = TransportSecurityEvidence.from_quic_stream(
                writer,
                endpoint_role="server",
            )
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
                result_future.set_result((result, evidence))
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
        result, evidence = await asyncio.wait_for(result_future, timeout=args.timeout_s)
    finally:
        server.close()
    return {
        "status": "ok" if result.completed else "failed",
        "result": asdict(result),
        "security_evidence": _security_evidence_payload(evidence),
        "scenario": _scenario_payload(args),
    }


def quic_server(args: argparse.Namespace) -> int:
    payload = asyncio.run(_quic_server(args))
    _write_result(args.result_json, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0


async def _quic_client(args: argparse.Namespace) -> dict[str, object]:
    from aioquic.asyncio import connect
    from aioquic.quic.configuration import QuicConfiguration
    from aioquic.quic.logger import QuicLogger

    project = load_project_config(args.config)
    scenario = _scenario_payload(args)
    logger = QuicLogger()
    configuration = QuicConfiguration(is_client=True, alpn_protocols=["sacf-rl/2"], quic_logger=logger)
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
        decision, observer = session.create(evidence, quic_read_only_snapshot(protocol))
        timing.update(await _signal_transfer_start_async(args))
        timing.update({
            "client_transfer_start_monotonic_ns": time.perf_counter_ns(),
            "client_transfer_start_wall_time_ns": time.time_ns(),
        })
        transfer_started = time.perf_counter()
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
            on_block_complete=observer,
            file_id=args.run_id,
        )
        elapsed_s = time.perf_counter() - transfer_started
        final_metrics = {str(key): value for key, value in quic_read_only_snapshot(protocol).items()}
        writer.close()
    args.qlog.parent.mkdir(parents=True, exist_ok=True)
    args.qlog.write_text(json.dumps(logger.to_dict(), sort_keys=True), encoding="utf-8")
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
        qlog_path=str(args.qlog),
    )


def quic_client(args: argparse.Namespace) -> int:
    payload = asyncio.run(_quic_client(args))
    _write_result(args.result_json, payload)
    print(json.dumps(payload, sort_keys=True))
    return 0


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
        item.add_argument("--seed", type=int, required=True)
        item.add_argument("--superblock-size", type=int, required=True)
        item.add_argument("--compressibility", type=float, required=True)
        item.add_argument("--entropy-bits", type=float, required=True)
        item.add_argument("--ppo-model-dir", type=Path)
        item.add_argument("--bc-model-path", type=Path)
        item.add_argument("--candidate-registry-root", type=Path)
        item.add_argument("--candidate-id")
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
