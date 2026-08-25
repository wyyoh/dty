from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import threading
import time

import pytest
import yaml

from sacf_rl.common.config import load_project_config
from sacf_rl.common.hashing import sha256_file
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.data_plane.models import ApplicationCryptoProfile, TransportSecurityProfile
from sacf_rl.experiments.netem import (
    LinuxNetemTopology,
    NetemCapability,
    NetemNamespace,
    detect_netem_capability,
)
from sacf_rl.experiments.linux_netem_runner import (
    _append_model_args,
    _append_scenario_args,
    _guarded_detector_available,
    build_parser as build_netem_parser,
    run as run_netem,
)
from sacf_rl.experiments.certificates import generate_localhost_certificate
from sacf_rl.experiments.remote_endpoint import (
    _load_client_models,
    build_parser as build_remote_parser,
    quic_client,
    quic_server,
    tls_client,
    tls_server,
)
from sacf_rl.experiments.quic_transfer import run_quic_loopback_transfer
from sacf_rl.experiments import protocol_session
from sacf_rl.experiments.protocol_session import receive_file_sync, send_file_sync
from sacf_rl.experiments.tls_transfer import run_tls_loopback_transfer
from sacf_rl.experiments.wire import receive_sync, send_sync
from sacf_rl.rl.network import NetworkConditions
from sacf_rl.security import (
    SecurityCapabilities,
    SecurityPolicy,
    SecurityPolicyViolation,
    TransportSecurityEvidence,
)


LEVELS = {0: 0, 1: 1, 2: 6, 3: 15}
VERIFIED_TRANSPORT_POLICY = SecurityPolicy.verified_transport_default()
SCENARIO_REFERENCE = {
    "scenario_id": "remote-test-" + "a" * 64,
    "condition_hash": "a" * 64,
    "condition_hash_domain": "sacf-real-protocol-condition-v1",
    "netem_schedule_hash": "b" * 64,
    "netem_schedule_hash_domain": "sacf-linux-netem-schedule-v1",
    "domain_label": "protocol_validation",
    "comparison_seed": 17,
}


def scenario_cli_arguments() -> list[str]:
    arguments: list[str] = []
    _append_scenario_args(arguments, SCENARIO_REFERENCE)
    return arguments


class MemoryStream:
    def __init__(self) -> None:
        self.buffer = bytearray()

    def sendall(self, data: bytes) -> None:
        self.buffer.extend(data)

    def recv(self, length: int) -> bytes:
        value = bytes(self.buffer[:length])
        del self.buffer[:length]
        return value


def test_wire_framing_is_bounded_and_exact() -> None:
    stream = MemoryStream()
    assert send_sync(stream, b"M", b"manifest") == 17
    assert receive_sync(stream) == (b"M", b"manifest")
    with pytest.raises(ValueError, match="kind"):
        send_sync(stream, b"X", b"")


def test_plain_stream_and_synthetic_tls_evidence_fail_before_manifest(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    source.write_bytes(b"must-not-be-sent")
    stream = MemoryStream()
    capabilities = SecurityCapabilities(
        confidentiality=True,
        data_integrity=True,
        data_authentication=True,
        peer_authentication=True,
        forward_secrecy=True,
        tag_bits=128,
    )
    evidence = TransportSecurityEvidence.for_test_only(
        profile=TransportSecurityProfile.TLS13,
        capabilities=capabilities,
        channel=stream,
    )
    with pytest.raises(SecurityPolicyViolation, match="live channel"):
        send_file_sync(
            stream,
            source,
            superblock_size=1048576,
            compression_levels=LEVELS,
            file_key=b"F" * 32,
            transport_profile=TransportSecurityProfile.TLS13,
            security_policy=VERIFIED_TRANSPORT_POLICY,
            transport_evidence=evidence,
        )
    assert stream.buffer == b""
    with pytest.raises(TypeError, match="ssl.SSLSocket"):
        TransportSecurityEvidence.from_tls_socket(stream, endpoint_role="client")  # type: ignore[arg-type]


def test_sync_protocol_rejects_plaintext_none_before_protocol_io(tmp_path: Path) -> None:
    source = tmp_path / "empty.bin"
    destination = tmp_path / "must-not-exist.bin"
    source.write_bytes(b"")
    policy = SecurityPolicy.application_only_test()
    evidence = TransportSecurityEvidence.none("plaintext-direct-api")

    sender_stream = MemoryStream()
    with pytest.raises(ValueError, match="sender requires TLS 1.3"):
        send_file_sync(
            sender_stream,
            source,
            superblock_size=1048576,
            compression_levels=LEVELS,
            file_key=b"N" * 32,
            transport_profile=TransportSecurityProfile.NONE,
            security_policy=policy,
            transport_evidence=evidence,
        )
    assert sender_stream.buffer == b""

    receiver_stream = MemoryStream()
    with pytest.raises(ValueError, match="receiver requires TLS 1.3"):
        receive_file_sync(
            receiver_stream,
            destination,
            compression_levels=LEVELS,
            file_key=b"N" * 32,
            expected_transport=TransportSecurityProfile.NONE,
            security_policy=policy,
            transport_evidence=evidence,
        )
    assert receiver_stream.buffer == b""
    assert not destination.exists()


def test_tcp_tls13_loopback_transfers_actual_bytes(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    destination = tmp_path / "tls-received.bin"
    source.write_bytes(os.urandom(256 * 1024))
    report = run_tls_loopback_transfer(
        source,
        destination,
        artifact_dir=tmp_path / "tls-artifacts",
        superblock_size=1048576,
        compression_levels=LEVELS,
        file_key=b"T" * 32,
        security_policy=VERIFIED_TRANSPORT_POLICY,
    )
    assert report.result.completed
    assert report.negotiated_protocol == "TLSv1.3"
    assert report.cipher_suite.startswith("TLS_")
    assert sha256_file(source) == sha256_file(destination)
    assert report.telemetry.backend == "tcp_tls13"
    assert report.security_evidence.peer_identity_verified
    assert report.security_evidence.forward_secrecy_verified
    assert len(report.block_records) == report.blocks == 1
    assert report.block_records[0].receipt.accepted
    assert report.block_records[0].duration_s > 0
    assert "source" in report.block_records[0].transport_metrics
    with pytest.raises(SecurityPolicyViolation, match="not bound to this live channel"):
        report.security_evidence.require_channel(MemoryStream(), endpoint_role="client")


def test_block_duration_starts_after_policy_decision(tmp_path: Path) -> None:
    source = tmp_path / "decision-source.bin"
    destination = tmp_path / "decision-received.bin"
    source.write_bytes(os.urandom(32 * 1024))
    decision_finished_ns = 0

    def decision(block_id: int, data: bytes):
        nonlocal decision_finished_ns
        config = protocol_session.default_decision(block_id, data)
        decision_finished_ns = time.perf_counter_ns()
        return config

    report = run_tls_loopback_transfer(
        source,
        destination,
        artifact_dir=tmp_path / "decision-tls-artifacts",
        superblock_size=1048576,
        compression_levels=LEVELS,
        file_key=b"I" * 32,
        security_policy=VERIFIED_TRANSPORT_POLICY,
        decision=decision,
    )
    record = report.block_records[0]
    assert decision_finished_ns > 0
    assert record.started_monotonic_ns >= decision_finished_ns
    assert record.completed_monotonic_ns > record.started_monotonic_ns
    assert sha256_file(source) == sha256_file(destination)


def test_receipt_processing_time_excludes_frame_delivery_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "delayed-source.bin"
    destination = tmp_path / "delayed-received.bin"
    source.write_bytes(os.urandom(32 * 1024))
    original_receive = protocol_session.receive_sync
    delivery_delay_s = 0.2

    def delayed_receive(stream: object) -> tuple[bytes, bytes]:
        kind, payload = original_receive(stream)
        if kind == b"F":
            time.sleep(delivery_delay_s)
        return kind, payload

    monkeypatch.setattr(protocol_session, "receive_sync", delayed_receive)
    report = run_tls_loopback_transfer(
        source,
        destination,
        artifact_dir=tmp_path / "delayed-tls-artifacts",
        superblock_size=1048576,
        compression_levels=LEVELS,
        file_key=b"D" * 32,
        security_policy=VERIFIED_TRANSPORT_POLICY,
    )
    record = report.block_records[0]
    receiver_processing_s = record.receipt.processing_ns / 1_000_000_000
    assert record.duration_s - receiver_processing_s >= delivery_delay_s * 0.75
    assert sha256_file(source) == sha256_file(destination)


@pytest.mark.skipif(importlib.util.find_spec("aioquic") is None, reason="aioquic is optional")
def test_quic_tls13_loopback_transfers_actual_bytes_and_writes_qlog(tmp_path: Path) -> None:
    source = tmp_path / "source.bin"
    destination = tmp_path / "quic-received.bin"
    source.write_bytes(os.urandom(256 * 1024))
    report = run_quic_loopback_transfer(
        source,
        destination,
        artifact_dir=tmp_path / "quic-artifacts",
        superblock_size=1048576,
        compression_levels=LEVELS,
        file_key=b"Q" * 32,
        security_policy=VERIFIED_TRANSPORT_POLICY,
    )
    assert report.result.completed
    assert report.negotiated_protocol == "QUICv1/TLS1.3"
    assert report.cipher_suite != "unknown"
    assert report.qlog_path is not None and Path(report.qlog_path).is_file()
    assert sha256_file(source) == sha256_file(destination)
    assert report.raw_transport_metrics["source"] == "aioquic_recovery_read_only"
    assert report.security_evidence.peer_identity_verified
    assert report.security_evidence.forward_secrecy_verified
    assert len(report.block_records) == report.blocks == 1
    assert report.block_records[0].receipt.accepted
    assert report.block_records[0].duration_s > 0
    assert "source" in report.block_records[0].transport_metrics


def test_netem_plan_is_namespace_scoped_and_dry_run_on_unsupported_host() -> None:
    namespace = NetemNamespace("sacftest", apply=False)
    conditions = NetworkConditions(5, 100, 0.03, 20, 0.01, 0.001)
    plan = namespace.printable_plan(conditions)
    assert "ip netns add sacftest" in plan
    assert "tc qdisc replace dev vsacftesth root netem" in plan
    assert "ip netns del sacftest" in plan
    with namespace:
        namespace.apply_conditions(conditions)
    capability = detect_netem_capability()
    if not capability.is_linux:
        assert not capability.supported
        assert "Linux" in capability.reason


def test_netem_rejects_shell_metacharacters() -> None:
    with pytest.raises(ValueError, match="namespace name"):
        NetemNamespace("bad;rm", apply=False)


def test_linux_netem_plan_uses_three_namespaces_and_shapes_both_directions() -> None:
    topology = LinuxNetemTopology("sacft", apply=False)
    conditions = NetworkConditions(8, 75, 0.04, 10, 0.01, 0.002)
    plan = topology.printable_plan(conditions)
    assert "ip netns add sacftc" in plan
    assert "ip netns add sacftr" in plan
    assert "ip netns add sacfts" in plan
    assert shlex.join((
        "ip", "netns", "exec", "sacftr", topology.tc_binary,
        "qdisc", "replace", "dev", "sacftrc",
    )) in plan
    assert shlex.join((
        "ip", "netns", "exec", "sacftr", topology.tc_binary,
        "qdisc", "replace", "dev", "sacftrs",
    )) in plan
    assert "net.ipv4.ip_forward=1" in plan
    assert topology.server_ip == "10.241.2.2"


def test_linux_netem_does_not_delete_a_preexisting_namespace(monkeypatch: pytest.MonkeyPatch) -> None:
    topology = LinuxNetemTopology("owned", apply=True)
    topology.capability = NetemCapability(
        True,
        True,
        True,
        "/sbin/ip",
        "/sbin/tc",
        "",
        "/bin/ping",
        "/sbin/sysctl",
        "/sbin/ethtool",
    )
    commands: list[tuple[str, ...]] = []

    def fail_first_create(command: tuple[str, ...], *, check: bool = True) -> None:
        commands.append(command)
        raise subprocess.CalledProcessError(1, command)

    monkeypatch.setattr(topology, "_run", fail_first_create)
    with pytest.raises(subprocess.CalledProcessError):
        topology.__enter__()
    assert commands == [("/sbin/ip", "netns", "add", "ownedc")]


def test_linux_netem_dry_run_never_creates_performance_rows(tmp_path: Path) -> None:
    config = Path(__file__).resolve().parents[1] / "configs" / "experiment_full.yaml"
    output = tmp_path / "netem-dry-run"
    args = build_netem_parser().parse_args(["--config", str(config), "--output", str(output)])
    result = run_netem(args)
    assert result["status"] == "dry_run"
    assert result["performance_results_created"] is False
    assert (output / "netem_plan.txt").is_file()
    assert not (output / "per_transfer.csv").exists()


def test_linux_netem_apply_requires_registry_for_cql_methods(tmp_path: Path) -> None:
    config = Path(__file__).resolve().parents[1] / "configs" / "experiment_full.yaml"
    output = tmp_path / "netem-apply-without-registry"
    args = build_netem_parser().parse_args([
        "--config", str(config),
        "--output", str(output),
        "--apply",
    ])
    with pytest.raises(ValueError, match="require --candidate-registry-root and --candidate-id"):
        run_netem(args)
    assert not output.exists()


def test_linux_client_command_exposes_registry_identity_only(tmp_path: Path) -> None:
    args = argparse.Namespace(
        ppo_model_dir=None,
        bc_model_path=None,
        ood_detector_path=None,
        candidate_registry_root=tmp_path / "registry",
        candidate_id="active-17",
        # Top-level CLI may retain these derived legacy attributes. They must
        # never cross the real remote subprocess boundary.
        cql_model_dir=tmp_path / "caller-selected-model",
        expected_candidate_model_hash="d" * 64,
    )
    command = ["python", "-m", "sacf_rl.experiments.remote_endpoint"]
    _append_model_args(command, args, method="OfflineQ")
    assert "--candidate-registry-root" in command
    assert command[command.index("--candidate-id") + 1] == "active-17"
    assert "--cql-model-dir" not in command
    assert "--expected-candidate-model-hash" not in command
    assert str(tmp_path / "caller-selected-model") not in command

    baseline_command = ["python", "-m", "sacf_rl.experiments.remote_endpoint"]
    _append_model_args(baseline_command, args, method="FCST")
    assert "--candidate-registry-root" not in baseline_command
    assert "--candidate-id" not in baseline_command


def test_linux_guarded_accepts_candidate_bound_ood_without_ppo_detector(tmp_path: Path) -> None:
    args = argparse.Namespace(
        ppo_model_dir=None,
        ood_detector_path=None,
    )
    assert _guarded_detector_available(args, tmp_path / "registry")
    assert not _guarded_detector_available(args, None)


def test_linux_guarded_auto_rollback_flag_reaches_only_registry_bound_client(
    tmp_path: Path,
) -> None:
    args = argparse.Namespace(
        ppo_model_dir=None,
        bc_model_path=None,
        ood_detector_path=None,
        candidate_registry_root=tmp_path / "registry",
        candidate_id="active-17",
        auto_rollback_active_candidate=True,
    )
    command = ["python", "-m", "sacf_rl.experiments.remote_endpoint"]
    _append_model_args(command, args, method="Guarded")
    assert "--auto-rollback-active-candidate" in command
    baseline = ["python", "-m", "sacf_rl.experiments.remote_endpoint"]
    _append_model_args(baseline, args, method="FCST")
    assert "--auto-rollback-active-candidate" not in baseline


def test_remote_client_parser_preserves_linux_execution_scope(tmp_path: Path) -> None:
    args = build_remote_parser().parse_args([
        "tls-client",
        "--host", "10.241.2.2",
        "--source", "source.bin",
        "--certificate", "certificate.pem",
        "--key-file", "key.bin",
        "--result-json", "result.json",
        "--trajectory-jsonl", "transitions.jsonl",
        "--method", "FCST",
        "--run-id", "parser-check",
        "--seed", "1",
        "--superblock-size", "1048576",
        "--compressibility", "0.5",
        "--entropy-bits", "6.0",
        "--execution-scope", "linux_three_namespace_netem",
        "--candidate-registry-root", str(tmp_path / "registry"),
        "--candidate-id", "candidate-17",
        *scenario_cli_arguments(),
    ])
    assert args.execution_scope == "linux_three_namespace_netem"
    assert args.scenario_id == SCENARIO_REFERENCE["scenario_id"]
    assert args.condition_hash == SCENARIO_REFERENCE["condition_hash"]
    assert args.candidate_registry_root == tmp_path / "registry"
    assert args.candidate_id == "candidate-17"


def test_remote_cql_loading_requires_registry_selected_candidate_hash(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError,
        match="candidate-registry-root and --candidate-id must be supplied together",
    ):
        _load_client_models(
            method="OfflineQ",
            ppo_model_dir=None,
            bc_model_path=None,
            candidate_registry_root=tmp_path,
            candidate_id=None,
            ood_detector_path=None,
        )


def test_remote_cql_loader_resolves_active_registry_and_binds_record_hash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sacf_rl.online.policy as policy_module
    import sacf_rl.online.registry as registry_module

    calls: dict[str, object] = {}
    bound_detector = object()

    class FakeRegistry:
        def __init__(self, root: Path) -> None:
            calls["registry_root"] = root

        def model_directory(self, candidate_id: str, *, require_active: bool = False) -> Path:
            calls["candidate_id"] = candidate_id
            calls["require_active"] = require_active
            return tmp_path / "active-model"

        def get(self, candidate_id: str) -> argparse.Namespace:
            assert candidate_id == "active-17"
            return argparse.Namespace(candidate_model_hash="c" * 64)

    class FakeOfflineQPolicy:
        def __init__(
            self,
            model_dir: Path,
            _codec: object,
            _state_builder: object,
            *,
            expected_reward_schema_hash: str,
            expected_candidate_model_hash: str,
        ) -> None:
            calls["model_dir"] = model_dir
            calls["expected_reward_schema_hash"] = expected_reward_schema_hash
            calls["expected_candidate_model_hash"] = expected_candidate_model_hash
            self.candidate_hash = expected_candidate_model_hash
            self.state_builder = StateBuilder().freeze()
            self.ood_detector = bound_detector
            self.ood_detector_hash = "e" * 64

    monkeypatch.setattr(registry_module, "CandidateRegistry", FakeRegistry)
    monkeypatch.setattr(policy_module, "OfflineQPolicy", FakeOfflineQPolicy)
    _ppo, _bc, cql, _builder, detector = _load_client_models(
        method="OfflineQ",
        ppo_model_dir=None,
        bc_model_path=None,
        candidate_registry_root=tmp_path / "registry",
        candidate_id="active-17",
        ood_detector_path=None,
    )
    assert isinstance(cql, FakeOfflineQPolicy)
    assert calls["registry_root"] == tmp_path / "registry"
    assert calls["candidate_id"] == "active-17"
    assert calls["require_active"] is True
    assert calls["expected_candidate_model_hash"] == "c" * 64
    assert detector is bound_detector

    monkeypatch.setattr(
        OODDetector,
        "load",
        staticmethod(lambda *_args, **_kwargs: argparse.Namespace(detector_hash="f" * 64)),
    )
    with pytest.raises(ValueError, match="differs from the active registry candidate binding"):
        _load_client_models(
            method="Guarded",
            ppo_model_dir=None,
            bc_model_path=None,
            candidate_registry_root=tmp_path / "registry",
            candidate_id="active-17",
            ood_detector_path=tmp_path / "unbound-detector.json",
        )


def test_remote_parser_rejects_direct_cql_path_and_hash(tmp_path: Path) -> None:
    base = [
        "tls-client",
        "--host", "10.241.2.2",
        "--source", "source.bin",
        "--certificate", "certificate.pem",
        "--key-file", "key.bin",
        "--result-json", "result.json",
        "--trajectory-jsonl", "transitions.jsonl",
        "--method", "OfflineQ",
        "--run-id", "parser-bypass",
        "--seed", "1",
        "--superblock-size", "1048576",
        "--compressibility", "0.5",
        "--entropy-bits", "6.0",
        *scenario_cli_arguments(),
    ]
    with pytest.raises(SystemExit):
        build_remote_parser().parse_args([
            *base,
            "--cql-model-dir", str(tmp_path / "model"),
            "--expected-candidate-model-hash", "c" * 64,
        ])


def test_remote_tls_endpoints_execute_two_closed_loop_blocks(tmp_path: Path) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    certificates = generate_localhost_certificate(tmp_path / "certificates")
    source = tmp_path / "source.bin"
    source.write_bytes(os.urandom(2 * 1024 * 1024))
    key_file = tmp_path / "key.bin"
    key_file.write_bytes(b"R" * 32)
    project_config = load_project_config().to_dict()
    project_config["security_policy"]["name"] = "remote-custom-sm4-only"  # type: ignore[index]
    project_config["security_policy"]["allowed_application_profiles"] = [  # type: ignore[index]
        ApplicationCryptoProfile.SM4_CBC_HMAC_SM3.value
    ]
    config_path = tmp_path / "project.yaml"
    config_path.write_text(yaml.safe_dump(project_config, sort_keys=False), encoding="utf-8")
    server_args = argparse.Namespace(
        **SCENARIO_REFERENCE,
        config=config_path,
        bind="127.0.0.1",
        port=port,
        destination=tmp_path / "received.bin",
        certificate=certificates.certificate,
        private_key=certificates.private_key,
        key_file=key_file,
        result_json=tmp_path / "server.json",
        timeout_s=30.0,
        execution_scope="linux_three_namespace_netem",
    )
    errors: list[BaseException] = []

    def serve() -> None:
        try:
            tls_server(server_args)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    time.sleep(0.1)
    client_args = argparse.Namespace(
        **SCENARIO_REFERENCE,
        config=config_path,
        host="127.0.0.1",
        port=port,
        server_name="localhost",
        source=source,
        certificate=certificates.certificate,
        key_file=key_file,
        result_json=tmp_path / "client.json",
        trajectory_jsonl=tmp_path / "transitions.jsonl",
        method="FCST",
        run_id="remote-run-0001",
        seed=17,
        superblock_size=1048576,
        compressibility=0.02,
        entropy_bits=7.9,
        ppo_model_dir=None,
        bc_model_path=None,
        ood_detector_path=None,
        timeout_s=30.0,
        execution_scope="linux_three_namespace_netem",
    )
    assert tls_client(client_args) == 0
    thread.join(timeout=30)
    assert not thread.is_alive()
    assert not errors
    payload = json.loads((tmp_path / "client.json").read_text(encoding="utf-8"))
    assert payload["status"] == "ok"
    assert len(payload["decisions"]) == 2
    assert len(payload["block_records"]) == 2
    assert len(payload["transitions"]) == 2
    assert payload["execution_scope"] == "linux_three_namespace_netem"
    assert payload["scenario"] == SCENARIO_REFERENCE
    assert {record["scenario_id"] for record in payload["transitions"]} == {
        SCENARIO_REFERENCE["scenario_id"]
    }
    assert payload["security_evidence"]["endpoint_role"] == "client"
    assert payload["security_evidence"]["peer_identity_verified"] is True
    server_payload = json.loads((tmp_path / "server.json").read_text(encoding="utf-8"))
    assert server_payload["execution_scope"] == "linux_three_namespace_netem"
    assert server_payload["scenario"] == SCENARIO_REFERENCE
    assert server_payload["security_evidence"]["endpoint_role"] == "server"
    assert server_payload["security_evidence"]["peer_identity_verified"] is False
    assert {
        record["config"]["crypto_profile"] for record in payload["block_records"]
    } == {ApplicationCryptoProfile.SM4_CBC_HMAC_SM3.value}
    expected_receipt_fields = {
        "version", "accepted", "file_id", "block_id", "config_version", "plain_bytes",
        "processing_ns", "block_sha256", "reason",
    }
    assert all(set(record["receipt"]) == expected_receipt_fields for record in payload["block_records"])
    assert sha256_file(source) == sha256_file(tmp_path / "received.bin")


@pytest.mark.skipif(importlib.util.find_spec("aioquic") is None, reason="aioquic is optional")
def test_remote_quic_endpoints_preserve_receiver_confirmed_evidence(tmp_path: Path) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = int(probe.getsockname()[1])
    certificates = generate_localhost_certificate(tmp_path / "certificates")
    source = tmp_path / "source.bin"
    source.write_bytes(os.urandom(256 * 1024))
    key_file = tmp_path / "key.bin"
    key_file.write_bytes(b"U" * 32)
    server_args = argparse.Namespace(
        **SCENARIO_REFERENCE,
        config=None,
        bind="127.0.0.1",
        port=port,
        destination=tmp_path / "received.bin",
        certificate=certificates.certificate,
        private_key=certificates.private_key,
        key_file=key_file,
        result_json=tmp_path / "server.json",
        timeout_s=30.0,
        execution_scope="linux_three_namespace_netem",
    )
    errors: list[BaseException] = []

    def serve() -> None:
        try:
            quic_server(server_args)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    time.sleep(0.15)
    client_args = argparse.Namespace(
        **SCENARIO_REFERENCE,
        config=None,
        host="127.0.0.1",
        port=port,
        server_name="localhost",
        source=source,
        certificate=certificates.certificate,
        key_file=key_file,
        result_json=tmp_path / "client.json",
        trajectory_jsonl=tmp_path / "transitions.jsonl",
        method="FCST",
        run_id="remote-quic-0001",
        seed=19,
        superblock_size=1048576,
        compressibility=0.02,
        entropy_bits=7.9,
        ppo_model_dir=None,
        bc_model_path=None,
        ood_detector_path=None,
        timeout_s=30.0,
        execution_scope="linux_three_namespace_netem",
        qlog=tmp_path / "client.qlog.json",
    )
    assert quic_client(client_args) == 0
    thread.join(timeout=30)
    assert not thread.is_alive()
    assert not errors
    payload = json.loads((tmp_path / "client.json").read_text(encoding="utf-8"))
    assert payload["status"] == "ok"
    assert payload["scenario"] == SCENARIO_REFERENCE
    assert payload["transitions"][0]["scenario_id"] == SCENARIO_REFERENCE["scenario_id"]
    assert len(payload["block_records"]) == 1
    assert payload["block_records"][0]["receipt"]["plain_bytes"] == source.stat().st_size
    assert payload["security_evidence"]["endpoint_role"] == "client"
    assert payload["security_evidence"]["peer_identity_verified"] is True
    assert payload["security_evidence"]["negotiated_protocol"] == "QUICv1/TLS1.3"
    assert payload["security_evidence"]["negotiated_quic_version"] == 1
    assert payload["transport_runtime"]["configured_supported_versions"] == [1]
    assert payload["transport_runtime"]["negotiated_version_name"] == "VERSION_1"
    assert payload["transport_runtime"]["version_pin_enforced"] is True
    assert payload["transport_runtime"]["aioquic_version"] == "1.3.0"
    server_payload = json.loads((tmp_path / "server.json").read_text(encoding="utf-8"))
    assert server_payload["execution_scope"] == "linux_three_namespace_netem"
    assert server_payload["scenario"] == SCENARIO_REFERENCE
    assert server_payload["security_evidence"]["endpoint_role"] == "server"
    assert server_payload["security_evidence"]["peer_identity_verified"] is False
    assert server_payload["security_evidence"]["negotiated_quic_version"] == 1
    assert Path(payload["qlog_path"]).is_file()
    assert sha256_file(source) == sha256_file(tmp_path / "received.bin")
