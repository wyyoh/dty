from __future__ import annotations

import argparse
from pathlib import Path
import socket
import struct
import subprocess
from types import SimpleNamespace

import pytest

from sacf_rl.data_plane.models import ApplicationCryptoProfile, BlockConfig
from sacf_rl.data_plane.protocol import BlockReceipt, PROTOCOL_VERSION
from sacf_rl.experiments.netem import (
    LinuxNetemTopology,
    NetemCapability,
    NetemCommandError,
    detect_netem_capability,
)
from sacf_rl.experiments.remote_endpoint import (
    _candidate_evaluation_request,
    _checkpoint_observer,
    _failure_envelope,
    _load_client_models,
)
from sacf_rl.experiments import telemetry_adapters
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH
from sacf_rl.rl.network import NetworkConditions


def _tcp_info_bytes(length: int = 232) -> bytes:
    raw = bytearray(length)
    struct.pack_into("=8B", raw, 0, 1, 0, 0, 0, 0, 0, 0, 0)
    prefix = [0] * 24
    prefix[0] = 200_000
    prefix[2] = 1_400
    prefix[4] = 3
    prefix[15] = 42_000
    prefix[16] = 7_000
    prefix[18] = 10
    prefix[23] = 4
    struct.pack_into("=24I", raw, 8, *prefix)
    if length >= 112:
        struct.pack_into("=Q", raw, 104, 250_000)
    if length >= 128:
        struct.pack_into("=Q", raw, 120, 12_345)
    if length >= 152:
        struct.pack_into("=I", raw, 148, 25_000)
    if length >= 168:
        struct.pack_into("=Q", raw, 160, 125_000)
    if length >= 216:
        struct.pack_into("=Q", raw, 208, 4_321)
    return bytes(raw)


def test_tcp_info_extended_fields_decode_units_and_preserve_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(socket, "TCP_INFO", 11, raising=False)
    extended = SimpleNamespace(getsockopt=lambda *_args: _tcp_info_bytes())
    result = telemetry_adapters.tcp_info_snapshot(extended)
    assert result["srtt_ms"] == 42
    assert result["min_rtt_ms"] == 25
    assert result["bytes_acked"] == 12_345
    assert result["bytes_retrans"] == 4_321
    assert result["pacing_rate_bps"] == 2_000_000
    assert result["delivery_rate_bps"] == 1_000_000

    prefix_only = SimpleNamespace(getsockopt=lambda *_args: _tcp_info_bytes(104))
    result = telemetry_adapters.tcp_info_snapshot(prefix_only)
    assert result["min_rtt_ms"] is None
    assert result["bytes_acked"] is None
    assert result["bytes_retrans"] is None
    assert result["pacing_rate_bps"] is None
    assert result["delivery_rate_bps"] is None


def test_quic_private_metrics_never_invent_missing_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(telemetry_adapters, "aioquic_runtime_version", lambda: "1.3.0")
    loss = SimpleNamespace(
        congestion_window=12_000,
        bytes_in_flight=1_200,
        _rtt_smoothed=0.04,
        _rtt_min=0.02,
        _rtt_variance=0.005,
        _pto_count=7,
    )
    protocol = SimpleNamespace(_quic=SimpleNamespace(_loss=loss))
    result = telemetry_adapters.quic_read_only_snapshot(protocol)
    assert result["aioquic_version"] == "1.3.0"
    assert result["pto_count"] is None
    assert result["pto_backoff_count"] == 7
    assert result["bytes_retrans"] is None
    assert result["delivery_rate_bps"] is None
    assert result["pacing_rate_bps"] is None


def test_aioquic_version_pin_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(telemetry_adapters, "aioquic_runtime_version", lambda: "1.4.0")
    with pytest.raises(RuntimeError, match="aioquic==1.3.0"):
        telemetry_adapters.require_pinned_aioquic()


def test_netem_uses_distinct_direction_seeds_and_truthful_loss_semantics() -> None:
    topology = LinuxNetemTopology("proof", apply=False)
    conditions = NetworkConditions(8, 75, 0.04, 10, 0.01, 0.002)
    commands = topology.condition_commands(conditions, random_seed=20260821)
    assert len(commands) == 2
    first_seed = commands[0][commands[0].index("seed") + 1]
    second_seed = commands[1][commands[1].index("seed") + 1]
    assert first_seed != second_seed
    assert "loss random 4.000000% 25%" in " ".join(commands[0])
    assert topology.loss_semantics() == {
        "tc_loss_model": "correlated_random",
        "loss_correlation_percent": 25.0,
        "profile_burst_semantics": "correlated-window",
        "gilbert_elliott": False,
    }


def test_condition_attestation_reads_qdisc_without_probe_traffic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    topology = LinuxNetemTopology("proof", apply=True)
    topology._created = True
    conditions = NetworkConditions(8, 75, 0.04, 10, 0.01, 0.002)
    monkeypatch.setattr(
        topology,
        "_run",
        lambda command, *, check=True: subprocess.CompletedProcess(command, 0, "", ""),
    )
    topology.apply_conditions(conditions, random_seed=20260821)
    expected = topology.directional_seeds(20260821)
    commands: list[tuple[str, ...]] = []

    def fake_execute(
        namespace: str,
        command: tuple[str, ...],
        *,
        check: bool = True,
        timeout: float = 300.0,
    ) -> subprocess.CompletedProcess[str]:
        assert namespace == topology.router
        assert command[1:5] == ("-s", "qdisc", "show", "dev")
        commands.append(command)
        direction = "server_to_client" if command[-1].endswith("rc") else "client_to_server"
        output = f"qdisc netem 8001: root refcnt 2 limit 20000 seed {expected[direction]}\n"
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(topology, "execute", fake_execute)
    attestation = topology.condition_attestation()
    assert len(commands) == 2
    assert all(
        value["matched"] is True
        for value in attestation["qdisc_seed_attestation"].values()
    )
    assert "ping" not in attestation


def test_netem_command_error_exposes_stderr(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            ["tc"], 2, stdout="usage", stderr="What is seed?"
        ),
    )
    with pytest.raises(NetemCommandError, match="What is seed"):
        LinuxNetemTopology._run(("tc", "qdisc", "replace"))


def test_explicit_tc_override_never_falls_back_to_system_binary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("SACF_TC_BINARY", "relative/tc")
    monkeypatch.setattr("shutil.which", lambda name: f"/system/{name}")
    capability = detect_netem_capability()
    assert capability.tc_path is None
    assert "must be an absolute path" in capability.reason
    assert "fallback is disabled" in capability.reason


def test_seed_probe_fails_closed_and_retains_diagnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    topology = LinuxNetemTopology("probe", apply=True)

    def fake_run(command: tuple[str, ...], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        if "seed" in command:
            return subprocess.CompletedProcess(command, 2, "", 'What is "seed"?')
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(topology, "_run", fake_run)
    with pytest.raises(RuntimeError, match="fail closed"):
        topology._probe_netem_seed_support()
    assert topology.seed_capability_evidence["seed_syntax_supported"] is False
    assert "seed" in str(topology.seed_capability_evidence["stderr"])


def test_setup_failure_removes_only_created_root_veths_and_namespaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    topology = LinuxNetemTopology("leak", apply=True)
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
    calls: list[tuple[str, ...]] = []

    def fake_run(command: tuple[str, ...], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[:4] == ("/sbin/ip", "link", "add", "leaks0"):
            raise subprocess.CalledProcessError(2, command, stderr="synthetic failure")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(topology, "_run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        topology.__enter__()
    assert ("/sbin/ip", "link", "del", "leakc0") in calls
    assert ("/sbin/ip", "link", "del", "leakrc") in calls
    assert ("/sbin/ip", "netns", "del", "leakc") in calls
    assert ("/sbin/ip", "netns", "del", "leakr") in calls
    assert ("/sbin/ip", "netns", "del", "leaks") in calls


def test_block_checkpoint_and_failure_envelope_retain_partial_evidence(tmp_path: Path) -> None:
    result_path = tmp_path / "client.json"
    trajectory_path = tmp_path / "transitions.jsonl"
    args = argparse.Namespace(
        result_json=result_path,
        trajectory_jsonl=trajectory_path,
        qlog=tmp_path / "partial.qlog.json",
        execution_scope="linux_three_namespace_netem",
        candidate_id=None,
        candidate_evaluation_authorization_hash=None,
        **{
            "scenario_id": "checkpoint-test",
            "condition_hash": "a" * 64,
            "condition_hash_domain": "condition-v1",
            "netem_schedule_hash": "b" * 64,
            "netem_schedule_hash_domain": "schedule-v1",
            "domain_label": "held_out",
            "comparison_seed": 17,
        },
    )
    policy = SimpleNamespace(
        decisions=[],
        transitions=[],
        policy_version="baseline:FCST",
        reward_schema_hash="c" * 64,
    )
    session = SimpleNamespace(
        policy=policy,
        initial_snapshot=SimpleNamespace(to_dict=lambda: {"block_id": 0}),
        initial_transport_metrics={},
        trajectory_buffer=None,
        outcome_snapshots=[],
        runtime_audit_metrics=[],
        network_profile="burst_loss",
        cql_policy=None,
        guard_registry_events=[],
    )
    evidence = SimpleNamespace(
        profile=SimpleNamespace(value="TLS13"),
        capabilities=SimpleNamespace(to_dict=lambda: {"confidentiality": True}),
        negotiated_protocol="TLSv1.3",
        cipher_suite="TLS_AES_256_GCM_SHA384",
        peer_identity_verified=True,
        forward_secrecy_verified=True,
        evidence_source="test",
        endpoint_role="client",
        test_only=False,
    )
    config = BlockConfig(0, 65536, ApplicationCryptoProfile.AES_256_GCM, 1)
    receipt = BlockReceipt(
        PROTOCOL_VERSION,
        "checkpoint-test",
        0,
        1,
        True,
        1024,
        100,
        "d" * 64,
        "",
    )
    record = SimpleNamespace(
        block_id=0,
        config=config,
        started_monotonic_ns=10,
        completed_monotonic_ns=20,
        duration_s=1e-8,
        bytes_framed=1200,
        receipt=receipt,
        transport_metrics={"source": "linux_tcp_info"},
    )
    observer, records, checkpoint_writer = _checkpoint_observer(
        args=args,
        session=session,
        evidence=evidence,
        delegate=lambda _record: None,
        scenario={key: getattr(args, key) for key in (
            "scenario_id",
            "condition_hash",
            "condition_hash_domain",
            "netem_schedule_hash",
            "netem_schedule_hash_domain",
            "domain_label",
            "comparison_seed",
        )},
        timing={"client_transfer_start_monotonic_ns": 1},
        transport_runtime={"implementation": "python_ssl"},
        qlog_logger=SimpleNamespace(to_dict=lambda: {"traces": [{"events": []}]}),
    )
    observer(record)
    checkpoint_writer.close()
    assert records == [record]
    assert checkpoint_writer.persistence_s >= 0
    assert checkpoint_writer.completed_writes == 1
    partial = __import__("json").loads(result_path.read_text(encoding="utf-8"))
    assert partial["status"] == "partial"
    assert partial["execution_scope"] == "linux_three_namespace_netem"
    assert partial["completed_blocks"] == 1
    assert partial["block_records"][0]["receipt"]["block_sha256"] == "d" * 64
    assert trajectory_path.is_file()
    assert args.qlog.is_file()
    assert (tmp_path / "block_checkpoints" / "block-00000000.json").is_file()

    _failure_envelope(
        args,
        RuntimeError("later block failed"),
        role="client",
        transport="tcp_tls13",
    )
    failed = __import__("json").loads(result_path.read_text(encoding="utf-8"))
    assert failed["status"] == "failed"
    assert failed["execution_scope"] == "linux_three_namespace_netem"
    assert failed["partial"] is True
    assert failed["completed_blocks"] == 1
    assert failed["block_records"] == partial["block_records"]
    assert failed["failure"]["message"] == "later block failed"


def test_candidate_authorization_requires_explicit_held_out_netem_mode() -> None:
    args = argparse.Namespace(
        candidate_evaluation=False,
        candidate_evaluation_authorization_hash="a" * 64,
        candidate_registry_root=Path("registry"),
        candidate_id="candidate-1",
        method="OfflineQ",
        auto_rollback_active_candidate=False,
        execution_scope="linux_three_namespace_netem",
        **{
            "scenario_id": "candidate-evaluation",
            "condition_hash": "b" * 64,
            "condition_hash_domain": "condition-v1",
            "netem_schedule_hash": "c" * 64,
            "netem_schedule_hash_domain": "schedule-v1",
            "domain_label": "held_out",
            "comparison_seed": 17,
        },
    )
    with pytest.raises(PermissionError, match="explicit --candidate-evaluation"):
        _candidate_evaluation_request(args, transport="tcp_tls13")
    args.candidate_evaluation = True
    enabled, authorization_hash, transport = _candidate_evaluation_request(
        args,
        transport="tcp_tls13",
    )
    assert enabled is True
    assert authorization_hash == "a" * 64
    assert transport == "tls"
    args.domain_label = "training"
    with pytest.raises(PermissionError, match="domain_label=held_out"):
        _candidate_evaluation_request(args, transport="tcp_tls13")


def test_candidate_evaluation_loader_uses_registry_capability_exactly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sacf_rl.online.policy as policy_module
    import sacf_rl.online.registry as registry_module

    calls: dict[str, object] = {}
    authorization = SimpleNamespace(
        candidate_id="candidate-1",
        candidate_model_hash="d" * 64,
        reward_schema_hash=DURATION_REWARD_SCHEMA_HASH,
    )

    class FakeRegistry:
        def __init__(self, root: Path) -> None:
            calls["root"] = root

        def load_candidate_evaluation_authorization(self, value: str) -> object:
            calls["authorization_hash"] = value
            return authorization

        def model_directory(self, *_args: object, **_kwargs: object) -> Path:
            raise AssertionError("candidate evaluation must not use active deployment lookup")

    class FakeOfflineQPolicy:
        candidate_hash = authorization.candidate_model_hash
        state_builder = StateBuilder().freeze()
        ood_detector = None
        ood_detector_hash = "e" * 64

        @classmethod
        def from_candidate_evaluation(
            cls,
            registry: object,
            supplied_authorization: object,
            **kwargs: object,
        ) -> "FakeOfflineQPolicy":
            calls["registry"] = registry
            calls["authorization"] = supplied_authorization
            calls.update(kwargs)
            return cls()

    monkeypatch.setattr(registry_module, "CandidateRegistry", FakeRegistry)
    monkeypatch.setattr(policy_module, "OfflineQPolicy", FakeOfflineQPolicy)
    _ppo, _bc, cql, _builder, _detector = _load_client_models(
        method="OfflineQ",
        ppo_model_dir=None,
        bc_model_path=None,
        candidate_registry_root=tmp_path / "registry",
        candidate_id="candidate-1",
        ood_detector_path=None,
        candidate_evaluation=True,
        candidate_evaluation_authorization_hash="a" * 64,
        execution_scope="linux_three_namespace_netem",
        domain_label="held_out",
        registry_transport="quic",
    )
    assert isinstance(cql, FakeOfflineQPolicy)
    assert calls["authorization_hash"] == "a" * 64
    assert calls["authorization"] is authorization
    assert calls["execution_scope"] == "linux_three_namespace_netem"
    assert calls["domain_label"] == "held_out"
    assert calls["transport"] == "quic"

    authorization.candidate_id = "candidate-2"
    with pytest.raises(PermissionError, match="belongs to another candidate"):
        _load_client_models(
            method="OfflineQ",
            ppo_model_dir=None,
            bc_model_path=None,
            candidate_registry_root=tmp_path / "registry",
            candidate_id="candidate-1",
            ood_detector_path=None,
            candidate_evaluation=True,
            candidate_evaluation_authorization_hash="a" * 64,
            execution_scope="linux_three_namespace_netem",
            domain_label="held_out",
            registry_transport="quic",
        )
