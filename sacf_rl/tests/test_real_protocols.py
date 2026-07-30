from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import pytest

from sacf_rl.common.hashing import sha256_file
from sacf_rl.experiments.netem import NetemNamespace, detect_netem_capability
from sacf_rl.experiments.quic_transfer import run_quic_loopback_transfer
from sacf_rl.experiments.tls_transfer import run_tls_loopback_transfer
from sacf_rl.experiments.wire import receive_sync, send_sync
from sacf_rl.rl.network import NetworkConditions


LEVELS = {0: 0, 1: 1, 2: 6, 3: 15}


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
    )
    assert report.result.completed
    assert report.negotiated_protocol == "TLSv1.3"
    assert report.cipher_suite.startswith("TLS_")
    assert sha256_file(source) == sha256_file(destination)
    assert report.telemetry.backend == "tcp_tls13"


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
    )
    assert report.result.completed
    assert report.negotiated_protocol == "QUICv1/TLS1.3"
    assert report.cipher_suite != "unknown"
    assert report.qlog_path is not None and Path(report.qlog_path).is_file()
    assert sha256_file(source) == sha256_file(destination)
    assert report.raw_transport_metrics["source"] == "aioquic_recovery_read_only"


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

