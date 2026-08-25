"""Actual localhost TCP/TLS 1.3 transfer using the SACF application protocol."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import queue
import socket
import ssl
import tempfile
import threading
import time
from typing import Callable, Mapping

from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.data_plane.models import TransportSecurityProfile
from sacf_rl.data_plane.protocol import TransferResult
from sacf_rl.experiments.certificates import generate_localhost_certificate
from sacf_rl.experiments.protocol_session import (
    BlockObserver,
    BlockSessionRecord,
    DecisionFunction,
    SenderSessionResult,
    default_decision,
    receive_file_sync,
    send_file_sync,
)
from sacf_rl.experiments.telemetry_adapters import tcp_info_snapshot
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence


@dataclass(frozen=True, slots=True)
class RealProtocolReport:
    transport: str
    negotiated_protocol: str
    cipher_suite: str
    elapsed_s: float
    handshake_s: float
    bytes_framed: int
    blocks: int
    result: TransferResult
    telemetry: TelemetrySnapshot
    raw_transport_metrics: dict[str, object]
    security_evidence: TransportSecurityEvidence
    block_records: tuple[BlockSessionRecord, ...] = ()
    qlog_path: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "transport": self.transport,
            "negotiated_protocol": self.negotiated_protocol,
            "cipher_suite": self.cipher_suite,
            "elapsed_s": self.elapsed_s,
            "handshake_s": self.handshake_s,
            "bytes_framed": self.bytes_framed,
            "blocks": self.blocks,
            "result": {
                "completed": self.result.completed,
                "bytes_written": self.result.bytes_written,
                "source_sha256": self.result.source_sha256,
                "destination_sha256": self.result.destination_sha256,
            },
            "telemetry": self.telemetry.to_dict(),
            "raw_transport_metrics": self.raw_transport_metrics,
            "security_evidence": {
                "profile": self.security_evidence.profile.value,
                "capabilities": self.security_evidence.capabilities.to_dict(),
                "negotiated_protocol": self.security_evidence.negotiated_protocol,
                "cipher_suite": self.security_evidence.cipher_suite,
                "peer_identity_verified": self.security_evidence.peer_identity_verified,
                "forward_secrecy_verified": self.security_evidence.forward_secrecy_verified,
                "evidence_source": self.security_evidence.evidence_source,
                "endpoint_role": self.security_evidence.endpoint_role,
                "test_only": self.security_evidence.test_only,
            },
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
                        "file_id": record.receipt.file_id,
                        "block_id": record.receipt.block_id,
                        "config_version": record.receipt.config_version,
                        "accepted": record.receipt.accepted,
                        "plain_bytes": record.receipt.plain_bytes,
                        "processing_ns": record.receipt.processing_ns,
                        "block_sha256": record.receipt.block_sha256,
                        "reason": record.receipt.reason,
                    },
                    "transport_metrics": dict(record.transport_metrics),
                }
                for record in self.block_records
            ],
            "qlog_path": self.qlog_path,
        }


DecisionSessionFactory = Callable[
    [TransportSecurityEvidence, Mapping[str, object]],
    tuple[DecisionFunction, BlockObserver | None],
]


def _server_context(certificate: Path, private_key: Path) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.maximum_version = ssl.TLSVersion.TLSv1_3
    context.load_cert_chain(certificate, private_key)
    return context


def _client_context(certificate: Path) -> ssl.SSLContext:
    context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=str(certificate))
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.maximum_version = ssl.TLSVersion.TLSv1_3
    context.check_hostname = True
    context.verify_mode = ssl.CERT_REQUIRED
    return context


def _tls_tag_bits(cipher_suite: str) -> int:
    """Return the TLS 1.3 AEAD tag size for the actually negotiated suite."""

    if cipher_suite == "TLS_AES_128_CCM_8_SHA256":
        return 64
    if cipher_suite.startswith(("TLS_AES_", "TLS_CHACHA20_")):
        return 128
    raise ValueError(f"unsupported TLS 1.3 cipher suite: {cipher_suite}")


def run_tls_loopback_transfer(
    source: str | Path,
    destination: str | Path,
    *,
    artifact_dir: str | Path,
    superblock_size: int,
    compression_levels: Mapping[int, int],
    file_key: bytes,
    security_policy: SecurityPolicy,
    decision: DecisionFunction = default_decision,
    decision_session_factory: DecisionSessionFactory | None = None,
) -> RealProtocolReport:
    """Run client and server over a real TLS 1.3 socket and return measured evidence."""

    artifact_path = Path(artifact_dir)
    artifact_path.mkdir(parents=True, exist_ok=True)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(60)
    port = listener.getsockname()[1]
    server_outcome: queue.Queue[TransferResult | BaseException] = queue.Queue(maxsize=1)

    with tempfile.TemporaryDirectory(prefix="sacf-tls-", dir=artifact_path) as certificate_dir:
        certificates = generate_localhost_certificate(certificate_dir)
        server_context = _server_context(certificates.certificate, certificates.private_key)

        def server_worker() -> None:
            try:
                connection, _address = listener.accept()
                connection.settimeout(60)
                with connection, server_context.wrap_socket(connection, server_side=True) as secure:
                    server_evidence = TransportSecurityEvidence.from_tls_socket(
                        secure,
                        endpoint_role="server",
                    )
                    result = receive_file_sync(
                        secure,
                        destination,
                        compression_levels=compression_levels,
                        file_key=file_key,
                        expected_transport=TransportSecurityProfile.TLS13,
                        security_policy=security_policy.for_receiving_endpoint(),
                        transport_evidence=server_evidence,
                    )
                server_outcome.put(result)
            except BaseException as exc:
                server_outcome.put(exc)

        thread = threading.Thread(target=server_worker, name="sacf-tls-server", daemon=True)
        thread.start()
        raw = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        raw.settimeout(60)
        connect_started = time.perf_counter()
        try:
            raw.connect(("127.0.0.1", port))
            with _client_context(certificates.certificate).wrap_socket(raw, server_hostname="localhost") as secure_client:
                handshake_s = time.perf_counter() - connect_started
                cipher = secure_client.cipher()
                cipher_suite = cipher[0] if cipher else "unknown"
                negotiated = secure_client.version() or "unknown"
                security_evidence = TransportSecurityEvidence.from_tls_socket(
                    secure_client,
                    endpoint_role="client",
                )
                initial_metrics = tcp_info_snapshot(secure_client)
                active_decision = decision
                block_observer: BlockObserver | None = None
                if decision_session_factory is not None:
                    active_decision, block_observer = decision_session_factory(
                        security_evidence,
                        initial_metrics,
                    )
                transfer_started = time.perf_counter()
                sender: SenderSessionResult = send_file_sync(
                    secure_client,
                    source,
                    superblock_size=superblock_size,
                    compression_levels=compression_levels,
                    file_key=file_key,
                    transport_profile=TransportSecurityProfile.TLS13,
                    security_policy=security_policy,
                    transport_evidence=security_evidence,
                    decision=active_decision,
                    telemetry_probe=lambda: tcp_info_snapshot(secure_client),
                    on_block_complete=block_observer,
                )
                elapsed_s = time.perf_counter() - transfer_started
                raw_metrics = tcp_info_snapshot(secure_client)
        finally:
            listener.close()
        thread.join(timeout=60)
        if thread.is_alive():
            raise TimeoutError("TLS server did not terminate")
        outcome = server_outcome.get(timeout=1)
        if isinstance(outcome, BaseException):
            raise RuntimeError("TLS receiver failed") from outcome
        if outcome != sender.result:
            raise RuntimeError("TLS sender and receiver results differ")

    source_size = Path(source).stat().st_size
    final_config = sender.last_config
    initial_retransmissions = initial_metrics.get("retransmissions")
    final_retransmissions = raw_metrics.get("retransmissions")
    retransmissions_delta = (
        int(final_retransmissions) - int(initial_retransmissions)
        if isinstance(initial_retransmissions, int)
        and not isinstance(initial_retransmissions, bool)
        and isinstance(final_retransmissions, int)
        and not isinstance(final_retransmissions, bool)
        and final_retransmissions >= initial_retransmissions
        else None
    )
    telemetry = TelemetrySnapshot(
        timestamp_s=elapsed_s,
        backend="tcp_tls13",
        transport="tcp_tls13",
        block_id=sender.blocks_sent,
        file_size_bytes=source_size,
        bytes_sent=source_size,
        bytes_acked=source_size,
        goodput_bps=source_size * 8 / max(elapsed_s, 1e-9),
        send_rate_bps=sender.bytes_framed * 8 / max(elapsed_s, 1e-9),
        srtt_ms=raw_metrics.get("srtt_ms"),  # type: ignore[arg-type]
        min_rtt_ms=raw_metrics.get("min_rtt_ms"),  # type: ignore[arg-type]
        rttvar_ms=raw_metrics.get("rttvar_ms"),  # type: ignore[arg-type]
        retransmissions=retransmissions_delta,
        cwnd_bytes=raw_metrics.get("cwnd_bytes"),  # type: ignore[arg-type]
        bytes_in_flight=raw_metrics.get("bytes_in_flight"),  # type: ignore[arg-type]
        current_compression_id=final_config.compression_id if final_config else 0,
        current_fragment_size=final_config.fragment_size if final_config else 65536,
        current_crypto_profile=final_config.crypto_profile.value if final_config else "NONE",
    )
    return RealProtocolReport(
        transport="TCP/TLS",
        negotiated_protocol=negotiated,
        cipher_suite=cipher_suite,
        elapsed_s=elapsed_s,
        handshake_s=handshake_s,
        bytes_framed=sender.bytes_framed,
        blocks=sender.blocks_sent,
        result=sender.result,
        telemetry=telemetry,
        raw_transport_metrics={str(key): value for key, value in raw_metrics.items()},
        security_evidence=security_evidence,
        block_records=sender.block_records,
    )
