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
from typing import Mapping

from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.data_plane.models import TransportSecurityProfile
from sacf_rl.data_plane.protocol import TransferResult
from sacf_rl.experiments.certificates import generate_localhost_certificate
from sacf_rl.experiments.protocol_session import DecisionFunction, SenderSessionResult, default_decision, receive_file_sync, send_file_sync
from sacf_rl.experiments.telemetry_adapters import tcp_info_snapshot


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
            "qlog_path": self.qlog_path,
        }


def _server_context(certificate: Path, private_key: Path) -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.maximum_version = ssl.TLSVersion.TLSv1_3
    context.load_cert_chain(certificate, private_key)
    return context


def _client_context() -> ssl.SSLContext:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.maximum_version = ssl.TLSVersion.TLSv1_3
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def run_tls_loopback_transfer(
    source: str | Path,
    destination: str | Path,
    *,
    artifact_dir: str | Path,
    superblock_size: int,
    compression_levels: Mapping[int, int],
    file_key: bytes,
    decision: DecisionFunction = default_decision,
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
                    result = receive_file_sync(
                        secure,
                        destination,
                        compression_levels=compression_levels,
                        file_key=file_key,
                        expected_transport=TransportSecurityProfile.TLS13,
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
            with _client_context().wrap_socket(raw, server_hostname="localhost") as secure_client:
                handshake_s = time.perf_counter() - connect_started
                transfer_started = time.perf_counter()
                sender: SenderSessionResult = send_file_sync(
                    secure_client,
                    source,
                    superblock_size=superblock_size,
                    compression_levels=compression_levels,
                    file_key=file_key,
                    transport_profile=TransportSecurityProfile.TLS13,
                    decision=decision,
                )
                elapsed_s = time.perf_counter() - transfer_started
                cipher = secure_client.cipher()
                cipher_suite = cipher[0] if cipher else "unknown"
                negotiated = secure_client.version() or "unknown"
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
    telemetry = TelemetrySnapshot(
        timestamp_s=elapsed_s,
        backend="tcp_tls13",
        transport="tcp_tls13",
        block_id=max(sender.blocks_sent - 1, 0),
        file_size_bytes=source_size,
        bytes_sent=source_size,
        bytes_acked=source_size,
        goodput_bps=source_size * 8 / max(elapsed_s, 1e-9),
        send_rate_bps=sender.bytes_framed * 8 / max(elapsed_s, 1e-9),
        srtt_ms=raw_metrics.get("srtt_ms"),  # type: ignore[arg-type]
        rttvar_ms=raw_metrics.get("rttvar_ms"),  # type: ignore[arg-type]
        retransmissions=raw_metrics.get("retransmissions"),  # type: ignore[arg-type]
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
    )
