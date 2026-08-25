"""Actual localhost QUIC v1 / TLS 1.3 transfer through aioquic."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import socket
import ssl
import tempfile
import time
from typing import Mapping

from aioquic.asyncio import connect, serve
from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.logger import QuicLogger

from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.experiments.certificates import generate_localhost_certificate
from sacf_rl.experiments.protocol_session import DecisionFunction, default_decision, receive_file_async, send_file_async
from sacf_rl.experiments.telemetry_adapters import quic_read_only_snapshot
from sacf_rl.experiments.tls_transfer import DecisionSessionFactory, RealProtocolReport
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence


def _available_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


async def _run_quic(
    source: Path,
    destination: Path,
    artifact_dir: Path,
    superblock_size: int,
    compression_levels: Mapping[int, int],
    file_key: bytes,
    security_policy: SecurityPolicy,
    decision: DecisionFunction,
    decision_session_factory: DecisionSessionFactory | None,
) -> RealProtocolReport:
    artifact_dir.mkdir(parents=True, exist_ok=True)
    loop = asyncio.get_running_loop()
    result_future: asyncio.Future[object] = loop.create_future()
    client_logger = QuicLogger()
    port = _available_udp_port()
    with tempfile.TemporaryDirectory(prefix="sacf-quic-", dir=artifact_dir) as certificate_dir:
        certificates = generate_localhost_certificate(certificate_dir)
        server_configuration = QuicConfiguration(is_client=False, alpn_protocols=["sacf-rl/2"])
        server_configuration.load_cert_chain(str(certificates.certificate), str(certificates.private_key))

        async def receiver(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                server_evidence = TransportSecurityEvidence.from_quic_stream(
                    writer,
                    endpoint_role="server",
                )
                result = await receive_file_async(
                    reader,
                    writer,
                    destination,
                    compression_levels=compression_levels,
                    file_key=file_key,
                    security_policy=security_policy.for_receiving_endpoint(),
                    transport_evidence=server_evidence,
                )
                if not result_future.done():
                    result_future.set_result(result)
            except BaseException as exc:
                if not result_future.done():
                    result_future.set_exception(exc)
            finally:
                writer.close()

        def stream_handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            asyncio.create_task(receiver(reader, writer))

        server = await serve(
            "127.0.0.1",
            port,
            configuration=server_configuration,
            stream_handler=stream_handler,
        )
        client_configuration = QuicConfiguration(
            is_client=True,
            alpn_protocols=["sacf-rl/2"],
            quic_logger=client_logger,
        )
        client_configuration.verify_mode = ssl.CERT_REQUIRED
        client_configuration.load_verify_locations(cafile=str(certificates.certificate))
        client_configuration.server_name = "localhost"
        connect_started = time.perf_counter()
        try:
            async with connect(
                "127.0.0.1",
                port,
                configuration=client_configuration,
                wait_connected=True,
            ) as protocol:
                handshake_s = time.perf_counter() - connect_started
                reader, writer = await protocol.create_stream()
                security_evidence = TransportSecurityEvidence.from_quic_stream(
                    writer,
                    endpoint_role="client",
                )
                cipher_suite = security_evidence.cipher_suite
                initial_metrics = quic_read_only_snapshot(protocol)
                active_decision = decision
                block_observer = None
                if decision_session_factory is not None:
                    active_decision, block_observer = decision_session_factory(
                        security_evidence,
                        initial_metrics,
                    )
                transfer_started = time.perf_counter()
                sender = await send_file_async(
                    reader,
                    writer,
                    source,
                    superblock_size=superblock_size,
                    compression_levels=compression_levels,
                    file_key=file_key,
                    security_policy=security_policy,
                    transport_evidence=security_evidence,
                    decision=active_decision,
                    telemetry_probe=lambda: quic_read_only_snapshot(protocol),
                    on_block_complete=block_observer,
                )
                elapsed_s = time.perf_counter() - transfer_started
                raw_metrics = quic_read_only_snapshot(protocol)
                server_result = await asyncio.wait_for(result_future, timeout=60)
                if server_result != sender.result:
                    raise RuntimeError("QUIC sender and receiver results differ")
                writer.close()
        finally:
            server.close()

    qlog_path = artifact_dir / "client.qlog.json"
    qlog_path.write_text(json.dumps(client_logger.to_dict(), sort_keys=True), encoding="utf-8")
    source_size = source.stat().st_size
    final_config = sender.last_config
    telemetry = TelemetrySnapshot(
        timestamp_s=elapsed_s,
        backend="quic_tls13",
        transport="quic_v1_tls13",
        block_id=sender.blocks_sent,
        file_size_bytes=source_size,
        bytes_sent=source_size,
        bytes_acked=source_size,
        goodput_bps=source_size * 8 / max(elapsed_s, 1e-9),
        send_rate_bps=sender.bytes_framed * 8 / max(elapsed_s, 1e-9),
        srtt_ms=raw_metrics.get("srtt_ms"),  # type: ignore[arg-type]
        min_rtt_ms=raw_metrics.get("min_rtt_ms"),  # type: ignore[arg-type]
        rttvar_ms=raw_metrics.get("rttvar_ms"),  # type: ignore[arg-type]
        pto_count=raw_metrics.get("pto_count"),  # type: ignore[arg-type]
        cwnd_bytes=raw_metrics.get("cwnd_bytes"),  # type: ignore[arg-type]
        bytes_in_flight=raw_metrics.get("bytes_in_flight"),  # type: ignore[arg-type]
        current_compression_id=final_config.compression_id if final_config else 0,
        current_fragment_size=final_config.fragment_size if final_config else 65536,
        current_crypto_profile=final_config.crypto_profile.value if final_config else "NONE",
    )
    return RealProtocolReport(
        transport="QUIC",
        negotiated_protocol=security_evidence.negotiated_protocol,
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
        qlog_path=str(qlog_path),
    )


def run_quic_loopback_transfer(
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
    """Synchronous entry point for one actual QUIC transfer."""

    return asyncio.run(
        _run_quic(
            Path(source),
            Path(destination),
            Path(artifact_dir),
            superblock_size,
            compression_levels,
            file_key,
            security_policy,
            decision,
            decision_session_factory,
        )
    )
