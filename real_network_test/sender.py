"""Sender for localhost ACFE real-network validation."""

from __future__ import annotations

import argparse
import json
import socket
import time
import zlib
from pathlib import Path
from typing import Any

from src.environment import NetworkEnvironment
from src.fragmentation import KB
from src.optimizer import ACFEOptimizer, ACFECandidateResult

from .crypto_adapter import DEFAULT_KEY, encrypt_fragment
from .network_emulator import ApplicationNetworkEmulator
from .protocol import recv_message, send_message, sha256_bytes


ZLIB_LEVEL_BY_COMPRESSION_LEVEL = {
    0: None,
    1: 1,
    2: 6,
    3: 9,
}
FCST_ENCRYPTION_BY_SECURITY_LEVEL = {
    1: "SM4-CTR",
    2: "SM4-GCM",
    3: "TLS13-SM4-GCM-SM3",
}


def compress_payload(data: bytes, compression_level: int) -> bytes:
    """Compress payload according to the selected ACFE compression level."""

    zlib_level = ZLIB_LEVEL_BY_COMPRESSION_LEVEL[compression_level]
    if zlib_level is None:
        return data
    return zlib.compress(data, level=zlib_level)


def split_fragments(data: bytes, fragment_size: int) -> list[bytes]:
    """Split bytes into ordered fragments."""

    return [data[offset : offset + fragment_size] for offset in range(0, len(data), fragment_size)] or [b""]


def select_strategy(
    *,
    scheme_name: str,
    file_size_bytes: int,
    bandwidth_MBps: float,
    rtt_ms: float,
    loss_rate: float,
    security_req: int,
) -> ACFECandidateResult:
    """Select ACFE or FCST strategy for a real transfer."""

    optimizer = ACFEOptimizer()
    environment = NetworkEnvironment(
        bandwidth_MBps=bandwidth_MBps,
        rtt_ms=rtt_ms,
        loss_rate=loss_rate,
    )
    if scheme_name == "ACFE":
        return optimizer.optimize(
            file_size_bytes=file_size_bytes,
            environment=environment,
            security_req=security_req,
        ).best_strategy
    if scheme_name == "FCST":
        return optimizer.evaluate_strategy(
            file_size_bytes=file_size_bytes,
            environment=environment,
            compression_level=1,
            fragment_size_bytes=64 * KB,
            encryption_mode=FCST_ENCRYPTION_BY_SECURITY_LEVEL[security_req],
            security_req=security_req,
        )
    raise ValueError("scheme_name must be ACFE or FCST for the real-network test.")


def _send_with_retry(
    sock: socket.socket,
    message: dict[str, Any],
    *,
    emulator: ApplicationNetworkEmulator,
    max_retries: int,
    expected_ack_type: str = "ACK",
    expected_seq: int | None = None,
) -> tuple[int, dict[str, Any]]:
    """Send one message with application-layer drop simulation and retries."""

    for attempt in range(1, max_retries + 2):
        emulator.wait()
        if emulator.should_drop():
            continue
        send_message(sock, message)
        try:
            response = recv_message(sock)
        except (socket.timeout, ConnectionError):
            continue
        if response.get("type") != expected_ack_type:
            continue
        if expected_seq is not None and response.get("seq") != expected_seq:
            continue
        return attempt, response
    raise TimeoutError(f"Message delivery failed after {max_retries + 1} attempts.")


def run_transfer(
    *,
    file_path: Path,
    scheme_name: str,
    host: str = "127.0.0.1",
    port: int = 5001,
    bandwidth_MBps: float = 10.0,
    rtt_ms: float = 50.0,
    loss_rate: float = 0.01,
    security_req: int = 2,
    delay_ms: float = 0.0,
    emulator_loss_rate: float | None = None,
    max_retries: int = 20,
    socket_timeout: float = 5.0,
    key: bytes = DEFAULT_KEY,
) -> dict[str, Any]:
    """Run one localhost transfer and return measured metrics."""

    file_path = Path(file_path)
    original_data = file_path.read_bytes()
    original_hash = sha256_bytes(original_data)
    strategy = select_strategy(
        scheme_name=scheme_name,
        file_size_bytes=len(original_data),
        bandwidth_MBps=bandwidth_MBps,
        rtt_ms=rtt_ms,
        loss_rate=loss_rate,
        security_req=security_req,
    )

    start_time = time.perf_counter()
    compressed_payload = compress_payload(
        original_data,
        compression_level=strategy.parameters.compression_level,
    )
    fragments = split_fragments(compressed_payload, strategy.parameters.fragment_size_bytes)
    emulator = ApplicationNetworkEmulator(
        delay_ms=delay_ms,
        loss_rate=loss_rate if emulator_loss_rate is None else emulator_loss_rate,
    )

    retry_count = 0
    with socket.create_connection((host, port), timeout=socket_timeout) as sock:
        sock.settimeout(socket_timeout)
        start_message = {
            "type": "START",
            "file_name": file_path.name,
            "scheme_name": scheme_name,
            "original_size_bytes": len(original_data),
            "compressed_size_bytes": len(compressed_payload),
            "original_sha256": original_hash,
            "compression_level": strategy.parameters.compression_level,
            "fragment_size": strategy.parameters.fragment_size_bytes,
            "fragment_count": len(fragments),
            "encryption_mode": strategy.parameters.encryption_mode,
            "security_req": security_req,
        }
        attempts, _ = _send_with_retry(
            sock,
            start_message,
            emulator=emulator,
            max_retries=max_retries,
        )
        retry_count += attempts - 1

        for seq, fragment in enumerate(fragments):
            aad = (
                f"{file_path.name}|{seq}|{len(fragments)}|"
                f"{strategy.parameters.fragment_size_bytes}"
            ).encode("utf-8")
            encrypted_payload = encrypt_fragment(
                strategy.parameters.encryption_mode,
                fragment,
                key,
                aad=aad,
            )
            fragment_message = {
                "type": "FRAGMENT",
                "seq": seq,
                "payload": encrypted_payload,
            }
            attempts, _ = _send_with_retry(
                sock,
                fragment_message,
                emulator=emulator,
                max_retries=max_retries,
                expected_seq=seq,
            )
            retry_count += attempts - 1

        attempts, result_message = _send_with_retry(
            sock,
            {"type": "END"},
            emulator=emulator,
            max_retries=max_retries,
            expected_ack_type="RESULT",
        )
        retry_count += attempts - 1

    transfer_time = time.perf_counter() - start_time
    throughput_mbps = len(original_data) * 8 / transfer_time / 1_000_000 if transfer_time > 0 else 0.0

    return {
        "scheme_name": scheme_name,
        "file_path": str(file_path),
        "file_size_bytes": len(original_data),
        "file_size_mb": len(original_data) / (1024 * 1024),
        "compression_level": strategy.parameters.compression_level,
        "fragment_size": strategy.parameters.fragment_size_bytes,
        "fragment_count": len(fragments),
        "encryption_mode": strategy.parameters.encryption_mode,
        "crypto_backend": "gmssl-route-b",
        "compressed_size_bytes": len(compressed_payload),
        "actual_compression_ratio": len(compressed_payload) / len(original_data),
        "transfer_time_seconds": transfer_time,
        "throughput_mbps": throughput_mbps,
        "retry_count": retry_count,
        "success": bool(result_message.get("success", False)),
        "receiver_result": json.dumps(result_message, ensure_ascii=False),
    }


def main() -> None:
    """CLI entrypoint for sending one file."""

    parser = argparse.ArgumentParser(description="Send one ACFE/FCST localhost test file.")
    parser.add_argument("--file", type=Path, required=True)
    parser.add_argument("--scheme", choices=["ACFE", "FCST"], default="ACFE")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--bandwidth", type=float, default=10.0, help="Bandwidth in MB/s for strategy selection.")
    parser.add_argument("--rtt", type=float, default=50.0, help="RTT in ms for strategy selection.")
    parser.add_argument("--loss-rate", type=float, default=0.01)
    parser.add_argument("--security-req", type=int, default=2)
    parser.add_argument("--delay-ms", type=float, default=0.0)
    args = parser.parse_args()

    print(
        run_transfer(
            file_path=args.file,
            scheme_name=args.scheme,
            host=args.host,
            port=args.port,
            bandwidth_MBps=args.bandwidth,
            rtt_ms=args.rtt,
            loss_rate=args.loss_rate,
            security_req=args.security_req,
            delay_ms=args.delay_ms,
        )
    )


if __name__ == "__main__":
    main()
