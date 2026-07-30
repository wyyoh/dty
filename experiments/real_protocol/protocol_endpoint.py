from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import ssl
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any

from aioquic.asyncio import connect, serve
from aioquic.quic.configuration import QuicConfiguration
from aioquic.quic.logger import QuicFileLogger
from aioquic.tls import CipherSuite


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from real_network_test.crypto_adapter import decrypt_fragment, encrypt_fragment


ALPN = ["acfe-real-benchmark-v1"]
SESSION_HEADER = struct.Struct("!4sQI")
FRAME_HEADER = struct.Struct("!II")
ACK = struct.Struct("!I")
MAGIC = b"ACFE"
ACFE_MAGIC = b"ACF2"
LENGTH_HEADER = struct.Struct("!I")
ZLIB_LEVEL = {0: None, 1: 1, 2: 6, 3: 9}


def payload_for(sequence: int, length: int) -> bytes:
    return bytes(((sequence * 17 + 31) % 251,)) * length


async def receive_session(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    header = await reader.readexactly(SESSION_HEADER.size)
    magic, file_size, fragment_size = SESSION_HEADER.unpack(header)
    if magic not in {MAGIC, ACFE_MAGIC} or fragment_size <= 0:
        raise ValueError("invalid session header")
    if magic == ACFE_MAGIC:
        await receive_acfe_session(
            reader, writer, original_size=file_size, fragment_size=fragment_size
        )
        return
    fragment_count = (file_size + fragment_size - 1) // fragment_size
    digest = hashlib.sha256()
    received = 0
    for expected_sequence in range(fragment_count):
        frame_header = await reader.readexactly(FRAME_HEADER.size)
        sequence, payload_size = FRAME_HEADER.unpack(frame_header)
        if sequence != expected_sequence:
            raise ValueError(f"out-of-order application frame: {sequence} != {expected_sequence}")
        payload = await reader.readexactly(payload_size)
        received += len(payload)
        digest.update(payload)
        writer.write(ACK.pack(sequence))
        await writer.drain()
    if received != file_size:
        raise ValueError(f"byte mismatch: {received} != {file_size}")
    writer.write(digest.digest())
    await writer.drain()
    writer.close()


async def receive_acfe_session(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    original_size: int,
    fragment_size: int,
) -> None:
    """Receive, authenticate, decrypt, restore, and verify one ACFE transfer."""

    (metadata_size,) = LENGTH_HEADER.unpack(await reader.readexactly(LENGTH_HEADER.size))
    metadata = json.loads((await reader.readexactly(metadata_size)).decode("utf-8"))
    fragment_count = int(metadata["fragment_count"])
    compression_level = int(metadata["compression_level"])
    expected_digest = str(metadata["original_sha256"])
    if compression_level not in ZLIB_LEVEL or fragment_count <= 0:
        raise ValueError("invalid ACFE metadata")

    decrypt_start_ns = time.perf_counter_ns()
    fragments: list[bytes] = []
    for expected_sequence in range(fragment_count):
        frame_header = await reader.readexactly(FRAME_HEADER.size)
        sequence, payload_size = FRAME_HEADER.unpack(frame_header)
        if sequence != expected_sequence:
            raise ValueError(f"out-of-order ACFE frame: {sequence} != {expected_sequence}")
        payload = json.loads((await reader.readexactly(payload_size)).decode("utf-8"))
        plaintext = decrypt_fragment(payload)
        fragments.append(plaintext)
        writer.write(ACK.pack(sequence))
        await writer.drain()
    decrypt_end_ns = time.perf_counter_ns()

    compressed = b"".join(fragments)
    decompress_start_ns = time.perf_counter_ns()
    restored = compressed if compression_level == 0 else zlib.decompress(compressed)
    decompress_end_ns = time.perf_counter_ns()
    actual_digest = hashlib.sha256(restored).hexdigest()
    if len(restored) != original_size or actual_digest != expected_digest:
        raise ValueError("ACFE end-to-end verification failed")

    response = json.dumps(
        {
            "status": "ok",
            "digest_sha256": actual_digest,
            "digest_verified": True,
            "decryption_seconds": (decrypt_end_ns - decrypt_start_ns) / 1e9,
            "decompression_seconds": (decompress_end_ns - decompress_start_ns) / 1e9,
            "restored_size_bytes": len(restored),
        },
        sort_keys=True,
    ).encode("utf-8")
    writer.write(LENGTH_HEADER.pack(len(response)) + response)
    await writer.drain()
    writer.close()


async def run_transfer(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    file_size: int,
    fragment_size: int,
    window: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if window < 1:
        raise ValueError("window must be positive")
    fragment_count = (file_size + fragment_size - 1) // fragment_size
    semaphore = asyncio.Semaphore(window)
    send_ns: dict[int, int] = {}
    ack_ns: dict[int, int] = {}
    inflight_send: dict[int, int] = {}
    inflight_ack: dict[int, int] = {}
    events: list[tuple[int, int]] = []
    digest = hashlib.sha256()
    outstanding = 0
    max_inflight = 0
    server_digest: bytes | None = None

    writer.write(SESSION_HEADER.pack(MAGIC, file_size, fragment_size))
    await writer.drain()
    transfer_start_ns = time.perf_counter_ns()

    async def read_acks() -> None:
        nonlocal outstanding, server_digest
        for _ in range(fragment_count):
            raw = await reader.readexactly(ACK.size)
            sequence = ACK.unpack(raw)[0]
            now = time.perf_counter_ns()
            ack_ns[sequence] = now
            outstanding -= 1
            inflight_ack[sequence] = outstanding
            events.append((now, outstanding))
            semaphore.release()
        server_digest = await reader.readexactly(hashlib.sha256().digest_size)

    ack_task = asyncio.create_task(read_acks())
    for sequence in range(fragment_count):
        await semaphore.acquire()
        payload_size = min(fragment_size, file_size - sequence * fragment_size)
        payload = payload_for(sequence, payload_size)
        digest.update(payload)
        writer.write(FRAME_HEADER.pack(sequence, payload_size))
        writer.write(payload)
        await writer.drain()
        now = time.perf_counter_ns()
        send_ns[sequence] = now
        outstanding += 1
        max_inflight = max(max_inflight, outstanding)
        inflight_send[sequence] = outstanding
        events.append((now, outstanding))

    await ack_task
    transfer_end_ns = time.perf_counter_ns()
    expected_digest = digest.digest()
    digest_ok = server_digest == expected_digest
    if not digest_ok:
        raise RuntimeError("end-to-end SHA-256 mismatch")

    trace = []
    for sequence in range(fragment_count):
        trace.append(
            {
                "sequence": sequence,
                "payload_bytes": min(fragment_size, file_size - sequence * fragment_size),
                "send_ns": send_ns[sequence],
                "ack_ns": ack_ns[sequence],
                "fragment_rtt_ms": (ack_ns[sequence] - send_ns[sequence]) / 1e6,
                "inflight_after_send": inflight_send[sequence],
                "inflight_after_ack": inflight_ack[sequence],
            }
        )

    events.sort()
    weighted = 0
    for (t0, depth), (t1, _) in zip(events, events[1:]):
        weighted += depth * (t1 - t0)
    mean_inflight = weighted / max(1, transfer_end_ns - transfer_start_ns)
    transfer_s = (transfer_end_ns - transfer_start_ns) / 1e9
    result = {
        "status": "ok",
        "file_size_bytes": file_size,
        "fragment_size_bytes": fragment_size,
        "fragment_count": fragment_count,
        "offered_window": window,
        "transfer_seconds": transfer_s,
        "goodput_mbps": file_size * 8 / transfer_s / 1e6,
        "max_inflight_fragments": max_inflight,
        "mean_inflight_fragments": mean_inflight,
        "digest_sha256": expected_digest.hex(),
        "digest_verified": digest_ok,
    }
    return result, trace


async def run_acfe_transfer(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    *,
    input_file: Path,
    compression_level: int,
    fragment_size: int,
    encryption_mode: str,
    window: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Execute the full compression-fragmentation-SM4 pipeline over a reliable stream."""

    if compression_level not in ZLIB_LEVEL:
        raise ValueError("compression_level must be one of 0, 1, 2, 3")
    if window < 1 or fragment_size < 1:
        raise ValueError("window and fragment_size must be positive")

    end_to_end_start_ns = time.perf_counter_ns()
    original = input_file.read_bytes()
    original_digest = hashlib.sha256(original).hexdigest()

    compression_start_ns = time.perf_counter_ns()
    zlib_level = ZLIB_LEVEL[compression_level]
    compressed = original if zlib_level is None else zlib.compress(original, level=zlib_level)
    compression_end_ns = time.perf_counter_ns()

    fragments = [
        compressed[offset : offset + fragment_size]
        for offset in range(0, len(compressed), fragment_size)
    ] or [b""]
    encryption_start_ns = time.perf_counter_ns()
    encoded_frames: list[bytes] = []
    for sequence, fragment in enumerate(fragments):
        aad = (
            f"{input_file.name}|{sequence}|{len(fragments)}|{fragment_size}|"
            f"c={compression_level}|m={encryption_mode}"
        ).encode("utf-8")
        encrypted = encrypt_fragment(encryption_mode, fragment, aad=aad)
        encoded_frames.append(
            json.dumps(encrypted, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
    encryption_end_ns = time.perf_counter_ns()

    metadata = json.dumps(
        {
            "input_name": input_file.name,
            "original_sha256": original_digest,
            "compression_level": compression_level,
            "encryption_mode": encryption_mode,
            "fragment_count": len(encoded_frames),
            "compressed_size_bytes": len(compressed),
        },
        sort_keys=True,
    ).encode("utf-8")
    writer.write(SESSION_HEADER.pack(ACFE_MAGIC, len(original), fragment_size))
    writer.write(LENGTH_HEADER.pack(len(metadata)) + metadata)
    await writer.drain()

    semaphore = asyncio.Semaphore(window)
    send_ns: dict[int, int] = {}
    ack_ns: dict[int, int] = {}
    inflight_send: dict[int, int] = {}
    inflight_ack: dict[int, int] = {}
    events: list[tuple[int, int]] = []
    outstanding = 0
    max_inflight = 0
    server_result: dict[str, Any] | None = None
    transfer_start_ns = time.perf_counter_ns()

    async def read_acks() -> None:
        nonlocal outstanding, server_result
        for _ in range(len(encoded_frames)):
            sequence = ACK.unpack(await reader.readexactly(ACK.size))[0]
            now = time.perf_counter_ns()
            ack_ns[sequence] = now
            outstanding -= 1
            inflight_ack[sequence] = outstanding
            events.append((now, outstanding))
            semaphore.release()
        (result_size,) = LENGTH_HEADER.unpack(await reader.readexactly(LENGTH_HEADER.size))
        server_result = json.loads((await reader.readexactly(result_size)).decode("utf-8"))

    ack_task = asyncio.create_task(read_acks())
    for sequence, frame in enumerate(encoded_frames):
        await semaphore.acquire()
        writer.write(FRAME_HEADER.pack(sequence, len(frame)))
        writer.write(frame)
        await writer.drain()
        now = time.perf_counter_ns()
        send_ns[sequence] = now
        outstanding += 1
        max_inflight = max(max_inflight, outstanding)
        inflight_send[sequence] = outstanding
        events.append((now, outstanding))
    await ack_task
    transfer_end_ns = time.perf_counter_ns()
    end_to_end_end_ns = transfer_end_ns

    if not server_result or not server_result.get("digest_verified"):
        raise RuntimeError("ACFE server did not verify the restored file")

    trace = []
    for sequence, frame in enumerate(encoded_frames):
        trace.append(
            {
                "sequence": sequence,
                "payload_bytes": len(frame),
                "send_ns": send_ns[sequence],
                "ack_ns": ack_ns[sequence],
                "fragment_rtt_ms": (ack_ns[sequence] - send_ns[sequence]) / 1e6,
                "inflight_after_send": inflight_send[sequence],
                "inflight_after_ack": inflight_ack[sequence],
            }
        )
    events.sort()
    weighted = sum(
        depth * (t1 - t0)
        for (t0, depth), (t1, _) in zip(events, events[1:])
    )
    transfer_s = (transfer_end_ns - transfer_start_ns) / 1e9
    result = {
        "status": "ok",
        "mode": "acfe_full_stack",
        "input_name": input_file.name,
        "file_size_bytes": len(original),
        "compressed_size_bytes": len(compressed),
        "actual_compression_ratio": len(compressed) / len(original),
        "compression_level": compression_level,
        "fragment_size_bytes": fragment_size,
        "fragment_count": len(encoded_frames),
        "encryption_mode": encryption_mode,
        "offered_window": window,
        "compression_seconds": (compression_end_ns - compression_start_ns) / 1e9,
        "encryption_seconds": (encryption_end_ns - encryption_start_ns) / 1e9,
        "decryption_seconds": float(server_result["decryption_seconds"]),
        "decompression_seconds": float(server_result["decompression_seconds"]),
        "transfer_seconds": transfer_s,
        "pipeline_seconds": (end_to_end_end_ns - end_to_end_start_ns) / 1e9,
        "wire_payload_bytes": sum(len(frame) for frame in encoded_frames),
        "goodput_mbps": len(original) * 8 / transfer_s / 1e6,
        "pipeline_goodput_mbps": len(original) * 8 / ((end_to_end_end_ns - end_to_end_start_ns) / 1e9) / 1e6,
        "max_inflight_fragments": max_inflight,
        "mean_inflight_fragments": weighted / max(1, transfer_end_ns - transfer_start_ns),
        "digest_sha256": original_digest,
        "digest_verified": True,
    }
    return result, trace


def save_trace(path: Path | None, rows: list[dict[str, Any]], metadata: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["protocol", "run_id", *rows[0].keys()]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({"protocol": metadata["protocol"], "run_id": metadata["run_id"], **row})


async def tls_server(args: argparse.Namespace) -> None:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.maximum_version = ssl.TLSVersion.TLSv1_3
    context.load_cert_chain(args.cert, args.key)

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            await receive_session(reader, writer)
        except (asyncio.IncompleteReadError, ConnectionError):
            writer.close()

    server = await asyncio.start_server(handler, args.host, args.port, ssl=context)
    async with server:
        await server.serve_forever()


async def quic_server(args: argparse.Namespace) -> None:
    configuration = QuicConfiguration(
        is_client=False,
        alpn_protocols=ALPN,
        cipher_suites=[CipherSuite.AES_128_GCM_SHA256],
        max_data=128 * 1024 * 1024,
        max_stream_data=128 * 1024 * 1024,
    )
    configuration.load_cert_chain(args.cert, args.key)

    def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        asyncio.create_task(receive_session(reader, writer))

    server = await serve(args.host, args.port, configuration=configuration, stream_handler=handler)
    try:
        await asyncio.Future()
    finally:
        server.close()


async def tls_client(args: argparse.Namespace) -> dict[str, Any]:
    context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH, cafile=args.cert)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.maximum_version = ssl.TLSVersion.TLSv1_3
    context.check_hostname = False
    start = time.perf_counter_ns()
    reader, writer = await asyncio.open_connection(args.host, args.port, ssl=context, server_hostname=None)
    connected = time.perf_counter_ns()
    ssl_object = writer.get_extra_info("ssl_object")
    if args.mode == "acfe":
        if args.input_file is None:
            raise ValueError("--input-file is required in ACFE mode")
        result, trace = await run_acfe_transfer(
            reader,
            writer,
            input_file=args.input_file,
            compression_level=args.compression_level,
            fragment_size=args.fragment_size,
            encryption_mode=args.encryption_mode,
            window=args.window,
        )
    else:
        result, trace = await run_transfer(
            reader,
            writer,
            file_size=args.file_size,
            fragment_size=args.fragment_size,
            window=args.window,
        )
    end = time.perf_counter_ns()
    result.update(
        {
            "protocol": "tcp_tls13",
            "run_id": args.run_id,
            "handshake_seconds": (connected - start) / 1e9,
            "total_seconds": (end - start) / 1e9,
            "tls_version": ssl_object.version(),
            "cipher": ssl_object.cipher()[0],
            "peer_certificate_verified": True,
        }
    )
    save_trace(args.trace, trace, result)
    writer.close()
    await writer.wait_closed()
    return result


async def quic_client(args: argparse.Namespace) -> dict[str, Any]:
    qlogger = QuicFileLogger(str(args.qlog_dir)) if args.qlog_dir else None
    configuration = QuicConfiguration(
        is_client=True,
        alpn_protocols=ALPN,
        cafile=str(args.cert),
        server_name="acfe-real-protocol.local",
        cipher_suites=[CipherSuite.AES_128_GCM_SHA256],
        max_data=128 * 1024 * 1024,
        max_stream_data=128 * 1024 * 1024,
        quic_logger=qlogger,
    )
    start = time.perf_counter_ns()
    async with connect(args.host, args.port, configuration=configuration) as protocol:
        connected = time.perf_counter_ns()
        reader, writer = await protocol.create_stream()
        if args.mode == "acfe":
            if args.input_file is None:
                raise ValueError("--input-file is required in ACFE mode")
            result, trace = await run_acfe_transfer(
                reader,
                writer,
                input_file=args.input_file,
                compression_level=args.compression_level,
                fragment_size=args.fragment_size,
                encryption_mode=args.encryption_mode,
                window=args.window,
            )
        else:
            result, trace = await run_transfer(
                reader,
                writer,
                file_size=args.file_size,
                fragment_size=args.fragment_size,
                window=args.window,
            )
    end = time.perf_counter_ns()
    result.update(
        {
            "protocol": "quic_v1_tls13",
            "run_id": args.run_id,
            "handshake_seconds": (connected - start) / 1e9,
            "total_seconds": (end - start) / 1e9,
            "tls_version": "TLSv1.3",
            "cipher": "TLS_AES_128_GCM_SHA256",
            "peer_certificate_verified": True,
            "quic_implementation": "aioquic 1.3.0",
        }
    )
    save_trace(args.trace, trace, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("server", "client"))
    parser.add_argument("--protocol", required=True, choices=("tls", "quic"))
    parser.add_argument("--host", default="10.20.2.2")
    parser.add_argument("--port", type=int, default=4433)
    parser.add_argument("--cert", type=Path, required=True)
    parser.add_argument("--key", type=Path)
    parser.add_argument("--file-size", type=int, default=1024 * 1024)
    parser.add_argument("--fragment-size", type=int, default=64 * 1024)
    parser.add_argument("--window", type=int, default=16)
    parser.add_argument("--run-id", default="smoke")
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--qlog-dir", type=Path)
    parser.add_argument("--mode", choices=("raw", "acfe"), default="raw")
    parser.add_argument("--input-file", type=Path)
    parser.add_argument("--compression-level", type=int, choices=(0, 1, 2, 3), default=0)
    parser.add_argument(
        "--encryption-mode",
        choices=("SM4-CTR", "SM4-CBC", "SM4-CBC-HMAC-SM3", "SM4-GCM"),
        default="SM4-GCM",
    )
    return parser.parse_args()


async def async_main(args: argparse.Namespace) -> None:
    if args.role == "server":
        if not args.key:
            raise SystemExit("--key is required for server")
        await (tls_server(args) if args.protocol == "tls" else quic_server(args))
        return
    result = await (tls_client(args) if args.protocol == "tls" else quic_client(args))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    asyncio.run(async_main(parse_args()))
