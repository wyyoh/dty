"""Bounded message framing over sync TLS streams and async QUIC streams."""

from __future__ import annotations

import asyncio
import struct
from typing import BinaryIO


MAX_MESSAGE_BYTES = 16 * 1024 * 1024
PREFIX = struct.Struct(">cQ")
VALID_KINDS = frozenset({b"M", b"U", b"A", b"B", b"F", b"K", b"E", b"R"})


def _validate(kind: bytes, payload: bytes) -> None:
    if kind not in VALID_KINDS:
        raise ValueError(f"invalid wire message kind: {kind!r}")
    if len(payload) > MAX_MESSAGE_BYTES:
        raise ValueError("wire message exceeds length limit")


def send_sync(stream: object, kind: bytes, payload: bytes) -> int:
    """Send one complete message through a socket-like ``sendall`` interface."""

    _validate(kind, payload)
    data = PREFIX.pack(kind, len(payload)) + payload
    stream.sendall(data)  # type: ignore[attr-defined]
    return len(data)


def _recv_exact_sync(stream: object, length: int) -> bytes:
    output = bytearray()
    while len(output) < length:
        chunk = stream.recv(length - len(output))  # type: ignore[attr-defined]
        if not chunk:
            raise EOFError("stream ended before framed message completed")
        output.extend(chunk)
    return bytes(output)


def receive_sync(stream: object) -> tuple[bytes, bytes]:
    prefix = _recv_exact_sync(stream, PREFIX.size)
    kind, length = PREFIX.unpack(prefix)
    if kind not in VALID_KINDS or length > MAX_MESSAGE_BYTES:
        raise ValueError("invalid wire prefix")
    return kind, _recv_exact_sync(stream, length)


async def send_async(writer: asyncio.StreamWriter, kind: bytes, payload: bytes) -> int:
    _validate(kind, payload)
    data = PREFIX.pack(kind, len(payload)) + payload
    writer.write(data)
    await writer.drain()
    return len(data)


async def receive_async(reader: asyncio.StreamReader) -> tuple[bytes, bytes]:
    prefix = await reader.readexactly(PREFIX.size)
    kind, length = PREFIX.unpack(prefix)
    if kind not in VALID_KINDS or length > MAX_MESSAGE_BYTES:
        raise ValueError("invalid wire prefix")
    return kind, await reader.readexactly(length)
