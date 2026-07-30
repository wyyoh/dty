"""Length-prefixed JSON protocol helpers for localhost transfer tests."""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import struct
from pathlib import Path
from typing import Any


HEADER_SIZE = 4


def sha256_bytes(data: bytes) -> str:
    """Return the SHA-256 hex digest of bytes."""

    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def bytes_to_b64(data: bytes) -> str:
    """Encode bytes as an ASCII base64 string."""

    return base64.b64encode(data).decode("ascii")


def b64_to_bytes(data: str) -> bytes:
    """Decode an ASCII base64 string to bytes."""

    return base64.b64decode(data.encode("ascii"))


def send_message(sock: socket.socket, message: dict[str, Any]) -> None:
    """Send one length-prefixed JSON message."""

    payload = json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def recv_exact(sock: socket.socket, size: int) -> bytes:
    """Receive exactly size bytes from a socket."""

    chunks: list[bytes] = []
    remaining = size
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("Socket closed while receiving data.")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def recv_message(sock: socket.socket) -> dict[str, Any]:
    """Receive one length-prefixed JSON message."""

    header = recv_exact(sock, HEADER_SIZE)
    (payload_size,) = struct.unpack("!I", header)
    payload = recv_exact(sock, payload_size)
    return json.loads(payload.decode("utf-8"))
