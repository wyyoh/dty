"""Receiver for localhost ACFE real-network validation."""

from __future__ import annotations

import argparse
import socket
import threading
import time
import zlib
from pathlib import Path
from typing import Any

from .crypto_adapter import DEFAULT_KEY, decrypt_fragment
from .protocol import recv_message, send_message, sha256_bytes


DEFAULT_RECEIVED_DIR = Path(__file__).resolve().parents[1] / "results" / "real_network_received"


def decompress_payload(data: bytes, compression_level: int) -> bytes:
    """Restore compressed payload according to the selected strategy."""

    if compression_level == 0:
        return data
    return zlib.decompress(data)


class ReceiverServer:
    """Simple TCP receiver that accepts ACFE fragment streams."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 5001,
        output_dir: Path = DEFAULT_RECEIVED_DIR,
        key: bytes = DEFAULT_KEY,
    ) -> None:
        self.host = host
        self.port = port
        self.output_dir = output_dir
        self.key = key
        self._stop_event = threading.Event()
        self._server_socket: socket.socket | None = None

    def stop(self) -> None:
        """Request server shutdown."""

        self._stop_event.set()
        if self._server_socket is not None:
            try:
                self._server_socket.close()
            except OSError:
                pass

    def serve_forever(self, max_connections: int | None = None) -> None:
        """Serve incoming transfer connections until stopped."""

        self.output_dir.mkdir(parents=True, exist_ok=True)
        handled = 0
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
            self._server_socket = server_socket
            server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_socket.bind((self.host, self.port))
            server_socket.listen()
            server_socket.settimeout(0.5)
            while not self._stop_event.is_set():
                if max_connections is not None and handled >= max_connections:
                    break
                try:
                    client_socket, _ = server_socket.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with client_socket:
                    self._handle_client(client_socket)
                handled += 1

    def _handle_client(self, client_socket: socket.socket) -> None:
        """Handle one file transfer."""

        state: dict[str, Any] = {}
        fragments: dict[int, bytes] = {}
        while True:
            try:
                message = recv_message(client_socket)
            except ConnectionError:
                break

            message_type = message.get("type")
            if message_type == "START":
                state = message
                fragments = {}
                send_message(client_socket, {"type": "ACK", "message": "START"})
            elif message_type == "FRAGMENT":
                seq = int(message["seq"])
                plaintext = decrypt_fragment(message["payload"], self.key)
                fragments[seq] = plaintext
                send_message(client_socket, {"type": "ACK", "seq": seq})
            elif message_type == "END":
                result = self._finalize_transfer(state, fragments)
                send_message(client_socket, {"type": "RESULT", **result})
                break
            else:
                send_message(client_socket, {"type": "ERROR", "message": f"Unknown message type: {message_type}"})
                break

    def _finalize_transfer(self, state: dict[str, Any], fragments: dict[int, bytes]) -> dict[str, Any]:
        """Merge, decompress, save, and hash-check one transfer."""

        expected_count = int(state["fragment_count"])
        missing = [seq for seq in range(expected_count) if seq not in fragments]
        if missing:
            return {
                "success": False,
                "error": f"Missing fragments: {missing[:10]}",
                "received_fragments": len(fragments),
            }

        compressed_payload = b"".join(fragments[seq] for seq in range(expected_count))
        restored_payload = decompress_payload(
            compressed_payload,
            compression_level=int(state["compression_level"]),
        )
        restored_hash = sha256_bytes(restored_payload)
        expected_hash = state["original_sha256"]
        success = restored_hash == expected_hash

        output_name = f"received_{int(time.time() * 1000)}_{Path(state['file_name']).name}"
        output_path = self.output_dir / output_name
        output_path.write_bytes(restored_payload)

        return {
            "success": success,
            "output_path": str(output_path),
            "restored_sha256": restored_hash,
            "expected_sha256": expected_hash,
            "received_fragments": len(fragments),
            "restored_size_bytes": len(restored_payload),
        }


def main() -> None:
    """CLI entrypoint for the receiver."""

    parser = argparse.ArgumentParser(description="Run ACFE localhost receiver.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RECEIVED_DIR)
    args = parser.parse_args()

    server = ReceiverServer(host=args.host, port=args.port, output_dir=args.output_dir)
    print(f"Receiver listening on {args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
