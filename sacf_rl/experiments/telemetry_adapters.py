"""Best-effort read-only transport metrics; unsupported values remain ``None``."""

from __future__ import annotations

import math
import socket
import struct
from typing import Any


def tcp_info_snapshot(sock: socket.socket) -> dict[str, int | float | None | str]:
    """Read the stable Linux TCP_INFO prefix or report platform unavailability."""

    empty: dict[str, int | float | None | str] = {
        "source": "unavailable",
        "srtt_ms": None,
        "rttvar_ms": None,
        "cwnd_bytes": None,
        "bytes_in_flight": None,
        "retransmissions": None,
        "rto_ms": None,
    }
    if not hasattr(socket, "TCP_INFO"):
        empty["reason"] = "TCP_INFO is unavailable on this platform"
        return empty
    try:
        raw = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 256)
    except OSError as exc:
        empty["reason"] = f"TCP_INFO read failed: {exc}"
        return empty
    if len(raw) < 104:
        empty["reason"] = f"TCP_INFO prefix too short: {len(raw)}"
        return empty
    header = struct.unpack_from("=8B", raw, 0)
    values = struct.unpack_from("=24I", raw, 8)
    snd_mss = values[2]
    return {
        "source": "linux_tcp_info",
        "tcp_state": header[0],
        "srtt_ms": values[15] / 1000,
        "rttvar_ms": values[16] / 1000,
        "cwnd_bytes": values[18] * snd_mss,
        "bytes_in_flight": values[4] * snd_mss,
        "retransmissions": values[23],
        "rto_ms": values[0] / 1000,
    }


def quic_read_only_snapshot(protocol: object) -> dict[str, int | float | None | str]:
    """Read aioquic recovery state without mutating congestion or pacing."""

    quic = getattr(protocol, "_quic", None)
    loss = getattr(quic, "_loss", None)
    if loss is None:
        return {
            "source": "unavailable",
            "srtt_ms": None,
            "min_rtt_ms": None,
            "rttvar_ms": None,
            "cwnd_bytes": None,
            "bytes_in_flight": None,
            "pto_count": None,
        }

    def milliseconds(name: str) -> float | None:
        value = getattr(loss, name, None)
        if value is None or not math.isfinite(float(value)) or float(value) <= 0:
            return None
        return float(value) * 1000

    return {
        "source": "aioquic_recovery_read_only",
        "srtt_ms": milliseconds("_rtt_smoothed"),
        "min_rtt_ms": milliseconds("_rtt_min"),
        "rttvar_ms": milliseconds("_rtt_variance"),
        "cwnd_bytes": int(loss.congestion_window),
        "bytes_in_flight": int(loss.bytes_in_flight),
        "pto_count": int(getattr(loss, "_pto_count", 0)),
    }


def quic_cipher_suite(protocol: object) -> str | None:
    quic = getattr(protocol, "_quic", None)
    tls = getattr(quic, "tls", None)
    schedule = getattr(tls, "key_schedule", None)
    suite = getattr(schedule, "cipher_suite", None)
    if suite is None:
        return None
    return getattr(suite, "name", str(suite))

