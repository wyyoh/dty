"""Best-effort read-only transport metrics; unsupported values remain ``None``."""

from __future__ import annotations

import math
from importlib import metadata
import socket
import struct
from typing import Any


PINNED_AIOQUIC_VERSION = "1.3.0"


def aioquic_runtime_version() -> str | None:
    """Return the installed aioquic distribution version without importing it."""

    try:
        return metadata.version("aioquic")
    except metadata.PackageNotFoundError:
        return None


def require_pinned_aioquic() -> str:
    """Reject unvalidated aioquic builds in evidence-producing experiments."""

    installed = aioquic_runtime_version()
    if installed != PINNED_AIOQUIC_VERSION:
        actual = "not installed" if installed is None else installed
        raise RuntimeError(
            "formal QUIC evidence requires aioquic=="
            f"{PINNED_AIOQUIC_VERSION}; found {actual}"
        )
    return installed


def _optional_uint(raw: bytes, offset: int, size: int) -> int | None:
    if len(raw) < offset + size:
        return None
    if size == 4:
        return int(struct.unpack_from("=I", raw, offset)[0])
    if size == 8:
        return int(struct.unpack_from("=Q", raw, offset)[0])
    raise ValueError("unsupported unsigned integer size")


def _rate_bps(raw_bytes_per_second: int | None) -> int | None:
    if raw_bytes_per_second in (None, 0, (1 << 64) - 1):
        return None
    return int(raw_bytes_per_second) * 8


def tcp_info_snapshot(sock: socket.socket) -> dict[str, int | float | None | str]:
    """Read Linux ``tcp_info`` while preserving absent kernel fields as ``None``.

    The first 104 bytes are the stable prefix through ``tcpi_total_retrans``.
    Later fields are decoded only when the running kernel returned their complete
    byte ranges. Linux reports pacing and delivery rates in bytes/s; evidence
    names use bits/s and the adapter performs that unit conversion explicitly.
    """

    empty: dict[str, int | float | None | str] = {
        "source": "unavailable",
        "srtt_ms": None,
        "min_rtt_ms": None,
        "rttvar_ms": None,
        "cwnd_bytes": None,
        "bytes_in_flight": None,
        "bytes_acked": None,
        "bytes_retrans": None,
        "retransmissions": None,
        "rto_ms": None,
        "delivery_rate_bps": None,
        "pacing_rate_bps": None,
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
    min_rtt_us = _optional_uint(raw, 148, 4)
    return {
        "source": "linux_tcp_info",
        "tcp_state": header[0],
        "srtt_ms": values[15] / 1000,
        "min_rtt_ms": (
            None
            if min_rtt_us in (None, 0, (1 << 32) - 1)
            else min_rtt_us / 1000
        ),
        "rttvar_ms": values[16] / 1000,
        "cwnd_bytes": values[18] * snd_mss,
        "bytes_in_flight": values[4] * snd_mss,
        "bytes_acked": _optional_uint(raw, 120, 8),
        "bytes_retrans": _optional_uint(raw, 208, 8),
        "retransmissions": values[23],
        "rto_ms": values[0] / 1000,
        "delivery_rate_bps": _rate_bps(_optional_uint(raw, 160, 8)),
        "pacing_rate_bps": _rate_bps(_optional_uint(raw, 104, 8)),
    }


def quic_read_only_snapshot(protocol: object) -> dict[str, int | float | None | str]:
    """Read aioquic recovery state without mutating congestion or pacing."""

    runtime_version = aioquic_runtime_version()
    quic = getattr(protocol, "_quic", None)
    loss = getattr(quic, "_loss", None)
    if loss is None:
        return {
            "source": "unavailable",
            "aioquic_version": runtime_version,
            "srtt_ms": None,
            "min_rtt_ms": None,
            "rttvar_ms": None,
            "cwnd_bytes": None,
            "bytes_in_flight": None,
            "bytes_retrans": None,
            "pto_count": None,
            "pto_backoff_count": None,
            "delivery_rate_bps": None,
            "pacing_rate_bps": None,
        }

    def milliseconds(name: str) -> float | None:
        value = getattr(loss, name, None)
        if value is None or not math.isfinite(float(value)) or float(value) <= 0:
            return None
        return float(value) * 1000

    def integer(name: str) -> int | None:
        value = getattr(loss, name, None)
        if value is None or isinstance(value, bool):
            return None
        try:
            converted = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return converted if converted >= 0 else None

    cwnd = getattr(loss, "congestion_window", None)
    in_flight = getattr(loss, "bytes_in_flight", None)

    return {
        "source": "aioquic_recovery_read_only",
        "aioquic_version": runtime_version,
        "srtt_ms": milliseconds("_rtt_smoothed"),
        "min_rtt_ms": milliseconds("_rtt_min"),
        "rttvar_ms": milliseconds("_rtt_variance"),
        "cwnd_bytes": (
            int(cwnd)
            if isinstance(cwnd, (int, float)) and not isinstance(cwnd, bool) and cwnd >= 0
            else None
        ),
        "bytes_in_flight": (
            int(in_flight)
            if isinstance(in_flight, (int, float))
            and not isinstance(in_flight, bool)
            and in_flight >= 0
            else None
        ),
        # aioquic 1.3 has no stable cumulative retransmitted-byte counter.
        "bytes_retrans": None,
        # aioquic's private ``_pto_count`` is the current exponential-backoff
        # state, not a cumulative count of PTO events.  Preserve it under an
        # audit-only name and do not relabel it as an event counter.
        "pto_count": None,
        "pto_backoff_count": integer("_pto_count"),
        # aioquic 1.3 does not expose stable read-only delivery/pacing rates.
        "delivery_rate_bps": None,
        "pacing_rate_bps": None,
    }


def quic_cipher_suite(protocol: object) -> str | None:
    quic = getattr(protocol, "_quic", None)
    tls = getattr(quic, "tls", None)
    schedule = getattr(tls, "key_schedule", None)
    suite = getattr(schedule, "cipher_suite", None)
    if suite is None:
        return None
    return getattr(suite, "name", str(suite))
