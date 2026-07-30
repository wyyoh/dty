"""Linux TCP_INFO parser and telemetry provider for TLS-over-TCP."""

from __future__ import annotations

import socket
import struct
import time
from dataclasses import dataclass
from typing import Any

from ..domain import NetworkObservation
from .base import TelemetryUnavailableError


_TCP_INFO_MIN_BYTES = 8 + 24 * 4


@dataclass(frozen=True)
class LinuxTcpInfo:
    state: int
    retransmits: int
    rto_us: int
    snd_mss: int
    unacked_segments: int
    lost_segments: int
    current_retrans_segments: int
    srtt_us: int
    rttvar_us: int
    snd_ssthresh_segments: int
    snd_cwnd_segments: int
    total_retransmissions: int

    @property
    def cwnd_bytes(self) -> int:
        return self.snd_cwnd_segments * self.snd_mss

    @property
    def bytes_in_flight(self) -> int:
        return self.unacked_segments * self.snd_mss


def parse_linux_tcp_info(raw: bytes) -> LinuxTcpInfo:
    """Parse the stable prefix of Linux ``struct tcp_info``.

    Linux may append fields in newer kernels.  The first 104 bytes used here
    have remained compatible and include RTT, congestion window, inflight
    segments, and cumulative retransmissions.
    """

    if len(raw) < _TCP_INFO_MIN_BYTES:
        raise ValueError(
            f"TCP_INFO requires at least {_TCP_INFO_MIN_BYTES} bytes, got {len(raw)}"
        )
    header = struct.unpack_from("=8B", raw, 0)
    values = struct.unpack_from("=24I", raw, 8)
    return LinuxTcpInfo(
        state=header[0],
        retransmits=header[2],
        rto_us=values[0],
        snd_mss=values[2],
        unacked_segments=values[4],
        lost_segments=values[6],
        current_retrans_segments=values[7],
        srtt_us=values[15],
        rttvar_us=values[16],
        snd_ssthresh_segments=values[17],
        snd_cwnd_segments=values[18],
        total_retransmissions=values[23],
    )


class TcpInfoTelemetry:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self._previous_total_retransmissions: int | None = None
        self._previous_timestamp_ns: int | None = None
        self._last_burst_score = 0.0

    @staticmethod
    def platform_supported() -> bool:
        return hasattr(socket, "TCP_INFO") and hasattr(socket, "IPPROTO_TCP")

    def _read(self) -> LinuxTcpInfo:
        if not self.platform_supported():
            raise TelemetryUnavailableError("TCP_INFO is unavailable on this platform")
        try:
            raw = self.sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 256)
        except OSError as exc:
            raise TelemetryUnavailableError(f"TCP_INFO read failed: {exc}") from exc
        return parse_linux_tcp_info(raw)

    def snapshot(
        self,
        *,
        remaining_bytes: int = 0,
        timestamp_ns: int | None = None,
    ) -> NetworkObservation:
        now_ns = time.monotonic_ns() if timestamp_ns is None else timestamp_ns
        info = self._read()
        loss_rate_hz: float | None = None
        delta_retransmissions = 0
        if (
            self._previous_total_retransmissions is not None
            and self._previous_timestamp_ns is not None
            and now_ns > self._previous_timestamp_ns
        ):
            delta_retransmissions = max(
                0,
                info.total_retransmissions - self._previous_total_retransmissions,
            )
            loss_rate_hz = delta_retransmissions / (
                (now_ns - self._previous_timestamp_ns) / 1e9
            )
            self._last_burst_score = min(1.0, delta_retransmissions / 4)
        self._previous_total_retransmissions = info.total_retransmissions
        self._previous_timestamp_ns = now_ns
        metadata: dict[str, Any] = {
            "tcp_state": info.state,
            "rto_ms": info.rto_us / 1000,
            "snd_mss": info.snd_mss,
            "lost_segments": info.lost_segments,
            "current_retrans_segments": info.current_retrans_segments,
            "delta_retransmissions": delta_retransmissions,
        }
        return NetworkObservation(
            monotonic_ns=now_ns,
            protocol="tcp_tls13",
            source="linux_tcp_info",
            remaining_bytes=remaining_bytes,
            srtt_ms=info.srtt_us / 1000,
            rttvar_ms=info.rttvar_us / 1000,
            loss_event_rate_hz=loss_rate_hz,
            burst_score=self._last_burst_score,
            cwnd_bytes=info.cwnd_bytes,
            bytes_in_flight=info.bytes_in_flight,
            retransmissions=info.total_retransmissions,
            metadata=metadata,
        )

