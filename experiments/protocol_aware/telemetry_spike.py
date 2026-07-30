"""Evaluate telemetry availability using existing traces and qlog files."""

from __future__ import annotations

import argparse
import json
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.paft.telemetry import AppAckTelemetry, QuicQlogTelemetry, TcpInfoTelemetry


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "results" / "protocol_aware" / "p1" / "telemetry_spike.json"


def latest_file(pattern: str) -> Path | None:
    candidates = list((ROOT / "results" / "real_protocol").glob(pattern))
    return max(candidates, key=lambda item: item.stat().st_mtime) if candidates else None


def app_ack_probe(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"status": "not_run", "reason": "no trace CSV found"}
    telemetry = AppAckTelemetry.from_trace_csv(path)
    replay_end_ns = telemetry.latest_event_ns
    return {
        "status": "validated",
        "input": str(path.relative_to(ROOT)),
        "observation": telemetry.snapshot(timestamp_ns=replay_end_ns).to_record(),
    }


def qlog_probe(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {"status": "not_run", "reason": "no qlog file found"}
    telemetry = QuicQlogTelemetry.from_file(path)
    return {
        "status": "validated",
        "input": str(path.relative_to(ROOT)),
        "observation": telemetry.snapshot().to_record(),
    }


def tcp_info_probe() -> dict[str, Any]:
    supported = TcpInfoTelemetry.platform_supported()
    return {
        "status": "available" if supported else "requires_linux_runtime",
        "platform": sys.platform,
        "socket_has_tcp_info": hasattr(socket, "TCP_INFO"),
        "next_check": "Run a live TLS transfer inside the Linux netns container.",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--qlog", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    trace = args.trace or latest_file("**/traces/*.csv")
    qlog = args.qlog or latest_file("**/*.qlog")
    result = {
        "schema_version": "paft-telemetry-spike-1.0",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "app_ack": app_ack_probe(trace),
        "tcp_info": tcp_info_probe(),
        "quic_qlog": qlog_probe(qlog),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
