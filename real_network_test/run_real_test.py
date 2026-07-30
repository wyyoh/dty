"""Run localhost real-network validation comparing ACFE and FCST."""

from __future__ import annotations

import argparse
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from .generate_test_files import DEFAULT_OUTPUT_DIR, MB, generate_test_file
from .receiver import DEFAULT_RECEIVED_DIR, ReceiverServer
from .sender import run_transfer


RESULTS_DIR = PROJECT_ROOT / "results"


def ensure_selected_test_files(output_dir: Path, include_100mb: bool = False) -> list[Path]:
    """Generate selected test files for the real-network validation."""

    specs = [
        ("test_1MB.bin", 1 * MB),
        ("test_10MB.bin", 10 * MB),
    ]
    if include_100mb:
        specs.append(("test_100MB.bin", 100 * MB))

    paths: list[Path] = []
    for file_name, size_bytes in specs:
        path = output_dir / file_name
        if not path.exists() or path.stat().st_size != size_bytes:
            generate_test_file(path, size_bytes)
        paths.append(path)
    return paths


def _failed_record(file_path: Path, scheme_name: str, error: Exception) -> dict[str, Any]:
    """Create a raw record for a failed transfer attempt."""

    return {
        "scheme_name": scheme_name,
        "file_path": str(file_path),
        "file_size_bytes": file_path.stat().st_size if file_path.exists() else 0,
        "file_size_mb": file_path.stat().st_size / MB if file_path.exists() else 0,
        "transfer_time_seconds": float("nan"),
        "throughput_mbps": 0.0,
        "retry_count": 0,
        "success": False,
        "error": str(error),
    }


def aggregate_records(raw_records: list[dict[str, Any]]) -> pd.DataFrame:
    """Aggregate repeated transfer attempts into paper-facing metrics."""

    dataframe = pd.DataFrame(raw_records)
    rows: list[dict[str, Any]] = []
    group_columns = ["scheme_name", "file_path", "file_size_bytes", "file_size_mb"]
    for group_values, group in dataframe.groupby(group_columns, dropna=False):
        successful = group[group["success"] == True]  # noqa: E712
        transfer_times = successful["transfer_time_seconds"].dropna().tolist()
        throughputs = successful["throughput_mbps"].dropna().tolist()
        retries = group["retry_count"].fillna(0).tolist()
        rows.append(
            {
                "scheme_name": group_values[0],
                "file_path": group_values[1],
                "file_size_bytes": group_values[2],
                "file_size_mb": group_values[3],
                "repeat_count": len(group),
                "success_count": int(group["success"].sum()),
                "recovery_success_rate": float(group["success"].mean()),
                "transfer_time_seconds_mean": statistics.mean(transfer_times) if transfer_times else float("nan"),
                "transfer_time_seconds_std": statistics.stdev(transfer_times) if len(transfer_times) > 1 else 0.0,
                "throughput_mbps_mean": statistics.mean(throughputs) if throughputs else 0.0,
                "retry_count_mean": statistics.mean(retries) if retries else 0.0,
                "compression_level": successful["compression_level"].iloc[0] if not successful.empty and "compression_level" in successful else None,
                "fragment_size": successful["fragment_size"].iloc[0] if not successful.empty and "fragment_size" in successful else None,
                "fragment_count": successful["fragment_count"].iloc[0] if not successful.empty and "fragment_count" in successful else None,
                "encryption_mode": successful["encryption_mode"].iloc[0] if not successful.empty and "encryption_mode" in successful else None,
                "actual_compression_ratio": successful["actual_compression_ratio"].iloc[0] if not successful.empty and "actual_compression_ratio" in successful else None,
            }
        )
    return pd.DataFrame(rows)


def run_experiment(
    *,
    host: str = "127.0.0.1",
    port: int = 5001,
    repeats: int = 3,
    delay_ms: float = 2.0,
    loss_rate: float = 0.01,
    bandwidth_MBps: float = 10.0,
    rtt_ms: float = 50.0,
    security_req: int = 2,
    include_100mb: bool = False,
) -> pd.DataFrame:
    """Run localhost ACFE-vs-FCST validation and save CSV outputs."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    test_files = ensure_selected_test_files(DEFAULT_OUTPUT_DIR, include_100mb=include_100mb)
    total_connections = len(test_files) * 2 * repeats

    server = ReceiverServer(host=host, port=port, output_dir=DEFAULT_RECEIVED_DIR)
    server_thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"max_connections": total_connections},
        daemon=True,
    )
    server_thread.start()
    time.sleep(0.3)

    raw_records: list[dict[str, Any]] = []
    try:
        for file_path in test_files:
            for scheme_name in ["ACFE", "FCST"]:
                for repeat_index in range(repeats):
                    try:
                        record = run_transfer(
                            file_path=file_path,
                            scheme_name=scheme_name,
                            host=host,
                            port=port,
                            bandwidth_MBps=bandwidth_MBps,
                            rtt_ms=rtt_ms,
                            loss_rate=loss_rate,
                            security_req=security_req,
                            delay_ms=delay_ms,
                            emulator_loss_rate=loss_rate,
                        )
                        record["repeat_index"] = repeat_index
                    except Exception as exc:
                        record = _failed_record(file_path, scheme_name, exc)
                        record["repeat_index"] = repeat_index
                    raw_records.append(record)
    finally:
        server.stop()
        server_thread.join(timeout=2.0)

    raw_dataframe = pd.DataFrame(raw_records)
    raw_dataframe.to_csv(RESULTS_DIR / "real_network_test_runs.csv", index=False, encoding="utf-8")

    summary_dataframe = aggregate_records(raw_records)
    summary_dataframe.to_csv(RESULTS_DIR / "real_network_test.csv", index=False, encoding="utf-8")
    return summary_dataframe


def main() -> None:
    """CLI entrypoint for real-network validation."""

    parser = argparse.ArgumentParser(description="Run localhost ACFE real-network validation.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5001)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--delay-ms", type=float, default=2.0)
    parser.add_argument("--loss-rate", type=float, default=0.01)
    parser.add_argument("--bandwidth", type=float, default=10.0)
    parser.add_argument("--rtt", type=float, default=50.0)
    parser.add_argument("--security-req", type=int, default=2)
    parser.add_argument("--include-100mb", action="store_true")
    args = parser.parse_args()

    dataframe = run_experiment(
        host=args.host,
        port=args.port,
        repeats=args.repeats,
        delay_ms=args.delay_ms,
        loss_rate=args.loss_rate,
        bandwidth_MBps=args.bandwidth,
        rtt_ms=args.rtt,
        security_req=args.security_req,
        include_100mb=args.include_100mb,
    )
    print(dataframe)


if __name__ == "__main__":
    main()
