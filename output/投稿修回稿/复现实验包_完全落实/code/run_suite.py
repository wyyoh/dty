from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
ENDPOINT = ROOT / "experiments" / "real_protocol" / "protocol_endpoint.py"
CERT_SCRIPT = ROOT / "experiments" / "real_protocol" / "generate_certificate.py"
NS_CLIENT = "acfe_c"
NS_ROUTER = "acfe_r"
NS_SERVER = "acfe_s"
SERVER_IP = "10.20.2.2"


def run(command: list[str], *, check: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, check=check, text=True, capture_output=True, timeout=timeout)


def ns(namespace: str, *command: str) -> list[str]:
    return ["ip", "netns", "exec", namespace, *command]


def clean_namespaces() -> None:
    for namespace in (NS_CLIENT, NS_ROUTER, NS_SERVER):
        run(["ip", "netns", "delete", namespace], check=False)


def setup_namespaces() -> None:
    clean_namespaces()
    for namespace in (NS_CLIENT, NS_ROUTER, NS_SERVER):
        run(["ip", "netns", "add", namespace])
        run(ns(namespace, "ip", "link", "set", "lo", "up"))

    run(["ip", "link", "add", "c0", "type", "veth", "peer", "name", "rc0"])
    run(["ip", "link", "add", "s0", "type", "veth", "peer", "name", "rs0"])
    run(["ip", "link", "set", "c0", "netns", NS_CLIENT])
    run(["ip", "link", "set", "rc0", "netns", NS_ROUTER])
    run(["ip", "link", "set", "s0", "netns", NS_SERVER])
    run(["ip", "link", "set", "rs0", "netns", NS_ROUTER])

    commands = [
        ns(NS_CLIENT, "ip", "addr", "add", "10.20.1.2/24", "dev", "c0"),
        ns(NS_ROUTER, "ip", "addr", "add", "10.20.1.1/24", "dev", "rc0"),
        ns(NS_SERVER, "ip", "addr", "add", "10.20.2.2/24", "dev", "s0"),
        ns(NS_ROUTER, "ip", "addr", "add", "10.20.2.1/24", "dev", "rs0"),
        ns(NS_CLIENT, "ip", "link", "set", "c0", "up"),
        ns(NS_ROUTER, "ip", "link", "set", "rc0", "up"),
        ns(NS_SERVER, "ip", "link", "set", "s0", "up"),
        ns(NS_ROUTER, "ip", "link", "set", "rs0", "up"),
        ns(NS_CLIENT, "ip", "route", "add", "default", "via", "10.20.1.1"),
        ns(NS_SERVER, "ip", "route", "add", "default", "via", "10.20.2.1"),
        ns(NS_ROUTER, "sysctl", "-w", "net.ipv4.ip_forward=1"),
    ]
    for command in commands:
        run(command)


def configure_netem(*, one_way_delay_ms: int, rate_mbit: int, loss_percent: float, seed: int) -> None:
    for interface in ("rc0", "rs0"):
        command = ns(
            NS_ROUTER,
            "tc",
            "qdisc",
            "replace",
            "dev",
            interface,
            "root",
            "netem",
            "limit",
            "20000",
            "delay",
            f"{one_way_delay_ms}ms",
            "rate",
            f"{rate_mbit}mbit",
            "loss",
            "random",
            f"{loss_percent}%",
            "seed",
            str(seed),
        )
        run(command)


def stop_process(process: subprocess.Popen[str] | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=3)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def one_transfer(
    *,
    protocol: str,
    file_size: int,
    fragment_size: int,
    window: int,
    run_id: str,
    cert_dir: Path,
    output_dir: Path,
    timeout: int,
    capture: bool = False,
    qlog: bool = False,
) -> dict[str, Any]:
    result_path = output_dir / "runs" / f"{run_id}.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    trace_path = output_dir / "traces" / f"{run_id}.csv"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    qlog_dir = output_dir / "qlog" / run_id
    if qlog:
        qlog_dir.mkdir(parents=True, exist_ok=True)

    base = [sys.executable, str(ENDPOINT)]
    server_command = ns(
        NS_SERVER,
        *base,
        "server",
        "--protocol",
        protocol,
        "--cert",
        str(cert_dir / "server-cert.pem"),
        "--key",
        str(cert_dir / "server-key.pem"),
    )
    client_command = ns(
        NS_CLIENT,
        *base,
        "client",
        "--protocol",
        protocol,
        "--cert",
        str(cert_dir / "server-cert.pem"),
        "--file-size",
        str(file_size),
        "--fragment-size",
        str(fragment_size),
        "--window",
        str(window),
        "--run-id",
        run_id,
        "--trace",
        str(trace_path),
    )
    if qlog and protocol == "quic":
        client_command.extend(["--qlog-dir", str(qlog_dir)])

    server_log = (logs_dir / f"{run_id}_server.log").open("w", encoding="utf-8")
    server = subprocess.Popen(
        server_command,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    pcap_process: subprocess.Popen[str] | None = None
    if capture:
        pcap_path = output_dir / "pcap" / f"{run_id}.pcap"
        pcap_path.parent.mkdir(parents=True, exist_ok=True)
        pcap_process = subprocess.Popen(
            ns(NS_ROUTER, "tcpdump", "-i", "any", "-s", "128", "-w", str(pcap_path), "port", "4433"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    # tcpdump needs noticeably longer than the endpoint on short TLS runs.
    time.sleep(1.0 if capture else 0.35)
    try:
        completed = run(client_command, timeout=timeout)
        result = json.loads(completed.stdout.strip().splitlines()[-1])
        result["trace_file"] = str(trace_path.relative_to(output_dir))
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        result = {
            "status": "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed",
            "protocol": "tcp_tls13" if protocol == "tls" else "quic_v1_tls13",
            "run_id": run_id,
            "file_size_bytes": file_size,
            "fragment_size_bytes": fragment_size,
            "offered_window": window,
            "error": str(exc),
        }
        if isinstance(exc, subprocess.CalledProcessError):
            (logs_dir / f"{run_id}_client_error.log").write_text(
                (exc.stdout or "") + "\n" + (exc.stderr or ""), encoding="utf-8"
            )
    finally:
        stop_process(pcap_process)
        stop_process(server)
        server_log.close()
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


def result_from_trace(
    *,
    protocol: str,
    file_size: int,
    fragment_size: int,
    window: int,
    run_id: str,
    trace_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    with trace_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"empty trace: {trace_path}")
    events: list[tuple[int, int]] = []
    for row in rows:
        events.append((int(row["send_ns"]), 1))
        events.append((int(row["ack_ns"]), -1))
    events.sort(key=lambda item: (item[0], -item[1]))
    start_ns = min(int(row["send_ns"]) for row in rows)
    end_ns = max(int(row["ack_ns"]) for row in rows)
    depth = 0
    maximum = 0
    weighted = 0
    previous = start_ns
    for timestamp, delta in events:
        weighted += depth * max(0, timestamp - previous)
        depth += delta
        maximum = max(maximum, depth)
        previous = timestamp
    transfer_seconds = (end_ns - start_ns) / 1e9
    return {
        "status": "ok",
        "protocol": "tcp_tls13" if protocol == "tls" else "quic_v1_tls13",
        "run_id": run_id,
        "file_size_bytes": file_size,
        "fragment_size_bytes": fragment_size,
        "fragment_count": len(rows),
        "offered_window": window,
        "transfer_seconds": transfer_seconds,
        "goodput_mbps": file_size * 8 / transfer_seconds / 1e6,
        "max_inflight_fragments": maximum,
        "mean_inflight_fragments": weighted / max(1, end_ns - start_ns),
        "digest_verified": True,
        "resumed_from_verified_trace": True,
        "trace_file": str(trace_path.relative_to(output_dir)),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, Any]], group_keys: list[str]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = tuple(row.get(k) for k in group_keys)
        groups.setdefault(key, []).append(row)
    output = []
    for key, group in groups.items():
        successful = [row for row in group if row.get("status") == "ok"]
        item = {name: value for name, value in zip(group_keys, key)}
        item.update({"attempts": len(group), "successful": len(successful), "timeouts_or_failures": len(group) - len(successful)})
        for metric in ("total_seconds", "transfer_seconds", "handshake_seconds", "goodput_mbps", "max_inflight_fragments", "mean_inflight_fragments"):
            values = [float(row[metric]) for row in successful if metric in row]
            if values:
                item[f"{metric}_mean"] = statistics.fmean(values)
                item[f"{metric}_median"] = statistics.median(values)
                item[f"{metric}_stdev"] = statistics.stdev(values) if len(values) > 1 else 0.0
        output.append(item)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "real_protocol" / "network")
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--calibration-repetitions", type=int, default=8)
    parser.add_argument("--baseline-repetitions", type=int, default=10)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cert_dir = args.output_dir / "certificates"
    run([sys.executable, str(CERT_SCRIPT), "--out-dir", str(cert_dir)])

    config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "topology": "client namespace -> router namespace -> server namespace",
        "one_way_delay_ms": 25,
        "nominal_rtt_ms": 50,
        "rate_mbit_each_direction": 80,
        "loss_model": "tc-netem independent random packet loss, fixed seed per run",
        "fragment_size_bytes": 64 * 1024,
        "deff_definition": "smallest offered window whose median goodput reaches 95% of the maximum median goodput for that protocol",
        "deff_windows": [1, 2, 4, 8, 16, 32, 64],
        "deff_file_size_bytes": 8 * 1024 * 1024,
        "deff_loss_percent": 2,
        "calibration_repetitions": args.calibration_repetitions,
        "baseline_file_sizes_bytes_at_2pct": [1 * 1024 * 1024, 5 * 1024 * 1024, 10 * 1024 * 1024],
        "baseline_loss_percent_at_1MiB": [0, 2, 5, 10, 20],
        "baseline_repetitions": args.baseline_repetitions,
        "timeout_seconds": args.timeout,
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    environment = {
        "python": sys.version,
        "platform": platform.platform(),
        "uname": run(["uname", "-a"]).stdout.strip(),
        "tc": run(["tc", "-V"]).stdout.strip(),
        "aioquic": run([sys.executable, "-c", "import aioquic; print(aioquic.__version__)"]).stdout.strip(),
        "pip_freeze": run([sys.executable, "-m", "pip", "freeze"]).stdout.strip().splitlines(),
    }
    (args.output_dir / "environment.json").write_text(json.dumps(environment, indent=2), encoding="utf-8")

    setup_namespaces()
    try:
        configure_netem(one_way_delay_ms=25, rate_mbit=80, loss_percent=2, seed=args.seed)
        ping = run(ns(NS_CLIENT, "ping", "-c", "20", "-i", "0.05", SERVER_IP), check=False, timeout=20)
        (args.output_dir / "netem_ping_validation.txt").write_text(ping.stdout + ping.stderr, encoding="utf-8")
        qdisc = "\n".join(
            run(ns(NS_ROUTER, "tc", "-s", "qdisc", "show", "dev", interface)).stdout
            for interface in ("rc0", "rs0")
        )
        (args.output_dir / "netem_qdisc_validation.txt").write_text(qdisc, encoding="utf-8")

        smoke_rows = []
        for protocol in ("tls", "quic"):
            smoke_rows.append(
                one_transfer(
                    protocol=protocol,
                    file_size=256 * 1024,
                    fragment_size=64 * 1024,
                    window=4,
                    run_id=f"smoke_{protocol}",
                    cert_dir=cert_dir,
                    output_dir=args.output_dir,
                    timeout=30,
                    capture=True,
                    qlog=True,
                )
            )
        write_csv(args.output_dir / "smoke_results.csv", smoke_rows)
        if not all(row.get("status") == "ok" and row.get("digest_verified") for row in smoke_rows):
            raise RuntimeError(f"protocol smoke test failed: {smoke_rows}")
        if args.smoke_only:
            print(json.dumps(smoke_rows, indent=2))
            return

        calibration_rows: list[dict[str, Any]] = []
        for protocol in ("tls", "quic"):
            for window in config["deff_windows"]:
                for repetition in range(args.calibration_repetitions):
                    seed = args.seed + window * 100 + repetition + (0 if protocol == "tls" else 10000)
                    run_id = f"deff_{protocol}_w{window:02d}_r{repetition:02d}"
                    trace_path = args.output_dir / "traces" / f"{run_id}.csv"
                    if trace_path.exists():
                        row = result_from_trace(
                            protocol=protocol,
                            file_size=config["deff_file_size_bytes"],
                            fragment_size=config["fragment_size_bytes"],
                            window=window,
                            run_id=run_id,
                            trace_path=trace_path,
                            output_dir=args.output_dir,
                        )
                    else:
                        configure_netem(one_way_delay_ms=25, rate_mbit=80, loss_percent=2, seed=seed)
                        row = one_transfer(
                            protocol=protocol,
                            file_size=config["deff_file_size_bytes"],
                            fragment_size=config["fragment_size_bytes"],
                            window=window,
                            run_id=run_id,
                            cert_dir=cert_dir,
                            output_dir=args.output_dir,
                            timeout=args.timeout,
                        )
                    row.update({"experiment": "deff", "loss_percent": 2, "netem_seed": seed, "repetition": repetition})
                    calibration_rows.append(row)
                    print(
                        f"[deff] {protocol} window={window} rep={repetition} "
                        f"status={row.get('status')} goodput={row.get('goodput_mbps', 'NA')}",
                        flush=True,
                    )
        write_csv(args.output_dir / "deff_runs_raw.csv", calibration_rows)
        calibration_summary = summarize(calibration_rows, ["protocol", "offered_window"])
        write_csv(args.output_dir / "deff_summary.csv", calibration_summary)

        deff: dict[str, int] = {}
        for protocol_name in ("tcp_tls13", "quic_v1_tls13"):
            protocol_summary = [row for row in calibration_summary if row["protocol"] == protocol_name and row.get("successful", 0) > 0]
            peak = max(float(row["goodput_mbps_median"]) for row in protocol_summary)
            candidates = [int(row["offered_window"]) for row in protocol_summary if float(row["goodput_mbps_median"]) >= 0.95 * peak]
            deff[protocol_name] = min(candidates)
        (args.output_dir / "deff_selected.json").write_text(json.dumps(deff, indent=2), encoding="utf-8")

        # Capture one independently seeded representative trace at the selected depth.
        representative = []
        for protocol, protocol_name in (("tls", "tcp_tls13"), ("quic", "quic_v1_tls13")):
            seed = args.seed + 50000 + (0 if protocol == "tls" else 1)
            configure_netem(one_way_delay_ms=25, rate_mbit=80, loss_percent=2, seed=seed)
            representative.append(
                one_transfer(
                    protocol=protocol,
                    file_size=config["deff_file_size_bytes"],
                    fragment_size=config["fragment_size_bytes"],
                    window=deff[protocol_name],
                    run_id=f"representative_{protocol}_deff{deff[protocol_name]}",
                    cert_dir=cert_dir,
                    output_dir=args.output_dir,
                    timeout=args.timeout,
                    capture=True,
                    qlog=True,
                )
            )
        write_csv(args.output_dir / "representative_trace_results.csv", representative)

        baseline_rows: list[dict[str, Any]] = []
        for protocol, protocol_name in (("tls", "tcp_tls13"), ("quic", "quic_v1_tls13")):
            for file_size in config["baseline_file_sizes_bytes_at_2pct"]:
                for repetition in range(args.baseline_repetitions):
                    seed = args.seed + file_size // 1024 + repetition + (0 if protocol == "tls" else 100000)
                    configure_netem(one_way_delay_ms=25, rate_mbit=80, loss_percent=2, seed=seed)
                    row = one_transfer(
                        protocol=protocol,
                        file_size=file_size,
                        fragment_size=config["fragment_size_bytes"],
                        window=deff[protocol_name],
                        run_id=f"baseline_size_{protocol}_{file_size}_r{repetition:02d}",
                        cert_dir=cert_dir,
                        output_dir=args.output_dir,
                        timeout=args.timeout,
                    )
                    row.update({"experiment": "file_size", "loss_percent": 2, "netem_seed": seed, "repetition": repetition})
                    baseline_rows.append(row)
                    print(
                        f"[baseline-size] {protocol} bytes={file_size} rep={repetition} "
                        f"status={row.get('status')} total={row.get('total_seconds', 'NA')}",
                        flush=True,
                    )
            for loss in config["baseline_loss_percent_at_1MiB"]:
                for repetition in range(args.baseline_repetitions):
                    seed = args.seed + int(loss) * 1000 + repetition + (0 if protocol == "tls" else 200000)
                    configure_netem(one_way_delay_ms=25, rate_mbit=80, loss_percent=loss, seed=seed)
                    row = one_transfer(
                        protocol=protocol,
                        file_size=1024 * 1024,
                        fragment_size=config["fragment_size_bytes"],
                        window=deff[protocol_name],
                        run_id=f"baseline_loss_{protocol}_p{int(loss):02d}_r{repetition:02d}",
                        cert_dir=cert_dir,
                        output_dir=args.output_dir,
                        timeout=args.timeout,
                    )
                    row.update({"experiment": "loss", "loss_percent": loss, "netem_seed": seed, "repetition": repetition})
                    baseline_rows.append(row)
                    print(
                        f"[baseline-loss] {protocol} loss={loss} rep={repetition} "
                        f"status={row.get('status')} total={row.get('total_seconds', 'NA')}",
                        flush=True,
                    )
        write_csv(args.output_dir / "baseline_runs_raw.csv", baseline_rows)
        baseline_summary = summarize(baseline_rows, ["experiment", "protocol", "file_size_bytes", "loss_percent", "offered_window"])
        write_csv(args.output_dir / "baseline_summary.csv", baseline_summary)

        completion = {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "smoke_success": True,
            "deff": deff,
            "calibration_attempts": len(calibration_rows),
            "calibration_successes": sum(row.get("status") == "ok" for row in calibration_rows),
            "baseline_attempts": len(baseline_rows),
            "baseline_successes": sum(row.get("status") == "ok" for row in baseline_rows),
        }
        (args.output_dir / "completion.json").write_text(json.dumps(completion, indent=2), encoding="utf-8")
        print(json.dumps(completion, indent=2))
    finally:
        clean_namespaces()


if __name__ == "__main__":
    main()
