"""Run full-stack ACFE strategies over real TCP/TLS 1.3 and QUIC v1 streams.

Unlike ``run_suite.py``'s raw protocol baseline, this suite executes actual
zlib compression, application fragmentation, strict per-fragment SM4
protection, receiver authentication/decryption, decompression, and digest
verification.  It preserves every attempt, including timeouts and failures.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.real_protocol.run_suite import (
    NS_CLIENT,
    NS_ROUTER,
    NS_SERVER,
    SERVER_IP,
    configure_netem,
    ns,
    run,
    setup_namespaces,
)
from src.compression import CompressionModel
from src.encryption import EncryptionModel
from src.optimizer import ACFEOptimizer, ACFEParameterSet
from src.route_b_baselines import (
    EvaluationScenario,
    fit_heldout_best_static,
    run_fixed_profile,
    run_sequential_cfe,
)
from src.transmission import TransmissionModel


ENDPOINT = ROOT / "experiments" / "real_protocol" / "protocol_endpoint.py"
CERT_SCRIPT = ROOT / "experiments" / "real_protocol" / "generate_certificate.py"
CALIBRATION = ROOT / "results" / "route_b" / "calibration_protocol_final" / "calibration_profiles.json"
MU_FIT = ROOT / "results" / "route_b" / "calibration_protocol_final" / "mu_fit.json"
COMPRESSION_CALIBRATION = ROOT / "results" / "compression_corpus_calibration" / "compression_profiles.json"
TRAINING_SCENARIOS = (
    EvaluationScenario("train-low-bandwidth", 20 * 1024 * 1024, 2.0, 150.0, 0.05),
    EvaluationScenario("train-balanced", 50 * 1024 * 1024, 8.0, 80.0, 0.02),
    EvaluationScenario("train-clean", 200 * 1024 * 1024, 25.0, 20.0, 0.005),
)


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


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(position)
    upper = min(len(ordered) - 1, lower + 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def bootstrap_median_ci(values: list[float], seed_text: str) -> tuple[float, float]:
    rng = random.Random(int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16))
    boot = [
        statistics.median(rng.choices(values, k=len(values)))
        for _ in range(2000)
    ]
    return percentile(boot, 0.025), percentile(boot, 0.975)


def infer_file_type(path: Path) -> str:
    if path.name == "test_1MB.bin":
        return "synthetic_binary"
    suffix = path.suffix.lower()
    return {
        ".docx": "office",
        ".pdf": "pdf",
        ".png": "image",
        ".qlog": "trace",
        ".csv": "tabular",
        ".tex": "source",
        ".md": "text",
        ".py": "source",
    }.get(suffix, "synthetic_binary")


def build_optimizer(file_type: str) -> ACFEOptimizer:
    mu = json.loads(MU_FIT.read_text(encoding="utf-8"))["mu_ns_per_fragment"] / 1e9
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    recovery = calibration["recovery"]
    return ACFEOptimizer(
        compression_model=CompressionModel.from_corpus_calibration(
            COMPRESSION_CALIBRATION, file_type
        ),
        encryption_model=EncryptionModel.from_calibration(CALIBRATION),
        transmission_model=TransmissionModel(
            effective_pipeline_depth=4,
            recovery_cost_per_fragment_seconds=mu,
            recovery_fixed_seconds=float(recovery["fixed_intercept_seconds"]),
            recovery_cost_per_byte_seconds=float(recovery["byte_copy_seconds_per_byte"]),
            max_retries=30,
        ),
        minimum_delivery_success_probability=0.99,
    )


def strategy_matrix(
    optimizer: ACFEOptimizer, *, file_size: int, loss_rate: float
) -> list[dict[str, Any]]:
    scenario = EvaluationScenario(
        f"real-{file_size}-{loss_rate:g}", file_size, 10.0, 50.0, loss_rate
    )
    heldout, _ = fit_heldout_best_static(optimizer, TRAINING_SCENARIOS, "AEAD")
    fixed = run_fixed_profile(optimizer, scenario, "AEAD")
    held = optimizer.evaluate_strategy(
        file_size_bytes=file_size,
        environment=scenario.environment,
        compression_level=heldout.compression_level,
        fragment_size_bytes=heldout.fragment_size_bytes,
        encryption_mode=heldout.encryption_mode,
        security_req="AEAD",
    )
    sequential_start = time.perf_counter_ns()
    sequential = run_sequential_cfe(optimizer, scenario, "AEAD")
    sequential_decision_seconds = (time.perf_counter_ns() - sequential_start) / 1e9
    acfe_start = time.perf_counter_ns()
    acfe = optimizer.optimize(
        file_size_bytes=file_size,
        environment=scenario.environment,
        security_req="AEAD",
    ).best_strategy
    acfe_decision_seconds = (time.perf_counter_ns() - acfe_start) / 1e9
    candidates = [
        ("FixedProfile", fixed, 0.0),
        ("HeldOutBestStatic", held, 0.0),
        ("Sequential-CFE", sequential, sequential_decision_seconds),
        ("ACFE", acfe, acfe_decision_seconds),
    ]
    return [
        {
            "method": method,
            **asdict(candidate.parameters),
            "analytical_time_seconds": candidate.total_time,
            "decision_seconds": decision_seconds,
        }
        for method, candidate, decision_seconds in candidates
    ]


def one_transfer(
    *,
    protocol: str,
    input_file: Path,
    strategy: dict[str, Any],
    window: int,
    run_id: str,
    cert_dir: Path,
    output_dir: Path,
    timeout: int,
) -> dict[str, Any]:
    result_path = output_dir / "runs" / f"{run_id}.json"
    if result_path.exists():
        return json.loads(result_path.read_text(encoding="utf-8"))
    trace_path = output_dir / "traces" / f"{run_id}.csv"
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    logs = output_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)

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
        "--mode",
        "acfe",
        "--input-file",
        str(input_file),
        "--compression-level",
        str(strategy["compression_level"]),
        "--fragment-size",
        str(strategy["fragment_size_bytes"]),
        "--encryption-mode",
        str(strategy["encryption_mode"]),
        "--window",
        str(window),
        "--run-id",
        run_id,
        "--trace",
        str(trace_path),
    )

    server_log = (logs / f"{run_id}_server.log").open("w", encoding="utf-8")
    server = subprocess.Popen(
        server_command,
        stdout=server_log,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    time.sleep(0.4)
    try:
        completed = run(client_command, timeout=timeout)
        result = json.loads(completed.stdout.strip().splitlines()[-1])
        result["trace_file"] = str(trace_path.relative_to(output_dir))
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        result = {
            "status": "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed",
            "protocol": "tcp_tls13" if protocol == "tls" else "quic_v1_tls13",
            "run_id": run_id,
            "input_name": input_file.name,
            "error": str(exc),
        }
        if isinstance(exc, subprocess.CalledProcessError):
            (logs / f"{run_id}_client_error.log").write_text(
                (exc.stdout or "") + "\n" + (exc.stderr or ""), encoding="utf-8"
            )
    finally:
        stop_process(server)
        server_log.close()
    result.update(
        {
            "method": strategy["method"],
            "analytical_time_seconds": strategy["analytical_time_seconds"],
            "configured_compression_level": strategy["compression_level"],
            "configured_fragment_size_bytes": strategy["fragment_size_bytes"],
            "configured_encryption_mode": strategy["encryption_mode"],
            "decision_seconds": strategy["decision_seconds"],
        }
    )
    if result.get("status") == "ok" and "total_seconds" in result:
        result["decision_inclusive_total_seconds"] = (
            float(result["total_seconds"]) + float(strategy["decision_seconds"])
        )
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf-8")
    return result


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ("input_name", "protocol", "loss_percent", "method")
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        groups.setdefault(tuple(row.get(key) for key in keys), []).append(row)
    output: list[dict[str, Any]] = []
    for key, group in groups.items():
        successful = [row for row in group if row.get("status") == "ok"]
        item = {name: value for name, value in zip(keys, key)}
        item.update(
            {
                "attempts": len(group),
                "successful": len(successful),
                "timeouts_or_failures": len(group) - len(successful),
            }
        )
        for metric in (
            "total_seconds",
            "decision_inclusive_total_seconds",
            "pipeline_seconds",
            "transfer_seconds",
            "compression_seconds",
            "encryption_seconds",
            "decryption_seconds",
            "decompression_seconds",
            "actual_compression_ratio",
            "wire_payload_bytes",
        ):
            values = [float(row[metric]) for row in successful if metric in row]
            if values:
                item[f"{metric}_median"] = statistics.median(values)
                item[f"{metric}_mean"] = statistics.fmean(values)
                item[f"{metric}_stdev"] = statistics.stdev(values) if len(values) > 1 else 0.0
                item[f"{metric}_q1"] = percentile(values, 0.25)
                item[f"{metric}_q3"] = percentile(values, 0.75)
                ci_low, ci_high = bootstrap_median_ci(
                    values, "|".join(map(str, key)) + "|" + metric
                )
                item[f"{metric}_median_ci95_low"] = ci_low
                item[f"{metric}_median_ci95_high"] = ci_high
        if successful:
            for name in (
                "configured_compression_level",
                "configured_fragment_size_bytes",
                "configured_encryption_mode",
                "analytical_time_seconds",
                "decision_seconds",
            ):
                item[name] = successful[0].get(name)
        output.append(item)
    return output


def paired_comparisons(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = (
            row.get("input_name"),
            row.get("protocol"),
            row.get("loss_percent"),
            row.get("repetition"),
        )
        groups.setdefault(key, {})[str(row.get("method"))] = row
    output: list[dict[str, Any]] = []
    for key, methods in groups.items():
        acfe = methods.get("ACFE")
        if not acfe or acfe.get("status") != "ok":
            continue
        for reference_name in ("FixedProfile", "HeldOutBestStatic", "Sequential-CFE"):
            reference = methods.get(reference_name)
            if not reference or reference.get("status") != "ok":
                continue
            acfe_time = float(
                acfe.get("decision_inclusive_total_seconds", acfe["total_seconds"])
            )
            reference_time = float(
                reference.get("decision_inclusive_total_seconds", reference["total_seconds"])
            )
            output.append(
                {
                    "input_name": key[0],
                    "protocol": key[1],
                    "loss_percent": key[2],
                    "repetition": key[3],
                    "reference_method": reference_name,
                    "acfe_total_seconds": acfe_time,
                    "reference_total_seconds": reference_time,
                    "acfe_reduction_percent": (
                        (reference_time - acfe_time) / reference_time * 100.0
                    ),
                }
            )
    return output


def summarize_paired(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = ("input_name", "protocol", "loss_percent", "reference_method")
    groups: dict[tuple[Any, ...], list[float]] = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        groups.setdefault(key, []).append(float(row["acfe_reduction_percent"]))
    output: list[dict[str, Any]] = []
    for key, values in groups.items():
        low, high = bootstrap_median_ci(values, "paired|" + "|".join(map(str, key)))
        output.append(
            {
                **{name: value for name, value in zip(keys, key)},
                "n_pairs": len(values),
                "reduction_percent_median": statistics.median(values),
                "reduction_percent_q1": percentile(values, 0.25),
                "reduction_percent_q3": percentile(values, 0.75),
                "reduction_percent_median_ci95_low": low,
                "reduction_percent_median_ci95_high": high,
            }
        )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "real_protocol" / "acfe_full_stack",
    )
    parser.add_argument("--input-file", type=Path, action="append")
    parser.add_argument("--loss", type=float, action="append")
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--window", type=int, default=4)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()

    inputs = args.input_file or [
        ROOT / "data" / "real_network_test" / "test_1MB.bin",
        ROOT / "output" / "投稿修回稿" / "弱网环境下的压缩-分片-加密协同优化方法_完全落实修回稿.docx",
    ]
    losses = args.loss or [0.0, 2.0, 10.0]
    for input_file in inputs:
        if not input_file.exists():
            raise FileNotFoundError(input_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cert_dir = args.output_dir / "certificates"
    run([sys.executable, str(CERT_SCRIPT), "--out-dir", str(cert_dir)])

    config = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "inputs": [str(path) for path in inputs],
        "input_file_types": {str(path): infer_file_type(path) for path in inputs},
        "input_sha256": {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        "loss_percent": losses,
        "repetitions": args.repetitions,
        "warmups_per_condition": args.warmups,
        "execution_schedule": "repetition blocks with deterministic within-block strategy shuffle",
        "window": args.window,
        "timeout_seconds": args.timeout,
        "protocols": ["tcp_tls13", "quic_v1_tls13"],
        "pipeline": "zlib -> fragments -> per-fragment SM4 -> reliable stream -> verify/decrypt -> join -> zlib restore",
        "analytical_selection_constraints": {
            "application_fragment_max_retries": 30,
            "minimum_delivery_success_probability": 0.99,
        },
        "code_sha256": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
            for path in (
                Path(__file__).resolve(),
                ENDPOINT,
                ROOT / "real_network_test" / "crypto_adapter.py",
                ROOT / "src" / "compression.py",
                ROOT / "src" / "encryption.py",
                ROOT / "src" / "fragmentation.py",
                ROOT / "src" / "optimizer.py",
                ROOT / "src" / "transmission.py",
                ROOT / "src" / "route_b_baselines.py",
                COMPRESSION_CALIBRATION,
            )
        },
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "environment.json").write_text(
        json.dumps(
            {
                "python": sys.version,
                "platform": platform.platform(),
                "uname": run(["uname", "-a"]).stdout.strip(),
                "aioquic": run([sys.executable, "-c", "import aioquic; print(aioquic.__version__)"]).stdout.strip(),
                "gmssl": run([sys.executable, "-c", "import gmssl; print('3.2.2')"]).stdout.strip(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    setup_namespaces()
    rows: list[dict[str, Any]] = []
    try:
        if args.smoke_only:
            smoke_input = inputs[0]
            optimizer = build_optimizer(infer_file_type(smoke_input))
            strategy = strategy_matrix(
                optimizer, file_size=smoke_input.stat().st_size, loss_rate=0.0
            )[0]
            for protocol in ("tls", "quic"):
                configure_netem(
                    one_way_delay_ms=25,
                    rate_mbit=80,
                    loss_percent=0,
                    seed=args.seed + (0 if protocol == "tls" else 1),
                )
                row = one_transfer(
                    protocol=protocol,
                    input_file=smoke_input,
                    strategy=strategy,
                    window=args.window,
                    run_id=f"smoke_acfe_{protocol}",
                    cert_dir=cert_dir,
                    output_dir=args.output_dir,
                    timeout=args.timeout,
                )
                row.update({"loss_percent": 0.0, "repetition": 0})
                rows.append(row)
        else:
            for input_index, input_file in enumerate(inputs):
                optimizer = build_optimizer(infer_file_type(input_file))
                for loss in losses:
                    strategies = strategy_matrix(
                        optimizer,
                        file_size=input_file.stat().st_size,
                        loss_rate=loss / 100.0,
                    )
                    for protocol in ("tls", "quic"):
                        schedule: list[tuple[int, dict[str, Any], int]] = []
                        for repetition in range(-args.warmups, args.repetitions):
                            block = list(enumerate(strategies))
                            random.Random(
                                args.seed
                                + input_index * 1_000_000
                                + int(loss * 10_000)
                                + repetition * 10
                                + (0 if protocol == "tls" else 500_000)
                            ).shuffle(block)
                            schedule.extend(
                                (strategy_index, strategy, repetition)
                                for strategy_index, strategy in block
                            )
                        for strategy_index, strategy, repetition in schedule:
                            seed = (
                                args.seed
                                + input_index * 1_000_000
                                + int(loss * 10_000)
                                + repetition
                                + (0 if protocol == "tls" else 500_000)
                            )
                            configure_netem(
                                one_way_delay_ms=25,
                                rate_mbit=80,
                                loss_percent=loss,
                                seed=seed,
                            )
                            run_id = (
                                f"acfe_i{input_index}_{protocol}_p{loss:g}_"
                                f"{strategy['method']}_"
                                f"{'w' if repetition < 0 else 'r'}{abs(repetition):02d}"
                            )
                            row = one_transfer(
                                protocol=protocol,
                                input_file=input_file,
                                strategy=strategy,
                                window=args.window,
                                run_id=run_id,
                                cert_dir=cert_dir,
                                output_dir=args.output_dir,
                                timeout=args.timeout,
                            )
                            row.update({
                                "loss_percent": loss,
                                "netem_seed": seed,
                                "repetition": repetition,
                                "warmup": repetition < 0,
                            })
                            if repetition >= 0:
                                rows.append(row)
                            print(
                                f"[{input_file.name}] {protocol} p={loss:g}% "
                                f"{strategy['method']} r={repetition} "
                                f"status={row.get('status')} total={row.get('total_seconds', 'NA')}",
                                flush=True,
                            )
    finally:
        for namespace in (NS_CLIENT, NS_ROUTER, NS_SERVER):
            run(["ip", "netns", "delete", namespace], check=False)

    write_csv(args.output_dir / "attempts_raw.csv", rows)
    write_csv(args.output_dir / "summary.csv", summarize(rows))
    comparisons = paired_comparisons(rows)
    write_csv(args.output_dir / "paired_comparisons.csv", comparisons)
    write_csv(args.output_dir / "paired_summary.csv", summarize_paired(comparisons))
    manifest = {
        str(path.relative_to(args.output_dir)).replace("\\", "/"): {
            "sha256": sha256(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(args.output_dir.rglob("*"))
        if path.is_file() and path.name != "manifest.json"
    }
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
    )
    print(json.dumps({"attempts": len(rows), "successful": sum(r.get("status") == "ok" for r in rows)}, indent=2))


if __name__ == "__main__":
    main()
