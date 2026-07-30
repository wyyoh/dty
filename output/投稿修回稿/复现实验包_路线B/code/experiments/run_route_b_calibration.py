"""Measure Route-B crypto and receiver recovery coefficients.

This script writes every timed repetition before producing fitted coefficients.
It deliberately uses the strict SM4 adapter exercised by the RFC 8998 tests;
there is no AES or stream-cipher fallback.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from real_network_test.crypto_adapter import decrypt_fragment, encrypt_fragment


MODES = (
    "SM4-CTR",
    "SM4-CBC",
    "SM4-CBC-HMAC-SM3",
    "SM4-GCM",
    "TLS13-SM4-GCM-SM3",
)
TOTAL_SIZES = (1024, 4096, 16384)
FRAGMENT_SIZES = (1024, 4096, 16384)
RECOVERY_FRAGMENT_COUNTS = (1, 4, 16, 64)
RECOVERY_TOTAL_BYTES = 64 * 1024


def _deterministic_bytes(length: int, seed: str) -> bytes:
    output = bytearray()
    counter = 0
    while len(output) < length:
        output.extend(hashlib.sha256(f"{seed}:{counter}".encode()).digest())
        counter += 1
    return bytes(output[:length])


def _nonce(mode: str, case_id: str, seq: int) -> bytes:
    length = 12 if mode in {"SM4-GCM", "TLS13-SM4-GCM-SM3"} else 16
    return hashlib.sha256(f"{mode}|{case_id}|{seq}".encode()).digest()[:length]


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"No rows available for {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _fit_nonnegative_two_term(
    rows: list[dict[str, object]], time_field: str,
) -> tuple[float, float, float]:
    """Fit time = startup*n + per_MB*MB with nonnegative coefficients."""

    x = np.array([
        [float(row["fragment_count"]), float(row["total_size_bytes"]) / (1024 * 1024)]
        for row in rows
    ])
    y = np.array([float(row[time_field]) for row in rows])
    candidates: list[np.ndarray] = []
    unconstrained = np.linalg.lstsq(x, y, rcond=None)[0]
    if np.all(unconstrained >= 0):
        candidates.append(unconstrained)
    per_mb_only = max(0.0, float(np.dot(x[:, 1], y) / np.dot(x[:, 1], x[:, 1])))
    startup_only = max(0.0, float(np.dot(x[:, 0], y) / np.dot(x[:, 0], x[:, 0])))
    candidates.extend((np.array([0.0, per_mb_only]), np.array([startup_only, 0.0])))
    beta = min(candidates, key=lambda item: float(np.sum((y - x @ item) ** 2)))
    predicted = x @ beta
    denominator = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - float(np.sum((y - predicted) ** 2)) / denominator if denominator else 1.0
    return float(beta[0]), float(beta[1]), r_squared


def benchmark_crypto(repetitions: int, warmups: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    cases: dict[tuple[str, int, int], list[bytes]] = {}
    for mode in MODES:
        for total_size in TOTAL_SIZES:
            for fragment_size in FRAGMENT_SIZES:
                if fragment_size <= total_size:
                    cases[(mode, total_size, fragment_size)] = [
                        _deterministic_bytes(
                            min(fragment_size, total_size - offset), f"{mode}-{offset}"
                        )
                        for offset in range(0, total_size, fragment_size)
                    ]

    schedule = [
        (mode, total_size, fragment_size, repetition)
        for repetition in range(-warmups, repetitions)
        for mode, total_size, fragment_size in cases
    ]
    random.Random(20260710).shuffle(schedule)
    for execution_order, (mode, total_size, fragment_size, repetition) in enumerate(schedule, 1):
        fragments = cases[(mode, total_size, fragment_size)]
        case_id = f"{total_size}-{fragment_size}"
        encrypted = []
        started = time.perf_counter_ns()
        for seq, fragment in enumerate(fragments):
            aad = f"route-b|{case_id}|{seq}|{len(fragments)}".encode()
            encrypted.append(encrypt_fragment(
                mode, fragment, aad=aad, nonce=_nonce(mode, case_id, seq)
            ))
        encryption_seconds = (time.perf_counter_ns() - started) / 1_000_000_000

        started = time.perf_counter_ns()
        restored = [decrypt_fragment(payload) for payload in encrypted]
        decryption_seconds = (time.perf_counter_ns() - started) / 1_000_000_000
        if restored != fragments:
            raise AssertionError(f"Round-trip mismatch for {mode}, {case_id}.")
        if repetition < 0:
            continue
        rows.append({
            "execution_order": execution_order,
            "run_id": repetition + 1,
            "mode": mode,
            "total_size_bytes": total_size,
            "fragment_size_bytes": fragment_size,
            "fragment_count": len(fragments),
            "encryption_seconds": encryption_seconds,
            "decryption_seconds": decryption_seconds,
            "ciphertext_and_crypto_bytes": sum(
                len(__import__("base64").b64decode(payload["ciphertext"]))
                + len(__import__("base64").b64decode(payload["nonce"]))
                + len(__import__("base64").b64decode(payload["tag"]))
                for payload in encrypted
            ),
            "backend": encrypted[0]["backend"],
        })
    return rows


def benchmark_recovery(repetitions: int, warmups: int, inner_loops: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for fragment_count in RECOVERY_FRAGMENT_COUNTS:
        fragment_size = math.ceil(RECOVERY_TOTAL_BYTES / fragment_count)
        payload = _deterministic_bytes(RECOVERY_TOTAL_BYTES, f"recovery-{fragment_count}")
        fragments = {
            seq: payload[offset : offset + fragment_size]
            for seq, offset in enumerate(range(0, len(payload), fragment_size))
        }
        actual_count = len(fragments)
        for repetition in range(-warmups, repetitions):
            started = time.perf_counter_ns()
            checksum = 0
            for _ in range(inner_loops):
                restored = b"".join(fragments[seq] for seq in range(actual_count))
                checksum ^= restored[0]
            elapsed = (time.perf_counter_ns() - started) / 1_000_000_000 / inner_loops
            if len(restored) != len(payload) or checksum < 0:
                raise AssertionError("Receiver recovery benchmark failed.")
            if repetition < 0:
                continue
            rows.append({
                "run_id": repetition + 1,
                "total_size_bytes": len(payload),
                "fragment_count": actual_count,
                "fragment_size_bytes": fragment_size,
                "inner_loops": inner_loops,
                "recovery_seconds": elapsed,
            })
    return rows


def _recovery_fit(rows: list[dict[str, object]]) -> tuple[float, float, float]:
    """Fit recovery = intercept + mu*n; only the slope enters the model."""

    x = np.array([[1.0, float(row["fragment_count"])] for row in rows])
    y = np.array([float(row["recovery_seconds"]) for row in rows])
    beta = np.linalg.lstsq(x, y, rcond=None)[0]
    predicted = x @ beta
    denominator = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - float(np.sum((y - predicted) ** 2)) / denominator if denominator else 1.0
    return max(0.0, float(beta[1])), max(0.0, float(beta[0])), r_squared


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(output_dir: Path, repetitions: int, warmups: int, inner_loops: int) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    started_utc = datetime.now(timezone.utc).isoformat()
    crypto_rows = benchmark_crypto(repetitions, warmups)
    recovery_rows = benchmark_recovery(repetitions, warmups, inner_loops)
    crypto_path = output_dir / "crypto_calibration_raw.csv"
    recovery_path = output_dir / "recovery_calibration_raw.csv"
    _write_csv(crypto_path, crypto_rows)
    _write_csv(recovery_path, recovery_rows)

    profiles: dict[str, dict[str, object]] = {}
    for mode in MODES:
        selected = [row for row in crypto_rows if row["mode"] == mode]
        enc_startup, enc_per_mb, enc_r2 = _fit_nonnegative_two_term(selected, "encryption_seconds")
        dec_startup, dec_per_mb, dec_r2 = _fit_nonnegative_two_term(selected, "decryption_seconds")
        profiles[mode] = {
            "encryption_cost_per_MB": enc_per_mb,
            "decryption_cost_per_MB": dec_per_mb,
            "startup_cost_per_fragment_seconds": (enc_startup + dec_startup) / 2,
            "encryption_startup_seconds": enc_startup,
            "decryption_startup_seconds": dec_startup,
            "encryption_r_squared": enc_r2,
            "decryption_r_squared": dec_r2,
            "observations": len(selected),
        }

    mu, intercept, recovery_r2 = _recovery_fit(recovery_rows)
    per_count_means = {
        str(count): statistics.mean(
            float(row["recovery_seconds"]) for row in recovery_rows
            if int(row["fragment_count"]) == count
        )
        for count in RECOVERY_FRAGMENT_COUNTS
    }
    artifact = {
        "schema_version": "route-b-calibration-1.0",
        "started_utc": started_utc,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "method": {
            "repetitions": repetitions,
            "warmups_per_case": warmups,
            "crypto_total_sizes_bytes": list(TOTAL_SIZES),
            "crypto_fragment_sizes_bytes": list(FRAGMENT_SIZES),
            "recovery_total_bytes": RECOVERY_TOTAL_BYTES,
            "recovery_fragment_counts": list(RECOVERY_FRAGMENT_COUNTS),
            "recovery_inner_loops": inner_loops,
            "timer": "time.perf_counter_ns",
            "crypto_schedule": "interleaved deterministic shuffle, seed=20260710",
            "crypto_scope": "strict gmssl Route-B adapter including key setup and base64 serialization",
            "recovery_scope": "ordered dictionary lookup and byte join only",
        },
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": sys.version,
            "python_executable": sys.executable,
            "cpu_count": os.cpu_count(),
        },
        "crypto_profiles": profiles,
        "recovery": {
            "mu_seconds_per_fragment": mu,
            "fixed_intercept_seconds": intercept,
            "r_squared": recovery_r2,
            "mean_seconds_by_fragment_count": per_count_means,
            "observations": len(recovery_rows),
        },
        "raw_files": {
            crypto_path.name: _sha256(crypto_path),
            recovery_path.name: _sha256(recovery_path),
        },
    }
    artifact_path = output_dir / "calibration_profiles.json"
    artifact_path.write_text(json.dumps(artifact, ensure_ascii=False, indent=2), encoding="utf-8")
    return artifact_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Route-B measured calibration.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results" / "route_b" / "calibration")
    parser.add_argument("--repetitions", type=int, default=30)
    parser.add_argument("--warmups", type=int, default=2)
    parser.add_argument("--recovery-inner-loops", type=int, default=500)
    args = parser.parse_args()
    if args.repetitions < 2 or args.warmups < 0 or args.recovery_inner_loops < 1:
        parser.error("repetitions>=2, warmups>=0 and recovery-inner-loops>=1 are required.")
    artifact = run(args.output_dir, args.repetitions, args.warmups, args.recovery_inner_loops)
    print(artifact)


if __name__ == "__main__":
    main()
