"""Reproducible application-crypto throughput calibration.

The benchmark exercises the exact SACF data-plane implementations. Secret
material and plaintext are generated with ``secrets.token_bytes`` and are
never persisted; their hashes bind a run without disclosing the bytes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
from pathlib import Path
import platform
import secrets
import ssl
import statistics
import sys
import time
from typing import Callable, Iterable, Protocol, TypeVar

import psutil

from sacf_rl.common.hashing import sha256_file
from sacf_rl.data_plane.crypto import (
    profile_availability,
    protect,
    unprotect,
)
from sacf_rl.data_plane.keys import KeyContext, NonceManager
from sacf_rl.data_plane.models import ApplicationCryptoProfile
from sacf_rl.experiments.matrix_artifacts import atomic_write_csv, atomic_write_json
from sacf_rl.experiments.matrix_artifacts import git_state
from sacf_rl.experiments.matrix_plan import domain_hash


BENCHMARK_SCHEMA_VERSION = 1
BENCHMARK_HASH_DOMAIN = "sacf-crypto-throughput-benchmark-v1"
IMPLEMENTATION_HASH_DOMAIN = "sacf-crypto-implementation-binding-v1"
SCHEDULE_HASH_DOMAIN = "sacf-crypto-benchmark-schedule-v1"
SCHEDULE_SCHEMA_VERSION = 1
BENCHMARK_PROFILES = (
    ApplicationCryptoProfile.AES_256_GCM,
    ApplicationCryptoProfile.SM4_CBC_HMAC_SM3,
)
_T = TypeVar("_T")


class _HashState(Protocol):
    def update(self, data: bytes, /) -> None: ...

    def hexdigest(self) -> str: ...


RAW_FIELDS = (
    "profile",
    "operation",
    "repetition",
    "schedule_index",
    "position_within_repetition",
    "input_bytes",
    "output_bytes",
    "elapsed_ns",
    "cpu_time_ns",
    "bytes_per_second",
    "cpu_bytes_per_second",
)
SUMMARY_FIELDS = (
    "profile",
    "operation",
    "sample_count",
    "input_bytes_per_iteration",
    "total_input_bytes",
    "mean_bytes_per_second",
    "median_bytes_per_second",
    "min_bytes_per_second",
    "max_bytes_per_second",
    "stdev_bytes_per_second",
    "mean_cpu_time_ns",
    "median_cpu_time_ns",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class CryptoBenchmarkConfig:
    """Fixed-size, warmup-separated benchmark parameters."""

    input_bytes: int = 1024 * 1024
    warmup_iterations: int = 2
    repetitions: int = 10
    aad_bytes: int = 64

    def __post_init__(self) -> None:
        if self.input_bytes <= 0:
            raise ValueError("benchmark input_bytes must be positive")
        if self.warmup_iterations < 1:
            raise ValueError("benchmark warmup_iterations must be at least one")
        if self.repetitions < 2:
            raise ValueError("benchmark repetitions must be at least two")
        if self.aad_bytes < 0:
            raise ValueError("benchmark aad_bytes must be non-negative")


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def _cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return platform.processor() or "unknown"


def _cpu_affinity() -> list[int] | None:
    try:
        affinity = psutil.Process().cpu_affinity()
    except (AttributeError, NotImplementedError, OSError, psutil.Error):
        return None
    return [int(value) for value in affinity]


def _environment() -> dict[str, object]:
    wall_clock = time.get_clock_info("perf_counter")
    cpu_clock = time.get_clock_info("process_time")
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "cpu_model": _cpu_model(),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "cpu_affinity": _cpu_affinity(),
        "python_version": platform.python_version(),
        "python_implementation": platform.python_implementation(),
        "python_executable": str(Path(sys.executable).resolve()),
        "openssl_version": ssl.OPENSSL_VERSION,
        "clocks": {
            "wall": {
                "function": "time.perf_counter_ns",
                "implementation": wall_clock.implementation,
                "monotonic": wall_clock.monotonic,
                "adjustable": wall_clock.adjustable,
                "resolution_s": wall_clock.resolution,
            },
            "process_cpu": {
                "function": "time.process_time_ns",
                "implementation": cpu_clock.implementation,
                "monotonic": cpu_clock.monotonic,
                "adjustable": cpu_clock.adjustable,
                "resolution_s": cpu_clock.resolution,
            },
        },
        "dependencies": {
            "sacf-rl": _package_version("sacf-rl"),
            "cryptography": _package_version("cryptography"),
            "gmssl": _package_version("gmssl"),
            "psutil": _package_version("psutil"),
        },
    }


def _implementation_evidence() -> dict[str, object]:
    import sacf_rl.data_plane.crypto as crypto_module
    import sacf_rl.data_plane.keys as keys_module

    files = {
        "data_plane_crypto": Path(crypto_module.__file__).resolve(),
        "data_plane_keys": Path(keys_module.__file__).resolve(),
        "benchmark": Path(__file__).resolve(),
    }
    file_bindings = {
        name: {
            "path": str(path),
            "sha256": sha256_file(path),
        }
        for name, path in files.items()
    }
    profiles = {
        ApplicationCryptoProfile.AES_256_GCM.value: {
            "implementation": "cryptography.hazmat.primitives.ciphers.aead.AESGCM",
            "library_version": _package_version("cryptography"),
            "backend": ssl.OPENSSL_VERSION,
            "measurement_scope": "protect/unprotect including SACF HMAC-SHA256 KDF",
        },
        ApplicationCryptoProfile.SM4_CBC_HMAC_SM3.value: {
            "implementation": "gmssl.sm4.CryptSM4 CBC plus Python hmac using OpenSSL SM3",
            "library_version": _package_version("gmssl"),
            "backend": ssl.OPENSSL_VERSION,
            "measurement_scope": "protect/unprotect including SACF HMAC-SHA256 KDF and HMAC-SM3",
        },
    }
    payload: dict[str, object] = {
        "source_files": file_bindings,
        "profiles": profiles,
    }
    payload["implementation_hash"] = domain_hash(IMPLEMENTATION_HASH_DOMAIN, payload)
    return payload


def _clean_repository_binding(repository_root: str | Path | None) -> dict[str, object]:
    """Bind a formal calibration to the clean checkout containing this code."""

    source = Path(__file__).resolve()
    repository = (
        source.parents[2]
        if repository_root is None
        else Path(repository_root).resolve()
    )
    if not repository.is_dir() or not source.is_relative_to(repository):
        raise ValueError(
            "crypto benchmark repository root must contain the executing SACF source"
        )
    state = git_state(repository)
    commit = state.get("commit")
    branch = state.get("branch")
    porcelain = state.get("porcelain")
    if (
        not isinstance(commit, str)
        or len(commit) not in {40, 64}
        or commit != commit.lower()
        or any(character not in "0123456789abcdef" for character in commit)
        or not isinstance(branch, str)
        or not isinstance(porcelain, list)
    ):
        raise RuntimeError("crypto benchmark Git provenance is malformed")
    if state.get("dirty") is not False or porcelain:
        raise RuntimeError("formal crypto benchmark requires a clean Git worktree")
    return {
        "repository_root": str(repository),
        "commit": commit,
        "branch": branch,
        "dirty": False,
        "porcelain": [],
    }


def _timed_operation(
    operation: Callable[[], _T],
    input_bytes: int,
) -> tuple[_T, int, int, float]:
    started_cpu = time.process_time_ns()
    started = time.perf_counter_ns()
    result = operation()
    elapsed_ns = time.perf_counter_ns() - started
    cpu_time_ns = time.process_time_ns() - started_cpu
    if elapsed_ns <= 0:
        raise RuntimeError("benchmark timer returned a non-positive duration")
    return result, elapsed_ns, cpu_time_ns, input_bytes / (elapsed_ns / 1_000_000_000)


@dataclass(slots=True)
class _ProfileBenchmarkState:
    profile: ApplicationCryptoProfile
    context: KeyContext
    nonces: NonceManager
    ciphertext_chain: _HashState


def _profile_state(
    profile: ApplicationCryptoProfile,
    *,
    file_key: bytes,
    run_token: str,
) -> _ProfileBenchmarkState:
    availability = profile_availability(profile)
    if not availability.available or not availability.real_experiment:
        raise RuntimeError(
            f"formal crypto benchmark cannot execute {profile.value}: "
            f"{availability.reason}"
        )
    context = KeyContext(file_key, f"benchmark-{run_token}-{profile.value.lower()}")
    return _ProfileBenchmarkState(
        profile=profile,
        context=context,
        nonces=NonceManager(context),
        ciphertext_chain=hashlib.sha256(),
    )


def _balanced_latin_phase(
    profiles: tuple[ApplicationCryptoProfile, ...],
    iterations: int,
) -> list[dict[str, object]]:
    """Return a deterministic two-profile Latin schedule.

    Consecutive iteration pairs form ABBA. Each profile is executed exactly
    once in every iteration; first/second-position exposure differs by at most
    one when ``iterations`` is odd and is equal when it is even.
    """

    if len(profiles) != 2 or len(set(profiles)) != 2:
        raise ValueError("crypto benchmark schedule requires two distinct profiles")
    schedule: list[dict[str, object]] = []
    for iteration in range(iterations):
        order = profiles if iteration % 2 == 0 else tuple(reversed(profiles))
        for position, profile in enumerate(order):
            schedule.append({
                "schedule_index": len(schedule),
                "iteration": iteration,
                "position_within_iteration": position,
                "profile": profile.value,
            })
    return schedule


def _phase_balance(
    entries: Iterable[dict[str, object]],
    profiles: tuple[ApplicationCryptoProfile, ...],
) -> dict[str, object]:
    profile_counts = {profile.value: 0 for profile in profiles}
    position_counts = {
        profile.value: {"0": 0, "1": 0}
        for profile in profiles
    }
    for entry in entries:
        profile = str(entry["profile"])
        position = str(int(entry["position_within_iteration"]))
        profile_counts[profile] += 1
        position_counts[profile][position] += 1
    return {
        "profile_execution_counts": profile_counts,
        "position_counts": position_counts,
        "max_within_profile_position_imbalance": max(
            abs(counts["0"] - counts["1"])
            for counts in position_counts.values()
        ),
    }


def _execution_schedule(config: CryptoBenchmarkConfig) -> dict[str, object]:
    warmup = _balanced_latin_phase(BENCHMARK_PROFILES, config.warmup_iterations)
    measurement = _balanced_latin_phase(BENCHMARK_PROFILES, config.repetitions)
    return {
        "schema_version": SCHEDULE_SCHEMA_VERSION,
        "algorithm": "two_profile_cyclic_latin_square_v1",
        "profiles": [profile.value for profile in BENCHMARK_PROFILES],
        "execution_unit": "protect_then_matching_unprotect",
        "warmup": warmup,
        "measurement": measurement,
        "warmup_balance": _phase_balance(warmup, BENCHMARK_PROFILES),
        "measurement_balance": _phase_balance(measurement, BENCHMARK_PROFILES),
    }


def _nonce_for_iteration(
    state: _ProfileBenchmarkState,
    *,
    iteration: int,
    plaintext: bytes,
) -> bytes:
    nonce_size = (
        12
        if state.profile is ApplicationCryptoProfile.AES_256_GCM
        else 16
    )
    return state.nonces.allocate(
        epoch=0,
        block_id=iteration,
        fragment_sequence=0,
        plaintext=plaintext,
        nonce_size=nonce_size,
    )


def _warmup_once(
    state: _ProfileBenchmarkState,
    *,
    iteration: int,
    plaintext: bytes,
    aad: bytes,
) -> None:
    nonce = _nonce_for_iteration(
        state,
        iteration=iteration,
        plaintext=plaintext,
    )
    protected = protect(
        state.profile,
        plaintext,
        aad,
        state.context,
        0,
        nonce,
        real_experiment=True,
    )
    recovered = unprotect(
        state.profile,
        protected,
        aad,
        state.context,
        0,
        real_experiment=True,
    )
    if recovered != plaintext:
        raise RuntimeError(f"{state.profile.value} benchmark warmup round-trip mismatch")


def _measure_once(
    state: _ProfileBenchmarkState,
    *,
    config: CryptoBenchmarkConfig,
    repetition: int,
    schedule_index: int,
    position_within_repetition: int,
    plaintext: bytes,
    aad: bytes,
) -> list[dict[str, object]]:
    iteration = config.warmup_iterations + repetition
    nonce = _nonce_for_iteration(
        state,
        iteration=iteration,
        plaintext=plaintext,
    )
    protected, elapsed_ns, cpu_ns, throughput = _timed_operation(
        lambda: protect(
            state.profile,
            plaintext,
            aad,
            state.context,
            0,
            nonce,
            real_experiment=True,
        ),
        len(plaintext),
    )
    output_bytes = len(protected.nonce) + len(protected.ciphertext) + len(protected.tag)
    rows: list[dict[str, object]] = [{
        "profile": state.profile.value,
        "operation": "protect",
        "repetition": repetition,
        "schedule_index": schedule_index,
        "position_within_repetition": position_within_repetition,
        "input_bytes": len(plaintext),
        "output_bytes": output_bytes,
        "elapsed_ns": elapsed_ns,
        "cpu_time_ns": cpu_ns,
        "bytes_per_second": throughput,
        "cpu_bytes_per_second": (
            None if cpu_ns <= 0 else len(plaintext) / (cpu_ns / 1_000_000_000)
        ),
    }]
    recovered, elapsed_ns, cpu_ns, throughput = _timed_operation(
        lambda: unprotect(
            state.profile,
            protected,
            aad,
            state.context,
            0,
            real_experiment=True,
        ),
        len(plaintext),
    )
    if recovered != plaintext:
        raise RuntimeError(f"{state.profile.value} benchmark round-trip mismatch")
    rows.append({
        "profile": state.profile.value,
        "operation": "unprotect",
        "repetition": repetition,
        "schedule_index": schedule_index,
        "position_within_repetition": position_within_repetition,
        "input_bytes": len(plaintext),
        "output_bytes": len(recovered),
        "elapsed_ns": elapsed_ns,
        "cpu_time_ns": cpu_ns,
        "bytes_per_second": throughput,
        "cpu_bytes_per_second": (
            None if cpu_ns <= 0 else len(plaintext) / (cpu_ns / 1_000_000_000)
        ),
    })
    chain = state.ciphertext_chain
    chain.update(protected.nonce)
    chain.update(protected.ciphertext)
    chain.update(protected.tag)
    return rows


def _summaries(rows: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["profile"]), str(row["operation"]))
        grouped.setdefault(key, []).append(row)
    output: list[dict[str, object]] = []
    for (profile, operation), values in sorted(grouped.items()):
        rates = [float(row["bytes_per_second"]) for row in values]
        cpu_times = [int(row["cpu_time_ns"]) for row in values]
        output.append({
            "profile": profile,
            "operation": operation,
            "sample_count": len(values),
            "input_bytes_per_iteration": int(values[0]["input_bytes"]),
            "total_input_bytes": sum(int(row["input_bytes"]) for row in values),
            "mean_bytes_per_second": statistics.fmean(rates),
            "median_bytes_per_second": statistics.median(rates),
            "min_bytes_per_second": min(rates),
            "max_bytes_per_second": max(rates),
            "stdev_bytes_per_second": statistics.stdev(rates),
            "mean_cpu_time_ns": statistics.fmean(cpu_times),
            "median_cpu_time_ns": statistics.median(cpu_times),
        })
    return output


def run_crypto_benchmark(
    output: str | Path,
    *,
    config: CryptoBenchmarkConfig | None = None,
    repository_root: str | Path | None = None,
) -> dict[str, object]:
    """Execute and atomically publish a two-profile benchmark artifact set."""

    actual_config = config or CryptoBenchmarkConfig()
    root = Path(output).resolve()
    if root.exists():
        raise FileExistsError(root)
    repository = _clean_repository_binding(repository_root)
    root.mkdir(parents=True, exist_ok=False)
    started_utc = _utc_now()
    plaintext = secrets.token_bytes(actual_config.input_bytes)
    aad = secrets.token_bytes(actual_config.aad_bytes)
    file_key = secrets.token_bytes(32)
    run_token = secrets.token_hex(12)
    config_payload = asdict(actual_config)
    config_hash = domain_hash("sacf-crypto-benchmark-config-v1", config_payload)
    implementation = _implementation_evidence()
    environment = _environment()
    execution_schedule = _execution_schedule(actual_config)
    schedule_hash = domain_hash(SCHEDULE_HASH_DOMAIN, execution_schedule)
    states = {
        profile.value: _profile_state(
            profile,
            file_key=file_key,
            run_token=run_token,
        )
        for profile in BENCHMARK_PROFILES
    }
    for entry in execution_schedule["warmup"]:
        if not isinstance(entry, dict):
            raise RuntimeError("invalid crypto benchmark warmup schedule entry")
        _warmup_once(
            states[str(entry["profile"])],
            iteration=int(entry["iteration"]),
            plaintext=plaintext,
            aad=aad,
        )
    raw_rows: list[dict[str, object]] = []
    for entry in execution_schedule["measurement"]:
        if not isinstance(entry, dict):
            raise RuntimeError("invalid crypto benchmark measurement schedule entry")
        raw_rows.extend(_measure_once(
            states[str(entry["profile"])],
            config=actual_config,
            repetition=int(entry["iteration"]),
            schedule_index=int(entry["schedule_index"]),
            position_within_repetition=int(entry["position_within_iteration"]),
            plaintext=plaintext,
            aad=aad,
        ))
    ciphertext_hashes = {
        profile: state.ciphertext_chain.hexdigest()
        for profile, state in states.items()
    }
    summaries = _summaries(raw_rows)

    raw_path = root / "crypto_benchmark_raw.csv"
    summary_path = root / "crypto_benchmark_summary.csv"
    atomic_write_csv(raw_path, raw_rows, fieldnames=RAW_FIELDS)
    atomic_write_csv(summary_path, summaries, fieldnames=SUMMARY_FIELDS)
    excluded = profile_availability(ApplicationCryptoProfile.SM4_GCM)
    completed_utc = _utc_now()
    evidence: dict[str, object] = {
        "schema_version": BENCHMARK_SCHEMA_VERSION,
        "benchmark_kind": "application_crypto_throughput",
        "measurement_class": "local_compute_calibration",
        "started_utc": started_utc,
        "completed_utc": completed_utc,
        "config": config_payload,
        "config_hash": config_hash,
        "git": repository,
        "warmup_excluded_from_results": True,
        "fixed_input_across_profiles_and_repetitions": True,
        "profile_order": [profile.value for profile in BENCHMARK_PROFILES],
        "execution_order": [
            str(entry["profile"])
            for entry in execution_schedule["measurement"]
        ],
        "execution_schedule": execution_schedule,
        "schedule_hash_domain": SCHEDULE_HASH_DOMAIN,
        "schedule_hash": schedule_hash,
        "operation_order": "protect then unprotect within each repetition",
        "throughput_numerator": "plaintext_bytes",
        "throughput_unit": "bytes_per_second",
        "key_mode": "secure_random",
        "random_source": "Python secrets.token_bytes backed by os.urandom",
        "nonce_mode": (
            "NonceManager HMAC-SHA256 allocation from the secure-random file key"
        ),
        "predictable_test_key": False,
        "secret_material_persisted": False,
        "plaintext_persisted": False,
        "input_sha256": hashlib.sha256(plaintext).hexdigest(),
        "aad_sha256": hashlib.sha256(aad).hexdigest(),
        "ciphertext_chain_sha256": dict(sorted(ciphertext_hashes.items())),
        "implementation": implementation,
        "environment": environment,
        "profiles": [profile.value for profile in BENCHMARK_PROFILES],
        "profile_availability": {
            profile.value: asdict(profile_availability(profile))
            for profile in BENCHMARK_PROFILES
        },
        "excluded_profiles": [{
            "profile": ApplicationCryptoProfile.SM4_GCM.value,
            "enforced_exclusion": True,
            "available": excluded.available,
            "real_experiment": excluded.real_experiment,
            "reason": excluded.reason,
        }],
        "known_implementation_limitations": [
            "gmssl SM4-CBC is a Python-facing implementation; its throughput does "
            "not represent optimized native SM4 implementations.",
            "Local-compute calibration rows do not establish end-to-end transfer "
            "superiority.",
        ],
        "raw_rows": len(raw_rows),
        "summary_rows": len(summaries),
        "artifacts": {
            raw_path.name: {"bytes": raw_path.stat().st_size, "sha256": sha256_file(raw_path)},
            summary_path.name: {
                "bytes": summary_path.stat().st_size,
                "sha256": sha256_file(summary_path),
            },
        },
    }
    evidence["benchmark_hash"] = domain_hash(BENCHMARK_HASH_DOMAIN, evidence)
    evidence_path = root / "crypto_benchmark.json"
    atomic_write_json(evidence_path, evidence)
    manifest = {
        "schema_version": 1,
        "created_utc": completed_utc,
        "benchmark_hash": evidence["benchmark_hash"],
        "git_commit": repository["commit"],
        "git_branch": repository["branch"],
        "git_dirty": repository["dirty"],
        "schedule_hash_domain": SCHEDULE_HASH_DOMAIN,
        "schedule_hash": schedule_hash,
        "files": {
            path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            for path in (raw_path, summary_path, evidence_path)
        },
    }
    atomic_write_json(root / "manifest.json", manifest)
    return evidence


__all__ = [
    "BENCHMARK_PROFILES",
    "SCHEDULE_HASH_DOMAIN",
    "CryptoBenchmarkConfig",
    "run_crypto_benchmark",
]
