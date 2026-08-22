"""Crash-safe journals and provenance helpers for long Linux matrices."""

from __future__ import annotations

import base64
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import threading
from typing import Iterable, Mapping

import psutil

from sacf_rl.common.hashing import sha256_file
from sacf_rl.experiments.matrix_plan import (
    TASK_PROJECT_SCOPE_FIELDS,
    canonical_task_binding,
    canonical_json_bytes,
    domain_hash,
    validate_timeout_s,
)


ATTEMPT_SCHEMA_VERSION = 1
MANIFEST_SCHEMA_VERSION = 1
ARTIFACT_HASH_DOMAIN = "sacf-linux-netem-artifact-tree-v1"
WSL_APPLICATION_PROVENANCE_SCHEMA_VERSION = 1
WSL_APPLICATION_PROVENANCE_SOURCE = "absolute_wsl_exe_version_probe"
WSL_ENVIRONMENT_BINDING_DOMAIN = "sacf-linux-netem-environment-binding-v2"
LEGACY_ENVIRONMENT_BINDING_DOMAIN = "sacf-linux-netem-environment-binding-v1"
MAX_WSL_VERSION_STREAM_BYTES = 1024 * 1024
_WSL_VERSION_PATTERN = re.compile(
    r"(?<![0-9.])(\d+\.\d+\.\d+(?:\.\d+)?)(?![0-9.])"
)
_WSL_PRODUCT_LINE_PATTERN = re.compile(r"^WSL(?=[^A-Za-z0-9]|$)", re.IGNORECASE)
_FIXED_WSL_EXECUTABLE = Path("/mnt/c/Windows/System32/wsl.exe")
_STABLE_ENVIRONMENT_FIELDS = (
    "platform_class",
    "system",
    "kernel_release",
    "kernel_version",
    "proc_version",
    "python",
    "python_executable",
    "cpu",
    "logical_cpu_count",
    "physical_cpu_count",
    "packages",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: object, *, exclusive: bool = False) -> None:
    """Durably publish canonical evidence without exposing a partial JSON file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    if exclusive and path.exists():
        raise FileExistsError(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        if exclusive and path.exists():
            raise FileExistsError(path)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_csv(
    path: Path,
    rows: Iterable[Mapping[str, object]],
    *,
    fieldnames: Iterable[str] | None = None,
) -> None:
    values = [dict(row) for row in rows]
    fields = list(fieldnames or sorted({key for row in values for key in row}))
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        with temporary.open("x", encoding="utf-8-sig", newline="") as stream:
            if fields:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
                writer.writeheader()
                writer.writerows({key: row.get(key, "") for key in fields} for row in values)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def hash_path(path: Path) -> str:
    """Hash a file or a complete directory tree with relative-path binding."""

    resolved = path.resolve()
    if resolved.is_file():
        return sha256_file(resolved)
    if not resolved.is_dir():
        return domain_hash(ARTIFACT_HASH_DOMAIN, {"missing": str(resolved)})
    entries = []
    for child in sorted(resolved.rglob("*")):
        if child.is_file():
            entries.append({
                "path": child.relative_to(resolved).as_posix(),
                "bytes": child.stat().st_size,
                "sha256": sha256_file(child),
            })
    return domain_hash(ARTIFACT_HASH_DOMAIN, entries)


def _git(project_root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", *arguments],
        cwd=project_root,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
        shell=False,
    )
    return result.stdout.strip()


def git_state(project_root: Path) -> dict[str, object]:
    status = _git(project_root, "status", "--porcelain")
    return {
        "commit": _git(project_root, "rev-parse", "HEAD"),
        "branch": _git(project_root, "branch", "--show-current"),
        "dirty": bool(status),
        "porcelain": status.splitlines(),
    }


def _resolve_wsl_executable() -> Path:
    """Resolve only the allowlisted Windows-owned WSL launcher."""

    candidate = _FIXED_WSL_EXECUTABLE
    if not candidate.is_absolute():
        raise RuntimeError("WSL application provenance fixed executable is not absolute")
    if candidate.is_symlink():
        raise RuntimeError("WSL application provenance fixed executable is a symlink")
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise RuntimeError(
            f"WSL application provenance fixed executable is unavailable: {candidate}"
        ) from exc
    if not resolved.is_file():
        raise RuntimeError(
            f"WSL application provenance fixed executable is not a regular file: {resolved}"
        )
    return resolved


def _stat_identity(value: os.stat_result) -> list[int]:
    return [
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_size),
        int(value.st_mtime_ns),
    ]


def _stable_executable_record(path: Path) -> dict[str, object]:
    """Hash one regular executable through a stable, no-follow file descriptor."""

    try:
        path_before = path.lstat()
    except OSError as exc:
        raise RuntimeError(
            f"WSL application provenance executable cannot be inspected: {path}"
        ) from exc
    if stat.S_ISLNK(path_before.st_mode) or not stat.S_ISREG(path_before.st_mode):
        raise RuntimeError(
            f"WSL application provenance executable is not a regular non-symlink: {path}"
        )
    flags = os.O_RDONLY
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise RuntimeError(
            f"WSL application provenance executable cannot be opened safely: {path}"
        ) from exc
    try:
        descriptor_before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(descriptor_before.st_mode)
            or _stat_identity(path_before) != _stat_identity(descriptor_before)
        ):
            raise RuntimeError(
                "WSL application provenance executable changed before stable read"
            )
        digest = hashlib.sha256()
        byte_count = 0
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
            byte_count += len(chunk)
        descriptor_after = os.fstat(descriptor)
        try:
            path_after = path.lstat()
        except OSError as exc:
            raise RuntimeError(
                "WSL application provenance executable disappeared during stable read"
            ) from exc
        if (
            _stat_identity(descriptor_before) != _stat_identity(descriptor_after)
            or _stat_identity(descriptor_after) != _stat_identity(path_after)
            or byte_count != descriptor_after.st_size
        ):
            raise RuntimeError(
                "WSL application provenance executable changed during stable read"
            )
        return {
            "bytes": byte_count,
            "sha256": digest.hexdigest(),
            "identity": _stat_identity(descriptor_after),
        }
    finally:
        os.close(descriptor)


def _decode_wsl_version_stream(raw: bytes, *, label: str) -> tuple[str, list[str]]:
    if len(raw) > MAX_WSL_VERSION_STREAM_BYTES:
        raise RuntimeError(
            f"WSL application provenance {label} exceeds the evidence size limit"
        )
    try:
        text = raw.decode("utf-16-le", errors="strict").lstrip("\ufeff")
    except UnicodeDecodeError as exc:
        raise RuntimeError(
            f"WSL application provenance {label} is not valid UTF-16LE"
        ) from exc
    if "\x00" in text:
        raise RuntimeError(f"WSL application provenance {label} contains NUL text")
    return text, [line.strip() for line in text.splitlines() if line.strip()]


def _parse_wsl_application_version(lines: Iterable[str]) -> str:
    normalized = list(lines)
    if (
        not normalized
        or any(not isinstance(line, str) or not line for line in normalized)
        or _WSL_PRODUCT_LINE_PATTERN.match(normalized[0]) is None
    ):
        raise RuntimeError(
            "WSL application provenance first line does not identify the WSL product"
        )
    matches = _WSL_VERSION_PATTERN.findall(normalized[0])
    if len(matches) != 1:
        raise RuntimeError(
            "WSL application provenance first line has an ambiguous semantic version"
        )
    return matches[0]


def _probe_wsl_application_provenance(
    executable: str | Path | None = None,
) -> dict[str, object]:
    """Capture one fail-closed, byte-bound ``wsl.exe --version`` probe."""

    path = _resolve_wsl_executable() if executable is None else Path(executable)
    if not path.is_absolute():
        raise RuntimeError("WSL application provenance executable is not absolute")
    try:
        path = path.resolve(strict=True)
    except OSError as exc:
        raise RuntimeError(
            f"WSL application provenance executable is unavailable: {path}"
        ) from exc
    if not path.is_file():
        raise RuntimeError(
            f"WSL application provenance executable is not a regular file: {path}"
        )
    executable_record = _stable_executable_record(path)
    argv = [str(path), "--version"]
    try:
        probe = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            timeout=15,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("WSL application provenance probe could not execute") from exc
    stdout = bytes(probe.stdout)
    stderr = bytes(probe.stderr)
    _stdout_text, stdout_lines = _decode_wsl_version_stream(stdout, label="stdout")
    _stderr_text, stderr_lines = _decode_wsl_version_stream(stderr, label="stderr")
    if probe.returncode != 0:
        raise RuntimeError(
            "WSL application provenance probe returned "
            f"non-zero status {probe.returncode}"
        )
    parsed_version = _parse_wsl_application_version(stdout_lines)
    ending_executable_record = _stable_executable_record(path)
    if ending_executable_record != executable_record:
        raise RuntimeError(
            "WSL application provenance executable changed during the version probe"
        )
    return {
        "schema_version": WSL_APPLICATION_PROVENANCE_SCHEMA_VERSION,
        "source": WSL_APPLICATION_PROVENANCE_SOURCE,
        "executable_path": str(path),
        "executable_bytes": executable_record["bytes"],
        "executable_sha256": executable_record["sha256"],
        "argv": argv,
        "returncode": int(probe.returncode),
        "stdout_encoding": "utf-16-le",
        "stdout_raw_base64": base64.b64encode(stdout).decode("ascii"),
        "stderr_raw_base64": base64.b64encode(stderr).decode("ascii"),
        "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
        "stderr_sha256": hashlib.sha256(stderr).hexdigest(),
        "stdout_lines": stdout_lines,
        "stderr_lines": stderr_lines,
        "parsed_version": parsed_version,
    }


def assert_wsl_application_provenance_unchanged(
    environment: Mapping[str, object],
) -> None:
    """Re-probe the WSL application before publishing a completed run."""

    if environment.get("platform_class") != "WSL2":
        return
    expected = environment.get("wsl_application_provenance")
    if not isinstance(expected, dict):
        raise RuntimeError("formal WSL environment lacks application provenance")
    observed = _probe_wsl_application_provenance()
    if observed != expected:
        raise RuntimeError("WSL application provenance changed during the run")


def environment_binding(metadata: Mapping[str, object]) -> str:
    """Bind stable platform, dependency, and WSL application provenance."""

    stable = {key: metadata.get(key) for key in _STABLE_ENVIRONMENT_FIELDS}
    if metadata.get("environment_schema_version") == 2:
        stable.update({
            "environment_schema_version": metadata.get("environment_schema_version"),
            "environment_binding_domain": metadata.get("environment_binding_domain"),
            "is_wsl2": metadata.get("is_wsl2"),
            "network_execution": metadata.get("network_execution"),
            "measurement_class": metadata.get("measurement_class"),
            "os_release": metadata.get("os_release"),
            "ubuntu_version": metadata.get("ubuntu_version"),
            "wsl_application_version": metadata.get("wsl_application_version"),
            "wsl_version_output": metadata.get("wsl_version_output"),
            "wsl_application_provenance": metadata.get(
                "wsl_application_provenance"
            ),
        })
        domain = WSL_ENVIRONMENT_BINDING_DOMAIN
    else:
        domain = LEGACY_ENVIRONMENT_BINDING_DOMAIN
    return domain_hash(domain, stable)


def environment_metadata(
    *,
    require_wsl_application_provenance: bool = False,
) -> dict[str, object]:
    proc_version = ""
    try:
        proc_version = Path("/proc/version").read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        pass
    release = platform.release()
    wsl = "microsoft" in (release + " " + proc_version).lower()
    if platform.system() == "Linux":
        platform_class = "WSL2" if wsl else "native_linux"
    else:
        platform_class = platform.system() or "unknown"
    packages: dict[str, str] = {}
    for name in (
        "sacf-rl",
        "numpy",
        "PyYAML",
        "psutil",
        "cryptography",
        "gmssl",
        "torch",
        "stable-baselines3",
        "sb3-contrib",
        "aioquic",
    ):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not_installed"
    memory = psutil.virtual_memory()
    swap = psutil.swap_memory()
    os_release: dict[str, str] = {}
    os_release_path = Path("/etc/os-release")
    if os_release_path.is_file():
        try:
            for line in os_release_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                if "=" not in line or line.startswith("#"):
                    continue
                key, value = line.split("=", 1)
                os_release[key] = value.strip().strip('"')
        except OSError:
            os_release = {}
    cpu_model = platform.processor()
    cpuinfo_path = Path("/proc/cpuinfo")
    if cpuinfo_path.is_file():
        try:
            for line in cpuinfo_path.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    cpu_model = line.split(":", 1)[1].strip()
                    break
        except OSError:
            pass
    try:
        load_average: list[float] | None = [float(value) for value in os.getloadavg()]
    except (AttributeError, OSError):
        load_average = None
    declared_wsl_version = os.environ.get("SACF_WSL_VERSION")
    wsl_application_version: str | None = None
    wsl_version_output: list[str] = []
    wsl_application_provenance: dict[str, object] | None = None
    if wsl:
        try:
            wsl_application_provenance = _probe_wsl_application_provenance()
        except RuntimeError:
            if require_wsl_application_provenance:
                raise
            wsl_application_version = declared_wsl_version
        else:
            wsl_application_version = str(wsl_application_provenance["parsed_version"])
            wsl_version_output = list(wsl_application_provenance["stdout_lines"])
            if (
                require_wsl_application_provenance
                and declared_wsl_version is not None
                and declared_wsl_version != wsl_application_version
            ):
                raise RuntimeError(
                    "SACF_WSL_VERSION differs from the live WSL application probe"
                )
    payload: dict[str, object] = {
        "created_utc": utc_now(),
        "platform_class": platform_class,
        "network_execution": "linux_netns_veth_tc_netem",
        "measurement_class": "controlled_emulation",
        "is_wsl2": wsl,
        "wsl_application_version": wsl_application_version,
        "wsl_version_output": wsl_version_output,
        "system": platform.system(),
        "kernel_release": release,
        "kernel_version": platform.version(),
        "proc_version": proc_version,
        "python": sys.version,
        "python_executable": sys.executable,
        "os_release": os_release,
        "ubuntu_version": os_release.get("PRETTY_NAME"),
        "cpu": cpu_model,
        "logical_cpu_count": psutil.cpu_count(logical=True),
        "physical_cpu_count": psutil.cpu_count(logical=False),
        "memory_total_bytes": memory.total,
        "memory_available_bytes": memory.available,
        "swap_total_bytes": swap.total,
        "swap_used_bytes": swap.used,
        "load_average_1_5_15": load_average,
        "packages": packages,
    }
    if require_wsl_application_provenance:
        payload["environment_schema_version"] = 2
        payload["environment_binding_domain"] = WSL_ENVIRONMENT_BINDING_DOMAIN
        payload["wsl_application_provenance"] = wsl_application_provenance
    elif wsl_application_provenance is not None:
        payload["environment_schema_version"] = 2
        payload["wsl_application_provenance"] = wsl_application_provenance
        payload["environment_binding_domain"] = WSL_ENVIRONMENT_BINDING_DOMAIN
    return payload


class RunLock:
    """OS-backed run lock released automatically after a crash or WSL shutdown."""

    def __init__(self, output: Path) -> None:
        self.path = output / ".runner.lock"
        self.descriptor: int | None = None
        self._backend: str | None = None

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.name == "posix":
                import fcntl

                fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self._backend = "flock"
            else:
                import msvcrt

                if os.fstat(descriptor).st_size == 0:
                    os.write(descriptor, b"\0")
                    os.fsync(descriptor)
                os.lseek(descriptor, 0, os.SEEK_SET)
                msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
                self._backend = "msvcrt"
        except (BlockingIOError, OSError) as exc:
            os.close(descriptor)
            raise RuntimeError(f"matrix output is locked: {self.path}") from exc
        self.descriptor = descriptor
        payload = json.dumps({
            "pid": os.getpid(),
            "created_utc": utc_now(),
            "host": platform.node(),
            "backend": self._backend,
        }, sort_keys=True).encode("utf-8") + b"\n"
        os.ftruncate(descriptor, 0)
        os.lseek(descriptor, 0, os.SEEK_SET)
        os.write(descriptor, payload)
        os.fsync(descriptor)
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self.descriptor is not None:
            if self._backend == "flock":
                import fcntl

                fcntl.flock(self.descriptor, fcntl.LOCK_UN)
            elif self._backend == "msvcrt":
                import msvcrt

                os.lseek(self.descriptor, 0, os.SEEK_SET)
                msvcrt.locking(self.descriptor, msvcrt.LK_UNLCK, 1)
            os.close(self.descriptor)
            self.descriptor = None
        self._backend = None


class AttemptJournal:
    """Immutable attempt records with a reconstructible effective result view."""

    def __init__(self, output: Path) -> None:
        self.output = output.resolve()
        self.attempt_root = self.output / "attempts"
        self.source_root = self.output / "sources"
        self.attempt_root.mkdir(parents=True, exist_ok=True)
        self.source_root.mkdir(parents=True, exist_ok=True)
        # Per-attempt records are authoritative.  If a previous process died
        # after committing one but before refreshing the compact root indexes,
        # reconcile once when the run is reopened.
        if (self.output / "manifest.json").is_file():
            self._reconcile_incremental_indexes()

    def allocate(self, task: Mapping[str, object]) -> tuple[int, Path]:
        task_key = str(task["task_key"])
        if len(task_key) != 64 or any(
            character not in "0123456789abcdef" for character in task_key
        ):
            raise ValueError("task_key must be a SHA-256 digest")
        parent = self.attempt_root / task_key
        parent.mkdir(parents=True, exist_ok=True)
        numbers = []
        for child in parent.glob("attempt-*"):
            try:
                numbers.append(int(child.name.removeprefix("attempt-")))
            except ValueError:
                continue
        number = max(numbers, default=-1) + 1
        directory = parent / f"attempt-{number:04d}"
        directory.mkdir(parents=False, exist_ok=False)
        return number, directory

    def commit(
        self,
        task: Mapping[str, object],
        *,
        attempt_number: int,
        attempt_dir: Path,
        transfer: Mapping[str, object],
        blocks: Iterable[Mapping[str, object]],
    ) -> dict[str, object]:
        if attempt_number < 0 or attempt_dir.parent.name != str(task["task_key"]):
            raise ValueError("attempt directory does not match task identity")
        path = attempt_dir / "attempt.json"
        if path.exists():
            raise FileExistsError(path)
        if any(field in task for field in TASK_PROJECT_SCOPE_FIELDS):
            frozen_binding = canonical_task_binding(task)
            if any(
                field not in transfer or transfer[field] != value
                for field, value in frozen_binding.items()
            ):
                raise ValueError("transfer identity differs from its frozen task binding")
        task_timeout = task.get("timeout_s")
        transfer_timeout = transfer.get("timeout_s")
        if task_timeout is not None or transfer_timeout is not None:
            frozen_timeout_s = validate_timeout_s(
                task_timeout,
                label="task timeout_s",
            )
            if validate_timeout_s(
                transfer_timeout,
                label="transfer timeout_s",
            ) != frozen_timeout_s:
                raise ValueError("transfer timeout_s differs from its frozen task binding")
        record: dict[str, object] = {
            "schema_version": ATTEMPT_SCHEMA_VERSION,
            "created_utc": utc_now(),
            "attempt_number": attempt_number,
            "task": dict(task),
            "transfer": dict(transfer),
            "blocks": [dict(row) for row in blocks],
        }
        record["record_hash"] = domain_hash("sacf-linux-netem-attempt-v1", record)
        atomic_write_json(path, record, exclusive=True)
        self._write_attempt_manifest(attempt_dir)
        self._update_incremental_indexes(record, attempt_dir)
        return record

    def _write_attempt_manifest(self, attempt_dir: Path) -> None:
        files: dict[str, dict[str, object]] = {}
        for path in sorted(attempt_dir.rglob("*")):
            if path.is_file() and path.name != "attempt_manifest.json":
                files[path.relative_to(attempt_dir).as_posix()] = {
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
        atomic_write_json(
            attempt_dir / "attempt_manifest.json",
            {"schema_version": 1, "created_utc": utc_now(), "files": files},
            exclusive=True,
        )

    def records(self) -> list[dict[str, object]]:
        records: list[dict[str, object]] = []
        for path in self.attempt_root.glob("*/attempt-*/attempt.json"):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"invalid committed attempt: {path}") from exc
            if not isinstance(raw, dict) or raw.get("schema_version") != ATTEMPT_SCHEMA_VERSION:
                raise RuntimeError(f"unsupported committed attempt: {path}")
            claimed_hash = raw.get("record_hash")
            payload = dict(raw)
            payload.pop("record_hash", None)
            if claimed_hash != domain_hash("sacf-linux-netem-attempt-v1", payload):
                raise RuntimeError(f"attempt record hash mismatch: {path}")
            records.append(raw)
        return sorted(
            records,
            key=lambda row: (
                int(dict(row["task"])["global_index"]),
                int(row["attempt_number"]),
            ),
        )

    def effective_by_task(self) -> dict[str, dict[str, object]]:
        grouped: dict[str, list[dict[str, object]]] = {}
        for record in self.records():
            task_key = str(dict(record["task"])["task_key"])
            grouped.setdefault(task_key, []).append(record)
        effective: dict[str, dict[str, object]] = {}
        for task_key, records in grouped.items():
            successes = [
                record for record in records
                if dict(record["transfer"]).get("status") == "ok"
                and dict(record["transfer"]).get("completed") is True
            ]
            effective[task_key] = successes[0] if successes else records[-1]
        return effective

    def failures(self) -> list[dict[str, object]]:
        return [
            record for record in self.records()
            if not (
                dict(record["transfer"]).get("status") == "ok"
                and dict(record["transfer"]).get("completed") is True
            )
        ]

    def should_run(self, task: Mapping[str, object], *, retry_failed: bool) -> bool:
        current = self.effective_by_task().get(str(task["task_key"]))
        if current is None:
            return True
        transfer = dict(current["transfer"])
        if transfer.get("status") == "ok" and transfer.get("completed") is True:
            return False
        return bool(retry_failed)

    def register_source(self, scenario_id: str, path: Path, sha256: str) -> None:
        if not path.is_file() or sha256_file(path) != sha256:
            raise ValueError("source registration hash does not match the source file")
        manifest = self._load_manifest()
        sources = dict(manifest.get("sources", {}))
        record = {
            "path": path.relative_to(self.output).as_posix(),
            "bytes": path.stat().st_size,
            "sha256": sha256,
        }
        existing = sources.get(scenario_id)
        if existing is not None and existing != record:
            raise RuntimeError(f"registered source changed for scenario {scenario_id}")
        sources[scenario_id] = record
        manifest["sources"] = sources
        self._write_manifest(manifest)

    def source_record(self, scenario_id: str) -> dict[str, object] | None:
        source = dict(self._load_manifest().get("sources", {})).get(scenario_id)
        if source is None:
            return None
        if not isinstance(source, dict):
            raise RuntimeError("source manifest entry must be an object")
        return dict(source)

    def register_files(self, paths: Iterable[Path], **metadata: object) -> None:
        manifest = self._load_manifest()
        if "timeout_s" in metadata:
            frozen_timeout_s = validate_timeout_s(
                metadata["timeout_s"],
                label="manifest timeout_s",
            )
            existing_timeout = manifest.get("timeout_s")
            if (
                existing_timeout is not None
                and validate_timeout_s(
                    existing_timeout,
                    label="existing manifest timeout_s",
                ) != frozen_timeout_s
            ):
                raise RuntimeError("manifest timeout_s differs from its frozen binding")
            metadata["timeout_s"] = frozen_timeout_s
        files = dict(manifest.get("files", {}))
        for path in paths:
            if path.is_file():
                files[path.relative_to(self.output).as_posix()] = {
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
        manifest["files"] = files
        manifest.update(metadata)
        self._write_manifest(manifest)

    def publish_attempt_history(self) -> None:
        """Bind every immutable attempt into the root run manifest.

        Live commits keep compact counters so a long matrix does not rewrite a
        growing index after every transfer. The complete mapping is published
        once when aggregate outputs are rebuilt; reopening for resume removes
        and regenerates this derived mapping before accepting new evidence.
        """

        grouped: dict[str, list[dict[str, object]]] = {}
        for record in self.records():
            task_key = str(dict(record["task"])["task_key"])
            attempt_dir = (
                self.attempt_root
                / task_key
                / f"attempt-{int(record['attempt_number']):04d}"
            )
            grouped.setdefault(task_key, []).append(
                self._attempt_index_row(record, attempt_dir)
            )
        for values in grouped.values():
            values.sort(key=lambda value: int(value["attempt_number"]))
        manifest = self._load_manifest()
        manifest["attempts"] = dict(sorted(grouped.items()))
        self._write_manifest(manifest)

    def _load_manifest(self) -> dict[str, object]:
        path = self.output / "manifest.json"
        if path.is_file():
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict) or raw.get("schema_version") != MANIFEST_SCHEMA_VERSION:
                raise RuntimeError("incremental manifest schema mismatch")
            return raw
        return {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "created_utc": utc_now(),
            "execution_scope": "linux_three_namespace_netem",
            "platform_class_required": "WSL2_or_native_linux",
            "network_execution": "linux_netns_veth_tc_netem",
            "measurement_class": "controlled_emulation",
            "attempt_index": "attempts/*/attempt-*/attempt_manifest.json",
            "sources": {},
            "files": {},
        }

    def _write_manifest(self, manifest: dict[str, object]) -> None:
        manifest["updated_utc"] = utc_now()
        atomic_write_json(self.output / "manifest.json", manifest)

    @staticmethod
    def _completed(record: Mapping[str, object]) -> bool:
        transfer = dict(record["transfer"])  # type: ignore[arg-type]
        return transfer.get("status") == "ok" and transfer.get("completed") is True

    @staticmethod
    def _failure_index_row(record: Mapping[str, object]) -> dict[str, object]:
        row = {
            "task": record["task"],
            "attempt_number": record["attempt_number"],
            "transfer": record["transfer"],
            "record_hash": record["record_hash"],
        }
        task = dict(record["task"])  # type: ignore[arg-type]
        if task.get("timeout_s") is not None:
            row["timeout_s"] = task["timeout_s"]
        return row

    def _attempt_index_row(
        self,
        record: Mapping[str, object],
        attempt_dir: Path,
    ) -> dict[str, object]:
        transfer = dict(record["transfer"])  # type: ignore[arg-type]
        return {
            "task_key": dict(record["task"])["task_key"],  # type: ignore[arg-type]
            "attempt_number": record["attempt_number"],
            "status": transfer.get("status", "failed"),
            "completed": self._completed(record),
            "record_hash": record["record_hash"],
            "attempt_path": (attempt_dir / "attempt.json").relative_to(self.output).as_posix(),
            "attempt_manifest_path": (
                attempt_dir / "attempt_manifest.json"
            ).relative_to(self.output).as_posix(),
            "attempt_manifest_sha256": sha256_file(attempt_dir / "attempt_manifest.json"),
        }

    def _update_incremental_indexes(
        self,
        record: Mapping[str, object],
        attempt_dir: Path,
    ) -> None:
        """Update compact indexes without rescanning prior successful attempts."""

        failure_path = self.output / "failures.json"
        failures: list[dict[str, object]] = []
        if failure_path.is_file():
            raw = json.loads(failure_path.read_text(encoding="utf-8"))
            if not isinstance(raw, list):
                raise RuntimeError("failures.json must contain a list")
            failures = [dict(row) for row in raw if isinstance(row, dict)]
        if not self._completed(record):
            failures.append(self._failure_index_row(record))
        atomic_write_json(failure_path, failures)

        manifest = self._load_manifest()
        task_key = str(dict(record["task"])["task_key"])  # type: ignore[arg-type]
        first_attempt_for_task = sum(
            1 for _path in (self.attempt_root / task_key).glob("attempt-*/attempt.json")
        ) == 1
        manifest["attempt_count"] = int(manifest.get("attempt_count", 0)) + 1
        manifest["failed_attempt_count"] = len(failures)
        manifest["effective_task_count"] = int(manifest.get("effective_task_count", 0)) + int(
            first_attempt_for_task
        )
        manifest["latest_attempt"] = self._attempt_index_row(record, attempt_dir)
        files = dict(manifest.get("files", {}))
        files["failures.json"] = {
            "bytes": failure_path.stat().st_size,
            "sha256": sha256_file(failure_path),
        }
        manifest["files"] = files
        self._write_manifest(manifest)

    def _reconcile_incremental_indexes(self) -> None:
        """Rebuild compact indexes once at resume startup after any crash."""

        records = self.records()
        failures = [
            self._failure_index_row(record)
            for record in records
            if not self._completed(record)
        ]
        failure_path = self.output / "failures.json"
        atomic_write_json(failure_path, failures)
        manifest = self._load_manifest()
        manifest.pop("attempts", None)
        manifest["attempt_index"] = "attempts/*/attempt-*/attempt_manifest.json"
        manifest["attempt_count"] = len(records)
        manifest["failed_attempt_count"] = len(failures)
        manifest["effective_task_count"] = len({
            str(dict(record["task"])["task_key"]) for record in records
        })
        if records:
            latest = max(records, key=lambda row: str(row["created_utc"]))
            task_key = str(dict(latest["task"])["task_key"])
            attempt_dir = self.attempt_root / task_key / f"attempt-{int(latest['attempt_number']):04d}"
            manifest["latest_attempt"] = self._attempt_index_row(latest, attempt_dir)
        else:
            manifest.pop("latest_attempt", None)
        files = dict(manifest.get("files", {}))
        files["failures.json"] = {
            "bytes": failure_path.stat().st_size,
            "sha256": sha256_file(failure_path),
        }
        manifest["files"] = files
        self._write_manifest(manifest)


def enforce_free_space(path: Path, required_bytes: int) -> dict[str, int]:
    if required_bytes < 0:
        raise ValueError("required disk space must be non-negative")
    probe = path if path.exists() else path.parent
    usage = shutil.disk_usage(probe)
    if usage.free < required_bytes:
        raise RuntimeError(
            f"insufficient disk space: required={required_bytes} free={usage.free} path={probe}"
        )
    return {"required_bytes": required_bytes, "free_bytes": usage.free, "total_bytes": usage.total}
