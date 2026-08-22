#!/usr/bin/env python3
"""Validate WSL2 netem profiles and publish a closed provenance envelope.

The validator is deliberately separate from performance measurement.  It
applies every selected profile segment on an owned three-namespace topology,
attests the seeded qdiscs, probes connectivity, and proves cleanup.  A formal
seven-profile run additionally publishes a self-verifying, content-closed root
manifest whose live Git, source, configuration, and ``tc`` bindings must stay
unchanged for the complete run.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import posixpath
import re
import shutil
import stat
import subprocess
import sys
import time
from typing import Iterable, Mapping, Sequence

import yaml

from sacf_rl.experiments.matrix_artifacts import (
    atomic_write_json,
    atomic_write_text,
    git_state,
    utc_now,
)
from sacf_rl.experiments.matrix_plan import canonical_json_bytes, domain_hash
from sacf_rl.experiments.netem import LinuxNetemTopology, NetemCapability, detect_netem_capability
from sacf_rl.rl.network import NetworkProfile, load_network_profiles


REQUIRED_PROFILES = (
    "stable_good",
    "stable_weak",
    "bandwidth_drop",
    "rtt_spike",
    "burst_loss",
    "recovery",
    "mixed_mobile",
)
REQUIRED_SEGMENT_COUNT = 18
ROOT_MANIFEST_NAME = "manifest.json"
ROOT_MANIFEST_SCHEMA_VERSION = 3
RESOLVED_PLAN_HASH_DOMAIN = "sacf-wsl2-netem-profile-plan-v1"
SOURCE_SET_HASH_DOMAIN = "sacf-wsl2-netem-validator-source-set-v1"
SEED_CAPABILITY_HASH_DOMAIN = "sacf-wsl2-netem-seed-capability-v1"
ROOT_MANIFEST_HASH_DOMAIN = "sacf-wsl2-netem-profile-validation-root-v1"
NETWORK_TOOLCHAIN_HASH_DOMAIN = "sacf-wsl2-netem-network-toolchain-v1"
GIT_IGNORE_POLICY_SCHEMA_VERSION = 1
GIT_IGNORE_PROBE_NAME = ".sacf-profile-validation-ignore-probe"
SOURCE_RELATIVE_PATHS = (
    "scripts/validate_wsl2_netem_profiles.py",
    "sacf_rl/experiments/netem.py",
    "sacf_rl/rl/network.py",
    "sacf_rl/experiments/matrix_artifacts.py",
    "sacf_rl/experiments/matrix_plan.py",
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _require_exact_keys(value: Mapping[str, object], expected: set[str], *, label: str) -> None:
    actual = set(value)
    if actual != expected:
        raise RuntimeError(
            f"{label} fields differ: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}"
        )


def _segment_seed(base_seed: int, profile: str, segment: int) -> int:
    digest = hashlib.sha256(
        f"sacf-netem-profile-validation-v1:{base_seed}:{profile}:{segment}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") % 2_147_483_647 + 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> object:
    raise ValueError(f"non-finite JSON constant is forbidden: {value}")


def _strict_json_bytes(data: bytes, *, label: str) -> object:
    try:
        text = data.decode("utf-8")
        return json.loads(
            text,
            object_pairs_hook=_strict_object,
            parse_constant=_reject_json_constant,
        )
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise RuntimeError(f"{label} is not strict UTF-8 JSON: {exc}") from exc


def _strict_json_file(path: Path, *, label: str) -> object:
    data, _ = _read_regular_bytes(path, label=label)
    return _strict_json_bytes(data, label=label)


def _require_regular_file(path: Path, *, label: str) -> os.stat_result:
    try:
        metadata = path.lstat()
    except OSError as exc:
        raise RuntimeError(f"{label} is missing: {path}") from exc
    if stat.S_ISLNK(metadata.st_mode):
        raise RuntimeError(f"{label} must not be a symlink: {path}")
    if not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError(f"{label} must be a regular file: {path}")
    return metadata


def _read_regular_bytes(path: Path, *, label: str) -> tuple[bytes, os.stat_result]:
    lexical_before = _require_regular_file(path, label=label)
    flags = os.O_RDONLY | getattr(os, "O_BINARY", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise RuntimeError(f"cannot safely open {label}: {path}") from exc
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RuntimeError(f"{label} descriptor is not a regular file: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        after = os.fstat(descriptor)
    finally:
        os.close(descriptor)
    lexical_after = _require_regular_file(path, label=label)
    stable_fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns")
    snapshots = (lexical_before, before, after, lexical_after)
    if any(
        getattr(snapshot, field) != getattr(snapshots[0], field)
        for snapshot in snapshots[1:]
        for field in stable_fields
    ):
        raise RuntimeError(f"{label} changed while it was being hashed: {path}")
    data = b"".join(chunks)
    if len(data) != after.st_size:
        raise RuntimeError(f"{label} byte count changed while being read: {path}")
    return data, after


def _file_record(path: Path, *, label: str) -> dict[str, object]:
    data, metadata = _read_regular_bytes(path, label=label)
    return {"bytes": metadata.st_size, "sha256": hashlib.sha256(data).hexdigest()}


def _strict_json_file_with_record(
    path: Path, *, label: str
) -> tuple[object, dict[str, object]]:
    data, metadata = _read_regular_bytes(path, label=label)
    return (
        _strict_json_bytes(data, label=label),
        {"bytes": metadata.st_size, "sha256": hashlib.sha256(data).hexdigest()},
    )


def _safe_relative_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise RuntimeError(f"manifest path is not normalized POSIX relative text: {value!r}")
    relative = PurePosixPath(value)
    if relative.is_absolute() or value != relative.as_posix() or any(
        part in {"", ".", ".."} for part in relative.parts
    ):
        raise RuntimeError(f"manifest path is unsafe: {value!r}")
    return relative


def _snapshot_tree_details(
    root: Path,
    *,
    exclude: frozenset[str] = frozenset(),
) -> tuple[dict[str, dict[str, object]], dict[str, bytes], frozenset[str]]:
    """Capture a stable, symlink-free tree once for closure and semantic checks."""

    try:
        root_metadata = root.lstat()
    except OSError as exc:
        raise RuntimeError(f"artifact root is missing: {root}") from exc
    if stat.S_ISLNK(root_metadata.st_mode) or not stat.S_ISDIR(root_metadata.st_mode):
        raise RuntimeError("artifact root must be a real directory, not a symlink")

    inventory: dict[str, dict[str, object]] = {}
    contents: dict[str, bytes] = {}
    directories: set[str] = set()

    def visit(directory: Path) -> None:
        directory_before = directory.lstat()
        if stat.S_ISLNK(directory_before.st_mode) or not stat.S_ISDIR(directory_before.st_mode):
            raise RuntimeError(f"artifact directory is not a real directory: {directory}")
        with os.scandir(directory) as entries:
            first_entries = sorted(entries, key=lambda item: item.name)
        first_names = [entry.name for entry in first_entries]
        for entry in first_entries:
                path = Path(entry.path)
                metadata = entry.stat(follow_symlinks=False)
                relative = path.relative_to(root).as_posix()
                if stat.S_ISLNK(metadata.st_mode) or entry.is_symlink():
                    raise RuntimeError(f"artifact tree contains a symlink: {relative}")
                if stat.S_ISDIR(metadata.st_mode):
                    directories.add(relative)
                    visit(path)
                    continue
                if not stat.S_ISREG(metadata.st_mode):
                    raise RuntimeError(f"artifact tree contains a non-regular entry: {relative}")
                _safe_relative_path(relative)
                if relative in exclude:
                    continue
                data, file_metadata = _read_regular_bytes(path, label=f"artifact {relative}")
                inventory[relative] = {
                    "bytes": file_metadata.st_size,
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
                contents[relative] = data
        with os.scandir(directory) as entries:
            second_names = sorted(entry.name for entry in entries)
        directory_after = directory.lstat()
        stable_fields = ("st_dev", "st_ino", "st_mtime_ns")
        if first_names != second_names or any(
            getattr(directory_before, field) != getattr(directory_after, field)
            for field in stable_fields
        ):
            raise RuntimeError(f"artifact directory changed while being inventoried: {directory}")

    visit(root)
    return (
        dict(sorted(inventory.items())),
        dict(sorted(contents.items())),
        frozenset(directories),
    )


def _snapshot_tree(
    root: Path,
    *,
    exclude: frozenset[str] = frozenset(),
) -> tuple[dict[str, dict[str, object]], dict[str, bytes]]:
    inventory, contents, _ = _snapshot_tree_details(root, exclude=exclude)
    return inventory, contents


def _inventory_tree(root: Path, *, exclude: frozenset[str] = frozenset()) -> dict[str, dict[str, object]]:
    inventory, _ = _snapshot_tree(root, exclude=exclude)
    return inventory


def _snapshot_json(
    contents: Mapping[str, bytes], relative: str, *, label: str
) -> object:
    try:
        data = contents[relative]
    except KeyError as exc:
        raise RuntimeError(f"{label} is absent from the verified closure: {relative}") from exc
    return _strict_json_bytes(data, label=label)


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _ping_summary(raw: str) -> dict[str, object]:
    loss = re.search(r"(\d+(?:\.\d+)?)% packet loss", raw)
    rtt = re.search(
        r"(?:rtt|round-trip) min/avg/max/(?:mdev|stddev) = "
        r"([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms",
        raw,
    )
    return {
        "packet_loss_percent": None if loss is None else float(loss.group(1)),
        "rtt_min_ms": None if rtt is None else float(rtt.group(1)),
        "rtt_avg_ms": None if rtt is None else float(rtt.group(2)),
        "rtt_max_ms": None if rtt is None else float(rtt.group(3)),
        "rtt_variation_ms": None if rtt is None else float(rtt.group(4)),
    }


def _qdisc_snapshot(topology: LinuxNetemTopology) -> str:
    ip_binary = topology.ip_binary
    if (
        not isinstance(ip_binary, str)
        or "\\" in ip_binary
        or not PurePosixPath(ip_binary).is_absolute()
    ):
        raise RuntimeError("qdisc snapshot requires an absolute capability-bound ip binary")
    ip_binary = PurePosixPath(ip_binary).as_posix()
    queries: list[dict[str, object]] = []
    for direction, interface in (
        ("server_to_client", f"{topology.prefix}rc"),
        ("client_to_server", f"{topology.prefix}rs"),
    ):
        inner_command = (topology.tc_binary, "-s", "qdisc", "show", "dev", interface)
        result = topology.execute(
            topology.router,
            inner_command,
            check=False,
            timeout=30,
        )
        if (
            not isinstance(result.returncode, int)
            or not isinstance(result.stdout, str)
            or not isinstance(result.stderr, str)
        ):
            raise RuntimeError(
                f"pre-apply qdisc query returned a malformed result for {direction}"
            )
        if result.returncode != 0:
            diagnostic = (result.stderr or result.stdout).strip()
            raise RuntimeError(
                f"pre-apply qdisc query failed for {direction} "
                f"with return code {result.returncode}: {diagnostic}"
            )
        queries.append(
            {
                "direction": direction,
                "namespace": topology.router,
                "interface": interface,
                "command": [ip_binary, "netns", "exec", topology.router, *inner_command],
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        )
    return json.dumps(
        {
            "schema_version": 1,
            "kind": "pre_apply_qdisc",
            "available": True,
            "error": None,
            "queries": queries,
        },
        indent=2,
        sort_keys=True,
    ) + "\n"


def _profile_document(profile: NetworkProfile) -> dict[str, object]:
    return {
        "schema_version": 1,
        "profile": profile.name,
        "segments": [
            {
                "index": index,
                "start_s": segment.start_s,
                "end_s": segment.end_s,
                "duration_s": segment.end_s - segment.start_s,
                **asdict(segment.conditions),
            }
            for index, segment in enumerate(profile.segments)
        ],
    }


def _resolved_profile_plan(
    profiles: Mapping[str, NetworkProfile], selected: Sequence[str]
) -> dict[str, object]:
    documents = [_profile_document(profiles[name]) for name in selected]
    return {
        "schema_version": 1,
        "profile_order": list(selected),
        "profile_count": len(documents),
        "segment_count": sum(len(document["segments"]) for document in documents),  # type: ignore[arg-type]
        "profiles": documents,
    }


def _source_set(project_root: Path) -> dict[str, object]:
    files: dict[str, dict[str, object]] = {}
    root = project_root.resolve()
    for relative in SOURCE_RELATIVE_PATHS:
        path = root / relative
        _reject_symlink_components(path, root=root, label=f"validator source {relative}")
        files[relative] = _file_record(path, label=f"validator source {relative}")
    return {
        "hash_domain": SOURCE_SET_HASH_DOMAIN,
        "hash": domain_hash(SOURCE_SET_HASH_DOMAIN, files),
        "files": files,
    }


def _reject_symlink_components(path: Path, *, root: Path, label: str) -> None:
    root = root.resolve()
    lexical = path.absolute()
    try:
        relative = lexical.relative_to(root)
    except ValueError as exc:
        raise RuntimeError(f"{label} must be contained by the project root") from exc
    current = root
    for part in relative.parts:
        current = current / part
        try:
            metadata = current.lstat()
        except OSError as exc:
            raise RuntimeError(f"{label} path component is missing: {current}") from exc
        if stat.S_ISLNK(metadata.st_mode):
            raise RuntimeError(f"{label} path contains a symlink: {current}")


def _config_binding(path: Path, *, project_root: Path) -> dict[str, object]:
    root = project_root.resolve()
    lexical = path.absolute()
    _reject_symlink_components(lexical, root=root, label="profiles config")
    absolute = lexical.resolve()
    try:
        relative = absolute.relative_to(root).as_posix()
    except ValueError as exc:
        raise RuntimeError("profiles config must be contained by the project root") from exc
    record = _file_record(absolute, label="profiles config")
    return {
        "path": relative,
        "absolute_path": absolute.as_posix(),
        **record,
    }


def _tc_binding(*, capability: NetemCapability | None = None) -> dict[str, object]:
    capability = detect_netem_capability() if capability is None else capability
    if not capability.supported or capability.tc_path is None:
        raise RuntimeError(f"netem capability preflight failed: {capability.reason}")
    raw = Path(capability.tc_path)
    if not raw.is_absolute():
        raise RuntimeError("selected tc binary is not an absolute path")
    path = raw.resolve()
    record = _file_record(path, label="pinned tc binary")
    version_argv = [str(path), "-V"]
    result = subprocess.run(
        version_argv,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        shell=False,
    )
    version = (result.stdout or result.stderr).strip()
    if result.returncode != 0 or not version:
        raise RuntimeError("pinned tc binary did not return a usable version")
    return {
        "absolute_path": path.as_posix(),
        "version_argv": version_argv,
        "version": version,
        "version_returncode": result.returncode,
        "sha256": record["sha256"],
        "bytes": record["bytes"],
        "kernel_release": platform.release(),
        "platform_system": platform.system(),
    }


def _versioned_tool_binding(name: str, path_value: str) -> dict[str, object]:
    path = Path(path_value).resolve()
    if not path.is_absolute():
        raise RuntimeError(f"selected {name} binary is not absolute")
    version_flags = {
        "ip": ["-V"],
        "ping": ["-V"],
        "sysctl": ["--version"],
        "ethtool": ["--version"],
    }
    argv = [path.as_posix(), *version_flags[name]]
    record = _file_record(path, label=f"pinned {name} binary")
    result = subprocess.run(
        argv,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        shell=False,
    )
    version = (result.stdout or result.stderr).strip()
    if result.returncode != 0 or not version:
        raise RuntimeError(f"pinned {name} binary did not return a usable version")
    return {
        "absolute_path": path.as_posix(),
        "version_argv": argv,
        "version": version,
        "version_returncode": result.returncode,
        **record,
    }


def _network_toolchain_binding(
    tc: Mapping[str, object], *, capability: NetemCapability | None = None
) -> dict[str, object]:
    capability = detect_netem_capability() if capability is None else capability
    paths = {
        "ip": capability.ip_path,
        "ping": capability.ping_path,
        "sysctl": capability.sysctl_path,
        "ethtool": capability.ethtool_path,
    }
    if any(not isinstance(value, str) for value in paths.values()):
        raise RuntimeError("network toolchain capability is incomplete")
    tc_path = tc.get("absolute_path")
    if not isinstance(tc_path, str):
        raise RuntimeError("pinned tc binding is malformed")
    tools = {
        name: _versioned_tool_binding(name, str(path))
        for name, path in paths.items()
    }
    tools["tc"] = {
        "absolute_path": tc_path,
        "version_argv": tc.get("version_argv"),
        "version": tc.get("version"),
        "version_returncode": tc.get("version_returncode"),
        "bytes": tc.get("bytes"),
        "sha256": tc.get("sha256"),
    }
    return {
        "hash_domain": NETWORK_TOOLCHAIN_HASH_DOMAIN,
        "hash": domain_hash(NETWORK_TOOLCHAIN_HASH_DOMAIN, tools),
        "tools": tools,
    }


def _toolchain_paths(binding: Mapping[str, object]) -> dict[str, str]:
    tools = binding.get("tools")
    if not isinstance(tools, dict):
        raise RuntimeError("network toolchain binding is malformed")
    result: dict[str, str] = {}
    for name in ("ip", "tc", "ping", "sysctl", "ethtool"):
        record = tools.get(name)
        if not isinstance(record, dict) or not isinstance(record.get("absolute_path"), str):
            raise RuntimeError(f"network toolchain lacks {name} binary")
        result[name] = str(record["absolute_path"])
    return result


def _capture_preflight(
    project_root: Path, profiles_config: Path, *, output_root: Path
) -> dict[str, object]:
    root = project_root.resolve()
    repository = git_state(root)
    if repository.get("dirty") is not False:
        raise RuntimeError(
            "formal profile validation requires a clean HEAD before output creation: "
            + repr(repository.get("porcelain"))
        )
    commit = repository.get("commit")
    if not isinstance(commit, str) or _GIT_COMMIT.fullmatch(commit) is None:
        raise RuntimeError("Git HEAD is not a full lowercase commit object ID")
    ignore_policy = _git_ignore_policy(root)
    _assert_no_untracked_files_hidden_by_mutable_ignores(root, ignore_policy)
    _assert_output_paths_unignored(root, output_root)
    _assert_no_untracked_files_hidden_by_mutable_ignores(root, ignore_policy)
    if _git_ignore_policy(root) != ignore_policy:
        raise RuntimeError("Git ignore policy changed during profile-validation preflight")
    capability = detect_netem_capability()
    tc = _tc_binding(capability=capability)
    return {
        "project_root": root.as_posix(),
        "git_state": repository,
        "git_ignore_policy": ignore_policy,
        "source_set": _source_set(root),
        "profiles_config": _config_binding(profiles_config, project_root=root),
        "tc": tc,
        "network_toolchain": _network_toolchain_binding(tc, capability=capability),
    }


def _git_output(project_root: Path, *arguments: str) -> bytes:
    result = _git_result(project_root, *arguments)
    if result.returncode != 0:
        diagnostic = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Git provenance command failed: {diagnostic}")
    return result.stdout


def _git_result(project_root: Path, *arguments: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(
        ["git", "-C", str(project_root), *arguments],
        check=False,
        capture_output=True,
        text=False,
        timeout=30,
        shell=False,
    )


def _output_relative_path(project_root: Path, output_root: Path) -> PurePosixPath:
    root = project_root.resolve()
    output = output_root.resolve()
    try:
        relative = PurePosixPath(output.relative_to(root).as_posix())
    except ValueError as exc:
        raise RuntimeError("profile output must remain contained by the project root") from exc
    if not relative.parts:
        raise RuntimeError("profile output must not be the project root")
    return relative


def _optional_file_binding(path: Path, *, label: str) -> dict[str, object]:
    lexical = Path(os.path.abspath(path))
    current = Path(lexical.anchor)
    for part in lexical.parts[1:]:
        current /= part
        try:
            component = current.lstat()
        except FileNotFoundError:
            break
        except OSError as exc:
            raise RuntimeError(f"cannot inspect {label} path component: {current}") from exc
        if stat.S_ISLNK(component.st_mode):
            raise RuntimeError(f"{label} path contains a symlink: {current}")
    try:
        metadata = lexical.lstat()
    except FileNotFoundError:
        return {
            "absolute_path": lexical.as_posix(),
            "exists": False,
            "bytes": None,
            "sha256": None,
        }
    except OSError as exc:
        raise RuntimeError(f"cannot inspect {label}: {lexical}") from exc
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
        raise RuntimeError(f"{label} must be a regular non-symlink file: {lexical}")
    return {
        "absolute_path": lexical.as_posix(),
        "exists": True,
        **_file_record(lexical, label=label),
    }


def _decode_git_path(data: bytes, *, label: str) -> Path:
    try:
        value = data.decode("utf-8").strip()
    except UnicodeDecodeError as exc:
        raise RuntimeError(f"{label} is not UTF-8") from exc
    if not value or "\0" in value:
        raise RuntimeError(f"{label} is malformed")
    path = Path(value)
    if not path.is_absolute():
        raise RuntimeError(f"{label} is not absolute: {value!r}")
    return path


def _git_ignore_policy(project_root: Path) -> dict[str, object]:
    repository_exclude = _decode_git_path(
        _git_output(
            project_root,
            "rev-parse",
            "--path-format=absolute",
            "--git-path",
            "info/exclude",
        ),
        label="repository info/exclude path",
    )
    configured = _git_result(
        project_root,
        "config",
        "--path",
        "--show-origin",
        "--show-scope",
        "-z",
        "--get",
        "core.excludesFile",
    )
    if configured.returncode == 0:
        try:
            fields = configured.stdout.decode("utf-8").split("\0")
        except UnicodeDecodeError as exc:
            raise RuntimeError("effective core.excludesFile provenance is not UTF-8") from exc
        if fields[-1:] == [""]:
            fields.pop()
        if len(fields) != 3 or not all(fields):
            raise RuntimeError("effective core.excludesFile provenance is malformed")
        scope, origin, raw_path = fields
        global_binding = {
            "selection": "core.excludesFile",
            "scope": scope,
            "origin": origin,
            **_optional_file_binding(
                _decode_git_path(raw_path.encode("utf-8"), label="core.excludesFile path"),
                label="effective core.excludesFile",
            ),
        }
    elif configured.returncode == 1:
        xdg_raw = os.environ.get("XDG_CONFIG_HOME")
        if xdg_raw:
            xdg = Path(xdg_raw)
            if not xdg.is_absolute():
                raise RuntimeError("XDG_CONFIG_HOME must be absolute for formal Git provenance")
        else:
            xdg = Path.home() / ".config"
        global_binding = {
            "selection": "xdg_default",
            "scope": None,
            "origin": None,
            **_optional_file_binding(
                xdg / "git" / "ignore",
                label="default global Git excludes file",
            ),
        }
    else:
        diagnostic = configured.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"cannot resolve effective core.excludesFile: {diagnostic}")
    return {
        "schema_version": GIT_IGNORE_POLICY_SCHEMA_VERSION,
        "repository_info_exclude": _optional_file_binding(
            repository_exclude,
            label="repository info/exclude",
        ),
        "effective_global_excludes": global_binding,
    }


def _assert_git_ignore_policy_unchanged(
    recorded: Mapping[str, object], *, project_root: Path
) -> None:
    if _git_ignore_policy(project_root) != recorded:
        raise RuntimeError("Git ignore policy changed during profile validation")


def _assert_no_untracked_files_hidden_by_mutable_ignores(
    project_root: Path, policy: Mapping[str, object]
) -> None:
    _require_exact_keys(
        policy,
        {
            "schema_version",
            "repository_info_exclude",
            "effective_global_excludes",
        },
        label="Git ignore policy",
    )
    if policy.get("schema_version") != GIT_IGNORE_POLICY_SCHEMA_VERSION:
        raise RuntimeError("Git ignore policy schema version is invalid")
    sources = (
        ("repository info/exclude", policy.get("repository_info_exclude")),
        ("effective global excludes", policy.get("effective_global_excludes")),
    )
    offenders: dict[str, list[str]] = {}
    for label, binding in sources:
        if not isinstance(binding, dict):
            raise RuntimeError(f"{label} binding is malformed")
        absolute_path = binding.get("absolute_path")
        exists = binding.get("exists")
        if not isinstance(absolute_path, str) or not Path(absolute_path).is_absolute():
            raise RuntimeError(f"{label} binding path is malformed")
        if not isinstance(exists, bool):
            raise RuntimeError(f"{label} binding existence flag is malformed")
        if not exists:
            continue
        result = _git_result(
            project_root,
            "ls-files",
            "--others",
            "--ignored",
            f"--exclude-from={absolute_path}",
            "-z",
        )
        if result.returncode != 0:
            diagnostic = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"cannot inventory paths hidden by {label}: {diagnostic}")
        hidden: list[str] = []
        for raw in result.stdout.split(b"\0"):
            if not raw:
                continue
            value = raw.decode("utf-8", errors="surrogateescape")
            if "\\" in value:
                raise RuntimeError(f"{label} produced a malformed Git path: {value!r}")
            relative = PurePosixPath(value)
            if relative.is_absolute() or any(
                part in {"", ".", ".."} for part in relative.parts
            ):
                raise RuntimeError(f"{label} produced a malformed Git path: {value!r}")
            hidden.append(relative.as_posix())
        if hidden:
            offenders[label] = sorted(set(hidden))
    if offenders:
        raise RuntimeError(
            "untracked files are hidden by mutable Git ignore policy: "
            + repr(offenders)
        )


def _assert_output_paths_unignored(
    project_root: Path,
    output_root: Path,
    *,
    relative_paths: Iterable[str] = (),
) -> None:
    output_relative = _output_relative_path(project_root, output_root)
    candidates = {
        output_relative.as_posix(),
        (output_relative / GIT_IGNORE_PROBE_NAME).as_posix(),
    }
    for raw in relative_paths:
        relative = _safe_relative_path(raw)
        candidates.add((output_relative / relative).as_posix())
    result = subprocess.run(
        [
            "git",
            "-C",
            str(project_root),
            "check-ignore",
            "-v",
            "-z",
            "--no-index",
            "--stdin",
        ],
        input=b"\0".join(value.encode("utf-8") for value in sorted(candidates)) + b"\0",
        check=False,
        capture_output=True,
        text=False,
        timeout=30,
        shell=False,
    )
    if result.returncode == 0:
        diagnostic = result.stdout.decode("utf-8", errors="replace").replace("\0", " | ")
        raise RuntimeError(
            "profile output or a required artifact path is ignored by Git: "
            + diagnostic.strip(" |")
        )
    if result.returncode != 1:
        diagnostic = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Git check-ignore provenance command failed: {diagnostic}")


def _expected_output_relative_paths(plan: Mapping[str, object]) -> tuple[str, ...]:
    documents = plan.get("profiles")
    if not isinstance(documents, list):
        raise RuntimeError("resolved plan profiles are malformed for Git ignore preflight")
    paths = {ROOT_MANIFEST_NAME, "summary.json"}
    for document in documents:
        if not isinstance(document, dict) or not isinstance(document.get("profile"), str):
            raise RuntimeError("resolved profile is malformed for Git ignore preflight")
        profile = str(document["profile"])
        _safe_relative_path(profile)
        paths.add(profile)
        segments = document.get("segments")
        if not isinstance(segments, list):
            raise RuntimeError("resolved segments are malformed for Git ignore preflight")
        paths.update(
            {
                f"{profile}/{ROOT_MANIFEST_NAME}",
                f"{profile}/requested_profile.yaml",
                f"{profile}/qdisc_before.txt",
                f"{profile}/qdisc_during.txt",
                f"{profile}/qdisc_after.txt",
                f"{profile}/probe.jsonl",
                f"{profile}/cleanup.txt",
                *(f"{profile}/segment-{index:02d}.json" for index in range(len(segments))),
            }
        )
    return tuple(sorted(paths))


def _assert_git_unchanged_except_output(
    recorded: Mapping[str, object],
    *,
    project_root: Path,
    output_root: Path,
    ignore_policy: Mapping[str, object],
) -> None:
    _assert_no_untracked_files_hidden_by_mutable_ignores(project_root, ignore_policy)
    current = git_state(project_root)
    if (
        current.get("commit") != recorded.get("commit")
        or current.get("branch") != recorded.get("branch")
    ):
        raise RuntimeError("Git HEAD/branch changed during profile validation")
    tracked = _git_output(
        project_root,
        "status",
        "--porcelain=v1",
        "-z",
        "--untracked-files=no",
    )
    if tracked:
        raise RuntimeError("tracked/staged/submodule Git state changed during profile validation")
    root = project_root.resolve()
    output = output_root.resolve()
    output_relative = _output_relative_path(root, output)
    untracked_raw = _git_output(
        project_root,
        "ls-files",
        "--others",
        "--exclude-standard",
        "-z",
    )
    untracked: set[PurePosixPath] = set()
    offenders: list[str] = []
    for raw in untracked_raw.split(b"\0"):
        if not raw:
            continue
        value = raw.decode("utf-8", errors="surrogateescape")
        if "\\" in value:
            offenders.append(value)
            continue
        relative = PurePosixPath(value)
        if relative.is_absolute() or any(part in {"", ".", ".."} for part in relative.parts):
            offenders.append(value)
            continue
        untracked.add(relative)
        if relative.parts[: len(output_relative.parts)] != output_relative.parts:
            offenders.append(value)
    if offenders:
        raise RuntimeError(
            "untracked files outside the current profile output appeared: "
            + repr(sorted(offenders))
        )
    output_files, _, _ = _snapshot_tree_details(output)
    expected_untracked = {
        output_relative / _safe_relative_path(relative)
        for relative in output_files
    }
    if untracked != expected_untracked:
        missing = sorted(path.as_posix() for path in expected_untracked - untracked)
        extra = sorted(path.as_posix() for path in untracked - expected_untracked)
        raise RuntimeError(
            "profile output closure is not fully visible in standard Git untracked inventory: "
            f"missing={missing}, extra={extra}"
        )
    _assert_no_untracked_files_hidden_by_mutable_ignores(project_root, ignore_policy)


def _assert_preflight_unchanged(
    preflight: Mapping[str, object], *, output_root: Path
) -> None:
    project_root_raw = preflight.get("project_root")
    if not isinstance(project_root_raw, str):
        raise RuntimeError("preflight project root is malformed")
    project_root = Path(project_root_raw)
    recorded_git = preflight.get("git_state")
    recorded_ignore_policy = preflight.get("git_ignore_policy")
    if not isinstance(recorded_git, dict) or not isinstance(recorded_ignore_policy, dict):
        raise RuntimeError("preflight Git/ignore state is malformed")
    _assert_git_ignore_policy_unchanged(
        recorded_ignore_policy, project_root=project_root
    )
    _assert_output_paths_unignored(project_root, output_root)
    _assert_git_unchanged_except_output(
        recorded_git,
        project_root=project_root,
        output_root=output_root,
        ignore_policy=recorded_ignore_policy,
    )
    if _source_set(project_root) != preflight.get("source_set"):
        raise RuntimeError("validator source set changed during profile validation")
    config = preflight.get("profiles_config")
    if not isinstance(config, dict) or not isinstance(config.get("absolute_path"), str):
        raise RuntimeError("profiles config preflight binding is malformed")
    if _config_binding(Path(config["absolute_path"]), project_root=project_root) != config:
        raise RuntimeError("profiles config changed during profile validation")
    capability = detect_netem_capability()
    current_tc = _tc_binding(capability=capability)
    if current_tc != preflight.get("tc"):
        raise RuntimeError("pinned tc binary/version/kernel changed during profile validation")
    if _network_toolchain_binding(
        current_tc, capability=capability
    ) != preflight.get("network_toolchain"):
        raise RuntimeError("pinned network toolchain changed during profile validation")
    _assert_git_ignore_policy_unchanged(
        recorded_ignore_policy, project_root=project_root
    )


def _validate_seed_capability(
    evidence: Mapping[str, object],
    tc: Mapping[str, object],
    *,
    topology_prefix: str,
    ip_path: str,
) -> None:
    _require_exact_keys(
        evidence,
        {
            "tc_binary",
            "tc_binary_version",
            "tc_binary_version_returncode",
            "tc_binary_version_stdout",
            "tc_binary_version_stderr",
            "tc_binary_sha256",
            "tc_binary_sha256_error",
            "tc_binary_override_environment",
            "kernel_release",
            "userspace_help_command",
            "userspace_help_returncode",
            "userspace_help_stdout",
            "userspace_help_stderr",
            "userspace_seed_syntax_supported",
            "probe_command",
            "returncode",
            "stdout",
            "stderr",
            "cleanup_returncode",
            "cleanup_stdout",
            "cleanup_stderr",
            "seed_syntax_supported",
            "kernel_seed_support_tested",
            "kernel_seed_support",
        },
        label="tc seed-capability evidence",
    )
    expected = {
        "tc_binary": tc.get("absolute_path"),
        "tc_binary_version": tc.get("version"),
        "tc_binary_version_returncode": tc.get("version_returncode"),
        "tc_binary_sha256": tc.get("sha256"),
        "kernel_release": tc.get("kernel_release"),
    }
    for field, value in expected.items():
        if evidence.get(field) != value:
            raise RuntimeError(f"running seed capability differs from pinned {field}")
    required_true = (
        "seed_syntax_supported",
        "kernel_seed_support_tested",
        "kernel_seed_support",
    )
    if any(evidence.get(field) is not True for field in required_true):
        raise RuntimeError("running tc/kernel seed capability is incomplete")
    if evidence.get("returncode") != 0 or evidence.get("cleanup_returncode") != 0:
        raise RuntimeError("running tc seed probe or cleanup failed")
    tc_path = str(tc.get("absolute_path"))
    router = f"{topology_prefix}r"
    interface = f"{topology_prefix}rc"
    expected_help = [
        ip_path, "netns", "exec", router, tc_path, "qdisc", "add", "dev", interface,
        "root", "netem", "help",
    ]
    expected_probe = [
        ip_path, "netns", "exec", router, tc_path, "qdisc", "replace", "dev", interface,
        "root", "netem", "loss", "random", "0.000000%", "0%", "seed", "1",
    ]
    if evidence.get("userspace_help_command") != expected_help or evidence.get(
        "probe_command"
    ) != expected_probe:
        raise RuntimeError("tc seed-capability commands differ from pinned topology/binary")


def _expected_condition_commands(
    *,
    prefix: str,
    conditions: Mapping[str, object],
    random_seed: int,
    tc_path: str,
    ip_path: str,
) -> list[list[str]]:
    directional = LinuxNetemTopology.directional_seeds(random_seed)
    common = [
        "root",
        "netem",
        "limit",
        "20000",
        "rate",
        f"{float(conditions['bandwidth_mbps']):.6f}mbit",
        "delay",
        f"{float(conditions['delay_ms']):.3f}ms",
        f"{float(conditions['jitter_ms']):.3f}ms",
        "loss",
        "random",
        f"{float(conditions['loss_rate']) * 100:.6f}%",
        "25%",
        "reorder",
        f"{float(conditions['reorder_rate']) * 100:.6f}%",
        "duplicate",
        f"{float(conditions['duplicate_rate']) * 100:.6f}%",
    ]
    return [
        [
            ip_path,
            "netns",
            "exec",
            f"{prefix}r",
            tc_path,
            "qdisc",
            "replace",
            "dev",
            interface,
            *common,
            "seed",
            str(directional[direction]),
        ]
        for direction, interface in (
            ("server_to_client", f"{prefix}rc"),
            ("client_to_server", f"{prefix}rs"),
        )
    ]


def _tc_time_ms(value: str, unit: str) -> float:
    scale = {"us": 0.001, "ms": 1.0, "s": 1000.0}.get(unit.lower())
    if scale is None:
        raise RuntimeError(f"unsupported tc time unit: {unit}")
    return float(value) * scale


def _tc_rate_mbps(value: str, unit: str) -> float:
    scale = {
        "bit": 1e-6,
        "kbit": 1e-3,
        "mbit": 1.0,
        "gbit": 1e3,
    }.get(unit.lower())
    if scale is None:
        raise RuntimeError(f"unsupported tc rate unit: {unit}")
    return float(value) * scale


def _qdisc_conditions_from_raw(raw: str) -> dict[str, float]:
    """Derive the applied netem values from a tc qdisc attestation."""

    line = next((line for line in raw.splitlines() if re.search(r"\bnetem\b", line)), "")
    if not line:
        raise RuntimeError("tc qdisc evidence does not contain a netem row")
    limit = re.search(r"\blimit\s+(\d+)\b", line)
    rate = re.search(r"\brate\s+([0-9.]+)\s*(bit|kbit|mbit|gbit)\b", line, re.I)
    delay = re.search(
        r"\bdelay\s+([0-9.]+)\s*(us|ms|s)(?:\s+([0-9.]+)\s*(us|ms|s))?",
        line,
        re.I,
    )
    loss = re.search(
        r"\bloss(?:\s+random)?\s+([0-9.]+)%?(?:\s+([0-9.]+)%)?",
        line,
        re.I,
    )
    reorder = re.search(r"\breorder\s+([0-9.]+)%", line, re.I)
    duplicate = re.search(r"\bduplicate\s+([0-9.]+)%", line, re.I)
    if limit is None or int(limit.group(1)) != 20000 or rate is None:
        raise RuntimeError("tc qdisc evidence lacks the requested limit/rate")
    delay_ms = 0.0 if delay is None else _tc_time_ms(delay.group(1), delay.group(2))
    jitter_ms = (
        0.0
        if delay is None or delay.group(3) is None
        else _tc_time_ms(delay.group(3), str(delay.group(4)))
    )
    return {
        "bandwidth_mbps": _tc_rate_mbps(rate.group(1), rate.group(2)),
        "delay_ms": delay_ms,
        "loss_rate": 0.0 if loss is None else float(loss.group(1)) / 100.0,
        "jitter_ms": jitter_ms,
        "reorder_rate": 0.0 if reorder is None else float(reorder.group(1)) / 100.0,
        "duplicate_rate": 0.0 if duplicate is None else float(duplicate.group(1)) / 100.0,
        "loss_correlation_percent": (
            0.0 if loss is None or loss.group(2) is None else float(loss.group(2))
        ),
    }


def _offload_states_from_raw(raw: str) -> dict[str, str | None]:
    names = {
        "tcp-segmentation-offload": "tso",
        "generic-segmentation-offload": "gso",
        "generic-receive-offload": "gro",
    }
    return {
        short: (
            None
            if (match := re.search(rf"(?m)^\s*{re.escape(feature)}:\s+(on|off)\b", raw))
            is None
            else match.group(1)
        )
        for feature, short in names.items()
    }


def _validate_profile(
    profile: NetworkProfile,
    *,
    output: Path,
    base_seed: int,
    hold_full_duration: bool,
    probe_count: int,
    prefix: str,
    tc_binding: Mapping[str, object],
    network_toolchain: Mapping[str, object],
) -> dict[str, object]:
    profile_output = output / profile.name
    profile_output.mkdir(parents=True, exist_ok=False)
    atomic_write_text(
        profile_output / "requested_profile.yaml",
        yaml.safe_dump(_profile_document(profile), sort_keys=False),
    )

    topology = LinuxNetemTopology(prefix=prefix, apply=True)
    segment_records: list[dict[str, object]] = []
    qdisc_during: list[str] = []
    cleanup: dict[str, object] = {}
    seed_capability: dict[str, object] = {}
    error: str | None = None
    started_ns = time.monotonic_ns()
    tool_paths = _toolchain_paths(network_toolchain)
    try:
        if topology.tool_paths != tool_paths:
            raise RuntimeError("running topology tools differ from pinned network toolchain")
        topology.__enter__()
        if topology.tool_paths != tool_paths:
            raise RuntimeError("topology tools changed while namespace setup entered")
        seed_capability = topology.seed_capability_evidence
        _validate_seed_capability(
            seed_capability,
            tc_binding,
            topology_prefix=prefix,
            ip_path=tool_paths["ip"],
        )
        atomic_write_text(profile_output / "qdisc_before.txt", _qdisc_snapshot(topology))
        previous_completed_ns = started_ns
        for index, segment in enumerate(profile.segments):
            seed = _segment_seed(base_seed, profile.name, index)
            transition_started_ns = time.monotonic_ns()
            if transition_started_ns < previous_completed_ns:
                raise RuntimeError("monotonic clock moved backwards between segments")
            topology.apply_conditions(segment.conditions, random_seed=seed)
            applied_ns = time.monotonic_ns()
            applied_utc = utc_now()
            attestation = topology.condition_attestation()
            if attestation.get("seed_capability") != seed_capability:
                raise RuntimeError("segment seed capability differs from topology preflight")
            ping_inner_command = (
                tool_paths["ping"],
                "-c",
                str(probe_count),
                "-i",
                "0.1",
                topology.server_ip,
            )
            ping = topology.execute(
                topology.client,
                ping_inner_command,
                check=False,
                timeout=max(30.0, probe_count * 2.0),
            )
            ping_raw = ping.stdout + ping.stderr
            if ping.returncode != 0:
                raise RuntimeError(
                    f"profile {profile.name} segment {index} ping probe failed: {ping_raw.strip()}"
                )
            configured_duration_s = segment.end_s - segment.start_s
            target_ns = applied_ns + math.ceil(configured_duration_s * 1_000_000_000)
            if hold_full_duration:
                remaining_ns = target_ns - time.monotonic_ns()
                if remaining_ns > 0:
                    time.sleep(remaining_ns / 1_000_000_000)
            completed_ns = time.monotonic_ns()
            held_duration_s = (completed_ns - applied_ns) / 1_000_000_000
            hold_complete = bool(
                hold_full_duration and held_duration_s + 1e-6 >= configured_duration_s
            )
            commands = [
                list(command)
                for command in topology.condition_commands(
                    segment.conditions,
                    random_seed=seed,
                )
            ]
            record = {
                "profile": profile.name,
                "segment": index,
                "started_utc": applied_utc,
                "elapsed_s": (applied_ns - started_ns) / 1_000_000_000,
                "transition_started_monotonic_ns": transition_started_ns,
                "applied_monotonic_ns": applied_ns,
                "hold_completed_monotonic_ns": completed_ns,
                "held_duration_s": held_duration_s,
                "hold_complete": hold_complete,
                "configured_start_s": segment.start_s,
                "configured_end_s": segment.end_s,
                "configured_duration_s": configured_duration_s,
                "netem_seed": seed,
                "conditions": asdict(segment.conditions),
                "commands": commands,
                "condition_attestation": attestation,
                "ping_command": [
                    tool_paths["ip"],
                    "netns",
                    "exec",
                    topology.client,
                    *ping_inner_command,
                ],
                "ping_returncode": ping.returncode,
                "ping": ping_raw,
                "ping_summary": _ping_summary(ping_raw),
            }
            segment_records.append(record)
            previous_completed_ns = completed_ns
            qdisc_during.append(
                f"profile={profile.name} segment={index} seed={seed}\n"
                f"{attestation['qdisc']}"
            )
            atomic_write_json(profile_output / f"segment-{index:02d}.json", record)
    except Exception as exc:  # preserve a complete diagnostic envelope
        error = f"{type(exc).__name__}: {exc}"
    finally:
        if not seed_capability:
            seed_capability = topology.seed_capability_evidence
        topology.cleanup()
        cleanup = topology.cleanup_evidence

    if not (profile_output / "qdisc_before.txt").is_file():
        atomic_write_text(
            profile_output / "qdisc_before.txt",
            json.dumps(
                {
                    "schema_version": 1,
                    "kind": "pre_apply_qdisc",
                    "available": False,
                    "error": "topology setup failed before the pre-apply qdisc snapshot",
                    "queries": [],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )
    atomic_write_text(profile_output / "qdisc_during.txt", "\n\n".join(qdisc_during))
    ip_binary = tool_paths["ip"]
    if "\\" in ip_binary or not PurePosixPath(ip_binary).is_absolute():
        raise RuntimeError("post-cleanup namespace inventory requires POSIX absolute ip")
    ip_binary = PurePosixPath(ip_binary).as_posix()
    after_command = [ip_binary, "netns", "list"]
    after = subprocess.run(
        after_command,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        shell=False,
    )
    atomic_write_text(
        profile_output / "qdisc_after.txt",
        json.dumps(
            {
                "schema_version": 1,
                "kind": "post_cleanup_namespace_inventory",
                "command": after_command,
                "returncode": after.returncode,
                "stdout": after.stdout,
                "stderr": after.stderr,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
    )
    if after.returncode != 0 and error is None:
        error = f"profile {profile.name} post-cleanup namespace inventory failed"
    atomic_write_text(
        profile_output / "probe.jsonl",
        "".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
            for record in segment_records
        ),
    )
    atomic_write_text(
        profile_output / "cleanup.txt",
        json.dumps(cleanup, indent=2, sort_keys=True) + "\n",
    )
    full_duration_verified = bool(
        hold_full_duration
        and len(segment_records) == len(profile.segments)
        and all(record["hold_complete"] is True for record in segment_records)
    )
    if cleanup.get("verified") is not True and error is None:
        error = f"profile {profile.name} topology cleanup was not verified"
    if len(segment_records) != len(profile.segments) and error is None:
        error = f"profile {profile.name} did not validate every segment"
    if hold_full_duration and not full_duration_verified and error is None:
        error = f"profile {profile.name} did not hold every segment for its full duration"

    profile_completed_ns = time.monotonic_ns()
    files = _inventory_tree(profile_output, exclude=frozenset({ROOT_MANIFEST_NAME}))
    seed_capability_hash = domain_hash(SEED_CAPABILITY_HASH_DOMAIN, seed_capability)
    result = {
        "schema_version": 2,
        "profile": profile.name,
        "topology_prefix": prefix,
        "status": "PASS" if error is None else "FAIL",
        "error": error,
        "segments_expected": len(profile.segments),
        "segments_validated": len(segment_records),
        "hold_full_duration": hold_full_duration,
        "full_duration_verified": full_duration_verified,
        "configured_duration_s_total": sum(
            segment.end_s - segment.start_s for segment in profile.segments
        ),
        "held_duration_s_total": sum(
            float(record["held_duration_s"]) for record in segment_records
        ),
        "profile_started_monotonic_ns": started_ns,
        "profile_completed_monotonic_ns": profile_completed_ns,
        "elapsed_s": (profile_completed_ns - started_ns) / 1_000_000_000,
        "cleanup_verified": cleanup.get("verified") is True,
        "seed_capability_hash_domain": SEED_CAPABILITY_HASH_DOMAIN,
        "seed_capability_hash": seed_capability_hash,
        "seed_capability": seed_capability,
        "files": files,
    }
    atomic_write_json(profile_output / ROOT_MANIFEST_NAME, result)
    return result


def _parse_profiles(values: Iterable[str] | None) -> tuple[str, ...]:
    selected = REQUIRED_PROFILES if values is None else tuple(values)
    if len(selected) != len(set(selected)):
        raise ValueError("profile selection contains duplicates")
    return selected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate real seeded tc/netem profiles without measuring transfer performance"
    )
    parser.add_argument(
        "--profiles-config",
        type=Path,
        default=Path("sacf_rl/configs/network_profiles.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", nargs="+")
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--probe-count", type=int, default=20)
    parser.add_argument(
        "--hold-full-duration",
        action="store_true",
        help="honour each configured segment duration before advancing",
    )
    return parser


def _normalized_argv(
    args: argparse.Namespace,
    selected: Sequence[str],
    *,
    script: str,
    cwd: Path,
) -> list[str]:
    def absolute(value: Path) -> str:
        candidate = value if value.is_absolute() else cwd / value
        return candidate.resolve().as_posix()

    script_path = Path(script)
    normalized = [absolute(script_path)]
    normalized.extend(["--profiles-config", absolute(args.profiles_config)])
    normalized.extend(["--output", absolute(args.output)])
    normalized.extend(["--profiles", *selected])
    normalized.extend(["--seed", str(args.seed), "--probe-count", str(args.probe_count)])
    if args.hold_full_duration:
        normalized.append("--hold-full-duration")
    return normalized


def _invocation_record(
    args: argparse.Namespace,
    selected: Sequence[str],
    *,
    argv_exact: Sequence[str],
    cwd: Path,
) -> dict[str, object]:
    python_lexical = Path(os.path.abspath(sys.executable))
    python_resolved = Path(sys.executable).resolve()
    process_argv: list[str] = []
    process_argv_source = "python_runtime_fallback"
    proc_cmdline = Path("/proc/self/cmdline")
    if proc_cmdline.is_file():
        try:
            process_argv = [
                value.decode("utf-8")
                for value in proc_cmdline.read_bytes().split(b"\0")
                if value
            ]
            process_argv_source = "/proc/self/cmdline"
        except (OSError, UnicodeDecodeError):
            process_argv = []
    if not process_argv:
        process_argv = [python_lexical.as_posix(), *argv_exact]
    return {
        "cwd": cwd.resolve().as_posix(),
        "python_executable": python_lexical.as_posix(),
        "python_executable_resolved": python_resolved.as_posix(),
        "python_executable_resolved_binding": _file_record(
            python_resolved, label="resolved Python executable"
        ),
        "python_version": platform.python_version(),
        "python_prefix": Path(sys.prefix).resolve().as_posix(),
        "python_base_prefix": Path(sys.base_prefix).resolve().as_posix(),
        "process_argv_exact": process_argv,
        "process_argv_source": process_argv_source,
        "argv_semantics": {
            "application_argv": "Python sys.argv including validator script and arguments",
            "process_argv": "NUL-separated OS process argv when /proc/self/cmdline is available",
            "outer_shell_or_sudo_captured": False,
        },
        "argv_exact": list(argv_exact),
        "argv_normalized": _normalized_argv(
            args,
            selected,
            script=str(argv_exact[0]),
            cwd=cwd,
        ),
        "arguments": {
            "profiles_config": args.profiles_config.resolve().as_posix(),
            "output": args.output.resolve().as_posix(),
            "profiles": list(selected),
            "seed": args.seed,
            "probe_count": args.probe_count,
            "hold_full_duration": bool(args.hold_full_duration),
        },
    }


def _child_registrations(
    output: Path, selected: Sequence[str]
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    registrations: list[dict[str, object]] = []
    payloads: list[dict[str, object]] = []
    for profile in selected:
        relative = f"{profile}/{ROOT_MANIFEST_NAME}"
        path = output / relative
        payload, record = _strict_json_file_with_record(
            path, label=f"child manifest {profile}"
        )
        if not isinstance(payload, dict):
            raise RuntimeError(f"child manifest {profile} root must be an object")
        registrations.append(
            {
                "profile": profile,
                "path": relative,
                "bytes": record["bytes"],
                "raw_sha256": record["sha256"],
                "canonical_sha256": _canonical_sha256(payload),
            }
        )
        payloads.append(payload)
    return registrations, payloads


def _formal_gate_reasons(
    plan: Mapping[str, object],
    children: Sequence[Mapping[str, object]],
    *,
    hold_full_duration: bool,
    seed: object,
    probe_count: object,
) -> list[str]:
    reasons: list[str] = []
    if tuple(plan.get("profile_order", [])) != REQUIRED_PROFILES:
        reasons.append("profile_order_not_exact")
    if plan.get("profile_count") != len(REQUIRED_PROFILES):
        reasons.append("profile_count_not_exact")
    if plan.get("segment_count") != REQUIRED_SEGMENT_COUNT:
        reasons.append("segment_count_not_exact")
    if not hold_full_duration:
        reasons.append("hold_full_duration_not_requested")
    if seed != 20260729:
        reasons.append("formal_seed_mismatch")
    if probe_count != 20:
        reasons.append("formal_probe_count_mismatch")
    if any(child.get("status") != "PASS" for child in children):
        reasons.append("child_profile_not_pass")
    if any(child.get("cleanup_verified") is not True for child in children):
        reasons.append("child_cleanup_not_verified")
    if any(child.get("full_duration_verified") is not True for child in children):
        reasons.append("child_full_duration_not_verified")
    return reasons


def _write_root_manifest(
    output: Path,
    *,
    preflight: Mapping[str, object],
    invocation: Mapping[str, object],
    plan: Mapping[str, object],
) -> dict[str, object]:
    arguments = invocation.get("arguments")
    if not isinstance(arguments, dict):
        raise RuntimeError("invocation arguments are malformed")
    selected = arguments.get("profiles")
    if not isinstance(selected, list) or not all(isinstance(value, str) for value in selected):
        raise RuntimeError("invocation profile selection is malformed")
    registrations, children = _child_registrations(output, selected)
    reasons = _formal_gate_reasons(
        plan,
        children,
        hold_full_duration=arguments.get("hold_full_duration") is True,
        seed=arguments.get("seed"),
        probe_count=arguments.get("probe_count"),
    )
    files = _inventory_tree(output, exclude=frozenset({ROOT_MANIFEST_NAME}))
    payload: dict[str, object] = {
        "schema_version": ROOT_MANIFEST_SCHEMA_VERSION,
        "created_utc": utc_now(),
        "manifest_hash_domain": ROOT_MANIFEST_HASH_DOMAIN,
        "measurement_class": "capability_validation_only",
        "performance_results_created": False,
        "platform_class": "WSL2",
        "network_execution": "linux_netns_veth_tc_netem",
        "project_root": preflight["project_root"],
        "output_root": output.resolve().as_posix(),
        "git_state": preflight["git_state"],
        "git_ignore_policy": preflight["git_ignore_policy"],
        "invocation": dict(invocation),
        "profiles_config": preflight["profiles_config"],
        "resolved_plan_hash_domain": RESOLVED_PLAN_HASH_DOMAIN,
        "resolved_plan_hash": domain_hash(RESOLVED_PLAN_HASH_DOMAIN, plan),
        "resolved_plan": dict(plan),
        "source_set": preflight["source_set"],
        "tc": preflight["tc"],
        "network_toolchain": preflight["network_toolchain"],
        "children": registrations,
        "files": files,
        "formal_gate_eligible": not reasons,
        "formal_gate_reasons": reasons,
    }
    payload["manifest_hash"] = domain_hash(ROOT_MANIFEST_HASH_DOMAIN, payload)
    atomic_write_json(output / ROOT_MANIFEST_NAME, payload, exclusive=True)
    return payload


def _posix_containment(manifest: Mapping[str, object]) -> None:
    project = manifest.get("project_root")
    output = manifest.get("output_root")
    config = manifest.get("profiles_config")
    if not isinstance(project, str) or not isinstance(output, str) or not isinstance(config, dict):
        raise RuntimeError("root/config path provenance is malformed")
    config_absolute = config.get("absolute_path")
    if not isinstance(config_absolute, str):
        raise RuntimeError("profiles config absolute path is malformed")
    values = (project, output, config_absolute)
    if any(
        "\\" in value
        or not PurePosixPath(value).is_absolute()
        or ".." in PurePosixPath(value).parts
        or value != PurePosixPath(value).as_posix()
        for value in values
    ):
        raise RuntimeError("project, output and profiles config paths must be POSIX absolute")
    project_path = PurePosixPath(project)
    try:
        PurePosixPath(output).relative_to(project_path)
        PurePosixPath(config_absolute).relative_to(project_path)
    except ValueError as exc:
        raise RuntimeError("output and profiles config must be contained by project root") from exc


def _verify_invocation(
    invocation: Mapping[str, object],
    *,
    verify_live_bindings: bool,
    project_root: str,
) -> dict[str, object]:
    _require_exact_keys(
        invocation,
        {
            "cwd",
            "python_executable",
            "python_executable_resolved",
            "python_executable_resolved_binding",
            "python_version",
            "python_prefix",
            "python_base_prefix",
            "process_argv_exact",
            "process_argv_source",
            "argv_semantics",
            "argv_exact",
            "argv_normalized",
            "arguments",
        },
        label="invocation",
    )
    exact = invocation.get("argv_exact")
    normalized = invocation.get("argv_normalized")
    arguments = invocation.get("arguments")
    cwd_raw = invocation.get("cwd")
    if (
        not isinstance(exact, list)
        or not exact
        or not all(isinstance(value, str) for value in exact)
        or not isinstance(normalized, list)
        or not all(isinstance(value, str) for value in normalized)
        or not isinstance(arguments, dict)
        or not isinstance(cwd_raw, str)
    ):
        raise RuntimeError("exact/normalized invocation provenance is malformed")
    _require_exact_keys(
        arguments,
        {
            "profiles_config",
            "output",
            "profiles",
            "seed",
            "probe_count",
            "hold_full_duration",
        },
        label="invocation arguments",
    )
    if Path(exact[0]).name != Path(__file__).name:
        raise RuntimeError("exact argv does not invoke the profile validator")
    process_argv = invocation.get("process_argv_exact")
    process_source = invocation.get("process_argv_source")
    semantics = invocation.get("argv_semantics")
    if (
        not isinstance(process_argv, list)
        or not process_argv
        or not all(isinstance(value, str) and value for value in process_argv)
        or process_source not in {"/proc/self/cmdline", "python_runtime_fallback"}
        or semantics
        != {
            "application_argv": "Python sys.argv including validator script and arguments",
            "process_argv": "NUL-separated OS process argv when /proc/self/cmdline is available",
            "outer_shell_or_sudo_captured": False,
        }
    ):
        raise RuntimeError("process/application argv semantics are malformed")
    if not any(process_argv[index : index + len(exact)] == exact for index in range(len(process_argv))):
        raise RuntimeError("OS process argv does not contain the exact application argv")
    selected = arguments.get("profiles")
    if not isinstance(selected, list) or not all(isinstance(value, str) for value in selected):
        raise RuntimeError("normalized invocation profile selection is malformed")
    if len(selected) != len(set(selected)):
        raise RuntimeError("normalized invocation contains duplicate profiles")
    if "\\" in cwd_raw or not PurePosixPath(cwd_raw).is_absolute():
        raise RuntimeError("invocation cwd must be POSIX absolute")
    def flag_positions(flag: str) -> list[int]:
        return [
            index
            for index, value in enumerate(exact)
            if value == flag or value.startswith(f"{flag}=")
        ]

    if len(flag_positions("--output")) != 1:
        raise RuntimeError("exact argv must contain exactly one --output")
    for flag in ("--profiles-config", "--profiles", "--seed", "--probe-count"):
        if len(flag_positions(flag)) > 1:
            raise RuntimeError(f"exact argv contains duplicate {flag}")
    expected_hold_count = 1 if arguments.get("hold_full_duration") is True else 0
    if len(flag_positions("--hold-full-duration")) != expected_hold_count:
        raise RuntimeError("exact argv hold flag multiplicity differs from structured arguments")

    try:
        parsed = build_parser().parse_args(exact[1:])
    except SystemExit as exc:
        raise RuntimeError("exact argv cannot be parsed by the current validator") from exc

    def exact_path(flag: str) -> str:
        positions = flag_positions(flag)
        if len(positions) != 1:
            raise RuntimeError(f"exact argv must contain one {flag}")
        token = exact[positions[0]]
        if token == flag:
            if positions[0] + 1 >= len(exact):
                raise RuntimeError(f"exact argv must contain one {flag}")
            raw = exact[positions[0] + 1]
        else:
            raw = token.removeprefix(f"{flag}=")
        if raw.startswith("--") or "\\" in raw:
            raise RuntimeError(f"exact argv {flag} value is malformed")
        candidate = PurePosixPath(raw)
        joined = candidate if candidate.is_absolute() else PurePosixPath(cwd_raw) / candidate
        normalized_path = posixpath.normpath(joined.as_posix())
        if not PurePosixPath(normalized_path).is_absolute():
            raise RuntimeError(f"exact argv {flag} does not resolve to POSIX absolute")
        return normalized_path

    def parsed_path(value: Path, *, label: str) -> str:
        raw = value.as_posix()
        if not raw or "\\" in raw:
            raise RuntimeError(f"parsed {label} path is malformed")
        candidate = PurePosixPath(raw)
        joined = candidate if candidate.is_absolute() else PurePosixPath(cwd_raw) / candidate
        normalized_path = posixpath.normpath(joined.as_posix())
        if not PurePosixPath(normalized_path).is_absolute():
            raise RuntimeError(f"parsed {label} path does not resolve to POSIX absolute")
        return normalized_path

    expected_script = (PurePosixPath(project_root) / SOURCE_RELATIVE_PATHS[0]).as_posix()
    exact_script = PurePosixPath(exact[0])
    exact_script_path = posixpath.normpath(
        (exact_script if exact_script.is_absolute() else PurePosixPath(cwd_raw) / exact_script).as_posix()
    )
    if exact_script_path != expected_script or normalized[0] != expected_script:
        raise RuntimeError("exact/normalized argv script path differs from bound validator source")
    python_lexical = invocation.get("python_executable")
    python_resolved = invocation.get("python_executable_resolved")
    python_binding = invocation.get("python_executable_resolved_binding")
    if (
        not isinstance(python_lexical, str)
        or not isinstance(python_resolved, str)
        or "\\" in python_lexical
        or "\\" in python_resolved
        or not PurePosixPath(python_lexical).is_absolute()
        or not PurePosixPath(python_resolved).is_absolute()
        or not isinstance(python_binding, dict)
        or not isinstance(python_binding.get("bytes"), int)
        or not isinstance(python_binding.get("sha256"), str)
        or _SHA256.fullmatch(str(python_binding["sha256"])) is None
    ):
        raise RuntimeError("Python executable/virtual-environment provenance is malformed")
    _require_exact_keys(
        python_binding,
        {"bytes", "sha256"},
        label="resolved Python executable binding",
    )
    if any(
        not isinstance(invocation.get(field), str) or not invocation.get(field)
        for field in ("python_version", "python_prefix", "python_base_prefix")
    ):
        raise RuntimeError("Python version/virtual-environment identity is malformed")
    process_launcher = PurePosixPath(process_argv[0])
    process_launcher_absolute = posixpath.normpath(
        (
            process_launcher
            if process_launcher.is_absolute()
            else PurePosixPath(cwd_raw) / process_launcher
        ).as_posix()
    )
    if process_launcher_absolute not in {python_lexical, python_resolved}:
        raise RuntimeError("OS process interpreter differs from recorded Python launcher")
    if (
        not isinstance(arguments.get("seed"), int)
        or isinstance(arguments.get("seed"), bool)
        or int(arguments["seed"]) < 0
        or not isinstance(arguments.get("probe_count"), int)
        or isinstance(arguments.get("probe_count"), bool)
        or not 1 <= int(arguments["probe_count"]) <= 1000
        or not isinstance(arguments.get("hold_full_duration"), bool)
    ):
        raise RuntimeError("structured invocation scalar arguments are malformed")

    parsed_config_path = parsed_path(parsed.profiles_config, label="profiles config")
    parsed_output_path = parsed_path(parsed.output, label="output")
    if (
        parsed_config_path != arguments.get("profiles_config")
        or parsed_output_path != arguments.get("output")
        or exact_path("--output") != arguments.get("output")
        or (
            flag_positions("--profiles-config")
            and exact_path("--profiles-config") != arguments.get("profiles_config")
        )
    ):
        raise RuntimeError("exact argv paths and structured arguments differ")
    if (
        list(_parse_profiles(parsed.profiles)) != selected
        or parsed.seed != arguments.get("seed")
        or parsed.probe_count != arguments.get("probe_count")
        or bool(parsed.hold_full_duration) is not arguments.get("hold_full_duration")
    ):
        raise RuntimeError("exact argv and structured arguments differ")
    expected_normalized = [
        normalized[0],
        "--profiles-config",
        arguments.get("profiles_config"),
        "--output",
        arguments.get("output"),
        "--profiles",
        *selected,
        "--seed",
        str(arguments.get("seed")),
        "--probe-count",
        str(arguments.get("probe_count")),
    ]
    if arguments.get("hold_full_duration") is True:
        expected_normalized.append("--hold-full-duration")
    if normalized != expected_normalized:
        raise RuntimeError("normalized argv does not match structured arguments")
    if verify_live_bindings:
        expected_python = {
            "python_executable": Path(os.path.abspath(sys.executable)).as_posix(),
            "python_executable_resolved": Path(sys.executable).resolve().as_posix(),
            "python_executable_resolved_binding": _file_record(
                Path(sys.executable).resolve(), label="live resolved Python executable"
            ),
            "python_version": platform.python_version(),
            "python_prefix": Path(sys.prefix).resolve().as_posix(),
            "python_base_prefix": Path(sys.base_prefix).resolve().as_posix(),
        }
        if any(invocation.get(key) != value for key, value in expected_python.items()):
            raise RuntimeError("live Python/virtual-environment binding differs from invocation")
        recomputed = _normalized_argv(
            parsed,
            _parse_profiles(parsed.profiles),
            script=exact[0],
            cwd=Path(cwd_raw),
        )
        if recomputed != normalized:
            raise RuntimeError("exact and normalized argv differ")
    expected_arguments = {
        "profiles_config": normalized[normalized.index("--profiles-config") + 1]
        if "--profiles-config" in normalized
        else None,
        "output": normalized[normalized.index("--output") + 1]
        if "--output" in normalized
        else None,
        "profiles": selected,
        "seed": arguments.get("seed"),
        "probe_count": arguments.get("probe_count"),
        "hold_full_duration": arguments.get("hold_full_duration"),
    }
    if expected_arguments != arguments:
        raise RuntimeError("normalized argv and structured arguments differ")
    return arguments


def _validate_segment_record(
    record: Mapping[str, object],
    expected: Mapping[str, object],
    *,
    profile: str,
    index: int,
    hold_full_duration: bool,
    previous_completed_ns: int | None,
    seed_capability: Mapping[str, object],
    root_seed: int,
    topology_prefix: str,
    tc: Mapping[str, object],
    tool_paths: Mapping[str, str],
    probe_count: int,
    profile_started_ns: int,
) -> int:
    _require_exact_keys(
        record,
        {
            "profile",
            "segment",
            "started_utc",
            "elapsed_s",
            "transition_started_monotonic_ns",
            "applied_monotonic_ns",
            "hold_completed_monotonic_ns",
            "held_duration_s",
            "hold_complete",
            "configured_start_s",
            "configured_end_s",
            "configured_duration_s",
            "netem_seed",
            "conditions",
            "commands",
            "condition_attestation",
            "ping_command",
            "ping_returncode",
            "ping",
            "ping_summary",
        },
        label=f"segment evidence {profile}/{index}",
    )
    if record.get("profile") != profile or record.get("segment") != index:
        raise RuntimeError(f"segment identity mismatch for {profile}/{index}")
    for field in ("configured_start_s", "configured_end_s", "configured_duration_s"):
        expected_field = field.removeprefix("configured_")
        if record.get(field) != expected.get(expected_field):
            raise RuntimeError(f"segment {profile}/{index} {field} differs from resolved plan")
    conditions = {
        key: value
        for key, value in expected.items()
        if key not in {"index", "start_s", "end_s", "duration_s"}
    }
    if record.get("conditions") != conditions:
        raise RuntimeError(f"segment {profile}/{index} conditions differ from resolved plan")
    expected_seed = _segment_seed(root_seed, profile, index)
    if record.get("netem_seed") != expected_seed:
        raise RuntimeError(f"segment {profile}/{index} base seed differs from deterministic plan")
    if record.get("ping_returncode") != 0:
        raise RuntimeError(f"segment {profile}/{index} ping probe did not pass")
    expected_ping_command = [
        tool_paths["ip"],
        "netns",
        "exec",
        f"{topology_prefix}c",
        tool_paths["ping"],
        "-c",
        str(probe_count),
        "-i",
        "0.1",
        LinuxNetemTopology.server_ip,
    ]
    if record.get("ping_command") != expected_ping_command:
        raise RuntimeError(f"segment {profile}/{index} ping command differs from toolchain")
    ping_raw = record.get("ping")
    ping_summary = record.get("ping_summary")
    if not isinstance(ping_raw, str) or ping_summary != _ping_summary(ping_raw):
        raise RuntimeError(f"segment {profile}/{index} ping summary differs from raw probe")
    packet_counts = re.search(r"(\d+) packets transmitted,\s*(\d+) received", ping_raw)
    if (
        packet_counts is None
        or int(packet_counts.group(1)) != probe_count
        or int(packet_counts.group(2)) <= 0
    ):
        raise RuntimeError(f"segment {profile}/{index} ping probe count/receipt is incomplete")
    applied = record.get("applied_monotonic_ns")
    transition_started = record.get("transition_started_monotonic_ns")
    completed = record.get("hold_completed_monotonic_ns")
    held = record.get("held_duration_s")
    duration = expected.get("duration_s")
    if (
        not isinstance(transition_started, int)
        or not isinstance(applied, int)
        or not isinstance(completed, int)
        or applied < transition_started
        or completed < applied
        or transition_started < profile_started_ns
        or not isinstance(held, (int, float))
        or isinstance(held, bool)
        or not math.isfinite(float(held))
        or not isinstance(duration, (int, float))
    ):
        raise RuntimeError(f"segment {profile}/{index} monotonic hold evidence is malformed")
    elapsed = record.get("elapsed_s")
    measured_elapsed = (applied - profile_started_ns) / 1_000_000_000
    if (
        applied < profile_started_ns
        or not isinstance(elapsed, (int, float))
        or isinstance(elapsed, bool)
        or not math.isfinite(float(elapsed))
        or not math.isclose(float(elapsed), measured_elapsed, rel_tol=0.0, abs_tol=1e-9)
    ):
        raise RuntimeError(f"segment {profile}/{index} elapsed time is not derived")
    if previous_completed_ns is not None and transition_started < previous_completed_ns:
        raise RuntimeError(f"segment {profile}/{index} monotonic intervals overlap or reorder")
    measured = (completed - applied) / 1_000_000_000
    if not math.isclose(float(held), measured, rel_tol=0.0, abs_tol=1e-9):
        raise RuntimeError(f"segment {profile}/{index} held duration is forged")
    computed_complete = bool(
        hold_full_duration and measured + 1e-6 >= float(duration)
    )
    if record.get("hold_complete") is not computed_complete:
        raise RuntimeError(f"segment {profile}/{index} hold completeness is inconsistent")
    attestation = record.get("condition_attestation")
    if not isinstance(attestation, dict) or attestation.get("seed_capability") != seed_capability:
        raise RuntimeError(f"segment {profile}/{index} seed capability binding is missing")
    _require_exact_keys(
        attestation,
        {
            "qdisc",
            "offloads",
            "condition",
            "loss_semantics",
            "seed_capability",
            "qdisc_seed_attestation",
        },
        label=f"condition attestation {profile}/{index}",
    )
    directional = LinuxNetemTopology.directional_seeds(expected_seed)
    expected_condition = {
        "conditions": conditions,
        "base_seed": expected_seed,
        "directional_seeds": directional,
        **LinuxNetemTopology.loss_semantics(),
    }
    if attestation.get("condition") != expected_condition or attestation.get(
        "loss_semantics"
    ) != LinuxNetemTopology.loss_semantics():
        raise RuntimeError(f"segment {profile}/{index} applied-condition attestation differs")
    qdisc = attestation.get("qdisc_seed_attestation")
    if not isinstance(qdisc, dict) or set(qdisc) != set(directional):
        raise RuntimeError(f"segment {profile}/{index} directional qdisc evidence is incomplete")
    for direction, interface in (
        ("server_to_client", f"{topology_prefix}rc"),
        ("client_to_server", f"{topology_prefix}rs"),
    ):
        row = qdisc.get(direction)
        expected_directional_seed = directional[direction]
        if (
            not isinstance(row, dict)
            or row.get("interface") != interface
            or row.get("expected_seed") != expected_directional_seed
            or row.get("observed_seed") != expected_directional_seed
            or row.get("matched") is not True
            or not isinstance(row.get("raw"), str)
            or "netem" not in str(row["raw"])
            or re.search(rf"\bseed\s+{expected_directional_seed}\b", str(row["raw"])) is None
        ):
            raise RuntimeError(f"segment {profile}/{index} {direction} seed attestation failed")
        _require_exact_keys(
            row,
            {"interface", "expected_seed", "observed_seed", "matched", "raw"},
            label=f"qdisc attestation {profile}/{index}/{direction}",
        )
        derived_conditions = _qdisc_conditions_from_raw(str(row["raw"]))
        for field, expected_value in conditions.items():
            if not math.isclose(
                float(derived_conditions[field]),
                float(expected_value),
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise RuntimeError(
                    f"segment {profile}/{index} {direction} raw qdisc {field} differs"
                )
        if not math.isclose(
            derived_conditions["loss_correlation_percent"], 25.0, rel_tol=0.0, abs_tol=1e-9
        ):
            raise RuntimeError(
                f"segment {profile}/{index} {direction} raw loss correlation differs"
            )
    qdisc_raw_rows = [
        str(qdisc[direction]["raw"])
        for direction in ("server_to_client", "client_to_server")
    ]
    if attestation.get("qdisc") != "\n".join(qdisc_raw_rows):
        raise RuntimeError(f"segment {profile}/{index} aggregate qdisc evidence differs")
    offloads = attestation.get("offloads")
    expected_offloads = {
        "client_endpoint": (f"{topology_prefix}c", f"{topology_prefix}c0"),
        "router_to_client": (f"{topology_prefix}r", f"{topology_prefix}rc"),
        "server_endpoint": (f"{topology_prefix}s", f"{topology_prefix}s0"),
        "router_to_server": (f"{topology_prefix}r", f"{topology_prefix}rs"),
    }
    if not isinstance(offloads, dict) or set(offloads) != set(expected_offloads):
        raise RuntimeError(f"segment {profile}/{index} offload evidence is incomplete")
    for label, (namespace, interface) in expected_offloads.items():
        row = offloads.get(label)
        if (
            not isinstance(row, dict)
            or row.get("namespace") != namespace
            or row.get("interface") != interface
            or row.get("after") != {"tso": "off", "gso": "off", "gro": "off"}
        ):
            raise RuntimeError(f"segment {profile}/{index} {label} offloads are not disabled")
        _require_exact_keys(
            row,
            {"namespace", "interface", "before", "after", "before_raw", "after_raw"},
            label=f"offload attestation {profile}/{index}/{label}",
        )
        before_raw = row.get("before_raw")
        after_raw = row.get("after_raw")
        if (
            not isinstance(before_raw, str)
            or not isinstance(after_raw, str)
            or row.get("before") != _offload_states_from_raw(before_raw)
            or row.get("after") != _offload_states_from_raw(after_raw)
        ):
            raise RuntimeError(
                f"segment {profile}/{index} {label} structured offloads differ from raw evidence"
            )
    tc_path = tc.get("absolute_path")
    if not isinstance(tc_path, str) or record.get("commands") != _expected_condition_commands(
        prefix=topology_prefix,
        conditions=conditions,
        random_seed=expected_seed,
        tc_path=tc_path,
        ip_path=tool_paths["ip"],
    ):
        raise RuntimeError(f"segment {profile}/{index} command argv differs from resolved plan")
    return completed


def _verify_child_manifest(
    root: Path,
    registration: Mapping[str, object],
    expected_profile: Mapping[str, object],
    *,
    snapshot_files: Mapping[str, Mapping[str, object]],
    snapshot_contents: Mapping[str, bytes],
    hold_full_duration: bool,
    tc: Mapping[str, object],
    network_toolchain: Mapping[str, object],
    root_seed: int,
    topology_prefix: str,
    probe_count: int,
) -> dict[str, object]:
    tool_paths = _toolchain_paths(network_toolchain)
    profile = expected_profile.get("profile")
    relative = registration.get("path")
    if not isinstance(profile, str) or not isinstance(relative, str):
        raise RuntimeError("child registration identity is malformed")
    if registration.get("profile") != profile or relative != f"{profile}/{ROOT_MANIFEST_NAME}":
        raise RuntimeError(f"child registration path/profile mismatch: {profile}")
    _safe_relative_path(relative)
    path = root / relative
    payload = _snapshot_json(
        snapshot_contents, relative, label=f"child manifest {profile}"
    )
    record = snapshot_files.get(relative)
    if not isinstance(record, dict):
        raise RuntimeError(f"child manifest is absent from root closure: {profile}")
    if record.get("bytes") != registration.get("bytes") or record.get("sha256") != registration.get("raw_sha256"):
        raise RuntimeError(f"child manifest raw hash changed: {profile}")
    if not isinstance(payload, dict):
        raise RuntimeError(f"child manifest root is not an object: {profile}")
    _require_exact_keys(
        registration,
        {"profile", "path", "bytes", "raw_sha256", "canonical_sha256"},
        label=f"child registration {profile}",
    )
    _require_exact_keys(
        payload,
        {
            "schema_version",
            "profile",
            "topology_prefix",
            "status",
            "error",
            "segments_expected",
            "segments_validated",
            "hold_full_duration",
            "full_duration_verified",
            "configured_duration_s_total",
            "held_duration_s_total",
            "profile_started_monotonic_ns",
            "profile_completed_monotonic_ns",
            "elapsed_s",
            "cleanup_verified",
            "seed_capability_hash_domain",
            "seed_capability_hash",
            "seed_capability",
            "files",
        },
        label=f"child manifest {profile}",
    )
    if _canonical_sha256(payload) != registration.get("canonical_sha256"):
        raise RuntimeError(f"child manifest canonical hash changed: {profile}")
    if payload.get("profile") != profile or payload.get("schema_version") != 2:
        raise RuntimeError(f"child manifest identity is invalid: {profile}")
    status_value = payload.get("status")
    if status_value not in {"PASS", "FAIL"} or (status_value == "PASS") != (
        payload.get("error") is None
    ):
        raise RuntimeError(f"child PASS/FAIL envelope is inconsistent: {profile}")
    if status_value == "FAIL" and (
        not isinstance(payload.get("error"), str) or not str(payload["error"]).strip()
    ):
        raise RuntimeError(f"child FAIL diagnostic is malformed: {profile}")
    if payload.get("topology_prefix") != topology_prefix:
        raise RuntimeError(f"child topology prefix differs from its ordered slot: {profile}")
    child_prefix = f"{profile}/"
    internal_files = {
        candidate.removeprefix(child_prefix): dict(binding)
        for candidate, binding in snapshot_files.items()
        if candidate.startswith(child_prefix) and candidate != relative
    }
    if payload.get("files") != internal_files:
        raise RuntimeError(f"child manifest file closure differs from tree: {profile}")
    segments = expected_profile.get("segments")
    if not isinstance(segments, list):
        raise RuntimeError(f"resolved profile segments are malformed: {profile}")
    if payload.get("segments_expected") != len(segments):
        raise RuntimeError(f"child expected segment count differs: {profile}")
    if payload.get("hold_full_duration") is not hold_full_duration:
        raise RuntimeError(f"child hold mode differs from root invocation: {profile}")
    seed_capability = payload.get("seed_capability")
    if not isinstance(seed_capability, dict):
        raise RuntimeError(f"child seed capability is malformed: {profile}")
    if payload.get("seed_capability_hash_domain") != SEED_CAPABILITY_HASH_DOMAIN or payload.get(
        "seed_capability_hash"
    ) != domain_hash(SEED_CAPABILITY_HASH_DOMAIN, seed_capability):
        raise RuntimeError(f"child seed capability hash mismatch: {profile}")
    validated_count = payload.get("segments_validated")
    if (
        not isinstance(validated_count, int)
        or isinstance(validated_count, bool)
        or not 0 <= validated_count <= len(segments)
    ):
        raise RuntimeError(f"child validated segment count is malformed: {profile}")
    expected_segment_files = {f"segment-{index:02d}.json" for index in range(validated_count)}
    actual_segment_files = {
        relative for relative in internal_files if re.fullmatch(r"segment-\d{2}\.json", relative)
    }
    if actual_segment_files != expected_segment_files:
        raise RuntimeError(f"child segment files are not an exact validated prefix: {profile}")
    exact_child_files = {
        "requested_profile.yaml",
        "qdisc_before.txt",
        "qdisc_during.txt",
        "qdisc_after.txt",
        "probe.jsonl",
        "cleanup.txt",
        *expected_segment_files,
    }
    if set(internal_files) != exact_child_files:
        raise RuntimeError(f"child artifact set differs from producer schema: {profile}")
    requested_relative = f"{profile}/requested_profile.yaml"
    requested_segments = expected_profile.get("segments")
    if not isinstance(requested_segments, list) or not all(
        isinstance(segment, dict) for segment in requested_segments
    ):
        raise RuntimeError(f"requested profile plan is malformed: {profile}")
    ordered_profile = {
        "schema_version": expected_profile.get("schema_version"),
        "profile": expected_profile.get("profile"),
        "segments": [
            {
                "index": segment.get("index"),
                "start_s": segment.get("start_s"),
                "end_s": segment.get("end_s"),
                "duration_s": segment.get("duration_s"),
                "bandwidth_mbps": segment.get("bandwidth_mbps"),
                "delay_ms": segment.get("delay_ms"),
                "loss_rate": segment.get("loss_rate"),
                "jitter_ms": segment.get("jitter_ms"),
                "reorder_rate": segment.get("reorder_rate"),
                "duplicate_rate": segment.get("duplicate_rate"),
            }
            for segment in requested_segments
        ],
    }
    expected_requested = yaml.safe_dump(ordered_profile, sort_keys=False).encode("utf-8")
    requested_bytes = snapshot_contents.get(requested_relative)
    if requested_bytes != expected_requested:
        raise RuntimeError(f"requested profile YAML differs from resolved plan: {profile}")
    try:
        requested_document = yaml.safe_load(requested_bytes)
    except yaml.YAMLError as exc:
        raise RuntimeError(f"requested profile YAML is malformed: {profile}") from exc
    if requested_document != ordered_profile:
        raise RuntimeError(f"requested profile YAML semantics differ from resolved plan: {profile}")
    profile_started = payload.get("profile_started_monotonic_ns")
    profile_completed = payload.get("profile_completed_monotonic_ns")
    profile_elapsed = payload.get("elapsed_s")
    if (
        not isinstance(profile_started, int)
        or isinstance(profile_started, bool)
        or not isinstance(profile_completed, int)
        or isinstance(profile_completed, bool)
        or profile_completed < profile_started
        or not isinstance(profile_elapsed, (int, float))
        or isinstance(profile_elapsed, bool)
        or not math.isfinite(float(profile_elapsed))
        or not math.isclose(
            float(profile_elapsed),
            (profile_completed - profile_started) / 1_000_000_000,
            rel_tol=0.0,
            abs_tol=1e-9,
        )
    ):
        raise RuntimeError(f"child profile elapsed time is not derived: {profile}")
    segment_records: list[dict[str, object]] = []
    previous_completed: int | None = None
    for index, expected_segment in enumerate(segments[:validated_count]):
        raw_segment = _snapshot_json(
            snapshot_contents,
            f"{profile}/segment-{index:02d}.json",
            label=f"segment evidence {profile}/{index}",
        )
        if not isinstance(raw_segment, dict) or not isinstance(expected_segment, dict):
            raise RuntimeError(f"segment evidence is malformed: {profile}/{index}")
        previous_completed = _validate_segment_record(
            raw_segment,
            expected_segment,
            profile=profile,
            index=index,
            hold_full_duration=hold_full_duration,
            previous_completed_ns=previous_completed,
            seed_capability=seed_capability,
            root_seed=root_seed,
            topology_prefix=topology_prefix,
            tc=tc,
            tool_paths=tool_paths,
            probe_count=probe_count,
            profile_started_ns=profile_started,
        )
        segment_records.append(raw_segment)
    if validated_count != len(segment_records):
        raise RuntimeError(f"child validated segment count differs: {profile}")
    if previous_completed is not None and previous_completed > profile_completed:
        raise RuntimeError(f"child completion precedes its last held segment: {profile}")
    expected_qdisc_during = "\n\n".join(
        f"profile={profile} segment={index} seed={record['netem_seed']}\n"
        f"{record['condition_attestation']['qdisc']}"
        for index, record in enumerate(segment_records)
    ).encode("utf-8")
    if snapshot_contents.get(f"{profile}/qdisc_during.txt") != expected_qdisc_during:
        raise RuntimeError(f"qdisc-during summary differs from segment attestations: {profile}")
    before_data = snapshot_contents.get(f"{profile}/qdisc_before.txt")
    if before_data is None:
        raise RuntimeError(f"qdisc-before diagnostic is absent: {profile}")
    before_evidence = _strict_json_bytes(
        before_data, label=f"qdisc-before diagnostic {profile}"
    )
    if not isinstance(before_evidence, dict):
        raise RuntimeError(f"qdisc-before diagnostic root is malformed: {profile}")
    _require_exact_keys(
        before_evidence,
        {"schema_version", "kind", "available", "error", "queries"},
        label=f"qdisc-before diagnostic {profile}",
    )
    queries = before_evidence.get("queries")
    if (
        before_evidence.get("schema_version") != 1
        or before_evidence.get("kind") != "pre_apply_qdisc"
        or not isinstance(queries, list)
    ):
        raise RuntimeError(f"qdisc-before diagnostic envelope is malformed: {profile}")
    before_available = before_evidence.get("available")
    if before_available is False:
        if (
            status_value != "FAIL"
            or not isinstance(before_evidence.get("error"), str)
            or not before_evidence.get("error")
            or queries != []
        ):
            raise RuntimeError(f"qdisc-before unavailable envelope is inconsistent: {profile}")
    elif (
        before_available is not True
        or before_evidence.get("error") is not None
        or len(queries) != 2
    ):
        raise RuntimeError(f"qdisc-before availability is malformed: {profile}")
    tc_path = tc.get("absolute_path")
    before_ip_path: str | None = tool_paths["ip"]
    query_expectations = (
            ("server_to_client", f"{topology_prefix}rc"),
            ("client_to_server", f"{topology_prefix}rs"),
        ) if before_available is True else ()
    for query, (direction, interface) in zip(
        queries,
        query_expectations,
        strict=True,
    ):
        if not isinstance(query, dict):
            raise RuntimeError(f"qdisc-before query is malformed: {profile}/{direction}")
        _require_exact_keys(
            query,
            {"direction", "namespace", "interface", "command", "returncode", "stdout", "stderr"},
            label=f"qdisc-before query {profile}/{direction}",
        )
        command = query.get("command")
        if not isinstance(command, list) or not command or not isinstance(command[0], str):
            raise RuntimeError(f"qdisc-before command is malformed: {profile}/{direction}")
        ip_path = command[0]
        if "\\" in ip_path or not PurePosixPath(ip_path).is_absolute():
            raise RuntimeError(f"qdisc-before ip command is not absolute: {profile}/{direction}")
        if ip_path != tool_paths["ip"]:
            raise RuntimeError(f"qdisc-before ip binary differs from toolchain: {profile}")
        if before_ip_path is None:
            before_ip_path = ip_path
        elif ip_path != before_ip_path:
            raise RuntimeError(f"qdisc-before queries use different ip binaries: {profile}")
        expected_command = [
            ip_path,
            "netns",
            "exec",
            f"{topology_prefix}r",
            tc_path,
            "-s",
            "qdisc",
            "show",
            "dev",
            interface,
        ]
        stdout = query.get("stdout")
        if (
            query.get("direction") != direction
            or query.get("namespace") != f"{topology_prefix}r"
            or query.get("interface") != interface
            or command != expected_command
            or not isinstance(query.get("returncode"), int)
            or isinstance(query.get("returncode"), bool)
            or not isinstance(stdout, str)
            or not isinstance(query.get("stderr"), str)
        ):
            raise RuntimeError(f"qdisc-before query/returncode is invalid: {profile}/{direction}")
        if status_value == "PASS" and (
            query.get("returncode") != 0 or not stdout.strip() or "netem" in stdout
        ):
            raise RuntimeError(f"PASS qdisc-before query failed: {profile}/{direction}")
    probe_data = snapshot_contents.get(f"{profile}/probe.jsonl")
    if probe_data is None:
        raise RuntimeError(f"probe evidence is absent from closure: {profile}")
    probe_lines = probe_data.splitlines()
    probe_records = [
        _strict_json_bytes(line, label=f"probe record {profile}/{index}")
        for index, line in enumerate(probe_lines)
        if line
    ]
    if probe_records != segment_records:
        raise RuntimeError(f"probe JSONL differs from segment evidence: {profile}")
    full_duration_verified = bool(
        hold_full_duration
        and validated_count == len(segments)
        and all(record.get("hold_complete") is True for record in segment_records)
    )
    if payload.get("full_duration_verified") is not full_duration_verified:
        raise RuntimeError(f"child full-duration conclusion is inconsistent: {profile}")
    total_configured = sum(float(segment["duration_s"]) for segment in segments)
    total_held = sum(float(record["held_duration_s"]) for record in segment_records)
    if not math.isclose(float(payload.get("configured_duration_s_total", math.nan)), total_configured):
        raise RuntimeError(f"child configured duration total differs: {profile}")
    if not math.isclose(float(payload.get("held_duration_s_total", math.nan)), total_held):
        raise RuntimeError(f"child held duration total differs: {profile}")
    if status_value == "PASS":
        _validate_seed_capability(
            seed_capability,
            tc,
            topology_prefix=topology_prefix,
            ip_path=tool_paths["ip"],
        )
        if validated_count != len(segments):
            raise RuntimeError(f"PASS child does not cover every segment: {profile}")
        if payload.get("cleanup_verified") is not True:
            raise RuntimeError(f"PASS child lacks verified cleanup: {profile}")
    cleanup_raw = _snapshot_json(
        snapshot_contents, f"{profile}/cleanup.txt", label=f"cleanup evidence {profile}"
    )
    if not isinstance(cleanup_raw, dict):
        raise RuntimeError(f"cleanup evidence root is malformed: {profile}")
    if cleanup_raw:
        _require_exact_keys(
            cleanup_raw,
            {
                "attempts",
                "owned_namespaces",
                "owned_veths",
                "remaining_owned_namespaces",
                "remaining_root_veths",
                "verified",
            },
            label=f"cleanup evidence {profile}",
        )
    expected_namespaces = [
        f"{topology_prefix}c",
        f"{topology_prefix}r",
        f"{topology_prefix}s",
    ]
    expected_veths = [
        f"{topology_prefix}c0",
        f"{topology_prefix}rc",
        f"{topology_prefix}s0",
        f"{topology_prefix}rs",
    ]
    remaining_namespaces = cleanup_raw.get("remaining_owned_namespaces")
    remaining_veths = cleanup_raw.get("remaining_root_veths")
    cleanup_derived = bool(remaining_namespaces == [] and remaining_veths == [])
    if cleanup_raw.get("verified") is not cleanup_derived or payload.get(
        "cleanup_verified"
    ) is not cleanup_derived:
        raise RuntimeError(f"cleanup conclusion is not derived from residue probes: {profile}")
    if status_value == "PASS" and (
        cleanup_raw.get("owned_namespaces") != expected_namespaces
        or cleanup_raw.get("owned_veths") != expected_veths
    ):
        raise RuntimeError(f"PASS cleanup does not bind every owned topology resource: {profile}")
    attempts = cleanup_raw.get("attempts")
    if not cleanup_raw:
        attempts = []
    if not isinstance(attempts, list) or any(
        not isinstance(row, dict)
        or set(row) != {"kind", "name", "returncode", "stderr"}
        or row.get("kind") not in {"root_veth", "namespace"}
        or not isinstance(row.get("name"), str)
        or not isinstance(row.get("returncode"), int)
        or isinstance(row.get("returncode"), bool)
        or not isinstance(row.get("stderr"), str)
        for row in attempts
    ):
        raise RuntimeError(f"cleanup attempt evidence is malformed: {profile}")
    if status_value == "PASS":
        expected_attempt_identity = [
            *(('root_veth', name) for name in reversed(expected_veths)),
            *(('namespace', name) for name in reversed(expected_namespaces)),
        ]
        actual_attempt_identity = [
            (str(row["kind"]), str(row["name"])) for row in attempts
        ]
        if actual_attempt_identity != expected_attempt_identity:
            raise RuntimeError(f"cleanup attempts do not cover exact owned resources: {profile}")
        if any(
            row.get("returncode") != 0
            for row in attempts
            if row.get("kind") == "namespace"
        ):
            raise RuntimeError(f"namespace cleanup command failed: {profile}")
    after_data = snapshot_contents.get(f"{profile}/qdisc_after.txt")
    if after_data is None:
        raise RuntimeError(f"post-cleanup evidence is absent from closure: {profile}")
    after_evidence = _strict_json_bytes(
        after_data, label=f"post-cleanup namespace inventory {profile}"
    )
    if not isinstance(after_evidence, dict):
        raise RuntimeError(f"post-cleanup namespace inventory root is malformed: {profile}")
    _require_exact_keys(
        after_evidence,
        {"schema_version", "kind", "command", "returncode", "stdout", "stderr"},
        label=f"post-cleanup namespace inventory {profile}",
    )
    after_command = after_evidence.get("command")
    after_stdout = after_evidence.get("stdout")
    if (
        after_evidence.get("schema_version") != 1
        or after_evidence.get("kind") != "post_cleanup_namespace_inventory"
        or not isinstance(before_ip_path, str)
        or after_command != [before_ip_path, "netns", "list"]
        or not isinstance(after_evidence.get("returncode"), int)
        or isinstance(after_evidence.get("returncode"), bool)
        or not isinstance(after_stdout, str)
        or not isinstance(after_evidence.get("stderr"), str)
    ):
        raise RuntimeError(f"post-cleanup command/returncode is invalid: {profile}")
    if status_value == "PASS" and after_evidence.get("returncode") != 0:
        raise RuntimeError(f"PASS post-cleanup namespace inventory failed: {profile}")
    if status_value == "PASS" and any(
        re.search(rf"(?m)^\s*{re.escape(name)}(?:\s|$)", after_stdout)
        for name in expected_namespaces
    ):
        raise RuntimeError(f"post-cleanup namespace inventory retains owned resources: {profile}")
    return payload


def _live_bindings(
    manifest: Mapping[str, object],
    *,
    expected_commit: str | None,
) -> None:
    project_raw = manifest.get("project_root")
    if not isinstance(project_raw, str):
        raise RuntimeError("manifest project root is malformed")
    project_root = Path(project_raw)
    recorded_git = manifest.get("git_state")
    recorded_ignore_policy = manifest.get("git_ignore_policy")
    output_raw = manifest.get("output_root")
    if (
        not isinstance(recorded_git, dict)
        or not isinstance(recorded_ignore_policy, dict)
        or not isinstance(output_raw, str)
    ):
        raise RuntimeError("manifest Git/output provenance is malformed")
    _assert_git_ignore_policy_unchanged(
        recorded_ignore_policy, project_root=project_root
    )
    _assert_output_paths_unignored(project_root, Path(output_raw))
    _assert_git_unchanged_except_output(
        recorded_git,
        project_root=project_root,
        output_root=Path(output_raw),
        ignore_policy=recorded_ignore_policy,
    )
    commit = recorded_git.get("commit")
    if expected_commit is not None and commit != expected_commit:
        raise RuntimeError("profile manifest/live HEAD differs from expected commit")
    sources = _source_set(project_root)
    if sources != manifest.get("source_set"):
        raise RuntimeError("live validator source set differs from profile manifest")
    config = manifest.get("profiles_config")
    if not isinstance(config, dict) or not isinstance(config.get("absolute_path"), str):
        raise RuntimeError("manifest profiles config binding is malformed")
    if _config_binding(Path(config["absolute_path"]), project_root=project_root) != config:
        raise RuntimeError("live profiles config differs from profile manifest")
    capability = detect_netem_capability()
    current_tc = _tc_binding(capability=capability)
    if current_tc != manifest.get("tc"):
        raise RuntimeError("live tc binary/version/kernel differs from profile manifest")
    if _network_toolchain_binding(
        current_tc, capability=capability
    ) != manifest.get("network_toolchain"):
        raise RuntimeError("live network toolchain differs from profile manifest")
    _assert_git_ignore_policy_unchanged(
        recorded_ignore_policy, project_root=project_root
    )


def _verify_live_cleanup(
    profile_count: int, network_toolchain: Mapping[str, object]
) -> None:
    ip_path = _toolchain_paths(network_toolchain)["ip"]
    namespace_result = subprocess.run(
        [ip_path, "netns", "list"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        shell=False,
    )
    link_result = subprocess.run(
        [ip_path, "-o", "link", "show"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
        shell=False,
    )
    if namespace_result.returncode != 0 or link_result.returncode != 0:
        raise RuntimeError("live namespace/root-link cleanup probe failed")
    live_names = {
        line.split()[0] for line in namespace_result.stdout.splitlines() if line.split()
    }
    owned_names = {
        f"nv{index:02d}{suffix}"
        for index in range(profile_count)
        for suffix in ("c", "r", "s")
    }
    residue_names = sorted(live_names.intersection(owned_names))
    owned_links = {
        f"nv{index:02d}{suffix}"
        for index in range(profile_count)
        for suffix in ("c0", "rc", "s0", "rs")
    }
    residue_links = sorted(
        name
        for name in owned_links
        if re.search(rf"(?m)^\d+:\s+{re.escape(name)}(?:[@:]|\s)", link_result.stdout)
    )
    if residue_names or residue_links:
        raise RuntimeError(
            f"live profile topology residue remains: namespaces={residue_names}, links={residue_links}"
        )


def _validate_record_shape(record: object, *, label: str) -> None:
    if (
        not isinstance(record, dict)
        or set(record) != {"bytes", "sha256"}
        or not isinstance(record.get("bytes"), int)
        or isinstance(record.get("bytes"), bool)
        or int(record["bytes"]) < 0
        or not isinstance(record.get("sha256"), str)
        or _SHA256.fullmatch(str(record["sha256"])) is None
    ):
        raise RuntimeError(f"{label} file binding is malformed")


def _validate_resolved_plan(plan: Mapping[str, object]) -> None:
    _require_exact_keys(
        plan,
        {"schema_version", "profile_order", "profile_count", "segment_count", "profiles"},
        label="resolved plan",
    )
    order = plan.get("profile_order")
    documents = plan.get("profiles")
    if (
        plan.get("schema_version") != 1
        or not isinstance(order, list)
        or not all(isinstance(name, str) and name for name in order)
        or len(order) != len(set(order))
        or not isinstance(documents, list)
        or len(documents) != len(order)
    ):
        raise RuntimeError("resolved plan envelope is malformed")
    segment_total = 0
    condition_fields = {
        "bandwidth_mbps",
        "delay_ms",
        "loss_rate",
        "jitter_ms",
        "reorder_rate",
        "duplicate_rate",
    }
    for profile_index, (name, document) in enumerate(zip(order, documents, strict=True)):
        if not isinstance(document, dict):
            raise RuntimeError(f"resolved profile {profile_index} is malformed")
        _require_exact_keys(
            document, {"schema_version", "profile", "segments"}, label=f"resolved profile {name}"
        )
        segments = document.get("segments")
        if document.get("schema_version") != 1 or document.get("profile") != name or not isinstance(
            segments, list
        ) or not segments:
            raise RuntimeError(f"resolved profile identity/segments are malformed: {name}")
        cursor = 0.0
        for index, segment in enumerate(segments):
            if not isinstance(segment, dict):
                raise RuntimeError(f"resolved segment is malformed: {name}/{index}")
            _require_exact_keys(
                segment,
                {"index", "start_s", "end_s", "duration_s", *condition_fields},
                label=f"resolved segment {name}/{index}",
            )
            numeric_fields = {"start_s", "end_s", "duration_s", *condition_fields}
            if segment.get("index") != index or any(
                not isinstance(segment.get(field), (int, float))
                or isinstance(segment.get(field), bool)
                or not math.isfinite(float(segment[field]))
                for field in numeric_fields
            ):
                raise RuntimeError(f"resolved segment values are malformed: {name}/{index}")
            start = float(segment["start_s"])
            end = float(segment["end_s"])
            duration = float(segment["duration_s"])
            if (
                not math.isclose(start, cursor, rel_tol=0.0, abs_tol=1e-12)
                or end <= start
                or not math.isclose(duration, end - start, rel_tol=0.0, abs_tol=1e-12)
                or float(segment["bandwidth_mbps"]) <= 0
                or float(segment["delay_ms"]) < 0
                or float(segment["jitter_ms"]) < 0
                or any(not 0 <= float(segment[field]) <= 1 for field in (
                    "loss_rate", "reorder_rate", "duplicate_rate"
                ))
            ):
                raise RuntimeError(f"resolved segment domain is invalid: {name}/{index}")
            cursor = end
        segment_total += len(segments)
    if plan.get("profile_count") != len(documents) or plan.get("segment_count") != segment_total:
        raise RuntimeError("resolved plan counts are inconsistent")


def _validate_static_provenance(manifest: Mapping[str, object]) -> None:
    repository = manifest.get("git_state")
    if isinstance(repository, dict):
        _require_exact_keys(
            repository,
            {"commit", "branch", "dirty", "porcelain"},
            label="Git state",
        )
    if (
        not isinstance(repository, dict)
        or repository.get("dirty") is not False
        or not isinstance(repository.get("porcelain"), list)
        or repository.get("porcelain") != []
        or not isinstance(repository.get("commit"), str)
        or _GIT_COMMIT.fullmatch(str(repository["commit"])) is None
    ):
        raise RuntimeError("recorded clean Git HEAD provenance is malformed")
    ignore_policy = manifest.get("git_ignore_policy")
    if not isinstance(ignore_policy, dict):
        raise RuntimeError("Git ignore-policy provenance is malformed")
    _require_exact_keys(
        ignore_policy,
        {"schema_version", "repository_info_exclude", "effective_global_excludes"},
        label="Git ignore policy",
    )
    if ignore_policy.get("schema_version") != GIT_IGNORE_POLICY_SCHEMA_VERSION:
        raise RuntimeError("Git ignore-policy schema version is unsupported")

    def validate_ignore_file(
        value: object, *, label: str, global_binding: bool
    ) -> None:
        if not isinstance(value, dict):
            raise RuntimeError(f"{label} binding is malformed")
        expected = {"absolute_path", "exists", "bytes", "sha256"}
        if global_binding:
            expected.update({"selection", "scope", "origin"})
        _require_exact_keys(value, expected, label=label)
        absolute = value.get("absolute_path")
        if (
            not isinstance(absolute, str)
            or "\\" in absolute
            or not PurePosixPath(absolute).is_absolute()
            or value.get("exists") not in {True, False}
        ):
            raise RuntimeError(f"{label} path/existence provenance is malformed")
        if value.get("exists") is True:
            _validate_record_shape(
                {"bytes": value.get("bytes"), "sha256": value.get("sha256")},
                label=label,
            )
        elif value.get("bytes") is not None or value.get("sha256") is not None:
            raise RuntimeError(f"missing {label} must have null byte/hash provenance")
        if global_binding:
            selection = value.get("selection")
            if selection == "xdg_default":
                if value.get("scope") is not None or value.get("origin") is not None:
                    raise RuntimeError("default global Git excludes source is inconsistent")
            elif selection == "core.excludesFile":
                if not isinstance(value.get("scope"), str) or not isinstance(
                    value.get("origin"), str
                ):
                    raise RuntimeError("configured global Git excludes source is malformed")
            else:
                raise RuntimeError("effective global Git excludes selection is invalid")

    validate_ignore_file(
        ignore_policy.get("repository_info_exclude"),
        label="repository info/exclude",
        global_binding=False,
    )
    validate_ignore_file(
        ignore_policy.get("effective_global_excludes"),
        label="effective global Git excludes",
        global_binding=True,
    )
    source_set = manifest.get("source_set")
    if not isinstance(source_set, dict) or source_set.get("hash_domain") != SOURCE_SET_HASH_DOMAIN:
        raise RuntimeError("validator source-set provenance is malformed")
    _require_exact_keys(source_set, {"hash_domain", "hash", "files"}, label="source set")
    source_files = source_set.get("files")
    if not isinstance(source_files, dict) or set(source_files) != set(SOURCE_RELATIVE_PATHS):
        raise RuntimeError("validator source-set coverage is not exact")
    for relative, record in source_files.items():
        _safe_relative_path(relative)
        _validate_record_shape(record, label=f"validator source {relative}")
    if source_set.get("hash") != domain_hash(SOURCE_SET_HASH_DOMAIN, source_files):
        raise RuntimeError("validator source-set domain hash mismatch")
    config = manifest.get("profiles_config")
    if not isinstance(config, dict):
        raise RuntimeError("profiles config provenance is malformed")
    _require_exact_keys(
        config,
        {"path", "absolute_path", "bytes", "sha256"},
        label="profiles config binding",
    )
    _validate_record_shape(
        {"bytes": config.get("bytes"), "sha256": config.get("sha256")},
        label="profiles config",
    )
    config_relative = config.get("path")
    if not isinstance(config_relative, str):
        raise RuntimeError("profiles config relative path is malformed")
    _safe_relative_path(config_relative)
    project_root = manifest.get("project_root")
    if (
        not isinstance(project_root, str)
        or (PurePosixPath(project_root) / config_relative).as_posix()
        != config.get("absolute_path")
    ):
        raise RuntimeError("profiles config relative/absolute/project paths are not cross-bound")
    tc = manifest.get("tc")
    if (
        not isinstance(tc, dict)
        or not isinstance(tc.get("absolute_path"), str)
        or "\\" in str(tc.get("absolute_path"))
        or not PurePosixPath(str(tc.get("absolute_path"))).is_absolute()
        or not isinstance(tc.get("version"), str)
        or not str(tc["version"])
        or tc.get("version_returncode") != 0
        or not isinstance(tc.get("kernel_release"), str)
        or not isinstance(tc.get("platform_system"), str)
    ):
        raise RuntimeError("pinned tc/version/kernel provenance is malformed")
    _require_exact_keys(
        tc,
        {
            "absolute_path",
            "version_argv",
            "version",
            "version_returncode",
            "sha256",
            "bytes",
            "kernel_release",
            "platform_system",
        },
        label="pinned tc binding",
    )
    _validate_record_shape(
        {"bytes": tc.get("bytes"), "sha256": tc.get("sha256")},
        label="pinned tc",
    )
    if tc.get("version_argv") != [tc.get("absolute_path"), "-V"]:
        raise RuntimeError("pinned tc version argv differs from its absolute binary")
    toolchain = manifest.get("network_toolchain")
    if not isinstance(toolchain, dict):
        raise RuntimeError("network toolchain provenance is malformed")
    _require_exact_keys(
        toolchain, {"hash_domain", "hash", "tools"}, label="network toolchain"
    )
    tools = toolchain.get("tools")
    if (
        toolchain.get("hash_domain") != NETWORK_TOOLCHAIN_HASH_DOMAIN
        or not isinstance(tools, dict)
        or set(tools) != {"ip", "tc", "ping", "sysctl", "ethtool"}
        or toolchain.get("hash") != domain_hash(NETWORK_TOOLCHAIN_HASH_DOMAIN, tools)
    ):
        raise RuntimeError("network toolchain hash/coverage is invalid")
    expected_flags = {
        "ip": ["-V"],
        "tc": ["-V"],
        "ping": ["-V"],
        "sysctl": ["--version"],
        "ethtool": ["--version"],
    }
    for name, flags in expected_flags.items():
        record = tools.get(name)
        if not isinstance(record, dict):
            raise RuntimeError(f"network toolchain {name} binding is malformed")
        _require_exact_keys(
            record,
            {"absolute_path", "version_argv", "version", "version_returncode", "bytes", "sha256"},
            label=f"network toolchain {name}",
        )
        absolute = record.get("absolute_path")
        if (
            not isinstance(absolute, str)
            or "\\" in absolute
            or not PurePosixPath(absolute).is_absolute()
            or record.get("version_argv") != [absolute, *flags]
            or not isinstance(record.get("version"), str)
            or not record.get("version")
            or record.get("version_returncode") != 0
        ):
            raise RuntimeError(f"network toolchain {name} identity is invalid")
        _validate_record_shape(
            {"bytes": record.get("bytes"), "sha256": record.get("sha256")},
            label=f"network toolchain {name}",
        )
    tc_tool = tools["tc"]
    assert isinstance(tc_tool, dict)
    if any(
        tc_tool.get(field) != tc.get(field)
        for field in (
            "absolute_path", "version_argv", "version", "version_returncode", "bytes", "sha256"
        )
    ):
        raise RuntimeError("network toolchain tc entry differs from pinned tc provenance")


def verify_profile_validation_root(
    root: str | Path,
    *,
    expected_commit: str | None = None,
    require_formal_eligible: bool = False,
    verify_live_bindings: bool = True,
) -> dict[str, object]:
    """Verify the complete profile-validation tree and its live provenance."""

    output = Path(root)
    complete_files, complete_contents, artifact_directories = _snapshot_tree_details(output)
    manifest = _snapshot_json(
        complete_contents, ROOT_MANIFEST_NAME, label="root profile manifest"
    )
    if not isinstance(manifest, dict):
        raise RuntimeError("root profile manifest must be an object")
    _require_exact_keys(
        manifest,
        {
            "schema_version",
            "created_utc",
            "manifest_hash_domain",
            "manifest_hash",
            "measurement_class",
            "performance_results_created",
            "platform_class",
            "network_execution",
            "project_root",
            "output_root",
            "git_state",
            "git_ignore_policy",
            "invocation",
            "profiles_config",
            "resolved_plan_hash_domain",
            "resolved_plan_hash",
            "resolved_plan",
            "source_set",
            "tc",
            "network_toolchain",
            "children",
            "files",
            "formal_gate_eligible",
            "formal_gate_reasons",
        },
        label="root profile manifest",
    )
    if manifest.get("schema_version") != ROOT_MANIFEST_SCHEMA_VERSION:
        raise RuntimeError("root profile manifest schema version is unsupported")
    if manifest.get("manifest_hash_domain") != ROOT_MANIFEST_HASH_DOMAIN:
        raise RuntimeError("root profile manifest hash domain mismatch")
    recorded_hash = manifest.get("manifest_hash")
    unsigned = dict(manifest)
    unsigned.pop("manifest_hash", None)
    if not isinstance(recorded_hash, str) or _SHA256.fullmatch(recorded_hash) is None or domain_hash(
        ROOT_MANIFEST_HASH_DOMAIN, unsigned
    ) != recorded_hash:
        raise RuntimeError("root profile manifest unsigned-domain hash mismatch")
    if manifest.get("measurement_class") != "capability_validation_only" or manifest.get(
        "performance_results_created"
    ) is not False:
        raise RuntimeError("profile manifest measurement boundary is invalid")
    if manifest.get("platform_class") != "WSL2" or manifest.get(
        "network_execution"
    ) != "linux_netns_veth_tc_netem":
        raise RuntimeError("profile manifest platform/network identity is invalid")
    _validate_static_provenance(manifest)
    _posix_containment(manifest)
    if verify_live_bindings and output.resolve().as_posix() != manifest.get("output_root"):
        raise RuntimeError("live output root differs from profile manifest")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise RuntimeError("root profile manifest file closure is malformed")
    actual_files = {
        relative: binding
        for relative, binding in complete_files.items()
        if relative != ROOT_MANIFEST_NAME
    }
    snapshot_contents = {
        relative: data
        for relative, data in complete_contents.items()
        if relative != ROOT_MANIFEST_NAME
    }
    if files != actual_files:
        raise RuntimeError("profile artifact tree differs from exact root closure")
    invocation = manifest.get("invocation")
    if not isinstance(invocation, dict):
        raise RuntimeError("profile invocation provenance is malformed")
    project_root = manifest.get("project_root")
    assert isinstance(project_root, str)
    arguments = _verify_invocation(
        invocation,
        verify_live_bindings=verify_live_bindings,
        project_root=project_root,
    )
    config_binding = manifest.get("profiles_config")
    assert isinstance(config_binding, dict)
    if arguments.get("output") != manifest.get("output_root") or arguments.get(
        "profiles_config"
    ) != config_binding.get("absolute_path"):
        raise RuntimeError("invocation paths are not cross-bound to output/config provenance")
    plan = manifest.get("resolved_plan")
    if not isinstance(plan, dict):
        raise RuntimeError("resolved profile plan is malformed")
    _validate_resolved_plan(plan)
    if manifest.get("resolved_plan_hash_domain") != RESOLVED_PLAN_HASH_DOMAIN or manifest.get(
        "resolved_plan_hash"
    ) != domain_hash(RESOLVED_PLAN_HASH_DOMAIN, plan):
        raise RuntimeError("resolved profile plan hash mismatch")
    selected = arguments.get("profiles")
    if not isinstance(selected, list) or plan.get("profile_order") != selected:
        raise RuntimeError("resolved plan and invocation profile order differ")
    if artifact_directories != frozenset(selected):
        raise RuntimeError("artifact directory set differs from exact profile schema")
    documents = plan.get("profiles")
    if not isinstance(documents, list) or len(documents) != len(selected):
        raise RuntimeError("resolved plan profile coverage is malformed")
    segment_count = sum(
        len(document.get("segments", []))
        for document in documents
        if isinstance(document, dict)
    )
    if plan.get("profile_count") != len(documents) or plan.get("segment_count") != segment_count:
        raise RuntimeError("resolved plan counts are inconsistent")
    registrations = manifest.get("children")
    if not isinstance(registrations, list) or len(registrations) != len(documents):
        raise RuntimeError("child manifest coverage is malformed")
    tc = manifest.get("tc")
    if not isinstance(tc, dict):
        raise RuntimeError("pinned tc provenance is malformed")
    network_toolchain = manifest.get("network_toolchain")
    if not isinstance(network_toolchain, dict):
        raise RuntimeError("network toolchain provenance is malformed")
    children: list[dict[str, object]] = []
    root_seed = arguments.get("seed")
    if not isinstance(root_seed, int) or isinstance(root_seed, bool) or root_seed < 0:
        raise RuntimeError("root invocation seed is malformed")
    probe_count = arguments.get("probe_count")
    if (
        not isinstance(probe_count, int)
        or isinstance(probe_count, bool)
        or not 1 <= probe_count <= 1000
    ):
        raise RuntimeError("root invocation probe count is malformed")
    for child_index, (registration, document) in enumerate(
        zip(registrations, documents, strict=True)
    ):
        if not isinstance(registration, dict) or not isinstance(document, dict):
            raise RuntimeError("child registration or resolved profile is malformed")
        children.append(
            _verify_child_manifest(
                output,
                registration,
                document,
                snapshot_files=actual_files,
                snapshot_contents=snapshot_contents,
                hold_full_duration=arguments.get("hold_full_duration") is True,
                tc=tc,
                network_toolchain=network_toolchain,
                root_seed=root_seed,
                topology_prefix=f"nv{child_index:02d}",
                probe_count=probe_count,
            )
        )
    expected_root_files = {
        "summary.json",
        *(
            relative
            for profile, child in zip(selected, children, strict=True)
            for relative in (
                f"{profile}/{ROOT_MANIFEST_NAME}",
                *(f"{profile}/{name}" for name in child["files"]),
            )
        ),
    }
    if set(actual_files) != expected_root_files:
        raise RuntimeError("root artifact set differs from exact producer schema")
    summary = _snapshot_json(snapshot_contents, "summary.json", label="profile summary")
    if not isinstance(summary, dict) or summary.get("profiles") != children:
        raise RuntimeError("summary profiles differ from child manifest objects")
    _require_exact_keys(
        summary,
        {
            "schema_version",
            "created_utc",
            "measurement_class",
            "performance_results_created",
            "platform_class",
            "network_execution",
            "seed",
            "profiles",
        },
        label="profile summary",
    )
    if summary.get("schema_version") != 2:
        raise RuntimeError("profile summary schema version is unsupported")
    expected_summary = {
        "measurement_class": "capability_validation_only",
        "performance_results_created": False,
        "platform_class": "WSL2",
        "network_execution": "linux_netns_veth_tc_netem",
        "seed": arguments.get("seed"),
    }
    if any(summary.get(key) != value for key, value in expected_summary.items()):
        raise RuntimeError("profile summary top-level identity is invalid")
    reasons = _formal_gate_reasons(
        plan,
        children,
        hold_full_duration=arguments.get("hold_full_duration") is True,
        seed=arguments.get("seed"),
        probe_count=arguments.get("probe_count"),
    )
    if manifest.get("formal_gate_reasons") != reasons or manifest.get(
        "formal_gate_eligible"
    ) is not (not reasons):
        raise RuntimeError("formal gate eligibility is not derived from verified evidence")
    recorded_git = manifest.get("git_state")
    if not isinstance(recorded_git, dict) or not isinstance(recorded_git.get("commit"), str):
        raise RuntimeError("recorded Git state is malformed")
    if expected_commit is not None and recorded_git.get("commit") != expected_commit:
        raise RuntimeError("profile manifest differs from expected commit")
    if verify_live_bindings:
        _verify_live_cleanup(len(documents), network_toolchain)
        _live_bindings(manifest, expected_commit=expected_commit)
        config = manifest.get("profiles_config")
        assert isinstance(config, dict)
        profiles = load_network_profiles(Path(str(config["absolute_path"])))
        rebuilt_plan = _resolved_profile_plan(profiles, selected)
        if rebuilt_plan != plan:
            raise RuntimeError("live profiles config does not rebuild the resolved plan")
    ending_files, _, ending_directories = _snapshot_tree_details(output)
    if ending_files != complete_files or ending_directories != artifact_directories:
        raise RuntimeError("root manifest or artifact tree changed during verification")
    if require_formal_eligible and manifest.get("formal_gate_eligible") is not True:
        raise RuntimeError("profile validation is complete but not formal-gate eligible")
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    arguments = list(sys.argv[1:] if argv is None else argv)
    argv_exact = [sys.argv[0] if argv is None else str(Path(__file__).resolve()), *arguments]
    args = parser.parse_args(arguments)
    if args.seed < 0 or not 1 <= args.probe_count <= 1000:
        parser.error("seed must be non-negative and probe-count must be in 1..1000")
    if platform.system() != "Linux" or "microsoft" not in platform.release().lower():
        parser.error("this validator must run inside WSL2 Linux")

    project_root = Path(__file__).resolve().parents[1]
    args.profiles_config = args.profiles_config.resolve()
    args.output = args.output.resolve()
    try:
        args.output.relative_to(project_root)
    except ValueError as exc:
        raise RuntimeError("validator output must be contained by the project root") from exc
    if args.output.exists():
        raise FileExistsError(args.output)
    selected = _parse_profiles(args.profiles)
    preflight = _capture_preflight(
        project_root,
        args.profiles_config,
        output_root=args.output,
    )
    profiles = load_network_profiles(args.profiles_config)
    if _config_binding(args.profiles_config, project_root=project_root) != preflight["profiles_config"]:
        raise RuntimeError("profiles config changed while its resolved plan was loaded")
    missing = set(selected) - profiles.keys()
    if missing:
        parser.error(f"unknown profiles: {sorted(missing)}")
    plan = _resolved_profile_plan(profiles, selected)
    recorded_ignore_policy = preflight.get("git_ignore_policy")
    if not isinstance(recorded_ignore_policy, dict):
        raise RuntimeError("preflight Git ignore-policy binding is malformed")
    _assert_git_ignore_policy_unchanged(
        recorded_ignore_policy,
        project_root=project_root,
    )
    _assert_no_untracked_files_hidden_by_mutable_ignores(
        project_root,
        recorded_ignore_policy,
    )
    _assert_output_paths_unignored(
        project_root,
        args.output,
        relative_paths=_expected_output_relative_paths(plan),
    )
    _assert_no_untracked_files_hidden_by_mutable_ignores(
        project_root,
        recorded_ignore_policy,
    )
    _assert_git_ignore_policy_unchanged(
        recorded_ignore_policy,
        project_root=project_root,
    )
    invocation = _invocation_record(
        args,
        selected,
        argv_exact=argv_exact,
        cwd=Path.cwd(),
    )

    args.output.mkdir(parents=True, exist_ok=False)
    summary: list[dict[str, object]] = []
    tc = preflight["tc"]
    network_toolchain = preflight["network_toolchain"]
    assert isinstance(tc, dict)
    assert isinstance(network_toolchain, dict)
    for index, name in enumerate(selected):
        summary.append(
            _validate_profile(
                profiles[name],
                output=args.output,
                base_seed=args.seed,
                hold_full_duration=bool(args.hold_full_duration),
                probe_count=args.probe_count,
                prefix=f"nv{index:02d}",
                tc_binding=tc,
                network_toolchain=network_toolchain,
            )
        )
    atomic_write_json(
        args.output / "summary.json",
        {
            "schema_version": 2,
            "created_utc": utc_now(),
            "measurement_class": "capability_validation_only",
            "performance_results_created": False,
            "platform_class": "WSL2",
            "network_execution": "linux_netns_veth_tc_netem",
            "seed": args.seed,
            "profiles": summary,
        },
    )
    _assert_preflight_unchanged(preflight, output_root=args.output)
    manifest = _write_root_manifest(
        args.output,
        preflight=preflight,
        invocation=invocation,
        plan=plan,
    )
    verified = verify_profile_validation_root(
        args.output,
        expected_commit=str(preflight["git_state"]["commit"]),  # type: ignore[index]
        verify_live_bindings=True,
    )
    if verified.get("manifest_hash") != manifest.get("manifest_hash"):
        raise RuntimeError("immediate root-manifest self-verification changed identity")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "profiles": summary,
                "manifest_hash": manifest["manifest_hash"],
                "formal_gate_eligible": manifest["formal_gate_eligible"],
                "formal_gate_reasons": manifest["formal_gate_reasons"],
            },
            indent=2,
        )
    )
    return 0 if all(record["status"] == "PASS" for record in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
