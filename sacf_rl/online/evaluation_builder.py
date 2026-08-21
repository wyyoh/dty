"""Build promotion evidence only from controlled real-protocol artifacts.

This module is intentionally stricter than the statistical gate.  It validates
the physical execution envelope, hashes, transport security, candidate
authorization, paired-condition identity, and development/evaluation split
before emitting the gate's compact canonical ``EvaluationBundle``.
"""

from __future__ import annotations

import csv
import hashlib
import ipaddress
import json
import math
from pathlib import Path
import re
from typing import Mapping, Sequence

from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.provenance import atomic_write_json
from sacf_rl.experiments.matrix_plan import PLAN_HASH_DOMAIN, domain_hash
from sacf_rl.experiments.telemetry_adapters import PINNED_AIOQUIC_VERSION
from sacf_rl.online.evidence import (
    EvaluationBundle,
    EvaluationRow,
    canonical_group_id,
    canonical_json_bytes,
    is_sha256,
    strict_json_object,
    validated_split_groups,
)
from sacf_rl.online.registry import (
    CANDIDATE_EVALUATION_DOMAIN,
    CANDIDATE_EVALUATION_SCOPE,
    CandidateEvaluationAuthorization,
    CandidateRegistry,
)


EVALUATOR_HASH_DOMAIN = b"sacf-evaluation-builder-v1\0"
AUTHORIZATION_COLUMN = "candidate_evaluation_authorization_hash"
_NETWORK_EXECUTION = "linux_netns_veth_tc_netem"
_MEASUREMENT_CLASS = "controlled_emulation"
_NETEM_DIRECTIONS = ("server_to_client", "client_to_server")
_OFFLOAD_LABELS = {
    "client_endpoint": "client",
    "router_to_client": "router",
    "server_endpoint": "server",
    "router_to_server": "router",
}
_RAW_NETWORK_FILES = {
    "environment.json",
    "namespace_topology.json",
    "netem_initial_validation.json",
    "netem_commands.jsonl",
    "qdisc_snapshots.jsonl",
    "netem_cleanup.json",
}
_SEED_PATTERN = re.compile(r"(?:^|\s)seed\s+([1-9]\d*)(?=\s|$)")


def evaluator_manifest_hash() -> str:
    """Hash the exact source files that validate and gate a bundle."""

    package = Path(__file__).resolve().parents[1]
    paths = (
        "online/evaluation_builder.py",
        "online/evidence.py",
        "online/gate.py",
        "online/registry.py",
    )
    digest = hashlib.sha256(EVALUATOR_HASH_DOMAIN)
    for relative in paths:
        data = (package / relative).read_bytes()
        encoded = relative.encode("utf-8")
        digest.update(len(encoded).to_bytes(4, "big"))
        digest.update(encoded)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def _json(path: Path, artifact: str) -> dict[str, object]:
    try:
        return strict_json_object(path.read_bytes(), artifact=artifact)
    except OSError as exc:
        raise ValueError(f"{artifact} is missing") from exc


def _csv(path: Path, artifact: str) -> list[dict[str, str]]:
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            rows = [dict(row) for row in csv.DictReader(stream)]
    except OSError as exc:
        raise ValueError(f"{artifact} is missing") from exc
    if not rows:
        raise ValueError(f"{artifact} is empty")
    return rows


def _boolean(value: object, field: str) -> bool:
    if value is True or value == "True" or value == "true" or value == "1":
        return True
    if value is False or value == "False" or value == "false" or value == "0":
        return False
    raise ValueError(f"evaluation field {field} is not boolean")


def _integer(value: object, field: str) -> int:
    try:
        parsed = int(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"evaluation field {field} is not an integer") from exc
    return parsed


def _number(value: object, field: str) -> float:
    try:
        parsed = float(str(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"evaluation field {field} is not numeric") from exc
    if not math.isfinite(parsed):
        raise ValueError(f"evaluation field {field} is non-finite")
    return parsed


def _csv_text(value: object) -> str:
    return "" if value is None else str(value)


def _verify_file_entry(root: Path, relative: str, raw: object, *, artifact: str) -> Path:
    if not isinstance(raw, dict) or set(raw) != {"bytes", "sha256"}:
        raise ValueError(f"{artifact} file entry is malformed")
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root) or path.is_symlink() or not path.is_file():
        raise ValueError(f"{artifact} file path is missing or unsafe: {relative}")
    if raw.get("bytes") != path.stat().st_size or raw.get("sha256") != sha256_file(path):
        raise ValueError(f"{artifact} file changed after manifesting: {relative}")
    return path


def _required_text(raw: object, field: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field} is missing or empty")
    return raw


def _strict_positive_integer(raw: object, field: str) -> int:
    if type(raw) is not int or raw <= 0:
        raise ValueError(f"{field} must be a positive integer")
    return raw


def _environment_binding(metadata: Mapping[str, object]) -> str:
    """Recompute the runner's stable platform/dependency binding."""

    return domain_hash(
        "sacf-linux-netem-environment-binding-v1",
        {
            key: metadata.get(key)
            for key in (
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
        },
    )


def _verify_environment(
    root: Path,
    manifest: Mapping[str, object],
) -> dict[str, object]:
    environment = _json(root / "environment.json", "execution environment")
    platform_class = environment.get("platform_class")
    if (
        platform_class not in {"WSL2", "native_linux"}
        or environment.get("system") != "Linux"
        or environment.get("network_execution") != _NETWORK_EXECUTION
        or environment.get("measurement_class") != _MEASUREMENT_CLASS
        or type(environment.get("is_wsl2")) is not bool
    ):
        raise ValueError("execution environment is not WSL2/native Linux controlled emulation")
    kernel_release = _required_text(environment.get("kernel_release"), "kernel_release")
    kernel_version = _required_text(environment.get("kernel_version"), "kernel_version")
    proc_version = _required_text(environment.get("proc_version"), "proc_version")
    _required_text(environment.get("python"), "python")
    python_executable = _required_text(environment.get("python_executable"), "python_executable")
    _required_text(environment.get("cpu"), "cpu")
    if not python_executable.startswith("/"):
        raise ValueError("formal Linux environment requires an absolute Python executable")
    _strict_positive_integer(environment.get("logical_cpu_count"), "logical_cpu_count")
    _strict_positive_integer(environment.get("memory_total_bytes"), "memory_total_bytes")
    memory_available = environment.get("memory_available_bytes")
    if type(memory_available) is not int or not 0 <= memory_available <= int(
        environment["memory_total_bytes"]
    ):
        raise ValueError("memory availability provenance is invalid")
    packages = environment.get("packages")
    if not isinstance(packages, dict) or not packages or any(
        not isinstance(name, str) or not isinstance(version, str)
        for name, version in packages.items()
    ):
        raise ValueError("execution environment package provenance is missing")
    if (
        packages.get("sacf-rl") in {None, "not_installed"}
        or packages.get("torch") in {None, "not_installed"}
        or packages.get("aioquic") != PINNED_AIOQUIC_VERSION
    ):
        raise ValueError("execution environment lacks the pinned evaluator/runtime packages")
    os_release = environment.get("os_release")
    if not isinstance(os_release, dict) or not os_release.get("ID") or not os_release.get(
        "PRETTY_NAME"
    ):
        raise ValueError("execution environment omits /etc/os-release identity")
    if platform_class == "WSL2":
        if (
            environment.get("is_wsl2") is not True
            or "microsoft" not in f"{kernel_release} {kernel_version} {proc_version}".lower()
            or str(os_release.get("ID", "")).lower() != "ubuntu"
            or not environment.get("ubuntu_version")
            or not environment.get("wsl_application_version")
        ):
            raise ValueError("WSL2 execution environment provenance is incomplete")
    elif environment.get("is_wsl2") is not False:
        raise ValueError("native Linux evidence is incorrectly marked as WSL2")
    binding = environment.get("environment_binding_hash")
    if binding != _environment_binding(environment):
        raise ValueError("execution environment binding hash mismatch")
    if (
        manifest.get("platform_class") != platform_class
        or manifest.get("environment_binding_hash") != binding
    ):
        raise ValueError("run manifest and execution environment bindings differ")
    return environment


def _verify_offloads(
    raw: object,
    *,
    namespaces: Mapping[str, str],
    artifact: str,
) -> dict[str, object]:
    if not isinstance(raw, dict) or set(raw) != set(_OFFLOAD_LABELS):
        raise ValueError(f"{artifact} does not cover all four data-path interfaces")
    interfaces: set[str] = set()
    for label, role in _OFFLOAD_LABELS.items():
        entry = raw.get(label)
        if not isinstance(entry, dict):
            raise ValueError(f"{artifact} offload entry is malformed: {label}")
        interface = _required_text(entry.get("interface"), f"{artifact}.{label}.interface")
        if entry.get("namespace") != namespaces[role] or interface in interfaces:
            raise ValueError(f"{artifact} offload namespace/interface binding is invalid")
        interfaces.add(interface)
        after = entry.get("after")
        if not isinstance(after, dict) or set(after) != {"tso", "gso", "gro"} or any(
            after.get(feature) != "off" for feature in ("tso", "gso", "gro")
        ):
            raise ValueError(f"{artifact} did not prove TSO/GSO/GRO disabled")
        _required_text(entry.get("after_raw"), f"{artifact}.{label}.after_raw")
    return raw


def _verify_topology(root: Path) -> tuple[dict[str, object], dict[str, str]]:
    topology = _json(root / "namespace_topology.json", "namespace topology")
    data_path = topology.get("data_path")
    if (
        not isinstance(data_path, list)
        or len(data_path) != 3
        or not all(isinstance(value, str) and value for value in data_path)
        or len(set(data_path)) != 3
        or topology.get("uses_loopback_data_path") is not False
        or topology.get("uses_wsl_eth0_data_path") is not False
    ):
        raise ValueError("network evidence is not an exact three-namespace data path")
    namespaces = dict(zip(("client", "router", "server"), data_path, strict=True))
    snapshots = topology.get("namespaces")
    if not isinstance(snapshots, dict) or set(snapshots) != set(namespaces):
        raise ValueError("namespace topology snapshots are incomplete")
    for role, namespace in namespaces.items():
        snapshot = snapshots.get(role)
        if not isinstance(snapshot, dict) or snapshot.get("namespace") != namespace:
            raise ValueError("namespace topology role binding is invalid")
        addresses = _required_text(snapshot.get("addresses"), f"{role} namespace addresses")
        links = _required_text(snapshot.get("links"), f"{role} namespace links")
        routes = _required_text(snapshot.get("routes"), f"{role} namespace routes")
        if "veth" not in links.lower() or "eth0" in f"{addresses}\n{links}\n{routes}".lower():
            raise ValueError("namespace topology did not prove an isolated veth data path")
    client_ip = _required_text(topology.get("client_ip"), "topology client_ip")
    server_ip = _required_text(topology.get("server_ip"), "topology server_ip")
    try:
        addresses = (ipaddress.ip_address(client_ip), ipaddress.ip_address(server_ip))
    except ValueError as exc:
        raise ValueError("topology endpoint address is invalid") from exc
    if any(value.is_loopback or value.is_unspecified for value in addresses) or addresses[0] == addresses[1]:
        raise ValueError("topology endpoint addresses are loopback, unspecified, or duplicated")
    if client_ip not in str(snapshots["client"].get("addresses")) or server_ip not in str(
        snapshots["server"].get("addresses")
    ):
        raise ValueError("topology endpoint addresses are absent from namespace snapshots")
    forwarding = _required_text(
        topology.get("router_ipv4_forwarding"), "router IPv4 forwarding evidence"
    )
    if re.search(r"(?m)^\s*net\.ipv4\.ip_forward\s*=\s*1\s*$", forwarding) is None:
        raise ValueError("router IPv4 forwarding was not enabled")
    _verify_offloads(
        topology.get("offloads"),
        namespaces=namespaces,
        artifact="namespace topology",
    )
    return topology, namespaces


def _verify_seed_capability(
    raw: object,
    *,
    environment: Mapping[str, object],
    artifact: str,
) -> str:
    if not isinstance(raw, dict):
        raise ValueError(f"{artifact} tc seed capability evidence is missing")
    tc_hash = raw.get("tc_binary_sha256")
    if (
        not is_sha256(tc_hash)
        or not _required_text(raw.get("tc_binary"), f"{artifact} tc binary").startswith("/")
        or not _required_text(raw.get("tc_binary_version"), f"{artifact} tc version")
        or raw.get("tc_binary_version_returncode") != 0
        or raw.get("returncode") != 0
        or raw.get("cleanup_returncode") != 0
        or raw.get("userspace_seed_syntax_supported") is not True
        or raw.get("seed_syntax_supported") is not True
        or raw.get("kernel_seed_support_tested") is not True
        or raw.get("kernel_seed_support") is not True
        or raw.get("kernel_release") != environment.get("kernel_release")
    ):
        raise ValueError(f"{artifact} did not prove pinned userspace/kernel netem seed support")
    return str(tc_hash)


def _verify_seed_attestation(
    raw: object,
    *,
    expected_interfaces: Mapping[str, str],
    artifact: str,
) -> dict[str, int]:
    if not isinstance(raw, dict) or set(raw) != set(_NETEM_DIRECTIONS):
        raise ValueError(f"{artifact} does not attest both netem directions")
    seeds: dict[str, int] = {}
    interfaces: set[str] = set()
    for direction in _NETEM_DIRECTIONS:
        entry = raw.get(direction)
        if not isinstance(entry, dict):
            raise ValueError(f"{artifact} directional qdisc evidence is malformed")
        expected = entry.get("expected_seed")
        observed = entry.get("observed_seed")
        interface = _required_text(entry.get("interface"), f"{artifact}.{direction}.interface")
        qdisc = _required_text(entry.get("raw"), f"{artifact}.{direction}.raw")
        if (
            type(expected) is not int
            or not 1 <= expected <= 2_147_483_647
            or observed != expected
            or entry.get("matched") is not True
            or interface in interfaces
            or interface != expected_interfaces[direction]
            or "netem" not in qdisc
            or re.search(rf"\bseed\s+{expected}\b", qdisc) is None
        ):
            raise ValueError(f"{artifact} qdisc seed attestation failed")
        interfaces.add(interface)
        seeds[direction] = expected
    if len(set(seeds.values())) != 2:
        raise ValueError(f"{artifact} reused one random stream in both directions")
    return seeds


def _verify_condition_attestation(
    raw: object,
    *,
    environment: Mapping[str, object],
    namespaces: Mapping[str, str],
    expected_offloads: object,
    expected_tc_hash: str | None,
    artifact: str,
) -> tuple[int, dict[str, int], str]:
    if not isinstance(raw, dict):
        raise ValueError(f"{artifact} condition attestation is missing")
    condition = raw.get("condition")
    if not isinstance(condition, dict):
        raise ValueError(f"{artifact} applied condition evidence is missing")
    base_seed = _strict_positive_integer(condition.get("base_seed"), f"{artifact} base_seed")
    if base_seed > 2_147_483_647:
        raise ValueError(f"{artifact} base_seed exceeds the netem seed range")
    directional = condition.get("directional_seeds")
    if not isinstance(directional, dict) or set(directional) != set(_NETEM_DIRECTIONS):
        raise ValueError(f"{artifact} applied directional seeds are incomplete")
    condition_seeds = {
        direction: _strict_positive_integer(
            directional.get(direction), f"{artifact}.{direction} applied seed"
        )
        for direction in _NETEM_DIRECTIONS
    }
    if raw.get("offloads") != expected_offloads:
        raise ValueError(f"{artifact} offload evidence changed during the run")
    if not isinstance(expected_offloads, Mapping):
        raise ValueError(f"{artifact} expected offload evidence is malformed")
    qdisc_seeds = _verify_seed_attestation(
        raw.get("qdisc_seed_attestation"),
        expected_interfaces={
            "server_to_client": str(expected_offloads["router_to_client"]["interface"]),
            "client_to_server": str(expected_offloads["router_to_server"]["interface"]),
        },
        artifact=artifact,
    )
    if condition_seeds != qdisc_seeds:
        raise ValueError(f"{artifact} applied and observed netem seeds differ")
    offloads = _verify_offloads(raw.get("offloads"), namespaces=namespaces, artifact=artifact)
    del offloads
    tc_hash = _verify_seed_capability(
        raw.get("seed_capability"), environment=environment, artifact=artifact
    )
    if expected_tc_hash is not None and tc_hash != expected_tc_hash:
        raise ValueError(f"{artifact} changed the pinned tc binary during the run")
    return base_seed, qdisc_seeds, tc_hash


def _verify_initial_netem(
    root: Path,
    *,
    environment: Mapping[str, object],
    topology: Mapping[str, object],
    namespaces: Mapping[str, str],
) -> str:
    validation = _json(root / "netem_initial_validation.json", "initial netem validation")
    ping = _required_text(validation.get("ping"), "initial namespace ping validation")
    if (
        str(topology.get("server_ip")) not in ping
        or re.search(r"\b0%\s+packet loss\b", ping) is None
    ):
        raise ValueError("initial namespace ping did not prove end-to-end reachability")
    _required_text(validation.get("qdisc"), "initial qdisc snapshot")
    if validation.get("offloads") != topology.get("offloads"):
        raise ValueError("initial validation and topology offload evidence differ")
    _base_seed, _seeds, tc_hash = _verify_condition_attestation(
        validation,
        environment=environment,
        namespaces=namespaces,
        expected_offloads=topology.get("offloads"),
        expected_tc_hash=None,
        artifact="initial netem validation",
    )
    return tc_hash


def _verify_cleanup(root: Path, *, data_path: object) -> None:
    cleanup = _json(root / "netem_cleanup.json", "netem cleanup evidence")
    owned_namespaces = cleanup.get("owned_namespaces")
    owned_veths = cleanup.get("owned_veths")
    if (
        cleanup.get("verified") is not True
        or cleanup.get("remaining_owned_namespaces") != []
        or cleanup.get("remaining_root_veths") != []
        or not isinstance(data_path, list)
        or not isinstance(owned_namespaces, list)
        or set(owned_namespaces) != set(data_path)
        or not isinstance(owned_veths, list)
        or len(owned_veths) < 4
    ):
        raise ValueError("netem namespace/veth cleanup was not verified")


def _jsonl_index(path: Path, artifact: str) -> dict[tuple[str, int], dict[str, object]]:
    try:
        lines = path.read_bytes().splitlines()
    except OSError as exc:
        raise ValueError(f"{artifact} is missing") from exc
    if not lines:
        raise ValueError(f"{artifact} is empty")
    indexed: dict[tuple[str, int], dict[str, object]] = {}
    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            raise ValueError(f"{artifact} contains an empty record at line {line_number}")
        row = strict_json_object(line, artifact=f"{artifact} line {line_number}")
        task_key = row.get("task_key")
        attempt_number = row.get("attempt_number")
        if (
            not is_sha256(task_key)
            or type(attempt_number) is not int
            or attempt_number < 0
            or type(row.get("global_index")) is not int
        ):
            raise ValueError(f"{artifact} record identity is malformed")
        key = (str(task_key), attempt_number)
        if key in indexed:
            raise ValueError(f"{artifact} contains a duplicate attempt record")
        indexed[key] = row
    return indexed


def _verify_attempt_network_evidence(
    row: Mapping[str, str],
    task: Mapping[str, object],
    *,
    command_index: Mapping[tuple[str, int], Mapping[str, object]],
    snapshot_index: Mapping[tuple[str, int], Mapping[str, object]],
    environment: Mapping[str, object],
    namespaces: Mapping[str, str],
    expected_offloads: object,
    tc_hash: str,
) -> None:
    task_key = str(task["task_key"])
    attempt_number = _integer(row.get("attempt_number"), "attempt_number")
    key = (task_key, attempt_number)
    command_record = command_index.get(key)
    snapshot_record = snapshot_index.get(key)
    if (
        not isinstance(command_record, Mapping)
        or not isinstance(snapshot_record, Mapping)
        or command_record.get("available") is not True
        or snapshot_record.get("available") is not True
        or command_record.get("global_index") != task.get("global_index")
        or snapshot_record.get("global_index") != task.get("global_index")
    ):
        raise ValueError("selected attempt lacks raw netem command/snapshot evidence")
    intended = command_record.get("commands")
    observed = snapshot_record.get("segment_attestations")
    if not isinstance(intended, list) or not intended or not isinstance(observed, list) or not observed:
        raise ValueError("selected attempt has an empty netem schedule")
    intended_by_segment: dict[int, Mapping[str, object]] = {}
    for entry in intended:
        if not isinstance(entry, Mapping) or type(entry.get("segment")) is not int:
            raise ValueError("selected attempt netem command segment is malformed")
        segment = int(entry["segment"])
        if segment < 0 or segment in intended_by_segment:
            raise ValueError("selected attempt netem command segments are duplicated")
        commands = entry.get("commands")
        netem_seed = entry.get("netem_seed")
        if (
            type(netem_seed) is not int
            or not 1 <= netem_seed <= 2_147_483_647
            or not isinstance(commands, list)
            or len(commands) != 2
            or not all(
                isinstance(command, str)
                and " qdisc replace dev " in command
                and " root netem " in command
                and _SEED_PATTERN.search(command) is not None
                for command in commands
            )
        ):
            raise ValueError("selected attempt contains an unseeded netem command")
        intended_by_segment[segment] = entry
    observed_by_segment: dict[int, Mapping[str, object]] = {}
    for event in observed:
        if not isinstance(event, Mapping) or type(event.get("segment")) is not int:
            raise ValueError("selected attempt netem schedule event is malformed")
        segment = int(event["segment"])
        if segment < 0 or segment in observed_by_segment:
            raise ValueError("selected attempt netem schedule events are duplicated")
        observed_by_segment[segment] = event
    if set(intended_by_segment) != set(observed_by_segment):
        raise ValueError("selected attempt did not attest every intended netem segment")
    for segment, intended_entry in intended_by_segment.items():
        event = observed_by_segment[segment]
        intended_seed = int(intended_entry["netem_seed"])
        if event.get("netem_seed") != intended_seed:
            raise ValueError("selected attempt applied a netem seed different from its frozen command")
        base_seed, directional_seeds, _ = _verify_condition_attestation(
            event.get("condition_attestation"),
            environment=environment,
            namespaces=namespaces,
            expected_offloads=expected_offloads,
            expected_tc_hash=tc_hash,
            artifact=f"attempt {task_key} segment {segment}",
        )
        if base_seed != intended_seed:
            raise ValueError("selected attempt condition attestation has the wrong base seed")
        commands = intended_entry["commands"]
        command_seeds = {
            int(match.group(1))
            for command in commands
            for match in [_SEED_PATTERN.search(str(command))]
            if match is not None
        }
        if command_seeds != set(directional_seeds.values()):
            raise ValueError("selected attempt command and observed directional seeds differ")
        if not isinstance(expected_offloads, Mapping):
            raise ValueError("selected attempt expected offload evidence is malformed")
        expected_interfaces = {
            "server_to_client": str(expected_offloads["router_to_client"]["interface"]),
            "client_to_server": str(expected_offloads["router_to_server"]["interface"]),
        }
        for direction, interface in expected_interfaces.items():
            matches = [
                str(command)
                for command in commands
                if f" dev {interface} " in f" {command} "
            ]
            if (
                len(matches) != 1
                or f"ip netns exec {namespaces['router']} " not in matches[0]
                or " dev eth0 " in f" {matches[0]} "
                or int(_SEED_PATTERN.search(matches[0]).group(1))
                != directional_seeds[direction]
            ):
                raise ValueError("selected attempt command is not bound to the router veth direction")


def _verify_run_manifest(root: Path) -> tuple[dict[str, object], str]:
    manifest_path = root / "manifest.json"
    manifest = _json(manifest_path, "real-run manifest")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("execution_scope") != CANDIDATE_EVALUATION_SCOPE
        or manifest.get("network_execution") != "linux_netns_veth_tc_netem"
        or manifest.get("measurement_class") != "controlled_emulation"
    ):
        raise ValueError("real-run manifest is not a controlled three-namespace execution")
    files = manifest.get("files")
    required = {
        "per_transfer.csv",
        "per_block.csv",
        "full_matrix_plan.json",
        "git_state.json",
        "model_freeze_manifest.json",
        "resolved_config.json",
        *_RAW_NETWORK_FILES,
    }
    if not isinstance(files, dict) or not required.issubset(files):
        raise ValueError("real-run manifest omits required raw/provenance files")
    for relative, entry in files.items():
        if not isinstance(relative, str):
            raise ValueError("real-run manifest contains a non-string file path")
        _verify_file_entry(root, relative, entry, artifact="real-run manifest")
    sources = manifest.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise ValueError("real-run manifest omits source artifacts")
    for entry in sources.values():
        if not isinstance(entry, dict) or set(entry) != {"path", "bytes", "sha256"}:
            raise ValueError("real-run source manifest entry is malformed")
        _verify_file_entry(
            root,
            str(entry["path"]),
            {"bytes": entry["bytes"], "sha256": entry["sha256"]},
            artifact="real-run source manifest",
        )
    return manifest, sha256_file(manifest_path)


def _verify_attempt(
    root: Path,
    manifest: Mapping[str, object],
    row: Mapping[str, str],
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    task_key = str(row.get("task_key", ""))
    attempt_number = _integer(row.get("attempt_number"), "attempt_number")
    attempts = manifest.get("attempts")
    indexed = attempts.get(task_key) if isinstance(attempts, dict) else None
    if not isinstance(indexed, list):
        raise ValueError("real-run manifest has no attempt history for an evaluation row")
    reference = next(
        (
            value
            for value in indexed
            if isinstance(value, dict) and value.get("attempt_number") == attempt_number
        ),
        None,
    )
    if not isinstance(reference, dict) or reference.get("status") != "ok" or reference.get("completed") is not True:
        raise ValueError("evaluation row is not a manifested successful attempt")
    attempt_manifest_relative = reference.get("attempt_manifest_path")
    attempt_relative = reference.get("attempt_path")
    if not isinstance(attempt_manifest_relative, str) or not isinstance(attempt_relative, str):
        raise ValueError("attempt manifest paths are invalid")
    attempt_manifest_path = (root / attempt_manifest_relative).resolve()
    if (
        not attempt_manifest_path.is_relative_to(root)
        or reference.get("attempt_manifest_sha256") != sha256_file(attempt_manifest_path)
    ):
        raise ValueError("attempt manifest hash mismatch")
    attempt_manifest = _json(attempt_manifest_path, "attempt manifest")
    files = attempt_manifest.get("files")
    if not isinstance(files, dict) or not {"attempt.json", "client.json", "server.json"}.issubset(files):
        raise ValueError("attempt manifest omits raw endpoint evidence")
    attempt_root = attempt_manifest_path.parent
    for relative, entry in files.items():
        if not isinstance(relative, str):
            raise ValueError("attempt manifest path is invalid")
        _verify_file_entry(attempt_root, relative, entry, artifact="attempt manifest")
    attempt_path = (root / attempt_relative).resolve()
    if attempt_path != attempt_root / "attempt.json":
        raise ValueError("attempt record path and manifest directory differ")
    attempt = _json(attempt_path, "attempt record")
    claimed = attempt.get("record_hash")
    unsigned = dict(attempt)
    unsigned.pop("record_hash", None)
    if claimed != domain_hash("sacf-linux-netem-attempt-v1", unsigned):
        raise ValueError("attempt record canonical hash mismatch")
    transfer = attempt.get("transfer")
    if not isinstance(transfer, dict) or any(
        _csv_text(transfer.get(key, "")) != str(row.get(key, "")) for key in row
    ):
        raise ValueError("per_transfer row differs from its immutable attempt record")
    return attempt, _json(attempt_root / "client.json", "client endpoint result"), _json(
        attempt_root / "server.json", "server endpoint result"
    )


def _security_evidence(raw: object, *, transport: str, role: str) -> None:
    if not isinstance(raw, dict):
        raise ValueError("endpoint transport security evidence is missing")
    expected_profile = "TLS13" if transport == "tls" else "QUIC_TLS13"
    expected_source = (
        f"python-ssl-{role}-verified-handshake"
        if transport == "tls"
        else f"aioquic-{role}-verified-handshake"
    )
    expected_protocol = "TLSv1.3" if transport == "tls" else "QUICv1/TLS1.3"
    capabilities = raw.get("capabilities")
    if (
        raw.get("profile") != expected_profile
        or raw.get("endpoint_role") != role
        or raw.get("evidence_source") != expected_source
        or raw.get("negotiated_protocol") != expected_protocol
        or raw.get("test_only") is not False
        or raw.get("forward_secrecy_verified") is not True
        or not isinstance(capabilities, dict)
        or set(capabilities)
        != {
            "confidentiality",
            "data_integrity",
            "data_authentication",
            "peer_authentication",
            "forward_secrecy",
            "tag_bits",
        }
        or capabilities.get("confidentiality") is not True
        or capabilities.get("data_integrity") is not True
        or capabilities.get("data_authentication") is not True
        or capabilities.get("forward_secrecy") is not True
        or capabilities.get("peer_authentication") is not (role == "client")
        or type(capabilities.get("tag_bits")) is not int
        or capabilities.get("tag_bits", 0) < 128
    ):
        raise ValueError("endpoint did not prove the required real TLS/QUIC security properties")
    if raw.get("peer_identity_verified") is not (role == "client"):
        raise ValueError("TLS/QUIC peer-identity evidence does not match the endpoint role")
    cipher = _required_text(raw.get("cipher_suite"), "endpoint cipher suite")
    runtime = raw.get("transport_runtime")
    if not isinstance(runtime, dict):
        raise ValueError("endpoint transport runtime evidence is missing")
    if transport == "tls":
        if (
            not cipher.startswith(("TLS_AES_", "TLS_CHACHA20_"))
            or runtime.get("implementation") != "python_ssl"
            or runtime.get("negotiated_protocol") != expected_protocol
            or not isinstance(runtime.get("openssl_version"), str)
            or not runtime.get("openssl_version")
        ):
            raise ValueError("endpoint did not prove a real Python/OpenSSL TLS 1.3 channel")
    elif (
        not any(name in cipher for name in ("GCM", "CHACHA20"))
        or runtime.get("implementation") != "aioquic"
        or runtime.get("aioquic_version") != PINNED_AIOQUIC_VERSION
        or runtime.get("pinned_aioquic_version") != PINNED_AIOQUIC_VERSION
        or runtime.get("version_pin_enforced") is not True
        or runtime.get("configured_supported_versions") != [1]
        or runtime.get("negotiated_version") != 1
        or runtime.get("negotiated_version_name") != "VERSION_1"
        or runtime.get("negotiated_protocol") != expected_protocol
        or raw.get("negotiated_quic_version") != 1
        or raw.get("negotiated_quic_version_name") != "VERSION_1"
    ):
        raise ValueError("endpoint did not prove a pinned aioquic QUIC v1/TLS 1.3 channel")


def _evaluation_row(
    row: Mapping[str, str],
    *,
    task: Mapping[str, object],
    client: Mapping[str, object],
) -> EvaluationRow:
    profile = str(task["network_profile"])
    seed = int(task["comparison_seed"])
    episode_id = str(task["scenario_id"])
    return EvaluationRow(
        sample_id=str(task["condition_hash"]),
        condition_id=str(task["condition_hash"]),
        network_profile=profile,
        seed=seed,
        episode_id=episode_id,
        group_id=canonical_group_id(profile, seed, episode_id),
        completed=True,
        completion_s=_number(row.get("elapsed_s"), "elapsed_s"),
        security_violations=_integer(row.get("security_violations", 0), "security_violations"),
        invalid_actions=_integer(row.get("illegal_actions", 0), "illegal_actions"),
        hash_failures=_integer(row.get("hash_failures", 0), "hash_failures"),
        authentication_failures=_integer(
            row.get("authentication_failures", 0), "authentication_failures"
        ),
    )


def build_evaluation_bundle(
    registry: CandidateRegistry,
    artifact_root: str | Path,
    *,
    candidate_id: str,
    authorizations: Sequence[CandidateEvaluationAuthorization | str],
    candidate_method: str = "OfflineQ",
    baseline_method: str = "FCST",
) -> EvaluationBundle:
    """Validate real raw evidence and construct one canonical paired bundle."""

    if not isinstance(registry, CandidateRegistry):
        raise TypeError("evaluation construction requires a CandidateRegistry")
    if candidate_method == baseline_method or not candidate_method or not baseline_method:
        raise ValueError("candidate and baseline method names must be distinct")
    root = Path(artifact_root).resolve()
    if not root.is_dir():
        raise ValueError("real evaluation artifact root is missing")
    manifest, run_manifest_hash = _verify_run_manifest(root)
    environment = _verify_environment(root, manifest)
    topology, namespaces = _verify_topology(root)
    tc_hash = _verify_initial_netem(
        root,
        environment=environment,
        topology=topology,
        namespaces=namespaces,
    )
    _verify_cleanup(root, data_path=topology.get("data_path"))
    command_index = _jsonl_index(root / "netem_commands.jsonl", "netem command evidence")
    snapshot_index = _jsonl_index(root / "qdisc_snapshots.jsonl", "qdisc snapshot evidence")
    if command_index.keys() != snapshot_index.keys():
        raise ValueError("netem command and qdisc snapshot attempt indexes differ")
    plan = _json(root / "full_matrix_plan.json", "full matrix plan")
    embedded_plan_hash = plan.get("plan_hash")
    unsigned_plan = dict(plan)
    unsigned_plan.pop("plan_hash", None)
    if embedded_plan_hash != domain_hash(PLAN_HASH_DOMAIN, unsigned_plan):
        raise ValueError("full matrix plan hash mismatch")
    if (
        plan.get("execution_scope") != CANDIDATE_EVALUATION_SCOPE
        or manifest.get("plan_hash") != embedded_plan_hash
        or not is_sha256(plan.get("config_hash"))
    ):
        raise ValueError("run manifest and full matrix plan bindings differ")
    git_state = _json(root / "git_state.json", "Git state")
    if git_state.get("dirty") is not False or git_state.get("commit") != plan.get("git_commit"):
        raise ValueError("formal candidate evaluation requires the plan's clean Git commit")
    experiment_freeze = _json(root / "model_freeze_manifest.json", "experiment model freeze")
    if (
        experiment_freeze.get("git_commit") != plan.get("git_commit")
        or experiment_freeze.get("config_hash") != plan.get("config_hash")
        or experiment_freeze.get("action_schema_hash") != plan.get("action_schema_hash")
    ):
        raise ValueError("experiment model freeze differs from the full matrix plan")

    record = registry.get(candidate_id)
    model_bindings = experiment_freeze.get("model_bindings")
    method_bindings = (
        model_bindings.get("method_binding_hashes")
        if isinstance(model_bindings, dict)
        else None
    )
    cql_binding = model_bindings.get("cql") if isinstance(model_bindings, dict) else None
    method_state_schemas = plan.get("method_state_schema_hashes")
    method_state_stats = plan.get("method_state_stats_hashes")
    if (
        not isinstance(method_bindings, dict)
        or method_bindings != plan.get("model_binding_hashes")
        or not isinstance(cql_binding, dict)
        or cql_binding.get("candidate_id") != candidate_id
        or not isinstance(method_state_schemas, dict)
        or not isinstance(method_state_stats, dict)
        or method_bindings.get(baseline_method)
        != registry.trusted_baseline_artifact_hash
        or plan.get("model_binding_hashes", {}).get(baseline_method)
        != registry.trusted_baseline_artifact_hash
        or plan.get("action_schema_hash") != record.action_schema_hash
        or method_state_schemas.get(candidate_method) != record.state_schema_hash
        or method_state_stats.get(candidate_method) != record.state_stats_hash
    ):
        raise ValueError("matrix plan is not bound to the registered candidate artifacts")
    authorization_by_transport: dict[str, CandidateEvaluationAuthorization] = {}
    for supplied_authorization in authorizations:
        authorization = (
            registry.load_candidate_evaluation_authorization(supplied_authorization)
            if isinstance(supplied_authorization, str)
            else supplied_authorization
        )
        if not isinstance(authorization, CandidateEvaluationAuthorization):
            raise TypeError("evaluation authorization must be typed or registry-owned")
        if authorization.candidate_id != candidate_id:
            raise ValueError("evaluation authorization belongs to another candidate")
        if authorization.transport in authorization_by_transport:
            raise ValueError("duplicate candidate evaluation transport authorization")
        registry.candidate_evaluation_model_directory(
            authorization,
            execution_scope=CANDIDATE_EVALUATION_SCOPE,
            domain_label=CANDIDATE_EVALUATION_DOMAIN,
            transport=authorization.transport,
        )
        authorization_by_transport[authorization.transport] = authorization
    if not authorization_by_transport:
        raise PermissionError("candidate evaluation has no explicit transport authorization")

    candidate_dir = (registry.root / record.model_dir).resolve()
    split = _json(candidate_dir / "split_manifest.json", "candidate split manifest")
    split_groups = validated_split_groups(split)
    if split.get("split_manifest_hash") != record.split_manifest_hash:
        raise ValueError("candidate split manifest differs from the registry")

    tasks_raw = plan.get("tasks")
    if not isinstance(tasks_raw, list) or not all(isinstance(task, dict) for task in tasks_raw):
        raise ValueError("full matrix plan tasks are malformed")
    tasks = {str(task["task_key"]): task for task in tasks_raw}
    if len(tasks) != len(tasks_raw):
        raise ValueError("full matrix plan contains duplicate task keys")
    transfer_rows = _csv(root / "per_transfer.csv", "per-transfer evidence")
    block_rows = _csv(root / "per_block.csv", "per-block evidence")
    selected = [
        row for row in transfer_rows if row.get("method") in {candidate_method, baseline_method}
    ]
    if not selected:
        raise ValueError("real run contains no candidate/baseline evaluation rows")
    sources = manifest.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("real-run manifest omits source file hashes")
    blocks_by_transfer: dict[str, list[dict[str, str]]] = {}
    for block in block_rows:
        blocks_by_transfer.setdefault(str(block.get("transfer_id", "")), []).append(block)

    candidate_by_condition: dict[str, EvaluationRow] = {}
    baseline_by_condition: dict[str, EvaluationRow] = {}
    used_transports: set[str] = set()
    for row in selected:
        task_key = str(row.get("task_key", ""))
        task = tasks.get(task_key)
        if task is None:
            raise ValueError("per-transfer row is not part of the frozen matrix plan")
        method = str(row.get("method"))
        if any(str(row.get(name, "")) != str(task.get(name, "")) for name in (
            "scenario_id", "condition_hash", "network_profile", "transport", "file_size_mib",
            "data_type", "repetition", "comparison_seed", "domain_label", "method",
            "git_commit", "config_hash", "model_binding_hash", "action_schema_hash",
            "state_schema_hash", "state_stats_hash",
        )):
            raise ValueError("per-transfer row differs from its planned condition or model binding")
        if (
            row.get("execution_scope") != CANDIDATE_EVALUATION_SCOPE
            or row.get("domain_label") != CANDIDATE_EVALUATION_DOMAIN
            or row.get("network_execution") != _NETWORK_EXECUTION
            or row.get("measurement_class") != _MEASUREMENT_CLASS
            or row.get("platform_class") != environment.get("platform_class")
            or row.get("environment_binding_hash")
            != environment.get("environment_binding_hash")
            or row.get("status") != "ok"
            or not _boolean(row.get("completed"), "completed")
            or _boolean(row.get("timed_out", False), "timed_out")
            or not _boolean(row.get("profile_exposure_complete"), "profile_exposure_complete")
            or not _boolean(row.get("hash_match"), "hash_match")
            or not _boolean(row.get("security_claim_eligible"), "security_claim_eligible")
            or _boolean(row.get("predictable_test_key"), "predictable_test_key")
            or row.get("key_mode") != "secure_random"
        ):
            raise ValueError("evaluation row is failed, incomplete, insecure, or outside held-out netem")
        source_hash = str(row.get("source_sha256", ""))
        if not is_sha256(source_hash) or row.get("destination_sha256") != source_hash:
            raise ValueError("evaluation source and destination hashes do not match")
        source_entry = sources.get(str(task["scenario_id"]))
        if not isinstance(source_entry, dict) or source_entry.get("sha256") != source_hash:
            raise ValueError("evaluation source hash differs from the run manifest")
        _, client, server = _verify_attempt(root, manifest, row)
        _verify_attempt_network_evidence(
            row,
            task,
            command_index=command_index,
            snapshot_index=snapshot_index,
            environment=environment,
            namespaces=namespaces,
            expected_offloads=topology.get("offloads"),
            tc_hash=tc_hash,
        )
        client_scenario = client.get("scenario")
        server_scenario = server.get("scenario")
        if (
            client.get("execution_scope") != CANDIDATE_EVALUATION_SCOPE
            or not isinstance(client_scenario, dict)
            or not isinstance(server_scenario, dict)
            or client_scenario.get("condition_hash") != task["condition_hash"]
            or server_scenario.get("condition_hash") != task["condition_hash"]
        ):
            raise ValueError("endpoint evidence differs from the planned execution scope or condition")
        client_result = client.get("result")
        server_result = server.get("result")
        if (
            not isinstance(client_result, dict)
            or not isinstance(server_result, dict)
            or client_result.get("completed") is not True
            or server_result.get("completed") is not True
            or any(
                result.get(name) != source_hash
                for result in (client_result, server_result)
                for name in ("source_sha256", "destination_sha256")
            )
        ):
            raise ValueError("client/server endpoint hashes or completion evidence differ")
        transport = str(task["transport"])
        _security_evidence(client.get("security_evidence"), transport=transport, role="client")
        _security_evidence(server.get("security_evidence"), transport=transport, role="server")
        transfer_id = str(row.get("transfer_id", ""))
        blocks = blocks_by_transfer.get(transfer_id, [])
        expected_blocks = _integer(row.get("blocks"), "blocks")
        if len(blocks) != expected_blocks or expected_blocks < 1:
            raise ValueError("per-block evidence does not cover the complete transfer")
        if any(
            not _boolean(block.get("receipt_accepted"), "receipt_accepted")
            or str(block.get("scenario_id")) != str(task["scenario_id"])
            or str(block.get("condition_hash")) != str(task["condition_hash"])
            or _integer(block.get("reward_action_id"), "reward_action_id")
            != _integer(block.get("executed_action_id"), "executed_action_id")
            for block in blocks
        ):
            raise ValueError("per-block receipts, condition bindings, or reward actions are invalid")

        condition_hash = str(task["condition_hash"])
        evaluation_row = _evaluation_row(row, task=task, client=client)
        target = candidate_by_condition if method == candidate_method else baseline_by_condition
        if condition_hash in target:
            raise ValueError("evaluation contains duplicate effective rows for one condition")
        if method == candidate_method:
            authorization = authorization_by_transport.get(transport)
            if authorization is None:
                raise PermissionError("candidate transport was not explicitly authorized")
            if (
                row.get("candidate_id") != candidate_id
                or row.get("candidate_model_hash") != record.candidate_model_hash
                or row.get("policy_version") != f"cql:{record.candidate_model_hash}"
                or row.get("reward_schema_hash") != record.reward_schema_hash
                or row.get(AUTHORIZATION_COLUMN) != authorization.authorization_hash
                or client.get(AUTHORIZATION_COLUMN) != authorization.authorization_hash
            ):
                raise ValueError("candidate row is not bound to the registry model and evaluation authorization")
            used_transports.add(transport)
        elif any(str(row.get(name, "")) for name in (
            "candidate_id", "candidate_model_hash", AUTHORIZATION_COLUMN
        )):
            raise ValueError("baseline row carries candidate-only identity")
        target[condition_hash] = evaluation_row

    if candidate_by_condition.keys() != baseline_by_condition.keys():
        raise ValueError("candidate and baseline do not cover identical held-out conditions")
    if used_transports != set(authorization_by_transport):
        raise ValueError("an evaluation authorization was not represented in candidate evidence")
    bundle = EvaluationBundle(
        candidate_id=candidate_id,
        candidate_model_hash=record.candidate_model_hash,
        candidate_split_manifest_hash=record.split_manifest_hash,
        baseline_artifact_hash=str(registry.trusted_baseline_artifact_hash),
        evaluator_manifest_hash=evaluator_manifest_hash(),
        config_manifest_hash=str(plan["config_hash"]),
        code_manifest_hash=sha256_file(root / "git_state.json"),
        run_manifest_hash=run_manifest_hash,
        candidate_rows=tuple(candidate_by_condition.values()),
        baseline_rows=tuple(baseline_by_condition.values()),
    )
    bundle.assert_independent_holdout(split_groups)
    return bundle


def build_evaluation_bundle_from_runs(
    registry: CandidateRegistry,
    runs: Sequence[
        tuple[str | Path, CandidateEvaluationAuthorization | str]
    ],
    *,
    candidate_id: str,
    candidate_method: str = "OfflineQ",
    baseline_method: str = "FCST",
) -> EvaluationBundle:
    """Combine independently authorized transport runs into one gate bundle.

    A candidate-evaluation capability is intentionally scoped to one transport.
    TLS and QUIC are therefore executed in separate immutable roots. Each child
    root first passes the complete single-run verifier above; only bundles with
    identical candidate, code, config, split, evaluator and pinned-baseline
    bindings can be combined.
    """

    if not runs:
        raise ValueError("multi-run evaluation requires at least one run")
    child_bundles = [
        build_evaluation_bundle(
            registry,
            artifact_root,
            candidate_id=candidate_id,
            authorizations=(authorization,),
            candidate_method=candidate_method,
            baseline_method=baseline_method,
        )
        for artifact_root, authorization in runs
    ]
    first = child_bundles[0]
    common_fields = (
        "candidate_id",
        "candidate_model_hash",
        "candidate_split_manifest_hash",
        "baseline_artifact_hash",
        "evaluator_manifest_hash",
        "config_manifest_hash",
        "code_manifest_hash",
    )
    for child in child_bundles[1:]:
        if any(getattr(child, name) != getattr(first, name) for name in common_fields):
            raise ValueError(
                "candidate evaluation runs do not share candidate/code/config/split/baseline bindings"
            )
    seen_pairs: set[tuple[str, str]] = set()
    candidate_rows: list[EvaluationRow] = []
    baseline_rows: list[EvaluationRow] = []
    for child in child_bundles:
        child_pairs = {row.pair_key for row in child.candidate_rows}
        overlap = seen_pairs & child_pairs
        if overlap:
            raise ValueError(
                "candidate evaluation runs contain duplicate sample/condition pairs"
            )
        seen_pairs.update(child_pairs)
        candidate_rows.extend(child.candidate_rows)
        baseline_rows.extend(child.baseline_rows)
    combined = EvaluationBundle(
        candidate_id=first.candidate_id,
        candidate_model_hash=first.candidate_model_hash,
        candidate_split_manifest_hash=first.candidate_split_manifest_hash,
        baseline_artifact_hash=first.baseline_artifact_hash,
        evaluator_manifest_hash=first.evaluator_manifest_hash,
        config_manifest_hash=first.config_manifest_hash,
        code_manifest_hash=first.code_manifest_hash,
        run_manifest_hash=domain_hash(
            "sacf-evaluation-multi-run-v1",
            {
                "child_run_manifest_hashes": sorted(
                    child.run_manifest_hash for child in child_bundles
                )
            },
        ),
        candidate_rows=tuple(candidate_rows),
        baseline_rows=tuple(baseline_rows),
    )
    record = registry.get(candidate_id)
    candidate_dir = (registry.root / record.model_dir).resolve()
    split = _json(candidate_dir / "split_manifest.json", "candidate split manifest")
    split_groups = validated_split_groups(split)
    if split.get("split_manifest_hash") != record.split_manifest_hash:
        raise ValueError("candidate split manifest differs from the registry")
    combined.assert_independent_holdout(split_groups)
    return combined


def write_evaluation_bundle(path: str | Path, bundle: EvaluationBundle) -> None:
    """Publish canonical evidence without exposing a partially written bundle."""

    if not isinstance(bundle, EvaluationBundle):
        raise TypeError("only a validated EvaluationBundle may be written")
    # atomic_write_json uses the same sorted JSON values; the registry later
    # canonicalizes bytes, so callers should import the returned object or load
    # and canonicalize it rather than treating pretty JSON bytes as its hash.
    atomic_write_json(path, bundle.to_dict())
