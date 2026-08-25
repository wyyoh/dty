from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest
import yaml

from sacf_rl.experiments.matrix_artifacts import atomic_write_json, git_state
from sacf_rl.experiments.netem import LinuxNetemTopology, NetemCapability
from sacf_rl.rl.network import NetworkConditions
from scripts import validate_wsl2_netem_profiles as validator


PROJECT_ROOT = "/project"
SCRIPT = f"{PROJECT_ROOT}/scripts/validate_wsl2_netem_profiles.py"
CONFIG = f"{PROJECT_ROOT}/sacf_rl/configs/network_profiles.yaml"
OUTPUT = f"{PROJECT_ROOT}/artifacts/netem_validation/formal"
TC = "/usr/sbin/tc"
IP = "/usr/bin/ip"
PING = "/usr/bin/ping"
SYSCTL = "/usr/sbin/sysctl"
ETHTOOL = "/usr/sbin/ethtool"


def _tool_paths() -> dict[str, str]:
    return {
        "ip": IP,
        "tc": TC,
        "ping": PING,
        "sysctl": SYSCTL,
        "ethtool": ETHTOOL,
    }


def _network_toolchain(tc: dict[str, object]) -> dict[str, object]:
    flags = {
        "ip": ["-V"],
        "tc": ["-V"],
        "ping": ["-V"],
        "sysctl": ["--version"],
        "ethtool": ["--version"],
    }
    tools: dict[str, dict[str, object]] = {}
    for index, (name, path) in enumerate(_tool_paths().items(), start=1):
        tools[name] = {
            "absolute_path": path,
            "version_argv": [path, *flags[name]],
            "version": (
                str(tc["version"])
                if name == "tc"
                else f"{name} fixture version"
            ),
            "version_returncode": 0,
            "bytes": int(tc["bytes"]) if name == "tc" else index,
            "sha256": str(tc["sha256"]) if name == "tc" else f"{index + 1:x}" * 64,
        }
    return {
        "hash_domain": validator.NETWORK_TOOLCHAIN_HASH_DOMAIN,
        "hash": validator.domain_hash(validator.NETWORK_TOOLCHAIN_HASH_DOMAIN, tools),
        "tools": tools,
    }


def _ignore_policy() -> dict[str, object]:
    return {
        "schema_version": validator.GIT_IGNORE_POLICY_SCHEMA_VERSION,
        "repository_info_exclude": {
            "absolute_path": f"{PROJECT_ROOT}/.git/info/exclude",
            "exists": True,
            "bytes": 17,
            "sha256": "e" * 64,
        },
        "effective_global_excludes": {
            "selection": "xdg_default",
            "scope": None,
            "origin": None,
            "absolute_path": "/home/test/.config/git/ignore",
            "exists": False,
            "bytes": None,
            "sha256": None,
        },
    }


def _invocation(profiles: list[str] | None = None) -> dict[str, object]:
    profiles = list(validator.REQUIRED_PROFILES) if profiles is None else list(profiles)
    exact = [
        SCRIPT,
        "--profiles-config",
        CONFIG,
        "--output",
        OUTPUT,
        "--profiles",
        *profiles,
        "--seed",
        "20260729",
        "--probe-count",
        "20",
        "--hold-full-duration",
    ]
    return {
        "cwd": PROJECT_ROOT,
        "python_executable": "/usr/bin/python3",
        "python_executable_resolved": "/usr/bin/python3.12",
        "python_executable_resolved_binding": {"bytes": 1, "sha256": "0" * 64},
        "python_version": "3.12.3",
        "python_prefix": "/usr",
        "python_base_prefix": "/usr",
        "process_argv_exact": ["/usr/bin/python3", *exact],
        "process_argv_source": "/proc/self/cmdline",
        "argv_semantics": {
            "application_argv": "Python sys.argv including validator script and arguments",
            "process_argv": "NUL-separated OS process argv when /proc/self/cmdline is available",
            "outer_shell_or_sudo_captured": False,
        },
        "argv_exact": exact,
        "argv_normalized": exact,
        "arguments": {
            "profiles_config": CONFIG,
            "output": OUTPUT,
            "profiles": profiles,
            "seed": 20260729,
            "probe_count": 20,
            "hold_full_duration": True,
        },
    }


def _manual_condition_commands(
    *, prefix: str, conditions: dict[str, float], random_seed: int
) -> list[list[str]]:
    directional = LinuxNetemTopology.directional_seeds(random_seed)
    common = [
        "root",
        "netem",
        "limit",
        "20000",
        "rate",
        f"{conditions['bandwidth_mbps']:.6f}mbit",
        "delay",
        f"{conditions['delay_ms']:.3f}ms",
        f"{conditions['jitter_ms']:.3f}ms",
        "loss",
        "random",
        f"{conditions['loss_rate'] * 100:.6f}%",
        "25%",
        "reorder",
        f"{conditions['reorder_rate'] * 100:.6f}%",
        "duplicate",
        f"{conditions['duplicate_rate'] * 100:.6f}%",
    ]
    return [
        [
            IP,
            "netns",
            "exec",
            f"{prefix}r",
            TC,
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


def _offload_raw(state: str) -> str:
    return (
        f"tcp-segmentation-offload: {state}\n"
        f"generic-segmentation-offload: {state}\n"
        f"generic-receive-offload: {state}\n"
    )


def _segment_fixture() -> tuple[
    dict[str, object], dict[str, object], dict[str, object], dict[str, object]
]:
    profile = "stable_good"
    prefix = "nv00"
    root_seed = 20260729
    expected_seed = validator._segment_seed(root_seed, profile, 0)
    directional = LinuxNetemTopology.directional_seeds(expected_seed)
    conditions = {
        "bandwidth_mbps": 50.0,
        "delay_ms": 15.0,
        "loss_rate": 0.001,
        "jitter_ms": 2.0,
        "reorder_rate": 0.0,
        "duplicate_rate": 0.0,
    }
    expected: dict[str, object] = {
        "index": 0,
        "start_s": 0.0,
        "end_s": 1.0,
        "duration_s": 1.0,
        **conditions,
    }
    qdisc_rows: dict[str, dict[str, object]] = {}
    for direction, interface in (
        ("server_to_client", f"{prefix}rc"),
        ("client_to_server", f"{prefix}rs"),
    ):
        seed = directional[direction]
        raw = (
            "qdisc netem 8002: root refcnt 2 limit 20000 "
            "delay 15ms 2ms loss 0.1% 25% rate 50Mbit "
            f"seed {seed}\n"
        )
        qdisc_rows[direction] = {
            "interface": interface,
            "expected_seed": seed,
            "observed_seed": seed,
            "matched": True,
            "raw": raw,
        }
    before_raw = _offload_raw("on")
    after_raw = _offload_raw("off")
    offloads = {
        label: {
            "namespace": namespace,
            "interface": interface,
            "before": {"tso": "on", "gso": "on", "gro": "on"},
            "after": {"tso": "off", "gso": "off", "gro": "off"},
            "before_raw": before_raw,
            "after_raw": after_raw,
        }
        for label, (namespace, interface) in {
            "client_endpoint": (f"{prefix}c", f"{prefix}c0"),
            "router_to_client": (f"{prefix}r", f"{prefix}rc"),
            "server_endpoint": (f"{prefix}s", f"{prefix}s0"),
            "router_to_server": (f"{prefix}r", f"{prefix}rs"),
        }.items()
    }
    seed_capability = {"fixture": "seed-capability"}
    loss_semantics = LinuxNetemTopology.loss_semantics()
    ping = (
        "20 packets transmitted, 20 received, 0% packet loss, time 1900ms\n"
        "rtt min/avg/max/mdev = 1.000/2.000/3.000/0.100 ms\n"
    )
    profile_started_ns = 1_000_000_000
    applied_ns = 1_200_000_000
    completed_ns = 2_200_000_000
    record: dict[str, object] = {
        "profile": profile,
        "segment": 0,
        "started_utc": "2026-08-22T00:00:00Z",
        "elapsed_s": (applied_ns - profile_started_ns) / 1_000_000_000,
        "transition_started_monotonic_ns": 1_100_000_000,
        "applied_monotonic_ns": applied_ns,
        "hold_completed_monotonic_ns": completed_ns,
        "held_duration_s": 1.0,
        "hold_complete": True,
        "configured_start_s": 0.0,
        "configured_end_s": 1.0,
        "configured_duration_s": 1.0,
        "netem_seed": expected_seed,
        "conditions": conditions,
        "commands": _manual_condition_commands(
            prefix=prefix, conditions=conditions, random_seed=expected_seed
        ),
        "condition_attestation": {
            "qdisc": "\n".join(
                str(qdisc_rows[direction]["raw"])
                for direction in ("server_to_client", "client_to_server")
            ),
            "offloads": offloads,
            "condition": {
                "conditions": conditions,
                "base_seed": expected_seed,
                "directional_seeds": directional,
                **loss_semantics,
            },
            "loss_semantics": loss_semantics,
            "seed_capability": seed_capability,
            "qdisc_seed_attestation": qdisc_rows,
        },
        "ping_command": [
            IP,
            "netns",
            "exec",
            f"{prefix}c",
            PING,
            "-c",
            "20",
            "-i",
            "0.1",
            LinuxNetemTopology.server_ip,
        ],
        "ping_returncode": 0,
        "ping": ping,
        "ping_summary": validator._ping_summary(ping),
    }
    tc = {"absolute_path": TC}
    context = {
        "profile": profile,
        "index": 0,
        "hold_full_duration": True,
        "previous_completed_ns": None,
        "seed_capability": seed_capability,
        "root_seed": root_seed,
        "topology_prefix": prefix,
        "tc": tc,
        "tool_paths": _tool_paths(),
        "probe_count": 20,
        "profile_started_ns": profile_started_ns,
    }
    return record, expected, tc, context


def _validate_segment(record: dict[str, object], expected: dict[str, object]) -> int:
    _, _, _, context = _segment_fixture()
    return validator._validate_segment_record(record, expected, **context)


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        + "\n"
    ).encode("utf-8")


def _binding(data: bytes) -> dict[str, object]:
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _git_repo(tmp_path: Path) -> tuple[Path, dict[str, object]]:
    root = tmp_path / "scoped git fixture"
    root.mkdir()

    def run(*arguments: str) -> None:
        subprocess.run(
            ["git", "-C", str(root), *arguments],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        )

    run("init", "-q")
    run("config", "user.email", "validator-test@example.invalid")
    run("config", "user.name", "Validator Test")
    (root / "tracked.txt").write_text("baseline\n", encoding="utf-8")
    run("add", "--", "tracked.txt")
    run("commit", "-q", "-m", "fixture")
    recorded = git_state(root)
    assert recorded["dirty"] is False
    return root, recorded


def _seed_capability(prefix: str, tc: dict[str, object]) -> dict[str, object]:
    tc_path = str(tc["absolute_path"])
    router = f"{prefix}r"
    interface = f"{prefix}rc"
    return {
        "tc_binary": tc_path,
        "tc_binary_version": tc["version"],
        "tc_binary_version_returncode": tc["version_returncode"],
        "tc_binary_version_stdout": str(tc["version"]),
        "tc_binary_version_stderr": "",
        "tc_binary_sha256": tc["sha256"],
        "tc_binary_sha256_error": None,
        "tc_binary_override_environment": tc_path,
        "kernel_release": tc["kernel_release"],
        "userspace_help_command": [
            IP,
            "netns",
            "exec",
            router,
            tc_path,
            "qdisc",
            "add",
            "dev",
            interface,
            "root",
            "netem",
            "help",
        ],
        "userspace_help_returncode": 0,
        "userspace_help_stdout": "seed SEED",
        "userspace_help_stderr": "",
        "userspace_seed_syntax_supported": True,
        "probe_command": [
            IP,
            "netns",
            "exec",
            router,
            tc_path,
            "qdisc",
            "replace",
            "dev",
            interface,
            "root",
            "netem",
            "loss",
            "random",
            "0.000000%",
            "0%",
            "seed",
            "1",
        ],
        "returncode": 0,
        "stdout": "",
        "stderr": "",
        "cleanup_returncode": 0,
        "cleanup_stdout": "",
        "cleanup_stderr": "",
        "seed_syntax_supported": True,
        "kernel_seed_support_tested": True,
        "kernel_seed_support": True,
    }


def _reseal_child(bundle: dict[str, object]) -> None:
    profile = str(bundle["profile"])
    contents = bundle["contents"]
    payload = bundle["payload"]
    registration = bundle["registration"]
    assert isinstance(contents, dict)
    assert isinstance(payload, dict)
    assert isinstance(registration, dict)
    child_prefix = f"{profile}/"
    manifest_relative = f"{profile}/{validator.ROOT_MANIFEST_NAME}"
    internal = {
        relative.removeprefix(child_prefix): _binding(data)
        for relative, data in contents.items()
        if relative.startswith(child_prefix) and relative != manifest_relative
    }
    payload["files"] = dict(sorted(internal.items()))
    manifest_data = _json_bytes(payload)
    contents[manifest_relative] = manifest_data
    snapshot_files = {
        relative: _binding(data) for relative, data in sorted(contents.items())
    }
    bundle["snapshot_files"] = snapshot_files
    registration.update(
        {
            "profile": profile,
            "path": manifest_relative,
            "bytes": len(manifest_data),
            "raw_sha256": hashlib.sha256(manifest_data).hexdigest(),
            "canonical_sha256": validator._canonical_sha256(payload),
        }
    )


def _child_bundle() -> dict[str, object]:
    record, expected_segment, _, _ = _segment_fixture()
    profile = "stable_good"
    prefix = "nv00"
    tc: dict[str, object] = {
        "absolute_path": TC,
        "version_argv": [TC, "-V"],
        "version": "tc utility, iproute2 fixture",
        "version_returncode": 0,
        "bytes": 1,
        "sha256": "1" * 64,
        "kernel_release": "fixture-wsl2",
        "platform_system": "Linux",
    }
    network_toolchain = _network_toolchain(tc)
    seed_capability = _seed_capability(prefix, tc)
    attestation = record["condition_attestation"]
    assert isinstance(attestation, dict)
    attestation["seed_capability"] = seed_capability
    expected_profile = {
        "schema_version": 1,
        "profile": profile,
        "segments": [expected_segment],
    }
    cleanup = {
        "attempts": [
            *(
                {"kind": "root_veth", "name": name, "returncode": 1, "stderr": "absent"}
                for name in reversed(["nv00c0", "nv00rc", "nv00s0", "nv00rs"])
            ),
            *(
                {"kind": "namespace", "name": name, "returncode": 0, "stderr": ""}
                for name in reversed(["nv00c", "nv00r", "nv00s"])
            ),
        ],
        "owned_namespaces": ["nv00c", "nv00r", "nv00s"],
        "owned_veths": ["nv00c0", "nv00rc", "nv00s0", "nv00rs"],
        "remaining_owned_namespaces": [],
        "remaining_root_veths": [],
        "verified": True,
    }
    qdisc = str(attestation["qdisc"])
    contents: dict[str, bytes] = {
        f"{profile}/requested_profile.yaml": yaml.safe_dump(
            expected_profile, sort_keys=False
        ).encode("utf-8"),
        f"{profile}/qdisc_before.txt": _json_bytes(
            {
                "schema_version": 1,
                "kind": "pre_apply_qdisc",
                "available": True,
                "error": None,
                "queries": [
                    {
                        "direction": direction,
                        "namespace": f"{prefix}r",
                        "interface": interface,
                        "command": [
                            IP, "netns", "exec", f"{prefix}r", TC,
                            "-s", "qdisc", "show", "dev", interface,
                        ],
                        "returncode": 0,
                        "stdout": "qdisc noqueue 0: root refcnt 2\n",
                        "stderr": "",
                    }
                    for direction, interface in (
                        ("server_to_client", f"{prefix}rc"),
                        ("client_to_server", f"{prefix}rs"),
                    )
                ],
            }
        ),
        f"{profile}/qdisc_during.txt": (
            f"profile={profile} segment=0 seed={record['netem_seed']}\n{qdisc}"
        ).encode("utf-8"),
        f"{profile}/qdisc_after.txt": _json_bytes(
            {
                "schema_version": 1,
                "kind": "post_cleanup_namespace_inventory",
                "command": [IP, "netns", "list"],
                "returncode": 0,
                "stdout": "",
                "stderr": "",
            }
        ),
        f"{profile}/probe.jsonl": (
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        ).encode("utf-8"),
        f"{profile}/cleanup.txt": _json_bytes(cleanup),
        f"{profile}/segment-00.json": _json_bytes(record),
    }
    payload: dict[str, object] = {
        "schema_version": 2,
        "profile": profile,
        "topology_prefix": prefix,
        "status": "PASS",
        "error": None,
        "segments_expected": 1,
        "segments_validated": 1,
        "hold_full_duration": True,
        "full_duration_verified": True,
        "configured_duration_s_total": 1.0,
        "held_duration_s_total": 1.0,
        "profile_started_monotonic_ns": 1_000_000_000,
        "profile_completed_monotonic_ns": 2_300_000_000,
        "elapsed_s": 1.3,
        "cleanup_verified": True,
        "seed_capability_hash_domain": validator.SEED_CAPABILITY_HASH_DOMAIN,
        "seed_capability_hash": validator.domain_hash(
            validator.SEED_CAPABILITY_HASH_DOMAIN, seed_capability
        ),
        "seed_capability": seed_capability,
        "files": {},
    }
    bundle: dict[str, object] = {
        "profile": profile,
        "payload": payload,
        "registration": {},
        "expected_profile": expected_profile,
        "contents": contents,
        "snapshot_files": {},
        "tc": tc,
        "network_toolchain": network_toolchain,
    }
    _reseal_child(bundle)
    return bundle


def _verify_child(bundle: dict[str, object], root: Path) -> dict[str, object]:
    registration = bundle["registration"]
    expected_profile = bundle["expected_profile"]
    snapshot_files = bundle["snapshot_files"]
    contents = bundle["contents"]
    tc = bundle["tc"]
    network_toolchain = bundle["network_toolchain"]
    assert isinstance(registration, dict)
    assert isinstance(expected_profile, dict)
    assert isinstance(snapshot_files, dict)
    assert isinstance(contents, dict)
    assert isinstance(tc, dict)
    assert isinstance(network_toolchain, dict)
    return validator._verify_child_manifest(
        root,
        registration,
        expected_profile,
        snapshot_files=snapshot_files,
        snapshot_contents=contents,
        hold_full_duration=True,
        tc=tc,
        network_toolchain=network_toolchain,
        root_seed=20260729,
        topology_prefix="nv00",
        probe_count=20,
    )


def _write_root_fixture(root: Path) -> dict[str, object]:
    bundle = _child_bundle()
    contents = bundle["contents"]
    payload = bundle["payload"]
    registration = bundle["registration"]
    expected_profile = bundle["expected_profile"]
    assert isinstance(contents, dict)
    assert isinstance(payload, dict)
    assert isinstance(registration, dict)
    assert isinstance(expected_profile, dict)
    for relative, data in contents.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    summary = {
        "schema_version": 2,
        "created_utc": "2026-08-22T00:00:01Z",
        "measurement_class": "capability_validation_only",
        "performance_results_created": False,
        "platform_class": "WSL2",
        "network_execution": "linux_netns_veth_tc_netem",
        "seed": 20260729,
        "profiles": [payload],
    }
    atomic_write_json(root / "summary.json", summary)
    invocation = _invocation(["stable_good"])
    plan = {
        "schema_version": 1,
        "profile_order": ["stable_good"],
        "profile_count": 1,
        "segment_count": 1,
        "profiles": [expected_profile],
    }
    source_files = {
        relative: {"bytes": 1, "sha256": hashlib.sha256(relative.encode()).hexdigest()}
        for relative in validator.SOURCE_RELATIVE_PATHS
    }
    source_set = {
        "hash_domain": validator.SOURCE_SET_HASH_DOMAIN,
        "hash": validator.domain_hash(validator.SOURCE_SET_HASH_DOMAIN, source_files),
        "files": source_files,
    }
    tc = dict(bundle["tc"])
    network_toolchain = bundle["network_toolchain"]
    assert isinstance(network_toolchain, dict)
    reasons = validator._formal_gate_reasons(
        plan,
        [payload],
        hold_full_duration=True,
        seed=20260729,
        probe_count=20,
    )
    manifest: dict[str, object] = {
        "schema_version": validator.ROOT_MANIFEST_SCHEMA_VERSION,
        "created_utc": "2026-08-22T00:00:02Z",
        "manifest_hash_domain": validator.ROOT_MANIFEST_HASH_DOMAIN,
        "measurement_class": "capability_validation_only",
        "performance_results_created": False,
        "platform_class": "WSL2",
        "network_execution": "linux_netns_veth_tc_netem",
        "project_root": PROJECT_ROOT,
        "output_root": OUTPUT,
        "git_state": {
            "commit": "a" * 40,
            "branch": "main",
            "dirty": False,
            "porcelain": [],
        },
        "git_ignore_policy": _ignore_policy(),
        "invocation": invocation,
        "profiles_config": {
            "path": "sacf_rl/configs/network_profiles.yaml",
            "absolute_path": CONFIG,
            "bytes": 1,
            "sha256": "2" * 64,
        },
        "resolved_plan_hash_domain": validator.RESOLVED_PLAN_HASH_DOMAIN,
        "resolved_plan_hash": validator.domain_hash(validator.RESOLVED_PLAN_HASH_DOMAIN, plan),
        "resolved_plan": plan,
        "source_set": source_set,
        "tc": tc,
        "network_toolchain": network_toolchain,
        "children": [registration],
        "files": validator._inventory_tree(root),
        "formal_gate_eligible": not reasons,
        "formal_gate_reasons": reasons,
    }
    manifest["manifest_hash"] = validator.domain_hash(
        validator.ROOT_MANIFEST_HASH_DOMAIN, manifest
    )
    atomic_write_json(root / validator.ROOT_MANIFEST_NAME, manifest)
    return manifest


def _reseal_root(root: Path, manifest: dict[str, object]) -> None:
    manifest["files"] = validator._inventory_tree(
        root, exclude=frozenset({validator.ROOT_MANIFEST_NAME})
    )
    manifest.pop("manifest_hash", None)
    manifest["manifest_hash"] = validator.domain_hash(
        validator.ROOT_MANIFEST_HASH_DOMAIN, manifest
    )
    atomic_write_json(root / validator.ROOT_MANIFEST_NAME, manifest)


def test_expected_commands_are_real_and_match_runtime_contract() -> None:
    record, _, _, context = _segment_fixture()
    conditions = record["conditions"]
    assert isinstance(conditions, dict)
    actual = validator._expected_condition_commands(
        prefix=str(context["topology_prefix"]),
        conditions=conditions,
        random_seed=int(record["netem_seed"]),
        tc_path=TC,
        ip_path=IP,
    )
    assert isinstance(actual, list)
    assert actual == record["commands"]


def test_real_topology_absolute_condition_commands_match_validator_helper() -> None:
    record, _, _, context = _segment_fixture()
    conditions = record["conditions"]
    assert isinstance(conditions, dict)
    topology = LinuxNetemTopology(str(context["topology_prefix"]), apply=False)
    topology.capability = NetemCapability(
        supported=True,
        is_linux=True,
        is_root=True,
        ip_path=IP,
        tc_path=TC,
        reason="",
        ping_path=PING,
        sysctl_path=SYSCTL,
        ethtool_path=ETHTOOL,
    )
    runtime = [
        list(command)
        for command in topology.condition_commands(
            NetworkConditions(**conditions), random_seed=int(record["netem_seed"])
        )
    ]
    expected = validator._expected_condition_commands(
        prefix=topology.prefix,
        conditions=conditions,
        random_seed=int(record["netem_seed"]),
        tc_path=TC,
        ip_path=IP,
    )
    assert runtime == expected


def test_absolute_seed_capability_matches_validator_contract() -> None:
    bundle = _child_bundle()
    tc = bundle["tc"]
    payload = bundle["payload"]
    assert isinstance(tc, dict)
    assert isinstance(payload, dict)
    evidence = payload["seed_capability"]
    assert isinstance(evidence, dict)
    validator._validate_seed_capability(
        evidence,
        tc,
        topology_prefix="nv00",
        ip_path=IP,
    )


def test_resigned_segment_command_with_alternate_ip_path_is_rejected() -> None:
    record, expected, _, _ = _segment_fixture()
    _validate_segment(record, expected)
    commands = record["commands"]
    assert isinstance(commands, list) and isinstance(commands[0], list)
    commands[0][0] = "/opt/unbound/ip"
    with pytest.raises(RuntimeError, match="command argv"):
        _validate_segment(record, expected)


def test_resigned_seed_capability_with_alternate_ip_path_is_rejected() -> None:
    bundle = _child_bundle()
    tc = bundle["tc"]
    payload = bundle["payload"]
    assert isinstance(tc, dict)
    assert isinstance(payload, dict)
    evidence = copy.deepcopy(payload["seed_capability"])
    assert isinstance(evidence, dict)
    help_command = evidence["userspace_help_command"]
    probe_command = evidence["probe_command"]
    assert isinstance(help_command, list) and isinstance(probe_command, list)
    help_command[0] = "/opt/unbound/ip"
    probe_command[0] = "/opt/unbound/ip"
    with pytest.raises(RuntimeError, match="commands differ"):
        validator._validate_seed_capability(
            evidence,
            tc,
            topology_prefix="nv00",
            ip_path=IP,
        )


def test_valid_segment_fixture_passes_before_tamper_checks() -> None:
    record, expected, _, _ = _segment_fixture()
    assert _validate_segment(record, expected) == record["hold_completed_monotonic_ns"]


@pytest.mark.parametrize(
    ("old", "new"),
    (("rate 50Mbit", "rate 49Mbit"), ("loss 0.1%", "loss 0.2%")),
)
def test_resigned_qdisc_raw_condition_tamper_is_rejected(old: str, new: str) -> None:
    record, expected, _, _ = _segment_fixture()
    _validate_segment(record, expected)
    tampered = copy.deepcopy(record)
    attestation = tampered["condition_attestation"]
    assert isinstance(attestation, dict)
    rows = attestation["qdisc_seed_attestation"]
    assert isinstance(rows, dict)
    first = rows["server_to_client"]
    assert isinstance(first, dict) and isinstance(first["raw"], str)
    first["raw"] = first["raw"].replace(old, new)
    attestation["qdisc"] = "\n".join(
        str(rows[direction]["raw"])
        for direction in ("server_to_client", "client_to_server")
    )
    with pytest.raises(RuntimeError, match="raw qdisc"):
        _validate_segment(tampered, expected)


def test_resigned_offload_raw_tamper_is_rejected() -> None:
    record, expected, _, _ = _segment_fixture()
    _validate_segment(record, expected)
    tampered = copy.deepcopy(record)
    attestation = tampered["condition_attestation"]
    assert isinstance(attestation, dict)
    offloads = attestation["offloads"]
    assert isinstance(offloads, dict)
    endpoint = offloads["client_endpoint"]
    assert isinstance(endpoint, dict)
    endpoint["after_raw"] = str(endpoint["after_raw"]).replace(
        "generic-segmentation-offload: off",
        "generic-segmentation-offload: on",
    )
    with pytest.raises(RuntimeError, match="structured offloads differ"):
        _validate_segment(tampered, expected)


def test_offload_structured_and_raw_tamper_is_rejected() -> None:
    record, expected, _, _ = _segment_fixture()
    _validate_segment(record, expected)
    tampered = copy.deepcopy(record)
    attestation = tampered["condition_attestation"]
    assert isinstance(attestation, dict)
    offloads = attestation["offloads"]
    assert isinstance(offloads, dict)
    endpoint = offloads["client_endpoint"]
    assert isinstance(endpoint, dict)
    endpoint["after"] = {"tso": "off", "gso": "on", "gro": "off"}
    endpoint["after_raw"] = str(endpoint["after_raw"]).replace(
        "generic-segmentation-offload: off",
        "generic-segmentation-offload: on",
    )
    with pytest.raises(RuntimeError, match="offloads are not disabled"):
        _validate_segment(tampered, expected)


def test_valid_child_fixture_passes_before_cleanup_and_closure_tampering(
    tmp_path: Path,
) -> None:
    bundle = _child_bundle()
    assert _verify_child(bundle, tmp_path) == bundle["payload"]


def test_setup_failure_child_remains_self_verifying(tmp_path: Path) -> None:
    bundle = _child_bundle()
    contents = bundle["contents"]
    payload = bundle["payload"]
    assert isinstance(contents, dict)
    assert isinstance(payload, dict)
    del contents["stable_good/segment-00.json"]
    contents["stable_good/qdisc_before.txt"] = _json_bytes(
        {
            "schema_version": 1,
            "kind": "pre_apply_qdisc",
            "available": False,
            "error": "topology setup failed before the pre-apply qdisc snapshot",
            "queries": [],
        }
    )
    contents["stable_good/qdisc_during.txt"] = b""
    contents["stable_good/probe.jsonl"] = b""
    contents["stable_good/cleanup.txt"] = _json_bytes(
        {
            "attempts": [],
            "owned_namespaces": [],
            "owned_veths": [],
            "remaining_owned_namespaces": [],
            "remaining_root_veths": [],
            "verified": True,
        }
    )
    payload.update(
        {
            "status": "FAIL",
            "error": "CalledProcessError: synthetic first-create failure",
            "segments_validated": 0,
            "full_duration_verified": False,
            "held_duration_s_total": 0.0,
            "cleanup_verified": True,
            "seed_capability": {},
            "seed_capability_hash": validator.domain_hash(
                validator.SEED_CAPABILITY_HASH_DOMAIN, {}
            ),
        }
    )
    _reseal_child(bundle)
    verified = _verify_child(bundle, tmp_path)
    assert verified["status"] == "FAIL"
    assert verified["cleanup_verified"] is True


def test_resigned_cleanup_residue_tamper_is_rejected(tmp_path: Path) -> None:
    bundle = _child_bundle()
    _verify_child(bundle, tmp_path)
    contents = bundle["contents"]
    assert isinstance(contents, dict)
    cleanup_path = "stable_good/cleanup.txt"
    cleanup = json.loads(contents[cleanup_path])
    cleanup["remaining_owned_namespaces"] = ["nv00c"]
    contents[cleanup_path] = _json_bytes(cleanup)
    _reseal_child(bundle)
    with pytest.raises(RuntimeError, match="cleanup conclusion"):
        _verify_child(bundle, tmp_path)


def test_resigned_post_cleanup_inventory_tamper_is_rejected(tmp_path: Path) -> None:
    bundle = _child_bundle()
    _verify_child(bundle, tmp_path)
    contents = bundle["contents"]
    assert isinstance(contents, dict)
    after = json.loads(contents["stable_good/qdisc_after.txt"])
    after["stdout"] = "nv00r retained\n"
    contents["stable_good/qdisc_after.txt"] = _json_bytes(after)
    _reseal_child(bundle)
    with pytest.raises(RuntimeError, match="retains owned resources"):
        _verify_child(bundle, tmp_path)


def test_resigned_failed_post_cleanup_probe_is_rejected(tmp_path: Path) -> None:
    bundle = _child_bundle()
    _verify_child(bundle, tmp_path)
    contents = bundle["contents"]
    assert isinstance(contents, dict)
    after = json.loads(contents["stable_good/qdisc_after.txt"])
    after["returncode"] = 1
    after["stderr"] = "ip: transient failure\n"
    contents["stable_good/qdisc_after.txt"] = _json_bytes(after)
    _reseal_child(bundle)
    with pytest.raises(RuntimeError, match="post-cleanup|returncode"):
        _verify_child(bundle, tmp_path)


def test_resigned_qdisc_during_summary_tamper_is_rejected(tmp_path: Path) -> None:
    bundle = _child_bundle()
    _verify_child(bundle, tmp_path)
    contents = bundle["contents"]
    assert isinstance(contents, dict)
    contents["stable_good/qdisc_during.txt"] = b"forged but fully re-signed\n"
    _reseal_child(bundle)
    with pytest.raises(RuntimeError, match="qdisc"):
        _verify_child(bundle, tmp_path)


def test_resigned_failed_qdisc_before_probe_is_rejected(tmp_path: Path) -> None:
    bundle = _child_bundle()
    _verify_child(bundle, tmp_path)
    contents = bundle["contents"]
    assert isinstance(contents, dict)
    before = json.loads(contents["stable_good/qdisc_before.txt"])
    for query in before["queries"]:
        query["returncode"] = 1
        query["stderr"] = f"{query['interface']} failed\n"
    contents["stable_good/qdisc_before.txt"] = _json_bytes(before)
    _reseal_child(bundle)
    with pytest.raises(RuntimeError, match="qdisc-before|returncode"):
        _verify_child(bundle, tmp_path)


def test_resigned_unavailable_qdisc_before_on_pass_is_rejected(tmp_path: Path) -> None:
    bundle = _child_bundle()
    _verify_child(bundle, tmp_path)
    contents = bundle["contents"]
    assert isinstance(contents, dict)
    before = json.loads(contents["stable_good/qdisc_before.txt"])
    before.update(
        {
            "available": False,
            "error": "synthetic pre-apply probe failure",
            "queries": [],
        }
    )
    contents["stable_good/qdisc_before.txt"] = _json_bytes(before)
    _reseal_child(bundle)
    with pytest.raises(RuntimeError, match="unavailable envelope"):
        _verify_child(bundle, tmp_path)


def test_resigned_split_ip_binary_in_qdisc_before_is_rejected(tmp_path: Path) -> None:
    bundle = _child_bundle()
    _verify_child(bundle, tmp_path)
    contents = bundle["contents"]
    assert isinstance(contents, dict)
    before = json.loads(contents["stable_good/qdisc_before.txt"])
    before["queries"][1]["command"][0] = "/opt/unbound/ip"
    contents["stable_good/qdisc_before.txt"] = _json_bytes(before)
    _reseal_child(bundle)
    with pytest.raises(RuntimeError, match="qdisc-before|ip.*differ"):
        _verify_child(bundle, tmp_path)


def test_resigned_extra_child_file_is_rejected(tmp_path: Path) -> None:
    bundle = _child_bundle()
    _verify_child(bundle, tmp_path)
    contents = bundle["contents"]
    assert isinstance(contents, dict)
    contents["stable_good/unexpected.txt"] = b"fully re-signed extra evidence\n"
    _reseal_child(bundle)
    with pytest.raises(RuntimeError, match="producer schema"):
        _verify_child(bundle, tmp_path)


def test_resigned_deleted_required_child_file_is_rejected(tmp_path: Path) -> None:
    bundle = _child_bundle()
    _verify_child(bundle, tmp_path)
    contents = bundle["contents"]
    assert isinstance(contents, dict)
    del contents["stable_good/requested_profile.yaml"]
    _reseal_child(bundle)
    with pytest.raises(RuntimeError, match="producer schema"):
        _verify_child(bundle, tmp_path)


def test_invocation_exact_and_normalized_argv_are_cross_bound() -> None:
    invocation = _invocation()
    assert validator._verify_invocation(
        invocation, verify_live_bindings=False, project_root=PROJECT_ROOT
    ) == invocation["arguments"]

    tampered = copy.deepcopy(invocation)
    exact = tampered["argv_exact"]
    assert isinstance(exact, list)
    exact[exact.index("--output") + 1] = f"{PROJECT_ROOT}/artifacts/other"
    with pytest.raises(RuntimeError):
        validator._verify_invocation(
            tampered, verify_live_bindings=False, project_root=PROJECT_ROOT
        )


def test_invocation_process_interpreter_is_cross_bound() -> None:
    invocation = _invocation()
    validator._verify_invocation(
        invocation, verify_live_bindings=False, project_root=PROJECT_ROOT
    )
    process_argv = invocation["process_argv_exact"]
    assert isinstance(process_argv, list)
    process_argv[0] = "/tmp/unbound-python"
    with pytest.raises(RuntimeError):
        validator._verify_invocation(
            invocation, verify_live_bindings=False, project_root=PROJECT_ROOT
        )


def test_synthetic_root_passes_offline_verifier_before_tampering(tmp_path: Path) -> None:
    manifest = _write_root_fixture(tmp_path)
    verified = validator.verify_profile_validation_root(
        tmp_path,
        expected_commit="a" * 40,
        verify_live_bindings=False,
    )
    assert verified["manifest_hash"] == manifest["manifest_hash"]
    assert verified["formal_gate_eligible"] is False


def test_manifest_payload_tamper_without_self_rehash_is_rejected(tmp_path: Path) -> None:
    manifest = _write_root_fixture(tmp_path)
    manifest["formal_gate_eligible"] = True
    atomic_write_json(tmp_path / validator.ROOT_MANIFEST_NAME, manifest)
    with pytest.raises(RuntimeError, match="unsigned-domain hash"):
        validator.verify_profile_validation_root(
            tmp_path, verify_live_bindings=False
        )


def test_file_tamper_without_manifest_rehash_is_rejected(tmp_path: Path) -> None:
    _write_root_fixture(tmp_path)
    (tmp_path / "summary.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="exact root closure"):
        validator.verify_profile_validation_root(
            tmp_path, verify_live_bindings=False
        )


def test_root_manifest_replacement_during_verification_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write_root_fixture(tmp_path)
    manifest_path = tmp_path / validator.ROOT_MANIFEST_NAME
    original_snapshot = validator._snapshot_tree_details
    calls = 0

    def replace_manifest_then_snapshot(*args: object, **kwargs: object):
        nonlocal calls
        calls += 1
        if calls == 2:
            manifest_path.write_text("{}\n", encoding="utf-8")
        return original_snapshot(*args, **kwargs)

    monkeypatch.setattr(validator, "_snapshot_tree_details", replace_manifest_then_snapshot)
    with pytest.raises(RuntimeError, match="manifest.*changed|changed.*manifest"):
        validator.verify_profile_validation_root(
            tmp_path, verify_live_bindings=False
        )


def test_resigned_extra_root_file_is_rejected_by_producer_schema(tmp_path: Path) -> None:
    manifest = _write_root_fixture(tmp_path)
    (tmp_path / "unexpected.txt").write_text("fully re-signed extra\n", encoding="utf-8")
    _reseal_root(tmp_path, manifest)
    with pytest.raises(RuntimeError, match="producer schema"):
        validator.verify_profile_validation_root(
            tmp_path, verify_live_bindings=False
        )


def test_formal_gate_rejects_partial_profiles_and_disabled_hold() -> None:
    bundle = _child_bundle()
    payload = bundle["payload"]
    expected_profile = bundle["expected_profile"]
    assert isinstance(payload, dict)
    assert isinstance(expected_profile, dict)
    plan = {
        "schema_version": 1,
        "profile_order": ["stable_good"],
        "profile_count": 1,
        "segment_count": 1,
        "profiles": [expected_profile],
    }
    reasons = validator._formal_gate_reasons(
        plan,
        [payload],
        hold_full_duration=False,
        seed=20260729,
        probe_count=20,
    )
    assert "profile_order_not_exact" in reasons
    assert "profile_count_not_exact" in reasons
    assert "segment_count_not_exact" in reasons
    assert "hold_full_duration_not_requested" in reasons


def test_scoped_git_allows_untracked_files_only_inside_exact_output(
    tmp_path: Path,
) -> None:
    root, recorded = _git_repo(tmp_path)
    output = root / "artifacts" / "run with space"
    output.mkdir(parents=True)
    (output / "manifest.json").write_text("{}\n", encoding="utf-8")

    validator._assert_git_unchanged_except_output(
        recorded,
        project_root=root,
        output_root=output,
        ignore_policy=validator._git_ignore_policy(root),
    )


@pytest.mark.parametrize(
    "relative",
    (
        "artifacts/run with space-evil/evidence.json",
        "artifacts/parent-level.json",
        "other-untracked.json",
    ),
)
def test_scoped_git_rejects_untracked_prefix_sibling_parent_and_other(
    tmp_path: Path, relative: str
) -> None:
    root, recorded = _git_repo(tmp_path)
    output = root / "artifacts" / "run with space"
    output.mkdir(parents=True)
    (output / "manifest.json").write_text("{}\n", encoding="utf-8")
    offender = root / relative
    offender.parent.mkdir(parents=True, exist_ok=True)
    offender.write_text("outside output\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="outside the current profile output"):
        validator._assert_git_unchanged_except_output(
            recorded,
            project_root=root,
            output_root=output,
            ignore_policy=validator._git_ignore_policy(root),
        )


def test_scoped_git_rejects_tracked_change_even_with_valid_output(tmp_path: Path) -> None:
    root, recorded = _git_repo(tmp_path)
    output = root / "artifacts" / "formal"
    output.mkdir(parents=True)
    (output / "manifest.json").write_text("{}\n", encoding="utf-8")
    (root / "tracked.txt").write_text("tampered\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="tracked/staged/submodule"):
        validator._assert_git_unchanged_except_output(
            recorded,
            project_root=root,
            output_root=output,
            ignore_policy=validator._git_ignore_policy(root),
        )


def test_scoped_git_handles_leading_dash_output_without_option_confusion(
    tmp_path: Path,
) -> None:
    root, recorded = _git_repo(tmp_path)
    output = root / "-formal output"
    output.mkdir()
    (output / "evidence.json").write_text("{}\n", encoding="utf-8")

    validator._assert_git_unchanged_except_output(
        recorded,
        project_root=root,
        output_root=output,
        ignore_policy=validator._git_ignore_policy(root),
    )


@pytest.mark.parametrize(
    "pattern",
    (
        "/artifacts/",
        "/artifacts/formal/",
    ),
)
def test_output_ignore_rule_is_rejected_before_directory_creation(
    tmp_path: Path, pattern: str
) -> None:
    root, _ = _git_repo(tmp_path)
    exclude = Path(
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "rev-parse",
                "--path-format=absolute",
                "--git-path",
                "info/exclude",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    )
    exclude.write_text(exclude.read_text(encoding="utf-8") + pattern + "\n", encoding="utf-8")
    output = root / "artifacts" / "formal"
    assert not output.exists()
    with pytest.raises(RuntimeError, match="ignored by Git"):
        validator._assert_output_paths_unignored(
            root,
            output,
            relative_paths=("manifest.json", "stable_good/segment-00.json"),
        )
    assert not output.exists()


def test_tracked_child_file_ignore_rule_is_rejected_pre_mkdir(tmp_path: Path) -> None:
    root, _ = _git_repo(tmp_path)
    (root / ".gitignore").write_text("*.json\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(root), "add", "--", ".gitignore"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    subprocess.run(
        ["git", "-C", str(root), "commit", "-q", "-m", "tracked ignore"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    output = root / "artifacts" / "formal"
    with pytest.raises(RuntimeError, match="required artifact path is ignored"):
        validator._assert_output_paths_unignored(
            root,
            output,
            relative_paths=("summary.json", "stable_good/manifest.json"),
        )


@pytest.mark.parametrize("binding", ("repository", "global"))
def test_ignore_policy_mutation_is_rejected(
    tmp_path: Path, binding: str
) -> None:
    root, _ = _git_repo(tmp_path)
    if binding == "global":
        global_ignore = tmp_path / "global excludes"
        global_ignore.write_text("*.scratch\n", encoding="utf-8")
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "config",
                "core.excludesFile",
                str(global_ignore),
            ],
            check=True,
            capture_output=True,
            timeout=30,
        )
        target = global_ignore
    else:
        target = Path(
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    "rev-parse",
                    "--path-format=absolute",
                    "--git-path",
                    "info/exclude",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout.strip()
        )
    recorded = validator._git_ignore_policy(root)
    target.write_text(target.read_text(encoding="utf-8") + "*.mutated\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ignore policy changed"):
        validator._assert_git_ignore_policy_unchanged(recorded, project_root=root)


def test_unrelated_tracked_venv_ignore_is_compatible_with_visible_output(
    tmp_path: Path,
) -> None:
    root, _ = _git_repo(tmp_path)
    (root / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(root), "add", "--", ".gitignore"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    subprocess.run(
        ["git", "-C", str(root), "commit", "-q", "-m", "ignore venv"],
        check=True,
        capture_output=True,
        timeout=30,
    )
    (root / ".venv").mkdir()
    (root / ".venv" / "cache.bin").write_bytes(b"ignored baseline")
    recorded = git_state(root)
    policy = validator._git_ignore_policy(root)
    output = root / "artifacts" / "formal"
    validator._assert_output_paths_unignored(
        root,
        output,
        relative_paths=("manifest.json", "stable_good/segment-00.json"),
    )
    output.mkdir(parents=True)
    (output / "manifest.json").write_text("{}\n", encoding="utf-8")
    validator._assert_git_ignore_policy_unchanged(policy, project_root=root)
    validator._assert_git_unchanged_except_output(
        recorded,
        project_root=root,
        output_root=output,
        ignore_policy=policy,
    )


def test_ignored_output_file_is_missing_from_standard_untracked_closure(
    tmp_path: Path,
) -> None:
    root, recorded = _git_repo(tmp_path)
    exclude = Path(
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "rev-parse",
                "--path-format=absolute",
                "--git-path",
                "info/exclude",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    )
    exclude.write_text(exclude.read_text(encoding="utf-8") + "*.json\n", encoding="utf-8")
    output = root / "artifacts" / "formal"
    output.mkdir(parents=True)
    (output / "manifest.json").write_text("{}\n", encoding="utf-8")
    with pytest.raises(
        RuntimeError,
        match="hidden by mutable Git ignore policy|not fully visible",
    ):
        validator._assert_git_unchanged_except_output(
            recorded,
            project_root=root,
            output_root=output,
            ignore_policy=validator._git_ignore_policy(root),
        )


@pytest.mark.parametrize("source", ("repository", "global"))
def test_mutable_ignore_source_cannot_hide_untracked_file_outside_output(
    tmp_path: Path, source: str
) -> None:
    root, _ = _git_repo(tmp_path)
    if source == "repository":
        ignore_file = Path(
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(root),
                    "rev-parse",
                    "--path-format=absolute",
                    "--git-path",
                    "info/exclude",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=30,
            ).stdout.strip()
        )
    else:
        ignore_file = tmp_path / "global excludes"
        ignore_file.write_text("", encoding="utf-8")
        subprocess.run(
            ["git", "-C", str(root), "config", "core.excludesFile", str(ignore_file)],
            check=True,
            capture_output=True,
            timeout=30,
        )
    ignore_file.write_text(
        ignore_file.read_text(encoding="utf-8") + "/artifacts/evil/\n",
        encoding="utf-8",
    )
    hidden = root / "artifacts" / "evil" / "hidden.json"
    hidden.parent.mkdir(parents=True)
    hidden.write_text("hidden evidence\n", encoding="utf-8")
    policy = validator._git_ignore_policy(root)

    with pytest.raises(RuntimeError, match="hidden by mutable Git ignore policy"):
        validator._assert_no_untracked_files_hidden_by_mutable_ignores(root, policy)


def test_runtime_file_hidden_by_unchanged_repository_exclude_is_rejected(
    tmp_path: Path,
) -> None:
    root, recorded = _git_repo(tmp_path)
    exclude = Path(
        subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "rev-parse",
                "--path-format=absolute",
                "--git-path",
                "info/exclude",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout.strip()
    )
    exclude.write_text(
        exclude.read_text(encoding="utf-8") + "/artifacts/evil/\n",
        encoding="utf-8",
    )
    policy = validator._git_ignore_policy(root)
    output = root / "artifacts" / "formal"
    output.mkdir(parents=True)
    (output / "manifest.json").write_text("{}\n", encoding="utf-8")
    validator._assert_git_unchanged_except_output(
        recorded,
        project_root=root,
        output_root=output,
        ignore_policy=policy,
    )

    hidden = root / "artifacts" / "evil" / "hidden.json"
    hidden.parent.mkdir(parents=True)
    hidden.write_text("appeared during validation\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="hidden by mutable Git ignore policy"):
        validator._assert_git_unchanged_except_output(
            recorded,
            project_root=root,
            output_root=output,
            ignore_policy=policy,
        )


def test_legacy_root_without_ignore_policy_cannot_be_formal(tmp_path: Path) -> None:
    manifest = _write_root_fixture(tmp_path)
    manifest.pop("git_ignore_policy")
    manifest["schema_version"] = 2
    _reseal_root(tmp_path, manifest)
    with pytest.raises(RuntimeError, match="fields differ|schema version"):
        validator.verify_profile_validation_root(
            tmp_path,
            require_formal_eligible=True,
            verify_live_bindings=False,
        )


def test_root_tree_inventory_detects_extra_and_deleted_files(tmp_path: Path) -> None:
    (tmp_path / "summary.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "child").mkdir()
    (tmp_path / "child" / "evidence.txt").write_text("evidence\n", encoding="utf-8")
    initial = validator._inventory_tree(tmp_path)

    extra = tmp_path / "unexpected.txt"
    extra.write_text("unexpected\n", encoding="utf-8")
    with_extra = validator._inventory_tree(tmp_path)
    assert set(with_extra) == {*initial, "unexpected.txt"}

    extra.unlink()
    (tmp_path / "child" / "evidence.txt").unlink()
    after_delete = validator._inventory_tree(tmp_path)
    assert set(after_delete) == {"summary.json"}
    assert after_delete != initial


def test_root_tree_inventory_rejects_symlink(tmp_path: Path) -> None:
    target = tmp_path / "target.txt"
    target.write_text("target\n", encoding="utf-8")
    link = tmp_path / "link.txt"
    try:
        os.symlink(target.name, link)
    except OSError as exc:  # pragma: no cover - Windows without Developer Mode
        pytest.skip(f"symlinks are unavailable in this environment: {exc}")
    with pytest.raises(RuntimeError, match="symlink"):
        validator._inventory_tree(tmp_path)


def test_exclusive_manifest_publish_cannot_replace_existing_file(tmp_path: Path) -> None:
    manifest = tmp_path / validator.ROOT_MANIFEST_NAME
    atomic_write_json(manifest, {"generation": 1}, exclusive=True)
    original = manifest.read_bytes()
    with pytest.raises(FileExistsError):
        atomic_write_json(manifest, {"generation": 2}, exclusive=True)
    assert manifest.read_bytes() == original
