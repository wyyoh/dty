from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest
import yaml

from sacf_rl.experiments.matrix_plan import domain_hash
from sacf_rl.experiments.netem import LinuxNetemTopology, NetemCapability
from sacf_rl.rl.network import NetworkConditions, NetworkProfile, NetworkSegment, load_network_profiles
from scripts import validate_wsl2_netem_profiles as validator


PROJECT = Path(__file__).resolve().parents[2]
CONFIG = PROJECT / "sacf_rl" / "configs" / "network_profiles.yaml"
FAKE_PROJECT = "/project"
FAKE_OUTPUT = "/project/artifacts/profile-validation"
FAKE_CONFIG = "/project/sacf_rl/configs/network_profiles.yaml"
FAKE_TC = "/opt/pinned/tc"
FAKE_IP = "/usr/bin/ip"
FAKE_PING = "/usr/bin/ping"
FAKE_SYSCTL = "/usr/sbin/sysctl"
FAKE_ETHTOOL = "/usr/sbin/ethtool"
COMMIT = "a" * 40
OFFLOAD_RAW = """Features for test0:
tcp-segmentation-offload: off
generic-segmentation-offload: off
generic-receive-offload: off
"""


def _json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _record_bytes(data: bytes) -> dict[str, object]:
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def _tc() -> dict[str, object]:
    return {
        "absolute_path": FAKE_TC,
        "version_argv": [FAKE_TC, "-V"],
        "version": "tc utility, iproute2-test",
        "version_returncode": 0,
        "sha256": "b" * 64,
        "bytes": 12345,
        "kernel_release": "6.6.0-microsoft-standard-WSL2",
        "platform_system": "Linux",
    }


def _toolchain() -> dict[str, object]:
    specifications = {
        "ip": (FAKE_IP, ["-V"]),
        "tc": (FAKE_TC, ["-V"]),
        "ping": (FAKE_PING, ["-V"]),
        "sysctl": (FAKE_SYSCTL, ["--version"]),
        "ethtool": (FAKE_ETHTOOL, ["--version"]),
    }
    tools = {
        name: {
            "absolute_path": path,
            "version_argv": [path, *flags],
            "version": f"{name} fixture version",
            "version_returncode": 0,
            "bytes": index + 100,
            "sha256": f"{index + 10:064x}",
        }
        for index, (name, (path, flags)) in enumerate(specifications.items())
    }
    tc = _tc()
    tools["tc"] = {
        field: tc[field]
        for field in (
            "absolute_path", "version_argv", "version", "version_returncode", "bytes", "sha256"
        )
    }
    return {
        "hash_domain": validator.NETWORK_TOOLCHAIN_HASH_DOMAIN,
        "hash": domain_hash(validator.NETWORK_TOOLCHAIN_HASH_DOMAIN, tools),
        "tools": tools,
    }


def _ignore_policy() -> dict[str, object]:
    return {
        "schema_version": validator.GIT_IGNORE_POLICY_SCHEMA_VERSION,
        "repository_info_exclude": {
            "absolute_path": "/project/.git/info/exclude",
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


def _seed_capability(prefix: str) -> dict[str, object]:
    tc = _tc()
    router = f"{prefix}r"
    interface = f"{prefix}rc"
    return {
        "tc_binary": FAKE_TC,
        "tc_binary_version": tc["version"],
        "tc_binary_version_returncode": 0,
        "tc_binary_version_stdout": f"{tc['version']}\n",
        "tc_binary_version_stderr": "",
        "tc_binary_sha256": tc["sha256"],
        "tc_binary_sha256_error": None,
        "tc_binary_override_environment": FAKE_TC,
        "kernel_release": tc["kernel_release"],
        "userspace_help_command": [
            FAKE_IP, "netns", "exec", router, FAKE_TC, "qdisc", "add", "dev", interface,
            "root", "netem", "help",
        ],
        "userspace_help_returncode": 2,
        "userspace_help_stdout": "Usage: ... seed SEED",
        "userspace_help_stderr": "",
        "userspace_seed_syntax_supported": True,
        "probe_command": [
            FAKE_IP, "netns", "exec", router, FAKE_TC, "qdisc", "replace", "dev", interface,
            "root", "netem", "loss", "random", "0.000000%", "0%", "seed", "1",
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


def _qdisc_raw(interface: str, conditions: dict[str, object], seed: int) -> str:
    return (
        f"qdisc netem 8001: root refcnt 2 limit 20000 "
        f"rate {float(conditions['bandwidth_mbps']):.6f}Mbit "
        f"delay {float(conditions['delay_ms']):.6f}ms "
        f"{float(conditions['jitter_ms']):.6f}ms "
        f"loss random {float(conditions['loss_rate']) * 100:.6f}% 25.000000% "
        f"reorder {float(conditions['reorder_rate']) * 100:.6f}% "
        f"duplicate {float(conditions['duplicate_rate']) * 100:.6f}% "
        f"seed {seed}\n"
    )


def _segment_record(
    profile: str,
    segment: dict[str, object],
    *,
    prefix: str,
    base_seed: int,
    profile_started: int,
    transition_started: int,
    hold: bool,
) -> tuple[dict[str, object], int]:
    index = int(segment["index"])
    seed = validator._segment_seed(base_seed, profile, index)
    directional = validator.LinuxNetemTopology.directional_seeds(seed)
    conditions = {
        key: value
        for key, value in segment.items()
        if key not in {"index", "start_s", "end_s", "duration_s"}
    }
    applied = transition_started + 1_000_000
    duration_ns = round(float(segment["duration_s"]) * 1_000_000_000)
    completed = applied + (duration_ns if hold else 0)
    qdisc_rows = {
        direction: {
            "interface": interface,
            "expected_seed": directional[direction],
            "observed_seed": directional[direction],
            "matched": True,
            "raw": _qdisc_raw(interface, conditions, directional[direction]),
        }
        for direction, interface in (
            ("server_to_client", f"{prefix}rc"),
            ("client_to_server", f"{prefix}rs"),
        )
    }
    offloads = {
        label: {
            "namespace": namespace,
            "interface": interface,
            "before": {"tso": "off", "gso": "off", "gro": "off"},
            "after": {"tso": "off", "gso": "off", "gro": "off"},
            "before_raw": OFFLOAD_RAW,
            "after_raw": OFFLOAD_RAW,
        }
        for label, (namespace, interface) in {
            "client_endpoint": (f"{prefix}c", f"{prefix}c0"),
            "router_to_client": (f"{prefix}r", f"{prefix}rc"),
            "server_endpoint": (f"{prefix}s", f"{prefix}s0"),
            "router_to_server": (f"{prefix}r", f"{prefix}rs"),
        }.items()
    }
    ping = (
        "20 packets transmitted, 20 received, 0% packet loss\n"
        "rtt min/avg/max/mdev = 1.000/2.000/3.000/0.500 ms\n"
    )
    capability = _seed_capability(prefix)
    record = {
        "profile": profile,
        "segment": index,
        "started_utc": "2026-08-22T00:00:00Z",
        "elapsed_s": (applied - profile_started) / 1_000_000_000,
        "transition_started_monotonic_ns": transition_started,
        "applied_monotonic_ns": applied,
        "hold_completed_monotonic_ns": completed,
        "held_duration_s": (completed - applied) / 1_000_000_000,
        "hold_complete": hold,
        "configured_start_s": segment["start_s"],
        "configured_end_s": segment["end_s"],
        "configured_duration_s": segment["duration_s"],
        "netem_seed": seed,
        "conditions": conditions,
        "commands": validator._expected_condition_commands(
            prefix=prefix,
            conditions=conditions,
            random_seed=seed,
            tc_path=FAKE_TC,
            ip_path=FAKE_IP,
        ),
        "condition_attestation": {
            "qdisc": "\n".join(str(qdisc_rows[name]["raw"]) for name in (
                "server_to_client", "client_to_server"
            )),
            "offloads": offloads,
            "condition": {
                "conditions": conditions,
                "base_seed": seed,
                "directional_seeds": directional,
                **validator.LinuxNetemTopology.loss_semantics(),
            },
            "loss_semantics": validator.LinuxNetemTopology.loss_semantics(),
            "seed_capability": capability,
            "qdisc_seed_attestation": qdisc_rows,
        },
        "ping_command": [
            FAKE_IP,
            "netns",
            "exec",
            f"{prefix}c",
            FAKE_PING,
            "-c",
            "20",
            "-i",
            "0.1",
            "10.241.2.2",
        ],
        "ping_returncode": 0,
        "ping": ping,
        "ping_summary": validator._ping_summary(ping),
    }
    return record, completed


def _build_root(
    root: Path,
    *,
    selected: tuple[str, ...] = validator.REQUIRED_PROFILES,
    hold: bool = True,
) -> Path:
    root.mkdir()
    profiles = load_network_profiles(CONFIG)
    plan = validator._resolved_profile_plan(profiles, selected)
    children: list[dict[str, object]] = []
    seed = 20260729
    for profile_index, document in enumerate(plan["profiles"]):
        assert isinstance(document, dict)
        profile = str(document["profile"])
        prefix = f"nv{profile_index:02d}"
        child_root = root / profile
        child_root.mkdir()
        (child_root / "requested_profile.yaml").write_bytes(
            yaml.safe_dump(document, sort_keys=False).encode("utf-8")
        )
        fake_ip = FAKE_IP
        _write_json(
            child_root / "qdisc_before.txt",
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
                            fake_ip, "netns", "exec", f"{prefix}r", FAKE_TC,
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
            },
        )
        profile_started = 10_000_000_000 + profile_index * 1_000_000_000_000
        cursor = profile_started
        segment_records: list[dict[str, object]] = []
        for segment in document["segments"]:
            assert isinstance(segment, dict)
            record, cursor = _segment_record(
                profile,
                segment,
                prefix=prefix,
                base_seed=seed,
                profile_started=profile_started,
                transition_started=cursor + 1_000_000,
                hold=hold,
            )
            segment_records.append(record)
            _write_json(child_root / f"segment-{int(segment['index']):02d}.json", record)
        (child_root / "qdisc_during.txt").write_bytes(
            "\n\n".join(
                f"profile={profile} segment={index} seed={record['netem_seed']}\n"
                f"{record['condition_attestation']['qdisc']}"
                for index, record in enumerate(segment_records)
            ).encode("utf-8")
        )
        _write_json(
            child_root / "qdisc_after.txt",
            {
                "schema_version": 1,
                "kind": "post_cleanup_namespace_inventory",
                "command": [fake_ip, "netns", "list"],
                "returncode": 0,
                "stdout": "",
                "stderr": "",
            },
        )
        (child_root / "probe.jsonl").write_text(
            "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in segment_records),
            encoding="utf-8",
        )
        namespaces = [f"{prefix}c", f"{prefix}r", f"{prefix}s"]
        veths = [f"{prefix}c0", f"{prefix}rc", f"{prefix}s0", f"{prefix}rs"]
        cleanup = {
            "attempts": [
                *(
                    {"kind": "root_veth", "name": name, "returncode": 1, "stderr": "absent"}
                    for name in reversed(veths)
                ),
                *(
                    {"kind": "namespace", "name": name, "returncode": 0, "stderr": ""}
                    for name in reversed(namespaces)
                ),
            ],
            "owned_namespaces": namespaces,
            "owned_veths": veths,
            "remaining_owned_namespaces": [],
            "remaining_root_veths": [],
            "verified": True,
        }
        _write_json(child_root / "cleanup.txt", cleanup)
        profile_completed = cursor + 1_000_000
        capability = _seed_capability(prefix)
        child = {
            "schema_version": 2,
            "profile": profile,
            "topology_prefix": prefix,
            "status": "PASS",
            "error": None,
            "segments_expected": len(document["segments"]),
            "segments_validated": len(segment_records),
            "hold_full_duration": hold,
            "full_duration_verified": hold,
            "configured_duration_s_total": sum(float(row["duration_s"]) for row in document["segments"]),
            "held_duration_s_total": sum(float(row["held_duration_s"]) for row in segment_records),
            "profile_started_monotonic_ns": profile_started,
            "profile_completed_monotonic_ns": profile_completed,
            "elapsed_s": (profile_completed - profile_started) / 1_000_000_000,
            "cleanup_verified": True,
            "seed_capability_hash_domain": validator.SEED_CAPABILITY_HASH_DOMAIN,
            "seed_capability_hash": domain_hash(validator.SEED_CAPABILITY_HASH_DOMAIN, capability),
            "seed_capability": capability,
            "files": validator._inventory_tree(child_root),
        }
        _write_json(child_root / validator.ROOT_MANIFEST_NAME, child)
        children.append(child)
    summary = {
        "schema_version": 2,
        "created_utc": "2026-08-22T00:00:01Z",
        "measurement_class": "capability_validation_only",
        "performance_results_created": False,
        "platform_class": "WSL2",
        "network_execution": "linux_netns_veth_tc_netem",
        "seed": seed,
        "profiles": children,
    }
    _write_json(root / "summary.json", summary)
    exact = [
        f"{FAKE_PROJECT}/scripts/validate_wsl2_netem_profiles.py",
        "--profiles-config", FAKE_CONFIG,
        "--output", FAKE_OUTPUT,
        "--profiles", *selected,
        "--seed", str(seed),
        "--probe-count", "20",
        *( ["--hold-full-duration"] if hold else [] ),
    ]
    arguments = {
        "profiles_config": FAKE_CONFIG,
        "output": FAKE_OUTPUT,
        "profiles": list(selected),
        "seed": seed,
        "probe_count": 20,
        "hold_full_duration": hold,
    }
    invocation = {
        "cwd": FAKE_PROJECT,
        "python_executable": "/venv/bin/python",
        "python_executable_resolved": "/usr/bin/python3",
        "python_executable_resolved_binding": {"bytes": 54321, "sha256": "c" * 64},
        "python_version": "3.12.0",
        "python_prefix": "/venv",
        "python_base_prefix": "/usr",
        "process_argv_exact": ["/venv/bin/python", *exact],
        "process_argv_source": "/proc/self/cmdline",
        "argv_semantics": {
            "application_argv": "Python sys.argv including validator script and arguments",
            "process_argv": "NUL-separated OS process argv when /proc/self/cmdline is available",
            "outer_shell_or_sudo_captured": False,
        },
        "argv_exact": exact,
        "argv_normalized": exact,
        "arguments": arguments,
    }
    source_files = {
        relative: {"bytes": index + 1, "sha256": f"{index + 1:064x}"}
        for index, relative in enumerate(validator.SOURCE_RELATIVE_PATHS)
    }
    manifest: dict[str, object] = {
        "schema_version": validator.ROOT_MANIFEST_SCHEMA_VERSION,
        "created_utc": "2026-08-22T00:00:02Z",
        "manifest_hash_domain": validator.ROOT_MANIFEST_HASH_DOMAIN,
        "measurement_class": "capability_validation_only",
        "performance_results_created": False,
        "platform_class": "WSL2",
        "network_execution": "linux_netns_veth_tc_netem",
        "project_root": FAKE_PROJECT,
        "output_root": FAKE_OUTPUT,
        "git_state": {"commit": COMMIT, "branch": "main", "dirty": False, "porcelain": []},
        "git_ignore_policy": _ignore_policy(),
        "invocation": invocation,
        "profiles_config": {
            "path": "sacf_rl/configs/network_profiles.yaml",
            "absolute_path": FAKE_CONFIG,
            "bytes": 111,
            "sha256": "d" * 64,
        },
        "resolved_plan_hash_domain": validator.RESOLVED_PLAN_HASH_DOMAIN,
        "resolved_plan_hash": domain_hash(validator.RESOLVED_PLAN_HASH_DOMAIN, plan),
        "resolved_plan": plan,
        "source_set": {
            "hash_domain": validator.SOURCE_SET_HASH_DOMAIN,
            "hash": domain_hash(validator.SOURCE_SET_HASH_DOMAIN, source_files),
            "files": source_files,
        },
        "tc": _tc(),
        "network_toolchain": _toolchain(),
        "children": [],
        "files": {},
        "formal_gate_eligible": False,
        "formal_gate_reasons": [],
    }
    _write_json(root / validator.ROOT_MANIFEST_NAME, manifest)
    _resign(root, rewrite_children=False)
    return root


def _resign(root: Path, *, rewrite_children: bool = True) -> None:
    manifest = _json(root / validator.ROOT_MANIFEST_NAME)
    plan = manifest["resolved_plan"]
    invocation = manifest["invocation"]
    assert isinstance(plan, dict) and isinstance(invocation, dict)
    arguments = invocation["arguments"]
    assert isinstance(arguments, dict)
    selected = arguments["profiles"]
    assert isinstance(selected, list)
    children: list[dict[str, object]] = []
    registrations: list[dict[str, object]] = []
    for profile in selected:
        assert isinstance(profile, str)
        child_path = root / profile / validator.ROOT_MANIFEST_NAME
        child = _json(child_path)
        if rewrite_children:
            child["files"] = validator._inventory_tree(
                child_path.parent, exclude=frozenset({validator.ROOT_MANIFEST_NAME})
            )
            _write_json(child_path, child)
        data = child_path.read_bytes()
        registrations.append({
            "profile": profile,
            "path": f"{profile}/{validator.ROOT_MANIFEST_NAME}",
            "bytes": len(data),
            "raw_sha256": hashlib.sha256(data).hexdigest(),
            "canonical_sha256": validator._canonical_sha256(child),
        })
        children.append(child)
    summary = _json(root / "summary.json")
    summary["profiles"] = children
    _write_json(root / "summary.json", summary)
    manifest["children"] = registrations
    manifest["files"] = validator._inventory_tree(
        root, exclude=frozenset({validator.ROOT_MANIFEST_NAME})
    )
    reasons = validator._formal_gate_reasons(
        plan,
        children,
        hold_full_duration=arguments["hold_full_duration"] is True,
        seed=arguments["seed"],
        probe_count=arguments["probe_count"],
    )
    manifest["formal_gate_reasons"] = reasons
    manifest["formal_gate_eligible"] = not reasons
    manifest.pop("manifest_hash", None)
    manifest["manifest_hash"] = domain_hash(validator.ROOT_MANIFEST_HASH_DOMAIN, manifest)
    _write_json(root / validator.ROOT_MANIFEST_NAME, manifest)


@pytest.fixture
def formal_root(tmp_path: Path) -> Path:
    return _build_root(tmp_path / "validation")


def _rewrite_segment_and_probe(
    root: Path, profile: str, index: int, mutation: Callable[[dict[str, object]], None]
) -> None:
    segment_path = root / profile / f"segment-{index:02d}.json"
    segment = _json(segment_path)
    mutation(segment)
    _write_json(segment_path, segment)
    child = _json(root / profile / validator.ROOT_MANIFEST_NAME)
    records = [
        _json(root / profile / f"segment-{position:02d}.json")
        for position in range(int(child["segments_validated"]))
    ]
    (root / profile / "probe.jsonl").write_text(
        "".join(json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n" for row in records),
        encoding="utf-8",
    )
    _resign(root)


def test_valid_formal_manifest_round_trip(formal_root: Path) -> None:
    verified = validator.verify_profile_validation_root(
        formal_root,
        expected_commit=COMMIT,
        require_formal_eligible=True,
        verify_live_bindings=False,
    )
    assert verified["formal_gate_eligible"] is True
    assert validator._expected_condition_commands(
        prefix="nv00",
        conditions={
            "bandwidth_mbps": 1,
            "delay_ms": 2,
            "loss_rate": 0.03,
            "jitter_ms": 4,
            "reorder_rate": 0.05,
            "duplicate_rate": 0.06,
        },
        random_seed=7,
        tc_path=FAKE_TC,
        ip_path=FAKE_IP,
    )[0][0:5] == [FAKE_IP, "netns", "exec", "nv00r", FAKE_TC]


def test_defaulted_minimal_invocation_round_trip(formal_root: Path) -> None:
    manifest = _json(formal_root / validator.ROOT_MANIFEST_NAME)
    invocation = manifest["invocation"]
    assert isinstance(invocation, dict)
    exact = [
        f"{FAKE_PROJECT}/scripts/validate_wsl2_netem_profiles.py",
        "--output",
        FAKE_OUTPUT,
        "--hold-full-duration",
    ]
    invocation["argv_exact"] = exact
    invocation["process_argv_exact"] = ["/venv/bin/python", *exact]
    _write_json(formal_root / validator.ROOT_MANIFEST_NAME, manifest)
    _resign(formal_root)
    verified = validator.verify_profile_validation_root(
        formal_root,
        expected_commit=COMMIT,
        require_formal_eligible=True,
        verify_live_bindings=False,
    )
    assert verified["formal_gate_eligible"] is True


def test_main_accepts_parser_defaults_in_minimal_invocation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    project = tmp_path / "project"
    script = project / "scripts" / "validate_wsl2_netem_profiles.py"
    config = project / "sacf_rl" / "configs" / "network_profiles.yaml"
    output = project / "artifacts" / "validation"
    script.parent.mkdir(parents=True)
    config.parent.mkdir(parents=True)
    monkeypatch.chdir(project)
    monkeypatch.setattr(validator, "__file__", str(script))
    monkeypatch.setattr(validator.platform, "system", lambda: "Linux")
    monkeypatch.setattr(validator.platform, "release", lambda: "fixture-microsoft-wsl2")
    profiles = {
        name: NetworkProfile(name, ()) for name in validator.REQUIRED_PROFILES
    }
    config_binding = {
        "path": "sacf_rl/configs/network_profiles.yaml",
        "absolute_path": config.resolve().as_posix(),
        "bytes": 0,
        "sha256": "a" * 64,
    }
    preflight = {
        "project_root": project.resolve().as_posix(),
        "git_state": {
            "commit": COMMIT,
            "branch": "main",
            "dirty": False,
            "porcelain": [],
        },
        "git_ignore_policy": _ignore_policy(),
        "source_set": {},
        "profiles_config": config_binding,
        "tc": {},
        "network_toolchain": {},
    }
    captured: dict[str, object] = {}
    ignore_preflight: list[tuple[str, ...]] = []

    def invocation_spy(
        args: object,
        selected: object,
        *,
        argv_exact: object,
        cwd: object,
    ) -> dict[str, object]:
        captured.update(
            {
                "profiles_config": args.profiles_config,
                "output": args.output,
                "profiles": tuple(selected),
                "seed": args.seed,
                "probe_count": args.probe_count,
                "hold_full_duration": args.hold_full_duration,
                "argv_exact": list(argv_exact),
                "cwd": cwd,
            }
        )
        return {"arguments": captured}

    monkeypatch.setattr(
        validator, "_capture_preflight", lambda *_args, **_kwargs: preflight
    )
    monkeypatch.setattr(validator, "load_network_profiles", lambda _path: profiles)
    monkeypatch.setattr(validator, "_config_binding", lambda *_args, **_kwargs: config_binding)
    monkeypatch.setattr(validator, "_invocation_record", invocation_spy)
    def ignore_preflight_spy(
        _project: Path,
        checked_output: Path,
        *,
        relative_paths: object = (),
    ) -> None:
        assert checked_output == output.resolve()
        assert not checked_output.exists()
        ignore_preflight.append(tuple(relative_paths))

    monkeypatch.setattr(validator, "_assert_output_paths_unignored", ignore_preflight_spy)
    monkeypatch.setattr(
        validator, "_assert_git_ignore_policy_unchanged", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(
        validator,
        "_assert_no_untracked_files_hidden_by_mutable_ignores",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        validator,
        "_validate_profile",
        lambda profile, **_kwargs: {"profile": profile.name, "status": "PASS"},
    )
    monkeypatch.setattr(validator, "_assert_preflight_unchanged", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        validator,
        "_write_root_manifest",
        lambda *_args, **_kwargs: {
            "manifest_hash": "b" * 64,
            "formal_gate_eligible": True,
            "formal_gate_reasons": [],
        },
    )
    monkeypatch.setattr(
        validator,
        "verify_profile_validation_root",
        lambda *_args, **_kwargs: {"manifest_hash": "b" * 64},
    )
    assert validator.main(
        ["--output", str(output), "--hold-full-duration"]
    ) == 0
    assert captured["profiles_config"] == config.resolve()
    assert captured["output"] == output.resolve()
    assert captured["profiles"] == validator.REQUIRED_PROFILES
    assert captured["seed"] == 20260729
    assert captured["probe_count"] == 20
    assert captured["hold_full_duration"] is True
    assert len(ignore_preflight) == 1
    assert len(ignore_preflight[0]) == 58
    assert validator.ROOT_MANIFEST_NAME in ignore_preflight[0]


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--profiles-config", FAKE_CONFIG),
        ("--output", FAKE_OUTPUT),
        ("--profiles", "stable_good"),
        ("--seed", "20260729"),
        ("--probe-count", "20"),
    ],
)
def test_duplicate_exact_option_is_rejected_after_resign(
    formal_root: Path, flag: str, value: str
) -> None:
    manifest = _json(formal_root / validator.ROOT_MANIFEST_NAME)
    invocation = manifest["invocation"]
    assert isinstance(invocation, dict)
    exact = invocation["argv_exact"]
    process = invocation["process_argv_exact"]
    assert isinstance(exact, list) and isinstance(process, list)
    exact.extend([flag, value])
    process.extend([flag, value])
    _write_json(formal_root / validator.ROOT_MANIFEST_NAME, manifest)
    _resign(formal_root)
    with pytest.raises(RuntimeError, match="exact argv"):
        validator.verify_profile_validation_root(
            formal_root,
            expected_commit=COMMIT,
            verify_live_bindings=False,
        )


def test_expected_condition_commands_match_absolute_topology_argv() -> None:
    topology = LinuxNetemTopology(prefix="nv00", apply=False)
    topology.capability = NetemCapability(
        True,
        True,
        True,
        FAKE_IP,
        FAKE_TC,
        "",
        FAKE_PING,
        FAKE_SYSCTL,
        FAKE_ETHTOOL,
    )
    conditions = NetworkConditions(
        bandwidth_mbps=7.0,
        delay_ms=30.0,
        loss_rate=0.02,
        jitter_ms=4.0,
        reorder_rate=0.003,
        duplicate_rate=0.001,
    )
    seed = 12345
    actual = [list(command) for command in topology.condition_commands(
        conditions, random_seed=seed
    )]
    expected = validator._expected_condition_commands(
        prefix="nv00",
        conditions={
            "bandwidth_mbps": conditions.bandwidth_mbps,
            "delay_ms": conditions.delay_ms,
            "loss_rate": conditions.loss_rate,
            "jitter_ms": conditions.jitter_ms,
            "reorder_rate": conditions.reorder_rate,
            "duplicate_rate": conditions.duplicate_rate,
        },
        random_seed=seed,
        tc_path=FAKE_TC,
        ip_path=FAKE_IP,
    )
    assert actual == expected


def test_git_ignore_preflight_covers_exact_future_formal_tree() -> None:
    profiles = load_network_profiles(CONFIG)
    plan = validator._resolved_profile_plan(profiles, validator.REQUIRED_PROFILES)
    paths = set(validator._expected_output_relative_paths(plan))
    assert len(paths) == 76
    assert {validator.ROOT_MANIFEST_NAME, "summary.json"}.issubset(paths)
    for name, document in zip(
        validator.REQUIRED_PROFILES, plan["profiles"], strict=True
    ):
        assert isinstance(document, dict)
        segments = document["segments"]
        assert isinstance(segments, list)
        expected = {
            name,
            f"{name}/{validator.ROOT_MANIFEST_NAME}",
            f"{name}/requested_profile.yaml",
            f"{name}/qdisc_before.txt",
            f"{name}/qdisc_during.txt",
            f"{name}/qdisc_after.txt",
            f"{name}/probe.jsonl",
            f"{name}/cleanup.txt",
            *(f"{name}/segment-{index:02d}.json" for index in range(len(segments))),
        }
        assert expected.issubset(paths)


def test_wrong_expected_commit_fails(formal_root: Path) -> None:
    with pytest.raises(RuntimeError, match="expected commit"):
        validator.verify_profile_validation_root(
            formal_root, expected_commit="f" * 40, verify_live_bindings=False
        )


@pytest.mark.parametrize("case", ["seed", "qdisc", "offload", "duration"])
def test_segment_semantic_tamper_fails_after_full_resign(formal_root: Path, case: str) -> None:
    def mutate(segment: dict[str, object]) -> None:
        if case == "seed":
            segment["netem_seed"] = int(segment["netem_seed"]) + 1
        elif case == "qdisc":
            attestation = segment["condition_attestation"]
            assert isinstance(attestation, dict)
            rows = attestation["qdisc_seed_attestation"]
            assert isinstance(rows, dict)
            row = rows["server_to_client"]
            assert isinstance(row, dict)
            row["raw"] = str(row["raw"]).replace("rate 50.000000Mbit", "rate 49.000000Mbit")
            attestation["qdisc"] = "\n".join(str(rows[name]["raw"]) for name in (
                "server_to_client", "client_to_server"
            ))
        elif case == "offload":
            attestation = segment["condition_attestation"]
            assert isinstance(attestation, dict)
            offloads = attestation["offloads"]
            assert isinstance(offloads, dict)
            row = offloads["client_endpoint"]
            assert isinstance(row, dict)
            row["after_raw"] = str(row["after_raw"]).replace(
                "tcp-segmentation-offload: off", "tcp-segmentation-offload: on"
            )
        else:
            segment["hold_completed_monotonic_ns"] = int(segment["applied_monotonic_ns"]) + 1
            segment["held_duration_s"] = 1e-9

    _rewrite_segment_and_probe(formal_root, "stable_good", 0, mutate)
    with pytest.raises(RuntimeError):
        validator.verify_profile_validation_root(formal_root, verify_live_bindings=False)


def test_cleanup_tamper_fails_after_full_resign(formal_root: Path) -> None:
    cleanup_path = formal_root / "stable_good" / "cleanup.txt"
    cleanup = _json(cleanup_path)
    cleanup["owned_namespaces"] = []
    _write_json(cleanup_path, cleanup)
    _resign(formal_root)
    with pytest.raises(RuntimeError, match="cleanup"):
        validator.verify_profile_validation_root(formal_root, verify_live_bindings=False)


def test_extra_file_fails_even_when_added_to_signed_closure(formal_root: Path) -> None:
    (formal_root / "stable_good" / ".hidden-extra").write_text("extra", encoding="utf-8")
    _resign(formal_root)
    with pytest.raises(RuntimeError, match="artifact set"):
        validator.verify_profile_validation_root(formal_root, verify_live_bindings=False)


def test_extra_empty_directory_is_rejected(formal_root: Path) -> None:
    (formal_root / "empty-extra").mkdir()
    with pytest.raises(RuntimeError, match="directory set"):
        validator.verify_profile_validation_root(formal_root, verify_live_bindings=False)


def test_child_whitespace_change_breaks_raw_hash(formal_root: Path) -> None:
    child = formal_root / "stable_good" / validator.ROOT_MANIFEST_NAME
    child.write_bytes(child.read_bytes() + b" \n")
    with pytest.raises(RuntimeError, match="closure|raw hash"):
        validator.verify_profile_validation_root(formal_root, verify_live_bindings=False)


def test_summary_tamper_fails_after_root_resign(formal_root: Path) -> None:
    summary_path = formal_root / "summary.json"
    summary = _json(summary_path)
    summary["seed"] = 1
    _write_json(summary_path, summary)
    _resign(formal_root, rewrite_children=False)
    with pytest.raises(RuntimeError, match="summary"):
        validator.verify_profile_validation_root(formal_root, verify_live_bindings=False)


def test_extra_root_field_fails_even_when_manifest_hash_is_resigned(formal_root: Path) -> None:
    path = formal_root / validator.ROOT_MANIFEST_NAME
    manifest = _json(path)
    manifest["passed"] = True
    manifest.pop("manifest_hash")
    manifest["manifest_hash"] = domain_hash(validator.ROOT_MANIFEST_HASH_DOMAIN, manifest)
    _write_json(path, manifest)
    with pytest.raises(RuntimeError, match="fields differ"):
        validator.verify_profile_validation_root(formal_root, verify_live_bindings=False)


@pytest.mark.parametrize("target", ["script", "config"])
def test_repathed_exact_invocation_fails_after_resign(formal_root: Path, target: str) -> None:
    path = formal_root / validator.ROOT_MANIFEST_NAME
    manifest = _json(path)
    invocation = manifest["invocation"]
    assert isinstance(invocation, dict)
    exact = invocation["argv_exact"]
    normalized = invocation["argv_normalized"]
    arguments = invocation["arguments"]
    process = invocation["process_argv_exact"]
    assert isinstance(exact, list) and isinstance(normalized, list)
    assert isinstance(arguments, dict) and isinstance(process, list)
    if target == "script":
        forged = "/project/other/validate_wsl2_netem_profiles.py"
        old = exact[0]
        exact[0] = forged
        normalized[0] = forged
        process[process.index(old)] = forged
    else:
        forged = "/project/other.yaml"
        exact[exact.index("--profiles-config") + 1] = forged
        normalized[normalized.index("--profiles-config") + 1] = forged
        process[process.index(FAKE_CONFIG)] = forged
        arguments["profiles_config"] = forged
    manifest.pop("manifest_hash")
    manifest["manifest_hash"] = domain_hash(validator.ROOT_MANIFEST_HASH_DOMAIN, manifest)
    _write_json(path, manifest)
    with pytest.raises(RuntimeError):
        validator.verify_profile_validation_root(formal_root, verify_live_bindings=False)


def test_diagnostic_subset_verifies_but_is_not_formal(tmp_path: Path) -> None:
    root = _build_root(
        tmp_path / "subset", selected=(validator.REQUIRED_PROFILES[0],), hold=False
    )
    manifest = validator.verify_profile_validation_root(root, verify_live_bindings=False)
    assert manifest["formal_gate_eligible"] is False
    with pytest.raises(RuntimeError, match="not formal-gate eligible"):
        validator.verify_profile_validation_root(
            root, verify_live_bindings=False, require_formal_eligible=True
        )


def test_failed_partial_child_retains_a_verifiable_nonformal_envelope(
    formal_root: Path,
) -> None:
    profile = "stable_good"
    child_path = formal_root / profile / validator.ROOT_MANIFEST_NAME
    child = _json(child_path)
    for path in (formal_root / profile).glob("segment-*.json"):
        path.unlink()
    (formal_root / profile / "probe.jsonl").write_bytes(b"")
    (formal_root / profile / "qdisc_during.txt").write_bytes(b"")
    child.update(
        {
            "status": "FAIL",
            "error": "RuntimeError: controlled partial fixture",
            "segments_validated": 0,
            "full_duration_verified": False,
            "held_duration_s_total": 0,
        }
    )
    _write_json(child_path, child)
    _resign(formal_root)
    verified = validator.verify_profile_validation_root(
        formal_root, verify_live_bindings=False
    )
    assert verified["formal_gate_eligible"] is False
    assert "child_profile_not_pass" in verified["formal_gate_reasons"]


def test_symlink_directory_is_rejected(formal_root: Path) -> None:
    try:
        os.symlink(formal_root / "stable_good", formal_root / "linked-profile", target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")
    with pytest.raises(RuntimeError, match="symlink"):
        validator.verify_profile_validation_root(formal_root, verify_live_bindings=False)


def test_dirty_preflight_fails_closed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        validator,
        "git_state",
        lambda _root: {"commit": COMMIT, "branch": "main", "dirty": True, "porcelain": [" M x"]},
    )
    with pytest.raises(RuntimeError, match="clean HEAD"):
        validator._capture_preflight(
            tmp_path,
            tmp_path / "profiles.yaml",
            output_root=tmp_path / "artifacts" / "run",
        )


@pytest.mark.parametrize("changed", ["source", "config", "tc", "toolchain"])
def test_end_preflight_detects_binding_mutation(
    changed: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    git = {"commit": COMMIT, "branch": "main", "dirty": False, "porcelain": []}
    source = {"hash": "source"}
    config = {"absolute_path": "/project/config.yaml", "hash": "config"}
    tc = {"hash": "tc"}
    toolchain = {"hash": "toolchain"}
    preflight = {
        "project_root": tmp_path.resolve().as_posix(),
        "git_state": git,
        "git_ignore_policy": _ignore_policy(),
        "source_set": source,
        "profiles_config": config,
        "tc": tc,
        "network_toolchain": toolchain,
    }
    monkeypatch.setattr(validator, "git_state", lambda _root: git)
    monkeypatch.setattr(validator, "_git_ignore_policy", lambda _root: _ignore_policy())
    monkeypatch.setattr(validator, "_assert_output_paths_unignored", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        validator, "_assert_git_unchanged_except_output", lambda *_args, **_kwargs: None
    )
    monkeypatch.setattr(validator, "_git_output", lambda _root, *_args: b"")
    monkeypatch.setattr(validator, "detect_netem_capability", lambda: object())
    monkeypatch.setattr(
        validator, "_source_set", lambda _root: {"hash": "changed"} if changed == "source" else source
    )
    monkeypatch.setattr(
        validator,
        "_config_binding",
        lambda _path, project_root: {"hash": "changed"} if changed == "config" else config,
    )
    monkeypatch.setattr(
        validator,
        "_tc_binding",
        lambda **_kwargs: {"hash": "changed"} if changed == "tc" else tc,
    )
    monkeypatch.setattr(
        validator,
        "_network_toolchain_binding",
        lambda _tc, **_kwargs: {"hash": "changed"} if changed == "toolchain" else toolchain,
    )
    with pytest.raises(RuntimeError, match="changed"):
        validator._assert_preflight_unchanged(
            preflight, output_root=tmp_path / "artifacts" / "run"
        )


def test_scoped_git_allows_only_untracked_files_inside_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = {"commit": COMMIT, "branch": "main", "dirty": False, "porcelain": []}
    monkeypatch.setattr(validator, "git_state", lambda _root: dict(recorded))
    output = tmp_path / "artifacts" / "run"
    (output / "sub").mkdir(parents=True)
    (output / "a.json").write_text("{}\n", encoding="utf-8")
    (output / "sub" / "b.txt").write_text("evidence\n", encoding="utf-8")

    def git_output(_root: Path, *args: str) -> bytes:
        if args[0] == "status":
            return b""
        return b"artifacts/run/a.json\0artifacts/run/sub/b.txt\0"

    monkeypatch.setattr(validator, "_git_output", git_output)
    monkeypatch.setattr(
        validator,
        "_assert_no_untracked_files_hidden_by_mutable_ignores",
        lambda *_args, **_kwargs: None,
    )
    validator._assert_git_unchanged_except_output(
        recorded,
        project_root=tmp_path,
        output_root=output,
        ignore_policy=_ignore_policy(),
    )


def test_scoped_git_rejects_untracked_output_prefix_sibling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = {"commit": COMMIT, "branch": "main", "dirty": False, "porcelain": []}
    monkeypatch.setattr(validator, "git_state", lambda _root: dict(recorded))
    monkeypatch.setattr(
        validator,
        "_git_output",
        lambda _root, *args: b"" if args[0] == "status" else b"artifacts/run-evil/x\0",
    )
    monkeypatch.setattr(
        validator,
        "_assert_no_untracked_files_hidden_by_mutable_ignores",
        lambda *_args, **_kwargs: None,
    )
    with pytest.raises(RuntimeError, match="outside"):
        validator._assert_git_unchanged_except_output(
            recorded,
            project_root=tmp_path,
            output_root=tmp_path / "artifacts" / "run",
            ignore_policy=_ignore_policy(),
        )


def test_scoped_git_rejects_tracked_change_even_inside_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorded = {"commit": COMMIT, "branch": "main", "dirty": False, "porcelain": []}
    monkeypatch.setattr(validator, "git_state", lambda _root: dict(recorded))
    monkeypatch.setattr(
        validator,
        "_git_output",
        lambda _root, *args: b" M tracked.txt\0" if args[0] == "status" else b"",
    )
    monkeypatch.setattr(
        validator,
        "_assert_no_untracked_files_hidden_by_mutable_ignores",
        lambda *_args, **_kwargs: None,
    )
    with pytest.raises(RuntimeError, match="tracked"):
        validator._assert_git_unchanged_except_output(
            recorded,
            project_root=tmp_path,
            output_root=tmp_path / "artifacts" / "run",
            ignore_policy=_ignore_policy(),
        )


def test_profile_hold_clock_starts_after_condition_apply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Clock:
        value = 1_000_000_000
        sleeps: list[float] = []

        @classmethod
        def monotonic_ns(cls) -> int:
            return cls.value

        @classmethod
        def sleep(cls, seconds: float) -> None:
            cls.sleeps.append(seconds)
            cls.value += round(seconds * 1_000_000_000)

    conditions = NetworkConditions(
        bandwidth_mbps=5.0,
        delay_ms=10.0,
        loss_rate=0.01,
        jitter_ms=1.0,
        reorder_rate=0.0,
        duplicate_rate=0.0,
    )
    profile = NetworkProfile(
        "clock_fixture", (NetworkSegment(0.0, 1.0, conditions),)
    )
    prefix = "nv00"
    real_topology = validator.LinuxNetemTopology
    capability = _seed_capability(prefix)
    namespaces = [f"{prefix}c", f"{prefix}r", f"{prefix}s"]
    veths = [f"{prefix}c0", f"{prefix}rc", f"{prefix}s0", f"{prefix}rs"]

    class FakeTopology:
        server_ip = "10.241.2.2"
        directional_seeds = staticmethod(real_topology.directional_seeds)

        def __init__(self, prefix: str, *, apply: bool) -> None:
            assert apply is True
            self.prefix = prefix
            self.router = f"{prefix}r"
            self.client = f"{prefix}c"
            self.tc_binary = FAKE_TC
            self.capability = SimpleNamespace(ip_path=FAKE_IP)
            self._seed = 0

        def __enter__(self) -> "FakeTopology":
            return self

        @property
        def seed_capability_evidence(self) -> dict[str, object]:
            return capability

        @property
        def ip_binary(self) -> str:
            return FAKE_IP

        @property
        def tool_paths(self) -> dict[str, str]:
            return {
                "ip": FAKE_IP,
                "tc": FAKE_TC,
                "ping": FAKE_PING,
                "sysctl": FAKE_SYSCTL,
                "ethtool": FAKE_ETHTOOL,
            }

        @property
        def cleanup_evidence(self) -> dict[str, object]:
            return {
                "attempts": [
                    *(
                        {"kind": "root_veth", "name": name, "returncode": 1, "stderr": "absent"}
                        for name in reversed(veths)
                    ),
                    *(
                        {"kind": "namespace", "name": name, "returncode": 0, "stderr": ""}
                        for name in reversed(namespaces)
                    ),
                ],
                "owned_namespaces": namespaces,
                "owned_veths": veths,
                "remaining_owned_namespaces": [],
                "remaining_root_veths": [],
                "verified": True,
            }

        def apply_conditions(self, _conditions: object, *, random_seed: int) -> None:
            self._seed = random_seed
            Clock.value += 200_000_000

        def condition_attestation(self) -> dict[str, object]:
            return {"seed_capability": capability, "qdisc": "fixture qdisc"}

        def condition_commands(
            self, applied: object, *, random_seed: int
        ) -> tuple[tuple[str, ...], ...]:
            assert isinstance(applied, NetworkConditions)
            return tuple(
                tuple(row)
                for row in validator._expected_condition_commands(
                    prefix=prefix,
                    conditions={
                        "bandwidth_mbps": applied.bandwidth_mbps,
                        "delay_ms": applied.delay_ms,
                        "loss_rate": applied.loss_rate,
                        "jitter_ms": applied.jitter_ms,
                        "reorder_rate": applied.reorder_rate,
                        "duplicate_rate": applied.duplicate_rate,
                    },
                    random_seed=random_seed,
                    tc_path=FAKE_TC,
                    ip_path=FAKE_IP,
                )
            )

        def execute(self, _namespace: str, command: object, **_kwargs: object) -> SimpleNamespace:
            assert isinstance(command, tuple)
            if command and command[0] == FAKE_PING:
                Clock.value += 300_000_000
                return SimpleNamespace(
                    returncode=0,
                    stdout=(
                        "20 packets transmitted, 20 received, 0% packet loss\n"
                        "rtt min/avg/max/mdev = 1.000/2.000/3.000/0.100 ms\n"
                    ),
                    stderr="",
                )
            return SimpleNamespace(returncode=0, stdout="qdisc noqueue\n", stderr="")

        def cleanup(self) -> None:
            return None

    monkeypatch.setattr(validator, "LinuxNetemTopology", FakeTopology)
    monkeypatch.setattr(validator.time, "monotonic_ns", Clock.monotonic_ns)
    monkeypatch.setattr(validator.time, "sleep", Clock.sleep)
    monkeypatch.setattr(
        validator.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    output = tmp_path / "clock"
    output.mkdir()
    result = validator._validate_profile(
        profile,
        output=output,
        base_seed=20260729,
        hold_full_duration=True,
        probe_count=20,
        prefix=prefix,
        tc_binding=_tc(),
        network_toolchain=_toolchain(),
    )
    assert result["status"] == "PASS", result
    segment = _json(output / profile.name / "segment-00.json")
    assert (
        int(segment["applied_monotonic_ns"])
        - int(segment["transition_started_monotonic_ns"])
    ) == 200_000_000
    assert (
        int(segment["hold_completed_monotonic_ns"])
        - int(segment["applied_monotonic_ns"])
    ) == 1_000_000_000
    assert Clock.sleeps == pytest.approx([0.7])


def test_toolchain_mismatch_is_rejected_before_topology_enter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class MismatchedTopology:
        entered = False

        def __init__(self, prefix: str, *, apply: bool) -> None:
            assert apply is True
            self.prefix = prefix

        @property
        def tool_paths(self) -> dict[str, str]:
            paths = validator._toolchain_paths(_toolchain())
            paths["ip"] = "/tmp/unbound-ip"
            return paths

        def __enter__(self) -> "MismatchedTopology":
            type(self).entered = True
            raise AssertionError("unbound topology must not enter")

        @property
        def seed_capability_evidence(self) -> dict[str, object]:
            return {}

        @property
        def cleanup_evidence(self) -> dict[str, object]:
            return {}

        def cleanup(self) -> None:
            return None

    monkeypatch.setattr(validator, "LinuxNetemTopology", MismatchedTopology)
    monkeypatch.setattr(
        validator.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    profile = NetworkProfile(
        "mismatch_fixture",
        (
            NetworkSegment(
                0.0,
                1.0,
                NetworkConditions(5.0, 10.0, 0.01, 1.0, 0.0, 0.0),
            ),
        ),
    )
    output = tmp_path / "mismatch"
    output.mkdir()
    result = validator._validate_profile(
        profile,
        output=output,
        base_seed=20260729,
        hold_full_duration=True,
        probe_count=20,
        prefix="nv00",
        tc_binding=_tc(),
        network_toolchain=_toolchain(),
    )
    assert result["status"] == "FAIL"
    assert "pinned network toolchain" in str(result["error"])
    assert MismatchedTopology.entered is False


def test_qdisc_query_failure_produces_self_verifying_fail_child(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prefix = "nv00"
    capability = _seed_capability(prefix)

    class FailingQdiscTopology:
        router = f"{prefix}r"
        client = f"{prefix}c"
        server_ip = "10.241.2.2"
        tc_binary = FAKE_TC

        def __init__(self, prefix: str, *, apply: bool) -> None:
            assert prefix == "nv00"
            assert apply is True
            self.prefix = prefix

        @property
        def tool_paths(self) -> dict[str, str]:
            return validator._toolchain_paths(_toolchain())

        @property
        def ip_binary(self) -> str:
            return FAKE_IP

        @property
        def seed_capability_evidence(self) -> dict[str, object]:
            return capability

        @property
        def cleanup_evidence(self) -> dict[str, object]:
            return {
                "attempts": [],
                "owned_namespaces": [],
                "owned_veths": [],
                "remaining_owned_namespaces": [],
                "remaining_root_veths": [],
                "verified": True,
            }

        def __enter__(self) -> "FailingQdiscTopology":
            return self

        def execute(self, *_args: object, **_kwargs: object) -> SimpleNamespace:
            return SimpleNamespace(
                returncode=1,
                stdout="",
                stderr="synthetic qdisc query failure",
            )

        def cleanup(self) -> None:
            return None

    monkeypatch.setattr(validator, "LinuxNetemTopology", FailingQdiscTopology)
    monkeypatch.setattr(
        validator.subprocess,
        "run",
        lambda *_args, **_kwargs: SimpleNamespace(returncode=0, stdout="", stderr=""),
    )
    profile = NetworkProfile(
        "qdisc_failure_fixture",
        (
            NetworkSegment(
                0.0,
                1.0,
                NetworkConditions(5.0, 10.0, 0.01, 1.0, 0.0, 0.0),
            ),
        ),
    )
    output = tmp_path / "qdisc-failure"
    output.mkdir()
    result = validator._validate_profile(
        profile,
        output=output,
        base_seed=20260729,
        hold_full_duration=True,
        probe_count=20,
        prefix=prefix,
        tc_binding=_tc(),
        network_toolchain=_toolchain(),
    )
    assert result["status"] == "FAIL"
    assert "pre-apply qdisc query failed" in str(result["error"])
    child_relative = f"{profile.name}/{validator.ROOT_MANIFEST_NAME}"
    snapshot_files, snapshot_contents = validator._snapshot_tree(output)
    child_payload = json.loads(snapshot_contents[child_relative])
    child_record = snapshot_files[child_relative]
    registration = {
        "profile": profile.name,
        "path": child_relative,
        "bytes": child_record["bytes"],
        "raw_sha256": child_record["sha256"],
        "canonical_sha256": validator._canonical_sha256(child_payload),
    }
    verified = validator._verify_child_manifest(
        output,
        registration,
        validator._profile_document(profile),
        snapshot_files=snapshot_files,
        snapshot_contents=snapshot_contents,
        hold_full_duration=True,
        tc=_tc(),
        network_toolchain=_toolchain(),
        root_seed=20260729,
        topology_prefix=prefix,
        probe_count=20,
    )
    assert verified["status"] == "FAIL"
    assert verified["segments_validated"] == 0
