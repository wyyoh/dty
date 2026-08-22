from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from sacf_rl.experiments import netem
from sacf_rl.experiments.netem import (
    LinuxNetemTopology,
    NetemCapability,
    NetemNamespace,
    detect_netem_capability,
)
from sacf_rl.rl.network import NetworkConditions


BARE_TOOLS = {"ip", "tc", "ping", "sysctl", "ethtool"}


def _capability(tmp_path: Path) -> NetemCapability:
    del tmp_path  # the execution contract is POSIX even when pytest runs on Windows
    tools = "/opt/nondefault-tools"
    return NetemCapability(
        supported=True,
        is_linux=True,
        is_root=True,
        ip_path=f"{tools}/ip-bound",
        tc_path=f"{tools}/tc-bound",
        reason="",
        ping_path=f"{tools}/ping-bound",
        sysctl_path=f"{tools}/sysctl-bound",
        ethtool_path=f"{tools}/ethtool-bound",
    )


def _conditions() -> NetworkConditions:
    return NetworkConditions(
        bandwidth_mbps=8.0,
        delay_ms=75.0,
        loss_rate=0.04,
        jitter_ms=10.0,
        reorder_rate=0.01,
        duplicate_rate=0.002,
    )


def _assert_no_bare_tools(commands: list[tuple[str, ...]]) -> None:
    assert commands
    assert all(BARE_TOOLS.isdisjoint(command) for command in commands)


def test_detect_capability_resolves_every_discovered_tool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    discovered = {
        name: str(tmp_path / "discovery" / f"{name}-nondefault")
        for name in BARE_TOOLS
    }
    monkeypatch.delenv("SACF_TC_BINARY", raising=False)
    monkeypatch.setattr(netem.platform, "system", lambda: "Linux")
    monkeypatch.setattr(netem.os, "geteuid", lambda: 0, raising=False)
    monkeypatch.setattr(netem.shutil, "which", lambda name: discovered.get(name))

    capability = detect_netem_capability()

    assert capability.supported is True
    assert capability.ip_path == str(Path(discovered["ip"]).resolve())
    assert capability.tc_path == str(Path(discovered["tc"]).resolve())
    assert capability.ping_path == str(Path(discovered["ping"]).resolve())
    assert capability.sysctl_path == str(Path(discovered["sysctl"]).resolve())
    assert capability.ethtool_path == str(Path(discovered["ethtool"]).resolve())


def test_namespace_and_topology_plans_use_only_bound_absolute_tools(
    tmp_path: Path,
) -> None:
    capability = _capability(tmp_path)
    assert capability.ip_path is not None
    assert capability.tc_path is not None
    assert capability.ping_path is not None
    assert capability.sysctl_path is not None
    assert capability.ethtool_path is not None

    namespace = NetemNamespace("boundns", apply=False)
    namespace.capability = capability
    namespace_commands = [
        *namespace.setup_commands(),
        namespace.condition_command(_conditions()),
        *namespace.cleanup_commands(),
    ]
    _assert_no_bare_tools(namespace_commands)
    assert all(command[0] in {capability.ip_path, capability.tc_path} for command in namespace_commands)
    nested_namespace = [
        command for command in namespace.setup_commands() if command[1:3] == ("netns", "exec")
    ]
    assert nested_namespace
    assert all(command[0] == capability.ip_path and command[4] == capability.ip_path for command in nested_namespace)

    topology = LinuxNetemTopology("bound", apply=False)
    topology.capability = capability
    setup = list(topology.setup_commands())
    offload = list(topology.offload_commands())
    condition = list(topology.condition_commands(_conditions(), random_seed=20260822))
    cleanup = list(topology.cleanup_commands())
    ping = topology.namespace_command(
        topology.client, ("ping", "-c", "1", topology.server_ip)
    )
    commands = [*setup, *offload, *condition, *cleanup, ping]

    assert topology.tool_paths == {
        "ip": capability.ip_path,
        "tc": capability.tc_path,
        "ping": capability.ping_path,
        "sysctl": capability.sysctl_path,
        "ethtool": capability.ethtool_path,
    }
    _assert_no_bare_tools(commands)
    assert all(command[0] == capability.ip_path for command in commands)
    assert all(command[4] == capability.ethtool_path for command in offload)
    assert all(command[4] == capability.tc_path for command in condition)
    assert ping[4] == capability.ping_path
    sysctl = next(command for command in setup if "net.ipv4.ip_forward=1" in command)
    assert sysctl[4] == capability.sysctl_path


def test_execute_and_cleanup_dispatch_bound_absolute_tools(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capability = _capability(tmp_path)
    assert capability.ip_path is not None
    assert capability.ping_path is not None
    topology = LinuxNetemTopology("runtime", apply=True)
    topology.capability = capability
    topology._created = True
    topology._owned_names = [topology.client, topology.router, topology.server]
    topology._owned_links = ["runtimec0", "runtimerc", "runtimes0", "runtimers"]
    execute_calls: list[tuple[str, ...]] = []

    def fake_subprocess_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        execute_calls.append(tuple(command))
        return subprocess.CompletedProcess(command, 0, "probe\n", "")

    monkeypatch.setattr(netem.subprocess, "run", fake_subprocess_run)
    topology.execute(topology.client, ("ping", "-c", "1", topology.server_ip))
    assert execute_calls == [
        (
            capability.ip_path,
            "netns",
            "exec",
            topology.client,
            capability.ping_path,
            "-c",
            "1",
            topology.server_ip,
        )
    ]

    cleanup_calls: list[tuple[str, ...]] = []

    def fake_run(
        command: tuple[str, ...], *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        cleanup_calls.append(command)
        returncode = 1 if command[1:3] == ("link", "show") else 0
        return subprocess.CompletedProcess(command, returncode, "", "")

    monkeypatch.setattr(topology, "_run", fake_run)
    topology.cleanup()

    _assert_no_bare_tools(cleanup_calls)
    assert all(command[0] == capability.ip_path for command in cleanup_calls)
    assert topology.cleanup_evidence["verified"] is True


def test_condition_and_seed_probe_contracts_use_bound_ip_and_tc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capability = _capability(tmp_path)
    assert capability.ip_path is not None
    assert capability.tc_path is not None
    topology = LinuxNetemTopology("seeded", apply=True)
    topology.capability = capability

    condition_commands = list(
        topology.condition_commands(_conditions(), random_seed=20260822)
    )
    assert len(condition_commands) == 2
    assert all(command[0] == capability.ip_path for command in condition_commands)
    assert all(command[4] == capability.tc_path for command in condition_commands)
    _assert_no_bare_tools(condition_commands)

    calls: list[tuple[str, ...]] = []

    def fake_run(
        command: tuple[str, ...], *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command == (capability.tc_path, "-V"):
            return subprocess.CompletedProcess(command, 0, "tc fixture\n", "")
        if command[-1] == "help":
            return subprocess.CompletedProcess(command, 2, "", "Usage: seed SEED\n")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(topology, "_run", fake_run)
    monkeypatch.setattr(netem, "_sha256_path", lambda _path: "a" * 64)
    topology._probe_netem_seed_support()

    evidence = topology.seed_capability_evidence
    help_command = tuple(evidence["userspace_help_command"])
    probe_command = tuple(evidence["probe_command"])
    assert help_command[0] == capability.ip_path
    assert help_command[4] == capability.tc_path
    assert probe_command[0] == capability.ip_path
    assert probe_command[4] == capability.tc_path
    assert evidence["seed_syntax_supported"] is True
    _assert_no_bare_tools(calls)


def test_setup_failure_tracks_ownership_with_absolute_ip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capability = _capability(tmp_path)
    assert capability.ip_path is not None
    topology = LinuxNetemTopology("owned", apply=True)
    topology.capability = capability
    calls: list[tuple[str, ...]] = []

    def fake_run(
        command: tuple[str, ...], *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        if command[1:4] == ("link", "add", "owneds0"):
            raise subprocess.CalledProcessError(2, command)
        returncode = 1 if command[1:3] == ("link", "show") else 0
        return subprocess.CompletedProcess(command, returncode, "", "")

    monkeypatch.setattr(topology, "_run", fake_run)
    with pytest.raises(subprocess.CalledProcessError):
        topology.__enter__()

    _assert_no_bare_tools(calls)
    assert all(command[0] == capability.ip_path for command in calls)
    assert (capability.ip_path, "link", "del", "ownedrc") in calls
    assert (capability.ip_path, "link", "del", "ownedc0") in calls
    assert (capability.ip_path, "netns", "del", "ownedc") in calls
    assert (capability.ip_path, "netns", "del", "ownedr") in calls
    assert (capability.ip_path, "netns", "del", "owneds") in calls


def test_first_setup_command_failure_publishes_empty_cleanup_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capability = _capability(tmp_path)
    assert capability.ip_path is not None
    topology = LinuxNetemTopology("fstfail", apply=True)
    topology.capability = capability
    calls: list[tuple[str, ...]] = []

    def fail_first(
        command: tuple[str, ...], *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        calls.append(command)
        raise subprocess.CalledProcessError(2, command)

    monkeypatch.setattr(topology, "_run", fail_first)
    with pytest.raises(subprocess.CalledProcessError):
        topology.__enter__()

    assert calls == [(capability.ip_path, "netns", "add", "fstfailc")]
    assert topology.cleanup_evidence == {
        "attempts": [],
        "owned_namespaces": [],
        "owned_veths": [],
        "remaining_owned_namespaces": [],
        "remaining_root_veths": [],
        "verified": True,
    }


def test_apply_mode_rejects_missing_absolute_tool_binding(tmp_path: Path) -> None:
    capability = _capability(tmp_path)
    topology = LinuxNetemTopology("missing", apply=True)
    topology.capability = replace(capability, ping_path=None)
    with pytest.raises(RuntimeError, match="absolute capability tool paths: ping"):
        topology.__enter__()


def test_apply_mode_accepts_linux_posix_paths_on_any_pytest_host(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    topology = LinuxNetemTopology("portable", apply=True)
    topology.capability = _capability(tmp_path)
    monkeypatch.setattr(topology, "setup_commands", lambda: ())
    monkeypatch.setattr(topology, "_disable_and_verify_offloads", lambda: None)
    monkeypatch.setattr(topology, "_probe_netem_seed_support", lambda: None)

    assert topology.__enter__() is topology
    assert topology.tool_paths["ip"].startswith("/opt/nondefault-tools/")
