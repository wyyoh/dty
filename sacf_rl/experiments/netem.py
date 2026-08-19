"""Namespace-scoped Linux netem with dry-run commands and owned cleanup."""

from __future__ import annotations

from dataclasses import dataclass
import os
import platform
import re
import shlex
import shutil
import subprocess
from typing import Sequence

from sacf_rl.rl.network import NetworkConditions


_NAME = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{0,14}$")


@dataclass(frozen=True, slots=True)
class NetemCapability:
    supported: bool
    is_linux: bool
    is_root: bool
    ip_path: str | None
    tc_path: str | None
    reason: str
    ping_path: str | None = None
    sysctl_path: str | None = None


def detect_netem_capability() -> NetemCapability:
    is_linux = platform.system() == "Linux"
    is_root = bool(is_linux and hasattr(os, "geteuid") and os.geteuid() == 0)
    ip_path = shutil.which("ip")
    tc_path = shutil.which("tc")
    ping_path = shutil.which("ping")
    sysctl_path = shutil.which("sysctl")
    reasons: list[str] = []
    if not is_linux:
        reasons.append("Linux is required")
    if is_linux and not is_root:
        reasons.append("root is required for an isolated network namespace")
    if not ip_path:
        reasons.append("ip command is unavailable")
    if not tc_path:
        reasons.append("tc command is unavailable")
    if not ping_path:
        reasons.append("ping command is unavailable")
    if not sysctl_path:
        reasons.append("sysctl command is unavailable")
    return NetemCapability(
        not reasons,
        is_linux,
        is_root,
        ip_path,
        tc_path,
        "; ".join(reasons),
        ping_path,
        sysctl_path,
    )


class NetemNamespace:
    """Create and delete only the explicitly owned namespace/veth pair."""

    def __init__(self, name: str = "sacfnet", *, apply: bool = False) -> None:
        if not _NAME.fullmatch(name):
            raise ValueError("namespace name must be 1..15 safe alphanumeric characters")
        self.name = name
        self.host_veth = f"v{name[:11]}h"
        self.ns_veth = f"v{name[:11]}n"
        self.apply = apply
        self.capability = detect_netem_capability()
        self._created = False

    def setup_commands(self) -> tuple[tuple[str, ...], ...]:
        return (
            ("ip", "netns", "add", self.name),
            ("ip", "link", "add", self.host_veth, "type", "veth", "peer", "name", self.ns_veth),
            ("ip", "link", "set", self.ns_veth, "netns", self.name),
            ("ip", "addr", "add", "10.231.0.1/24", "dev", self.host_veth),
            ("ip", "link", "set", self.host_veth, "up"),
            ("ip", "netns", "exec", self.name, "ip", "addr", "add", "10.231.0.2/24", "dev", self.ns_veth),
            ("ip", "netns", "exec", self.name, "ip", "link", "set", self.ns_veth, "up"),
            ("ip", "netns", "exec", self.name, "ip", "link", "set", "lo", "up"),
        )

    def condition_command(self, conditions: NetworkConditions) -> tuple[str, ...]:
        return (
            "tc", "qdisc", "replace", "dev", self.host_veth, "root", "netem",
            "rate", f"{conditions.bandwidth_mbps:.6f}mbit",
            "delay", f"{conditions.delay_ms:.3f}ms", f"{conditions.jitter_ms:.3f}ms",
            "loss", f"{conditions.loss_rate * 100:.6f}%",
            "reorder", f"{conditions.reorder_rate * 100:.6f}%",
            "duplicate", f"{conditions.duplicate_rate * 100:.6f}%",
        )

    def cleanup_commands(self) -> tuple[tuple[str, ...], ...]:
        return (
            ("ip", "link", "del", self.host_veth),
            ("ip", "netns", "del", self.name),
        )

    def printable_plan(self, conditions: NetworkConditions) -> str:
        commands = (*self.setup_commands(), self.condition_command(conditions), *self.cleanup_commands())
        return "\n".join(shlex.join(command) for command in commands)

    @staticmethod
    def _run(command: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            list(command),
            check=check,
            capture_output=True,
            text=True,
            timeout=30,
            shell=False,
        )

    def __enter__(self) -> "NetemNamespace":
        if not self.apply:
            return self
        if not self.capability.supported:
            raise RuntimeError(f"netem is unavailable: {self.capability.reason}")
        try:
            for command in self.setup_commands():
                self._run(command)
            self._created = True
        except (OSError, subprocess.SubprocessError):
            self.cleanup()
            raise
        return self

    def apply_conditions(self, conditions: NetworkConditions) -> None:
        if not self.apply:
            return
        if not self._created:
            raise RuntimeError("netem namespace is not active")
        self._run(self.condition_command(conditions))

    def cleanup(self) -> None:
        if not self._created:
            return
        for command in self.cleanup_commands():
            self._run(command, check=False)
        self._created = False

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.cleanup()


class LinuxNetemTopology:
    """Owned client-router-server namespaces with bidirectional shaping."""

    client_ip = "10.241.1.2"
    server_ip = "10.241.2.2"

    def __init__(self, prefix: str = "sacf", *, apply: bool = False) -> None:
        if not _NAME.fullmatch(prefix) or len(prefix) > 8:
            raise ValueError("topology prefix must be 1..8 safe alphanumeric characters")
        self.prefix = prefix
        self.client = f"{prefix}c"
        self.router = f"{prefix}r"
        self.server = f"{prefix}s"
        self.apply = apply
        self.capability = detect_netem_capability()
        self._created = False
        self._owned_names: list[str] = []

    @staticmethod
    def _ns(namespace: str, *command: str) -> tuple[str, ...]:
        return ("ip", "netns", "exec", namespace, *command)

    @staticmethod
    def _run(command: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            list(command),
            check=check,
            capture_output=True,
            text=True,
            timeout=30,
            shell=False,
        )

    def setup_commands(self) -> tuple[tuple[str, ...], ...]:
        return (
            ("ip", "netns", "add", self.client),
            ("ip", "netns", "add", self.router),
            ("ip", "netns", "add", self.server),
            ("ip", "link", "add", f"{self.prefix}c0", "type", "veth", "peer", "name", f"{self.prefix}rc"),
            ("ip", "link", "add", f"{self.prefix}s0", "type", "veth", "peer", "name", f"{self.prefix}rs"),
            ("ip", "link", "set", f"{self.prefix}c0", "netns", self.client),
            ("ip", "link", "set", f"{self.prefix}rc", "netns", self.router),
            ("ip", "link", "set", f"{self.prefix}s0", "netns", self.server),
            ("ip", "link", "set", f"{self.prefix}rs", "netns", self.router),
            self._ns(self.client, "ip", "link", "set", "lo", "up"),
            self._ns(self.router, "ip", "link", "set", "lo", "up"),
            self._ns(self.server, "ip", "link", "set", "lo", "up"),
            self._ns(self.client, "ip", "addr", "add", f"{self.client_ip}/24", "dev", f"{self.prefix}c0"),
            self._ns(self.router, "ip", "addr", "add", "10.241.1.1/24", "dev", f"{self.prefix}rc"),
            self._ns(self.server, "ip", "addr", "add", f"{self.server_ip}/24", "dev", f"{self.prefix}s0"),
            self._ns(self.router, "ip", "addr", "add", "10.241.2.1/24", "dev", f"{self.prefix}rs"),
            self._ns(self.client, "ip", "link", "set", f"{self.prefix}c0", "up"),
            self._ns(self.router, "ip", "link", "set", f"{self.prefix}rc", "up"),
            self._ns(self.server, "ip", "link", "set", f"{self.prefix}s0", "up"),
            self._ns(self.router, "ip", "link", "set", f"{self.prefix}rs", "up"),
            self._ns(self.client, "ip", "route", "add", "default", "via", "10.241.1.1"),
            self._ns(self.server, "ip", "route", "add", "default", "via", "10.241.2.1"),
            self._ns(self.router, "sysctl", "-w", "net.ipv4.ip_forward=1"),
        )

    def condition_commands(
        self,
        conditions: NetworkConditions,
        *,
        random_seed: int | None = None,
    ) -> tuple[tuple[str, ...], ...]:
        arguments = (
            "root", "netem", "limit", "20000",
            "rate", f"{conditions.bandwidth_mbps:.6f}mbit",
            "delay", f"{conditions.delay_ms:.3f}ms", f"{conditions.jitter_ms:.3f}ms",
            "loss", f"{conditions.loss_rate * 100:.6f}%", "25%",
            "reorder", f"{conditions.reorder_rate * 100:.6f}%",
            "duplicate", f"{conditions.duplicate_rate * 100:.6f}%",
        )
        if random_seed is not None:
            if not 1 <= random_seed <= 2_147_483_647:
                raise ValueError("netem random_seed must be in 1..2147483647")
            arguments += ("seed", str(random_seed))
        return tuple(
            self._ns(self.router, "tc", "qdisc", "replace", "dev", interface, *arguments)
            for interface in (f"{self.prefix}rc", f"{self.prefix}rs")
        )

    def cleanup_commands(self) -> tuple[tuple[str, ...], ...]:
        return tuple(("ip", "netns", "del", namespace) for namespace in (self.client, self.router, self.server))

    def execute(
        self,
        namespace: str,
        command: Sequence[str],
        *,
        check: bool = True,
        timeout: float = 300.0,
    ) -> subprocess.CompletedProcess[str]:
        if namespace not in {self.client, self.router, self.server}:
            raise ValueError("command target is not owned by this topology")
        if not self.apply or not self._created:
            raise RuntimeError("netem topology is not active")
        return subprocess.run(
            list(self._ns(namespace, *command)),
            check=check,
            capture_output=True,
            text=True,
            timeout=timeout,
            shell=False,
        )

    def namespace_command(self, namespace: str, command: Sequence[str]) -> tuple[str, ...]:
        if namespace not in {self.client, self.router, self.server}:
            raise ValueError("command target is not owned by this topology")
        return self._ns(namespace, *command)

    def apply_conditions(self, conditions: NetworkConditions, *, random_seed: int | None = None) -> None:
        if not self.apply:
            return
        if not self._created:
            raise RuntimeError("netem topology is not active")
        for command in self.condition_commands(conditions, random_seed=random_seed):
            self._run(command)

    def validation(self) -> dict[str, str]:
        if not self.apply or not self._created:
            raise RuntimeError("netem topology is not active")
        ping = self.execute(
            self.client,
            ("ping", "-c", "10", "-i", "0.1", self.server_ip),
            check=False,
            timeout=30,
        )
        if ping.returncode != 0:
            raise RuntimeError("namespace route validation failed: client cannot reach server")
        qdiscs = []
        for interface in (f"{self.prefix}rc", f"{self.prefix}rs"):
            result = self.execute(
                self.router,
                ("tc", "-s", "qdisc", "show", "dev", interface),
                timeout=30,
            )
            if "netem" not in result.stdout:
                raise RuntimeError(f"netem validation failed on router interface {interface}")
            qdiscs.append(result.stdout)
        return {"ping": ping.stdout + ping.stderr, "qdisc": "\n".join(qdiscs)}

    def printable_plan(self, conditions: NetworkConditions) -> str:
        commands = (*self.setup_commands(), *self.condition_commands(conditions), *self.cleanup_commands())
        return "\n".join(shlex.join(command) for command in commands)

    def __enter__(self) -> "LinuxNetemTopology":
        if not self.apply:
            return self
        if not self.capability.supported:
            raise RuntimeError(f"netem is unavailable: {self.capability.reason}")
        try:
            for command in self.setup_commands():
                self._run(command)
                if len(command) >= 4 and command[:3] == ("ip", "netns", "add"):
                    self._owned_names.append(command[3])
            self._created = True
        except (OSError, subprocess.SubprocessError):
            self.cleanup()
            raise
        return self

    def cleanup(self) -> None:
        if not self._owned_names:
            return
        for namespace in reversed(self._owned_names):
            self._run(("ip", "netns", "del", namespace), check=False)
        self._owned_names.clear()
        self._created = False

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.cleanup()
