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


def detect_netem_capability() -> NetemCapability:
    is_linux = platform.system() == "Linux"
    is_root = bool(is_linux and hasattr(os, "geteuid") and os.geteuid() == 0)
    ip_path = shutil.which("ip")
    tc_path = shutil.which("tc")
    reasons: list[str] = []
    if not is_linux:
        reasons.append("Linux is required")
    if is_linux and not is_root:
        reasons.append("root is required for an isolated network namespace")
    if not ip_path:
        reasons.append("ip command is unavailable")
    if not tc_path:
        reasons.append("tc command is unavailable")
    return NetemCapability(not reasons, is_linux, is_root, ip_path, tc_path, "; ".join(reasons))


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

