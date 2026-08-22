"""Namespace-scoped Linux netem with dry-run commands and owned cleanup."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shlex
import shutil
import subprocess
from typing import Sequence

from sacf_rl.rl.network import NetworkConditions


_NAME = re.compile(r"^[a-zA-Z][a-zA-Z0-9_-]{0,14}$")
_NETEM_MAX_SEED = 2_147_483_647
_LOSS_CORRELATION_PERCENT = 25.0
_OFFLOAD_FEATURES = {
    "tcp-segmentation-offload": "tso",
    "generic-segmentation-offload": "gso",
    "generic-receive-offload": "gro",
}
_TC_BINARY_ENV = "SACF_TC_BINARY"


class NetemCommandError(subprocess.CalledProcessError):
    """A failed argv-only command whose diagnostic streams remain visible."""

    def __str__(self) -> str:
        details = [super().__str__()]
        if self.stdout:
            details.append(f"stdout={str(self.stdout).strip()!r}")
        if self.stderr:
            details.append(f"stderr={str(self.stderr).strip()!r}")
        return "; ".join(details)


def _run_checked(
    command: Sequence[str],
    *,
    check: bool = True,
    timeout: float = 30,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        list(command),
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout,
        shell=False,
    )
    if check and result.returncode != 0:
        raise NetemCommandError(
            result.returncode,
            list(command),
            output=result.stdout,
            stderr=result.stderr,
        )
    return result


def _configured_tc_binary() -> tuple[str | None, str | None]:
    configured = os.environ.get(_TC_BINARY_ENV)
    if configured is None:
        discovered = shutil.which("tc")
        return (
            None if discovered is None else str(Path(discovered).resolve()),
            None if discovered else "tc command is unavailable",
        )
    if not configured.strip():
        return None, f"{_TC_BINARY_ENV} is set but empty; system tc fallback is disabled"
    candidate = Path(configured).expanduser()
    if not candidate.is_absolute():
        return None, f"{_TC_BINARY_ENV} must be an absolute path; system tc fallback is disabled"
    resolved = candidate.resolve()
    if not resolved.is_file():
        return None, f"{_TC_BINARY_ENV} does not name a file; system tc fallback is disabled"
    if not os.access(resolved, os.X_OK):
        return None, f"{_TC_BINARY_ENV} is not executable; system tc fallback is disabled"
    return str(resolved), None


def _sha256_path(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _require_absolute_tools(tools: dict[str, str | None]) -> None:
    malformed = sorted(
        name
        for name, path in tools.items()
        if path is None or "\\" in path or not PurePosixPath(path).is_absolute()
    )
    if malformed:
        raise RuntimeError(
            "netem apply mode requires absolute capability tool paths: "
            + ", ".join(malformed)
        )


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
    ethtool_path: str | None = None


def detect_netem_capability() -> NetemCapability:
    is_linux = platform.system() == "Linux"
    is_root = bool(is_linux and hasattr(os, "geteuid") and os.geteuid() == 0)

    def resolved_tool(name: str) -> str | None:
        discovered = shutil.which(name)
        return None if discovered is None else str(Path(discovered).resolve())

    ip_path = resolved_tool("ip")
    tc_path, tc_error = _configured_tc_binary()
    ping_path = resolved_tool("ping")
    sysctl_path = resolved_tool("sysctl")
    ethtool_path = resolved_tool("ethtool")
    reasons: list[str] = []
    if not is_linux:
        reasons.append("Linux is required")
    if is_linux and not is_root:
        reasons.append("root is required for an isolated network namespace")
    if not ip_path:
        reasons.append("ip command is unavailable")
    if tc_error:
        reasons.append(tc_error)
    if not ping_path:
        reasons.append("ping command is unavailable")
    if not sysctl_path:
        reasons.append("sysctl command is unavailable")
    if not ethtool_path:
        reasons.append("ethtool command is unavailable")
    return NetemCapability(
        not reasons,
        is_linux,
        is_root,
        ip_path,
        tc_path,
        "; ".join(reasons),
        ping_path,
        sysctl_path,
        ethtool_path,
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

    @property
    def ip_binary(self) -> str:
        return self.capability.ip_path or "ip"

    @property
    def tc_binary(self) -> str:
        return self.capability.tc_path or "tc"

    def _ns(self, *command: str) -> tuple[str, ...]:
        if not command:
            raise ValueError("namespace command must not be empty")
        inner = (self.ip_binary, *command[1:]) if command[0] == "ip" else command
        return (self.ip_binary, "netns", "exec", self.name, *inner)

    def setup_commands(self) -> tuple[tuple[str, ...], ...]:
        return (
            (self.ip_binary, "netns", "add", self.name),
            (self.ip_binary, "link", "add", self.host_veth, "type", "veth", "peer", "name", self.ns_veth),
            (self.ip_binary, "link", "set", self.ns_veth, "netns", self.name),
            (self.ip_binary, "addr", "add", "10.231.0.1/24", "dev", self.host_veth),
            (self.ip_binary, "link", "set", self.host_veth, "up"),
            self._ns("ip", "addr", "add", "10.231.0.2/24", "dev", self.ns_veth),
            self._ns("ip", "link", "set", self.ns_veth, "up"),
            self._ns("ip", "link", "set", "lo", "up"),
        )

    def condition_command(self, conditions: NetworkConditions) -> tuple[str, ...]:
        return (
            self.tc_binary,
            "qdisc", "replace", "dev", self.host_veth, "root", "netem",
            "rate", f"{conditions.bandwidth_mbps:.6f}mbit",
            "delay", f"{conditions.delay_ms:.3f}ms", f"{conditions.jitter_ms:.3f}ms",
            "loss", f"{conditions.loss_rate * 100:.6f}%",
            "reorder", f"{conditions.reorder_rate * 100:.6f}%",
            "duplicate", f"{conditions.duplicate_rate * 100:.6f}%",
        )

    def cleanup_commands(self) -> tuple[tuple[str, ...], ...]:
        return (
            (self.ip_binary, "link", "del", self.host_veth),
            (self.ip_binary, "netns", "del", self.name),
        )

    def printable_plan(self, conditions: NetworkConditions) -> str:
        commands = (*self.setup_commands(), self.condition_command(conditions), *self.cleanup_commands())
        return "\n".join(shlex.join(command) for command in commands)

    @staticmethod
    def _run(command: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        return _run_checked(command, check=check)

    def __enter__(self) -> "NetemNamespace":
        if not self.apply:
            return self
        if not self.capability.supported:
            raise RuntimeError(f"netem is unavailable: {self.capability.reason}")
        _require_absolute_tools(
            {"ip": self.capability.ip_path, "tc": self.capability.tc_path}
        )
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
    """Owned client-router-server namespaces with bidirectional shaping.

    Linux ``netem loss random`` with a fixed correlation is used deliberately.
    A time window that raises ``loss_rate`` is therefore a *correlated loss
    window*, not a Gilbert--Elliott packet-state model. The profile schema does
    not carry the transition probabilities needed to claim the latter.
    """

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
        self._owned_links: list[str] = []
        self._offload_evidence: dict[str, dict[str, object]] = {}
        self._seed_capability_evidence: dict[str, object] = {}
        self._last_condition_evidence: dict[str, object] | None = None
        self._cleanup_evidence: dict[str, object] = {}

    @property
    def ip_binary(self) -> str:
        return self.capability.ip_path or "ip"

    @property
    def tc_binary(self) -> str:
        return self.capability.tc_path or "tc"

    @property
    def ping_binary(self) -> str:
        return self.capability.ping_path or "ping"

    @property
    def sysctl_binary(self) -> str:
        return self.capability.sysctl_path or "sysctl"

    @property
    def ethtool_binary(self) -> str:
        return self.capability.ethtool_path or "ethtool"

    @property
    def tool_paths(self) -> dict[str, str]:
        """Return the exact executables used to build topology commands."""

        return {
            "ip": self.ip_binary,
            "tc": self.tc_binary,
            "ping": self.ping_binary,
            "sysctl": self.sysctl_binary,
            "ethtool": self.ethtool_binary,
        }

    def _bind_inner_command(self, command: Sequence[str]) -> tuple[str, ...]:
        if not command:
            raise ValueError("namespace command must not be empty")
        executable = self.tool_paths.get(command[0], command[0])
        return (executable, *command[1:])

    def _ns(self, namespace: str, *command: str) -> tuple[str, ...]:
        return (
            self.ip_binary,
            "netns",
            "exec",
            namespace,
            *self._bind_inner_command(command),
        )

    @staticmethod
    def _run(command: Sequence[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
        return _run_checked(command, check=check)

    def setup_commands(self) -> tuple[tuple[str, ...], ...]:
        return (
            (self.ip_binary, "netns", "add", self.client),
            (self.ip_binary, "netns", "add", self.router),
            (self.ip_binary, "netns", "add", self.server),
            (self.ip_binary, "link", "add", f"{self.prefix}c0", "type", "veth", "peer", "name", f"{self.prefix}rc"),
            (self.ip_binary, "link", "add", f"{self.prefix}s0", "type", "veth", "peer", "name", f"{self.prefix}rs"),
            (self.ip_binary, "link", "set", f"{self.prefix}c0", "netns", self.client),
            (self.ip_binary, "link", "set", f"{self.prefix}rc", "netns", self.router),
            (self.ip_binary, "link", "set", f"{self.prefix}s0", "netns", self.server),
            (self.ip_binary, "link", "set", f"{self.prefix}rs", "netns", self.router),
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

    def _interfaces(self) -> tuple[tuple[str, str, str], ...]:
        return (
            (self.client, f"{self.prefix}c0", "client_endpoint"),
            (self.router, f"{self.prefix}rc", "router_to_client"),
            (self.server, f"{self.prefix}s0", "server_endpoint"),
            (self.router, f"{self.prefix}rs", "router_to_server"),
        )

    def offload_commands(self) -> tuple[tuple[str, ...], ...]:
        return tuple(
            self._ns(
                namespace,
                "ethtool",
                "-K",
                interface,
                "tso",
                "off",
                "gso",
                "off",
                "gro",
                "off",
            )
            for namespace, interface, _label in self._interfaces()
        )

    @staticmethod
    def _offload_states(output: str) -> dict[str, str | None]:
        states: dict[str, str | None] = {}
        for feature, short_name in _OFFLOAD_FEATURES.items():
            match = re.search(rf"(?m)^\s*{re.escape(feature)}:\s+(on|off)\b", output)
            states[short_name] = None if match is None else match.group(1)
        return states

    def _read_offloads(self, namespace: str, interface: str) -> tuple[str, dict[str, str | None]]:
        result = self._run(self._ns(namespace, "ethtool", "-k", interface))
        output = result.stdout + result.stderr
        return output, self._offload_states(output)

    def _disable_and_verify_offloads(self) -> None:
        evidence: dict[str, dict[str, object]] = {}
        commands = self.offload_commands()
        for (namespace, interface, label), command in zip(self._interfaces(), commands, strict=True):
            before_raw, before = self._read_offloads(namespace, interface)
            self._run(command)
            after_raw, after = self._read_offloads(namespace, interface)
            if any(after[name] != "off" for name in _OFFLOAD_FEATURES.values()):
                raise RuntimeError(
                    f"failed to verify TSO/GSO/GRO disabled on {namespace}/{interface}: {after}"
                )
            evidence[label] = {
                "namespace": namespace,
                "interface": interface,
                "before": before,
                "after": after,
                "before_raw": before_raw,
                "after_raw": after_raw,
            }
        self._offload_evidence = evidence

    def _probe_netem_seed_support(self) -> None:
        interface = f"{self.prefix}rc"
        version_result = self._run((self.tc_binary, "-V"), check=False)
        binary_hash: str | None = None
        binary_hash_error: str | None = None
        try:
            binary_hash = _sha256_path(self.tc_binary)
        except OSError as exc:
            binary_hash_error = f"{type(exc).__name__}: {exc}"
        help_command = self._ns(
            self.router,
            self.tc_binary,
            "qdisc",
            "add",
            "dev",
            interface,
            "root",
            "netem",
            "help",
        )
        help_result = self._run(help_command, check=False)
        help_output = help_result.stdout + help_result.stderr
        userspace_support = bool(re.search(r"(?i)\bseed\s+(?:SEED|VALUE|INTEGER|NUMBER)\b", help_output))
        command = self._ns(
            self.router,
            self.tc_binary,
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
        )
        result = self._run(command, check=False)
        delete_result = self._run(
            self._ns(
                self.router,
                self.tc_binary,
                "qdisc",
                "del",
                "dev",
                interface,
                "root",
            ),
            check=False,
        )
        self._seed_capability_evidence = {
            "tc_binary": self.tc_binary,
            "tc_binary_version": (
                version_result.stdout or version_result.stderr
            ).strip() or None,
            "tc_binary_version_returncode": version_result.returncode,
            "tc_binary_version_stdout": version_result.stdout,
            "tc_binary_version_stderr": version_result.stderr,
            "tc_binary_sha256": binary_hash,
            "tc_binary_sha256_error": binary_hash_error,
            "tc_binary_override_environment": os.environ.get(_TC_BINARY_ENV),
            "kernel_release": platform.release(),
            "userspace_help_command": list(help_command),
            "userspace_help_returncode": help_result.returncode,
            "userspace_help_stdout": help_result.stdout,
            "userspace_help_stderr": help_result.stderr,
            "userspace_seed_syntax_supported": userspace_support or result.returncode == 0,
            "probe_command": list(command),
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "cleanup_returncode": delete_result.returncode,
            "cleanup_stdout": delete_result.stdout,
            "cleanup_stderr": delete_result.stderr,
            "seed_syntax_supported": result.returncode == 0,
            "kernel_seed_support_tested": userspace_support or result.returncode == 0,
            "kernel_seed_support": result.returncode == 0,
        }
        if (
            result.returncode == 0
            and (version_result.returncode != 0 or binary_hash is None)
        ):
            raise RuntimeError(
                "tc netem seed probe succeeded but binary provenance is incomplete; "
                "formal weak-network experiments fail closed unless the selected tc "
                "binary has a readable SHA-256 digest and a successful version query. "
                f"tc={self.tc_binary!r}; version_returncode={version_result.returncode}; "
                f"sha256_error={binary_hash_error!r}"
            )
        if result.returncode != 0:
            diagnostic = (result.stderr or result.stdout or "no diagnostic output").strip()
            layer = (
                "user-space tc parser"
                if not userspace_support
                else "running kernel netem implementation"
            )
            version_text = (
                version_result.stdout or version_result.stderr or "unknown"
            ).strip()
            raise RuntimeError(
                f"tc netem seed support is unavailable in the {layer}; "
                "paired weak-network experiments "
                "fail closed instead of silently dropping the seed. Install or build an "
                "iproute2 release whose netem parser supports the 'seed VALUE' option "
                f"and use a compatible kernel. Set {_TC_BINARY_ENV} to the absolute path "
                "of a pinned tc binary; no system-binary fallback is performed when that "
                "variable is set. Verify both layers in an isolated namespace before rerunning. "
                f"tc={self.tc_binary!r}; tc_version={version_text!r}; "
                f"tc_sha256={binary_hash!r}; kernel={platform.release()!r}; "
                f"probe_diagnostic={diagnostic!r}"
            )

    @staticmethod
    def directional_seeds(random_seed: int) -> dict[str, int]:
        if not 1 <= random_seed <= _NETEM_MAX_SEED:
            raise ValueError("netem random_seed must be in 1..2147483647")
        seeds: dict[str, int] = {}
        for direction in ("server_to_client", "client_to_server"):
            digest = hashlib.sha256(f"sacf-netem-v1:{random_seed}:{direction}".encode()).digest()
            seeds[direction] = int.from_bytes(digest[:8], "big") % _NETEM_MAX_SEED + 1
        if seeds["server_to_client"] == seeds["client_to_server"]:
            seeds["client_to_server"] = seeds["client_to_server"] % _NETEM_MAX_SEED + 1
        return seeds

    @staticmethod
    def loss_semantics() -> dict[str, object]:
        return {
            "tc_loss_model": "correlated_random",
            "loss_correlation_percent": _LOSS_CORRELATION_PERCENT,
            "profile_burst_semantics": "correlated-window",
            "gilbert_elliott": False,
        }

    @property
    def offload_evidence(self) -> dict[str, dict[str, object]]:
        return {name: dict(value) for name, value in self._offload_evidence.items()}

    @property
    def condition_evidence(self) -> dict[str, object] | None:
        return None if self._last_condition_evidence is None else dict(self._last_condition_evidence)

    @property
    def cleanup_evidence(self) -> dict[str, object]:
        return dict(self._cleanup_evidence)

    @property
    def seed_capability_evidence(self) -> dict[str, object]:
        return dict(self._seed_capability_evidence)

    def condition_commands(
        self,
        conditions: NetworkConditions,
        *,
        random_seed: int | None = None,
    ) -> tuple[tuple[str, ...], ...]:
        common_arguments = (
            "root", "netem", "limit", "20000",
            "rate", f"{conditions.bandwidth_mbps:.6f}mbit",
            "delay", f"{conditions.delay_ms:.3f}ms", f"{conditions.jitter_ms:.3f}ms",
            "loss", "random", f"{conditions.loss_rate * 100:.6f}%", f"{_LOSS_CORRELATION_PERCENT:.0f}%",
            "reorder", f"{conditions.reorder_rate * 100:.6f}%",
            "duplicate", f"{conditions.duplicate_rate * 100:.6f}%",
        )
        direction_interfaces = (
            ("server_to_client", f"{self.prefix}rc"),
            ("client_to_server", f"{self.prefix}rs"),
        )
        seeds = None if random_seed is None else self.directional_seeds(random_seed)
        commands: list[tuple[str, ...]] = []
        for direction, interface in direction_interfaces:
            arguments = common_arguments
            if seeds is not None:
                arguments += ("seed", str(seeds[direction]))
            commands.append(
                self._ns(
                    self.router,
                    self.tc_binary,
                    "qdisc",
                    "replace",
                    "dev",
                    interface,
                    *arguments,
                )
            )
        return tuple(commands)

    def cleanup_commands(self) -> tuple[tuple[str, ...], ...]:
        return tuple(
            (self.ip_binary, "netns", "del", namespace)
            for namespace in (self.client, self.router, self.server)
        )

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
        if random_seed is None:
            raise ValueError(
                "real netem conditions require an explicit random_seed; "
                "unseeded execution is not reproducible"
            )
        for command in self.condition_commands(conditions, random_seed=random_seed):
            self._run(command)
        self._last_condition_evidence = {
            "conditions": {
                "bandwidth_mbps": conditions.bandwidth_mbps,
                "delay_ms": conditions.delay_ms,
                "loss_rate": conditions.loss_rate,
                "jitter_ms": conditions.jitter_ms,
                "reorder_rate": conditions.reorder_rate,
                "duplicate_rate": conditions.duplicate_rate,
            },
            "base_seed": random_seed,
            "directional_seeds": (
                None if random_seed is None else self.directional_seeds(random_seed)
            ),
            **self.loss_semantics(),
        }

    def validation(self) -> dict[str, object]:
        if not self.apply or not self._created:
            raise RuntimeError("netem topology is not active")
        ping = self.execute(
            self.client,
            (self.ping_binary, "-c", "10", "-i", "0.1", self.server_ip),
            check=False,
            timeout=30,
        )
        if ping.returncode != 0:
            raise RuntimeError("namespace route validation failed: client cannot reach server")
        condition_attestation = self.condition_attestation()
        return {
            "ping": ping.stdout + ping.stderr,
            **condition_attestation,
        }

    def condition_attestation(self) -> dict[str, object]:
        """Read both router qdiscs and attest their seeds without sending traffic."""

        if not self.apply or not self._created:
            raise RuntimeError("netem topology is not active")
        if self._last_condition_evidence is None:
            raise RuntimeError("netem conditions have not been applied")
        qdiscs = []
        qdisc_attestation: dict[str, dict[str, object]] = {}
        expected_seeds = self._last_condition_evidence.get("directional_seeds")
        if not isinstance(expected_seeds, dict):
            raise RuntimeError("applied netem condition lacks directional seed evidence")
        for direction, interface in (
            ("server_to_client", f"{self.prefix}rc"),
            ("client_to_server", f"{self.prefix}rs"),
        ):
            result = self.execute(
                self.router,
                (self.tc_binary, "-s", "qdisc", "show", "dev", interface),
                timeout=30,
            )
            if "netem" not in result.stdout:
                raise RuntimeError(f"netem validation failed on router interface {interface}")
            seed_match = re.search(r"\bseed\s+(\d+)\b", result.stdout)
            observed_seed = None if seed_match is None else int(seed_match.group(1))
            expected_seed = (
                None
                if not isinstance(expected_seeds, dict)
                else expected_seeds.get(direction)
            )
            if not isinstance(expected_seed, int):
                raise RuntimeError(f"applied netem condition lacks a seed for {direction}")
            if expected_seed is not None and observed_seed != expected_seed:
                raise RuntimeError(
                    f"netem seed attestation failed on {interface}: "
                    f"expected {expected_seed}, observed {observed_seed}"
                )
            qdiscs.append(result.stdout)
            qdisc_attestation[direction] = {
                "interface": interface,
                "expected_seed": expected_seed,
                "observed_seed": observed_seed,
                "matched": expected_seed is not None and observed_seed == expected_seed,
                "raw": result.stdout,
            }
        return {
            "qdisc": "\n".join(qdiscs),
            "offloads": self._offload_evidence,
            "condition": self._last_condition_evidence,
            "loss_semantics": self.loss_semantics(),
            "seed_capability": self._seed_capability_evidence,
            "qdisc_seed_attestation": qdisc_attestation,
        }

    def printable_plan(self, conditions: NetworkConditions) -> str:
        commands = (
            *self.setup_commands(),
            *self.offload_commands(),
            *self.condition_commands(conditions),
            *self.cleanup_commands(),
        )
        return "\n".join(shlex.join(command) for command in commands)

    def __enter__(self) -> "LinuxNetemTopology":
        if not self.apply:
            return self
        if not self.capability.supported:
            raise RuntimeError(f"netem is unavailable: {self.capability.reason}")
        _require_absolute_tools(
            {
                "ip": self.capability.ip_path,
                "tc": self.capability.tc_path,
                "ping": self.capability.ping_path,
                "sysctl": self.capability.sysctl_path,
                "ethtool": self.capability.ethtool_path,
            }
        )
        self._offload_evidence = {}
        self._seed_capability_evidence = {}
        self._last_condition_evidence = None
        self._cleanup_evidence = {}
        try:
            for command in self.setup_commands():
                self._run(command)
                if len(command) >= 4 and command[0] == self.ip_binary and command[1:3] == (
                    "netns",
                    "add",
                ):
                    self._owned_names.append(command[3])
                if len(command) >= 9 and command[0] == self.ip_binary and command[1:3] == (
                    "link",
                    "add",
                ):
                    self._owned_links.extend((command[3], command[8]))
            self._disable_and_verify_offloads()
            self._probe_netem_seed_support()
            self._created = True
        except (OSError, subprocess.SubprocessError, RuntimeError):
            self.cleanup()
            raise
        return self

    def cleanup(self) -> None:
        if not self._owned_names and not self._owned_links:
            if not self._cleanup_evidence:
                self._cleanup_evidence = {
                    "attempts": [],
                    "owned_namespaces": [],
                    "owned_veths": [],
                    "remaining_owned_namespaces": [],
                    "remaining_root_veths": [],
                    "verified": True,
                }
            self._created = False
            return
        attempts: list[dict[str, object]] = []
        for interface in reversed(self._owned_links):
            result = self._run((self.ip_binary, "link", "del", interface), check=False)
            attempts.append({
                "kind": "root_veth",
                "name": interface,
                "returncode": result.returncode,
                "stderr": result.stderr,
            })
        for namespace in reversed(self._owned_names):
            result = self._run((self.ip_binary, "netns", "del", namespace), check=False)
            attempts.append({
                "kind": "namespace",
                "name": namespace,
                "returncode": result.returncode,
                "stderr": result.stderr,
            })
        namespace_probe = self._run((self.ip_binary, "netns", "list"), check=False)
        remaining_namespaces = {
            line.split()[0]
            for line in namespace_probe.stdout.splitlines()
            if line.split()
        }
        root_link_probe: dict[str, bool] = {}
        for interface in self._owned_links:
            result = self._run(
                (self.ip_binary, "link", "show", "dev", interface), check=False
            )
            root_link_probe[interface] = result.returncode == 0
        self._cleanup_evidence = {
            "attempts": attempts,
            "owned_namespaces": list(self._owned_names),
            "owned_veths": list(self._owned_links),
            "remaining_owned_namespaces": sorted(remaining_namespaces.intersection(self._owned_names)),
            "remaining_root_veths": sorted(
                interface for interface, present in root_link_probe.items() if present
            ),
            "verified": (
                not remaining_namespaces.intersection(self._owned_names)
                and not any(root_link_probe.values())
            ),
        }
        self._owned_names.clear()
        self._owned_links.clear()
        self._created = False

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.cleanup()
