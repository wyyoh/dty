from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
import shutil
import threading

import pytest

from sacf_rl.common.config import default_config_path, load_project_config
from sacf_rl.common.hashing import sha256_file
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.experiments.matrix_artifacts import (
    AttemptJournal,
    WSL_ENVIRONMENT_BINDING_DOMAIN,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    environment_binding,
)
from sacf_rl.experiments.linux_netem_runner import (
    _bind_project_snapshot_to_plan,
    _project_config_snapshot,
)
from sacf_rl.experiments.matrix_plan import ConditionSpec, build_matrix_plan, domain_hash
from sacf_rl.online.evidence import canonical_json_bytes
from sacf_rl.online.evaluation_builder import (
    AUTHORIZATION_COLUMN,
    build_evaluation_bundle,
    build_evaluation_bundle_from_runs,
)
from sacf_rl.online.learner import train_conservative_offline_q
from sacf_rl.online.registry import (
    CANDIDATE_EVALUATION_DOMAIN,
    CANDIDATE_EVALUATION_SCOPE,
    CandidateRegistry,
    CandidateStatus,
)
from sacf_rl.tests.formal_lineage_fixture import registered_formal_manifest_for_records
from sacf_rl.tests.test_online_shadow import trajectory


def _security(transport: str, role: str) -> dict[str, object]:
    negotiated = "TLSv1.3" if transport == "tls" else "QUICv1/TLS1.3"
    runtime = (
        {
            "implementation": "python_ssl",
            "openssl_version": "OpenSSL 3.0.13 30 Jan 2024",
            "negotiated_protocol": negotiated,
        }
        if transport == "tls"
        else {
            "implementation": "aioquic",
            "aioquic_version": "1.3.0",
            "pinned_aioquic_version": "1.3.0",
            "version_pin_enforced": True,
            "configured_supported_versions": [1],
            "negotiated_version": 1,
            "negotiated_version_hex": "0x00000001",
            "negotiated_version_name": "VERSION_1",
            "negotiated_protocol": negotiated,
        }
    )
    return {
        "profile": "TLS13" if transport == "tls" else "QUIC_TLS13",
        "capabilities": {
            "confidentiality": True,
            "data_integrity": True,
            "data_authentication": True,
            "peer_authentication": role == "client",
            "forward_secrecy": True,
            "tag_bits": 128,
        },
        "negotiated_protocol": negotiated,
        "cipher_suite": (
            "TLS_AES_256_GCM_SHA384" if transport == "tls" else "AES_256_GCM_SHA384"
        ),
        "peer_identity_verified": role == "client",
        "forward_secrecy_verified": True,
        "evidence_source": (
            f"python-ssl-{role}-verified-handshake"
            if transport == "tls"
            else f"aioquic-{role}-verified-handshake"
        ),
        "endpoint_role": role,
        "test_only": False,
        "transport_runtime": runtime,
        **(
            {
                "negotiated_quic_version": 1,
                "negotiated_quic_version_name": "VERSION_1",
            }
            if transport == "quic"
            else {}
        ),
    }


def _directional_seeds(base_seed: int) -> dict[str, int]:
    upper = 2_147_483_647
    seeds = {
        direction: int.from_bytes(
            hashlib.sha256(f"sacf-netem-v1:{base_seed}:{direction}".encode()).digest()[:8],
            "big",
        )
        % upper
        + 1
        for direction in ("server_to_client", "client_to_server")
    }
    if seeds["server_to_client"] == seeds["client_to_server"]:
        seeds["client_to_server"] = seeds["client_to_server"] % upper + 1
    return seeds


def _environment() -> dict[str, object]:
    stdout = "WSL version: 2.7.12.0\r\nKernel version: 6.18.33.2\r\n".encode(
        "utf-16-le"
    )
    payload: dict[str, object] = {
        "created_utc": "2026-08-21T00:00:00+00:00",
        "platform_class": "WSL2",
        "network_execution": "linux_netns_veth_tc_netem",
        "measurement_class": "controlled_emulation",
        "is_wsl2": True,
        "wsl_application_version": "2.7.12.0",
        "wsl_version_output": [
            "WSL version: 2.7.12.0",
            "Kernel version: 6.18.33.2",
        ],
        "environment_schema_version": 2,
        "environment_binding_domain": WSL_ENVIRONMENT_BINDING_DOMAIN,
        "wsl_application_provenance": {
            "schema_version": 1,
            "source": "absolute_wsl_exe_version_probe",
            "executable_path": "/mnt/c/Windows/System32/wsl.exe",
            "executable_bytes": 278528,
            "executable_sha256": "f" * 64,
            "argv": ["/mnt/c/Windows/System32/wsl.exe", "--version"],
            "returncode": 0,
            "stdout_encoding": "utf-16-le",
            "stdout_raw_base64": base64.b64encode(stdout).decode("ascii"),
            "stderr_raw_base64": "",
            "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
            "stderr_sha256": hashlib.sha256(b"").hexdigest(),
            "stdout_lines": [
                "WSL version: 2.7.12.0",
                "Kernel version: 6.18.33.2",
            ],
            "stderr_lines": [],
            "parsed_version": "2.7.12.0",
        },
        "system": "Linux",
        "kernel_release": "6.18.33.2-microsoft-standard-WSL2",
        "kernel_version": "#1 SMP Microsoft WSL2",
        "proc_version": "Linux version 6.18.33.2-microsoft-standard-WSL2",
        "python": "3.12.3 (main, fixture)",
        "python_executable": "/root/research/dty/.venv-wsl/bin/python",
        "os_release": {"ID": "ubuntu", "PRETTY_NAME": "Ubuntu 24.04.4 LTS"},
        "ubuntu_version": "Ubuntu 24.04.4 LTS",
        "cpu": "AMD Ryzen 7 7840HS w/ Radeon 780M Graphics",
        "logical_cpu_count": 16,
        "physical_cpu_count": 8,
        "memory_total_bytes": 13 * 1024**3,
        "memory_available_bytes": 10 * 1024**3,
        "swap_total_bytes": 4 * 1024**3,
        "swap_used_bytes": 0,
        "load_average_1_5_15": [0.1, 0.2, 0.3],
        "packages": {
            "sacf-rl": "0.1.0",
            "numpy": "2.1.0",
            "torch": "2.9.1",
            "aioquic": "1.3.0",
        },
    }
    payload["environment_binding_hash"] = environment_binding(payload)
    return payload


def _offloads(namespaces: dict[str, str]) -> dict[str, object]:
    roles = {
        "client_endpoint": ("client", "fixturec0"),
        "router_to_client": ("router", "fixturerc"),
        "server_endpoint": ("server", "fixtures0"),
        "router_to_server": ("router", "fixturers"),
    }
    return {
        label: {
            "namespace": namespaces[role],
            "interface": interface,
            "before": {"tso": "on", "gso": "on", "gro": "on"},
            "after": {"tso": "off", "gso": "off", "gro": "off"},
            "before_raw": "tcp-segmentation-offload: on\n",
            "after_raw": (
                "tcp-segmentation-offload: off\n"
                "generic-segmentation-offload: off\n"
                "generic-receive-offload: off\n"
            ),
        }
        for label, (role, interface) in roles.items()
    }


def _seed_capability(environment: dict[str, object]) -> dict[str, object]:
    return {
        "tc_binary": "/root/research/toolchains/iproute2-6.18.0/tc/tc",
        "tc_binary_version": "tc utility, iproute2-6.18.0",
        "tc_binary_version_returncode": 0,
        "tc_binary_version_stdout": "tc utility, iproute2-6.18.0\n",
        "tc_binary_version_stderr": "",
        "tc_binary_sha256": "c" * 64,
        "tc_binary_sha256_error": None,
        "tc_binary_override_environment": "/root/research/toolchains/iproute2-6.18.0/tc/tc",
        "kernel_release": environment["kernel_release"],
        "userspace_help_command": ["tc", "qdisc", "add", "netem", "help"],
        "userspace_help_returncode": 1,
        "userspace_help_stdout": "Usage: ... seed SEED",
        "userspace_help_stderr": "",
        "userspace_seed_syntax_supported": True,
        "probe_command": ["tc", "qdisc", "replace", "netem", "seed", "1"],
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


def _condition_attestation(
    base_seed: int,
    *,
    environment: dict[str, object],
    offloads: dict[str, object],
) -> dict[str, object]:
    seeds = _directional_seeds(base_seed)
    interfaces = {
        "server_to_client": "fixturerc",
        "client_to_server": "fixturers",
    }
    qdiscs = {
        direction: {
            "interface": interfaces[direction],
            "expected_seed": seed,
            "observed_seed": seed,
            "matched": True,
            "raw": f"qdisc netem 8001: root limit 20000 seed {seed}\n",
        }
        for direction, seed in seeds.items()
    }
    return {
        "qdisc": "".join(str(value["raw"]) for value in qdiscs.values()),
        "offloads": offloads,
        "condition": {
            "conditions": {
                "bandwidth_mbps": 10.0,
                "delay_ms": 25.0,
                "loss_rate": 0.01,
                "jitter_ms": 2.0,
                "reorder_rate": 0.0,
                "duplicate_rate": 0.0,
            },
            "base_seed": base_seed,
            "directional_seeds": seeds,
            "tc_loss_model": "correlated_random",
            "loss_correlation_percent": 25.0,
            "profile_burst_semantics": "correlated-window",
            "gilbert_elliott": False,
        },
        "loss_semantics": {
            "tc_loss_model": "correlated_random",
            "loss_correlation_percent": 25.0,
            "profile_burst_semantics": "correlated-window",
            "gilbert_elliott": False,
        },
        "seed_capability": _seed_capability(environment),
        "qdisc_seed_attestation": qdiscs,
    }


def _entry(path: Path) -> dict[str, object]:
    return {"bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _write_controlled_run(
    root: Path,
    *,
    registry: CandidateRegistry,
    candidate_id: str,
    authorizations: dict[str, object],
    transport: str,
    condition_count: int = 12,
    timeout_s: float = 300.0,
    condition_identity_transport: str | None = None,
) -> None:
    root.mkdir()
    journal = AttemptJournal(root)
    record = registry.get(candidate_id)
    codec = ActionCodec()
    identity = StateBuilder()
    git_commit = "a" * 40
    config_hash = "b" * 64
    identity_transport = condition_identity_transport or transport
    conditions = tuple(
        ConditionSpec(
            scenario_id=f"held-out-{identity_transport}-scenario-{index:02d}",
            condition_hash=hashlib.sha256(
                f"condition:{identity_transport}:{index}".encode()
            ).hexdigest(),
            network_profile="promotion_holdout",
            transport=transport,
            file_size_mib=4,
            data_type="binary",
            repetition=index,
            comparison_seed=9000 + index,
            domain_label=CANDIDATE_EVALUATION_DOMAIN,
        )
        for index in range(condition_count)
    )
    plan = build_matrix_plan(
        conditions,
        methods=("FCST", "OfflineQ"),
        base_seed=20260821,
        git_commit=git_commit,
        config_hash=config_hash,
        model_binding_hashes={
            "FCST": str(registry.trusted_baseline_artifact_hash),
            "OfflineQ": record.artifact_manifest_hash,
        },
        action_schema_hash=codec.schema_hash,
        state_schema_hash=identity.schema_hash,
        state_stats_hash=identity.stats_hash,
        method_state_schema_hashes={
            "FCST": identity.schema_hash,
            "OfflineQ": record.state_schema_hash,
        },
        method_state_stats_hashes={
            "FCST": identity.stats_hash,
            "OfflineQ": record.state_stats_hash,
        },
        method_authorization_hashes={
            "FCST": None,
            "OfflineQ": getattr(authorizations[transport], "authorization_hash"),
        },
        timeout_s=timeout_s,
    )
    project_path = default_config_path().resolve()
    project_snapshot = _project_config_snapshot(
        load_project_config(project_path),
        source_path=project_path,
        explicit=False,
    )
    plan = _bind_project_snapshot_to_plan(plan, project_snapshot)
    atomic_write_json(root / "full_matrix_plan.json", plan)
    atomic_write_json(
        root / "git_state.json",
        {"commit": git_commit, "branch": "test-fixture", "dirty": False, "porcelain": []},
    )
    atomic_write_json(
        root / "model_freeze_manifest.json",
        {
            "git_commit": git_commit,
            "config_hash": config_hash,
            "project_config_hash": project_snapshot["project_config_hash"],
            "security_policy_hash": project_snapshot["security_policy_hash"],
            "action_schema_hash": codec.schema_hash,
            "timeout_s": timeout_s,
            "model_bindings": {
                "cql": {
                    "candidate_id": candidate_id,
                    "candidate_model_hash": record.candidate_model_hash,
                },
                "method_binding_hashes": plan["model_binding_hashes"],
            },
        },
    )
    atomic_write_json(
        root / "project_config_snapshot.json",
        project_snapshot,
    )
    atomic_write_json(
        root / "resolved_config.json",
        {
            "execution_scope": CANDIDATE_EVALUATION_SCOPE,
            "domain_label": CANDIDATE_EVALUATION_DOMAIN,
            "plan_hash": plan["plan_hash"],
            "timeout_s": timeout_s,
            "project_config_hash": project_snapshot["project_config_hash"],
            "security_policy_hash": project_snapshot["security_policy_hash"],
            "linux_netem_profiles": ["promotion_holdout"],
            "real_protocols": {
                "enabled": True,
                "execution_scope": "linux_netem",
                "methods": ["FCST", "OfflineQ"],
                "transports": ["tls", "quic"],
                "file_sizes_mib": [4],
                "data_types": ["binary"],
            },
        },
    )
    selected_task_keys = sorted(str(task["task_key"]) for task in plan["tasks"])
    selected_analysis_ids = sorted(str(row["analysis_id"]) for row in plan["analysis_only"])
    atomic_write_json(
        root / "selection.json",
        {
            "plan_hash": plan["plan_hash"],
            "selected_task_count": len(selected_task_keys),
            "selected_analysis_only_count": len(selected_analysis_ids),
            "start_index": 0,
            "only_profile": ["promotion_holdout"],
            "only_transport": [transport],
            "only_method": ["FCST", "OfflineQ"],
            "only_size": [4],
            "only_content": ["binary"],
            "only_repetition": list(range(condition_count)),
            AUTHORIZATION_COLUMN: getattr(
                authorizations[transport], "authorization_hash"
            ),
            "timeout_s": timeout_s,
        },
    )
    atomic_write_json(
        root / "selection_scope.json",
        {
            "schema_version": 1,
            "plan_hash": plan["plan_hash"],
            "timeout_s": timeout_s,
            "updated_utc": "2026-08-21T00:00:00+00:00",
            "selected_task_count": len(selected_task_keys),
            "selected_analysis_only_count": len(selected_analysis_ids),
            "selected_task_keys": selected_task_keys,
            "selected_analysis_ids": selected_analysis_ids,
        },
    )
    environment = _environment()
    namespaces = {
        "client": "fixturec",
        "router": "fixturer",
        "server": "fixtures",
    }
    offloads = _offloads(namespaces)
    topology = {
        "captured_utc": "2026-08-21T00:00:01+00:00",
        "data_path": [namespaces[role] for role in ("client", "router", "server")],
        "client_ip": "10.241.1.2",
        "server_ip": "10.241.2.2",
        "uses_loopback_data_path": False,
        "uses_wsl_eth0_data_path": False,
        "router_ipv4_forwarding": "net.ipv4.ip_forward = 1\n",
        "namespaces": {
            "client": {
                "namespace": namespaces["client"],
                "addresses": "inet 10.241.1.2/24 scope global fixturec0\n",
                "links": "fixturec0: <UP> mtu 1500 link/ether aa:bb veth\n",
                "routes": "default via 10.241.1.1 dev fixturec0\n",
            },
            "router": {
                "namespace": namespaces["router"],
                "addresses": "inet 10.241.1.1/24\ninet 10.241.2.1/24\n",
                "links": "fixturerc: <UP> veth\nfixturers: <UP> veth\n",
                "routes": "10.241.1.0/24 dev fixturerc\n10.241.2.0/24 dev fixturers\n",
            },
            "server": {
                "namespace": namespaces["server"],
                "addresses": "inet 10.241.2.2/24 scope global fixtures0\n",
                "links": "fixtures0: <UP> mtu 1500 link/ether cc:dd veth\n",
                "routes": "default via 10.241.2.1 dev fixtures0\n",
            },
        },
        "offloads": offloads,
    }
    initial_seed = 7001
    initial_validation = {
        "ping": (
            "PING 10.241.2.2 (10.241.2.2) 56(84) bytes of data.\n"
            "10 packets transmitted, 10 received, 0% packet loss\n"
        ),
        **_condition_attestation(
            initial_seed,
            environment=environment,
            offloads=offloads,
        ),
    }
    cleanup = {
        "attempts": [],
        "owned_namespaces": [namespaces[role] for role in ("client", "router", "server")],
        "owned_veths": ["fixturec0", "fixturerc", "fixtures0", "fixturers"],
        "remaining_owned_namespaces": [],
        "remaining_root_veths": [],
        "verified": True,
    }
    atomic_write_json(root / "environment.json", environment)
    atomic_write_json(root / "namespace_topology.json", topology)
    atomic_write_json(root / "netem_initial_validation.json", initial_validation)
    atomic_write_json(root / "netem_cleanup.json", cleanup)

    transfers: list[dict[str, object]] = []
    blocks: list[dict[str, object]] = []
    attempt_rows: list[dict[str, object]] = []
    command_rows: list[dict[str, object]] = []
    snapshot_rows: list[dict[str, object]] = []
    for task_raw in plan["tasks"]:  # type: ignore[index]
        task = dict(task_raw)
        task_key = str(task["task_key"])
        method = str(task["method"])
        transport = str(task["transport"])
        scenario_id = str(task["scenario_id"])
        source = journal.source_root / f"{scenario_id}.bin"
        if not source.is_file():
            source.write_bytes(f"source:{scenario_id}".encode())
        source_hash = sha256_file(source)
        journal.register_source(scenario_id, source, source_hash)
        attempt_number, attempt_root = journal.allocate(task)
        transfer_id = f"test-{task['global_index']:03d}-{method.lower()}"
        authorization = authorizations[transport]
        authorization_hash = getattr(authorization, "authorization_hash") if method == "OfflineQ" else None
        transfer: dict[str, object] = {
            **task,
            "transfer_id": transfer_id,
            "attempt_number": attempt_number,
            "backend": f"{transport}_linux_netem",
            "execution_scope": CANDIDATE_EVALUATION_SCOPE,
            "network_execution": "linux_netns_veth_tc_netem",
            "measurement_class": "controlled_emulation",
            "platform_class": environment["platform_class"],
            "environment_binding_hash": environment["environment_binding_hash"],
            "status": "ok",
            "completed": True,
            "timed_out": False,
            "profile_exposure_complete": True,
            "hash_match": True,
            "key_mode": "secure_random",
            "predictable_test_key": False,
            "security_claim_eligible": True,
            "elapsed_s": 9.8 if method == "OfflineQ" else 10.0,
            "blocks": 1,
            "source_sha256": source_hash,
            "destination_sha256": source_hash,
            "security_violations": 0,
            "illegal_actions": 0,
            "hash_failures": 0,
            "authentication_failures": 0,
            "candidate_id": candidate_id if method == "OfflineQ" else None,
            "candidate_model_hash": record.candidate_model_hash if method == "OfflineQ" else None,
            "policy_version": f"cql:{record.candidate_model_hash}" if method == "OfflineQ" else "baseline:FCST",
            "reward_schema_hash": record.reward_schema_hash,
            AUTHORIZATION_COLUMN: authorization_hash,
        }
        scenario = {"condition_hash": task["condition_hash"]}
        result = {
            "completed": True,
            "source_sha256": source_hash,
            "destination_sha256": source_hash,
        }
        client: dict[str, object] = {
            "status": "ok",
            "execution_scope": CANDIDATE_EVALUATION_SCOPE,
            "scenario": scenario,
            "result": result,
            "security_evidence": _security(transport, "client"),
            AUTHORIZATION_COLUMN: authorization_hash,
        }
        server = {
            "status": "ok",
            "execution_scope": CANDIDATE_EVALUATION_SCOPE,
            "scenario": scenario,
            "result": result,
            "security_evidence": _security(transport, "server"),
        }
        atomic_write_json(attempt_root / "client.json", client)
        atomic_write_json(attempt_root / "server.json", server)
        block = {
            **task,
            "transfer_id": transfer_id,
            "block_id": 0,
            "receipt_accepted": True,
            "reward_action_id": 0,
            "executed_action_id": 0,
        }
        committed = journal.commit(
            task,
            attempt_number=attempt_number,
            attempt_dir=attempt_root,
            transfer=transfer,
            blocks=[block],
        )
        transfers.append(transfer)
        blocks.append(block)
        attempt_rows.append(
            {
                **transfer,
                "attempt_number": attempt_number,
                "attempt_record_hash": committed["record_hash"],
            }
        )
        base_seed = 10_000 + int(task["global_index"])
        direction_seeds = _directional_seeds(base_seed)
        commands = [
            (
                "ip netns exec fixturer /root/research/toolchains/iproute2-6.18.0/tc/tc "
                f"qdisc replace dev {interface} root netem limit 20000 rate 10mbit "
                f"delay 25ms loss random 1% 25% seed {direction_seeds[direction]}"
            )
            for direction, interface in (
                ("server_to_client", "fixturerc"),
                ("client_to_server", "fixturers"),
            )
        ]
        reference = {
            "task_key": task_key,
            "global_index": task["global_index"],
            "attempt_number": attempt_number,
        }
        command_rows.append(
            {
                **reference,
                "available": True,
                "commands": [{"segment": 0, "netem_seed": base_seed, "commands": commands}],
            }
        )
        snapshot_rows.append(
            {
                **reference,
                "available": True,
                "segment_attestations": [
                    {
                        "segment": 0,
                        "scheduled_start_s": 0.0,
                        "applied_elapsed_s": 0.0,
                        "applied_monotonic_ns": 1000,
                        "applied_wall_time_ns": 2000,
                        "conditions": {
                            "bandwidth_mbps": 10.0,
                            "delay_ms": 25.0,
                            "loss_rate": 0.01,
                            "jitter_ms": 2.0,
                            "reorder_rate": 0.0,
                            "duplicate_rate": 0.0,
                        },
                        "netem_seed": base_seed,
                        "condition_attestation": _condition_attestation(
                            base_seed,
                            environment=environment,
                            offloads=offloads,
                        ),
                    }
                ],
            }
        )

    atomic_write_csv(root / "per_transfer.csv", transfers)
    atomic_write_csv(root / "per_block.csv", blocks)
    atomic_write_csv(root / "attempts.csv", attempt_rows)
    atomic_write_json(root / "skipped.json", [])
    atomic_write_text(
        root / "netem_commands.jsonl",
        "".join(canonical_json_bytes(row).decode("utf-8") + "\n" for row in command_rows),
    )
    atomic_write_text(
        root / "qdisc_snapshots.jsonl",
        "".join(canonical_json_bytes(row).decode("utf-8") + "\n" for row in snapshot_rows),
    )
    core = (
        "per_transfer.csv",
        "per_block.csv",
        "attempts.csv",
        "failures.json",
        "skipped.json",
        "full_matrix_plan.json",
        "git_state.json",
        "model_freeze_manifest.json",
        "project_config_snapshot.json",
        "selection.json",
        "selection_scope.json",
        "resolved_config.json",
        "environment.json",
        "namespace_topology.json",
        "netem_initial_validation.json",
        "netem_commands.jsonl",
        "qdisc_snapshots.jsonl",
        "netem_cleanup.json",
    )
    journal.register_files(
        (root / name for name in core),
        plan_hash=plan["plan_hash"],
        platform_class=environment["platform_class"],
        environment_schema_version=environment["environment_schema_version"],
        environment_binding_domain=environment["environment_binding_domain"],
        environment_binding_hash=environment["environment_binding_hash"],
        project_config_hash=project_snapshot["project_config_hash"],
        security_policy_hash=project_snapshot["security_policy_hash"],
        timeout_s=timeout_s,
        planning_only=False,
        selected_deployable_transfers=len(selected_task_keys),
        completed_transfer_count=len(selected_task_keys),
        skipped_task_count=0,
    )
    journal.publish_attempt_history()


def _prepared_candidate(tmp_path: Path) -> tuple[CandidateRegistry, str, Path, dict[str, object]]:
    builder = StateBuilder()
    registry = CandidateRegistry(tmp_path / "registry")
    candidate_id, candidate_dir = registry.allocate_directory()
    records = [trajectory(index, state_builder=builder) for index in range(6)]
    metadata = train_conservative_offline_q(
        records,
        candidate_dir,
        threading.Event(),
        epochs=1,
        state_builder=builder,
        trajectory_manifest=registered_formal_manifest_for_records(
            records,
            tmp_path / "formal-training-source",
        ),
    )
    registry.register_candidate(
        candidate_id,
        candidate_dir,
        action_schema_hash=str(metadata["action_schema_hash"]),
        state_schema_hash=str(metadata["state_schema_hash"]),
        state_stats_hash=str(metadata["state_stats_hash"]),
        reward_schema_hash=str(metadata["reward_schema_hash"]),
        metadata=metadata,
    )
    authorizations = {
        transport: registry.authorize_candidate_evaluation(
            candidate_id,
            execution_scope=CANDIDATE_EVALUATION_SCOPE,
            domain_label=CANDIDATE_EVALUATION_DOMAIN,
            transport=transport,
            explicit_authorization=True,
        )
        for transport in ("tls", "quic")
    }
    return registry, candidate_id, candidate_dir, authorizations


def _refresh_manifest_entry(root: Path, relative: str) -> None:
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][relative] = _entry(root / relative)
    atomic_write_json(manifest_path, manifest)


def test_train_freeze_real_bundle_gate_and_promote_pipeline(tmp_path: Path) -> None:
    registry, candidate_id, candidate_dir, authorizations = _prepared_candidate(tmp_path)
    tls_run = tmp_path / "controlled-run-tls"
    _write_controlled_run(
        tls_run,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="tls",
    )
    quic_run = tmp_path / "controlled-run-quic"
    _write_controlled_run(
        quic_run,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="quic",
    )
    bundle = build_evaluation_bundle_from_runs(
        registry,
        (
            (tls_run, authorizations["tls"]),
            (quic_run, authorizations["quic"]),
        ),
        candidate_id=candidate_id,
    )
    assert len(bundle.candidate_rows) == len(bundle.baseline_rows) == 24
    reference = registry.import_evaluation_bundle(candidate_id, bundle)
    decision = registry.record_gate(candidate_id, reference)
    assert decision.passed
    promoted = registry.promote(candidate_id, manual_approval=True)
    assert promoted.status is CandidateStatus.ACTIVE
    assert registry.model_directory(candidate_id, require_active=True) == candidate_dir.resolve()


def test_single_root_retains_public_twenty_pair_minimum(tmp_path: Path) -> None:
    registry, candidate_id, _candidate_dir, authorizations = _prepared_candidate(tmp_path)
    sufficient = tmp_path / "single-tls-20"
    _write_controlled_run(
        sufficient,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="tls",
        condition_count=20,
    )
    bundle = build_evaluation_bundle(
        registry,
        sufficient,
        candidate_id=candidate_id,
        authorizations=(authorizations["tls"],),
    )
    assert len(bundle.candidate_rows) == len(bundle.baseline_rows) == 20

    insufficient = tmp_path / "single-tls-12"
    _write_controlled_run(
        insufficient,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="tls",
    )
    with pytest.raises(ValueError, match="at least 20 paired rows"):
        build_evaluation_bundle(
            registry,
            insufficient,
            candidate_id=candidate_id,
            authorizations=(authorizations["tls"],),
        )


def test_joint_builder_requires_two_distinct_tls_quic_roots(tmp_path: Path) -> None:
    registry, candidate_id, _candidate_dir, authorizations = _prepared_candidate(tmp_path)
    root = tmp_path / "controlled-run-tls"
    _write_controlled_run(
        root,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="tls",
    )
    with pytest.raises(ValueError, match="exactly two child roots"):
        build_evaluation_bundle_from_runs(
            registry,
            ((root, authorizations["tls"]),),
            candidate_id=candidate_id,
        )
    with pytest.raises(ValueError, match="must be distinct"):
        build_evaluation_bundle_from_runs(
            registry,
            ((root, authorizations["tls"]), (root, authorizations["quic"])),
            candidate_id=candidate_id,
        )
    with pytest.raises(ValueError, match="one TLS and one QUIC"):
        build_evaluation_bundle_from_runs(
            registry,
            (
                (root, authorizations["tls"]),
                (tmp_path / "other-root", authorizations["tls"]),
            ),
            candidate_id=candidate_id,
        )


def test_joint_builder_requires_twelve_pairs_in_each_child(tmp_path: Path) -> None:
    registry, candidate_id, _candidate_dir, authorizations = _prepared_candidate(tmp_path)
    tls_run = tmp_path / "controlled-run-tls-11"
    _write_controlled_run(
        tls_run,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="tls",
        condition_count=11,
    )
    quic_run = tmp_path / "controlled-run-quic-12"
    _write_controlled_run(
        quic_run,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="quic",
    )
    with pytest.raises(ValueError, match="exactly 24 selected tasks"):
        build_evaluation_bundle_from_runs(
            registry,
            (
                (tls_run, authorizations["tls"]),
                (quic_run, authorizations["quic"]),
            ),
            candidate_id=candidate_id,
        )


def test_evaluation_rejects_scope_tampering_and_unpublished_partial_attempt(
    tmp_path: Path,
) -> None:
    registry, candidate_id, _candidate_dir, authorizations = _prepared_candidate(tmp_path)
    scope_run = tmp_path / "scope-tamper"
    _write_controlled_run(
        scope_run,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="tls",
        condition_count=20,
    )
    scope_path = scope_run / "selection_scope.json"
    scope = json.loads(scope_path.read_text(encoding="utf-8"))
    scope["selected_task_keys"].pop()
    scope["selected_task_count"] -= 1
    atomic_write_json(scope_path, scope)
    _refresh_manifest_entry(scope_run, "selection_scope.json")
    with pytest.raises(ValueError, match="does not exactly cover"):
        build_evaluation_bundle(
            registry,
            scope_run,
            candidate_id=candidate_id,
            authorizations=(authorizations["tls"],),
        )

    partial_run = tmp_path / "partial-attempt"
    _write_controlled_run(
        partial_run,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="quic",
        condition_count=20,
    )
    task_parent = next((partial_run / "attempts").iterdir())
    (task_parent / "attempt-0001").mkdir()
    with pytest.raises(ValueError, match="retry or partial directories"):
        build_evaluation_bundle(
            registry,
            partial_run,
            candidate_id=candidate_id,
            authorizations=(authorizations["quic"],),
        )


def test_evaluation_rejects_published_failed_retry_history(tmp_path: Path) -> None:
    registry, candidate_id, _candidate_dir, authorizations = _prepared_candidate(tmp_path)
    run = tmp_path / "failed-retry-history"
    _write_controlled_run(
        run,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="tls",
        condition_count=20,
    )
    manifest_path = run / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    task_key = next(iter(manifest["attempts"]))
    original = dict(manifest["attempts"][task_key][0])
    source = run / original["attempt_manifest_path"]
    retry_dir = source.parent.parent / "attempt-0001"
    shutil.copytree(source.parent, retry_dir)
    retry = dict(original)
    retry.update(
        {
            "attempt_number": 1,
            "status": "failed",
            "completed": False,
            "attempt_path": f"attempts/{task_key}/attempt-0001/attempt.json",
            "attempt_manifest_path": (
                f"attempts/{task_key}/attempt-0001/attempt_manifest.json"
            ),
        }
    )
    manifest["attempts"][task_key].append(retry)
    atomic_write_json(manifest_path, manifest)
    with pytest.raises(ValueError, match="exactly one published attempt"):
        build_evaluation_bundle(
            registry,
            run,
            candidate_id=candidate_id,
            authorizations=(authorizations["tls"],),
        )


def test_joint_builder_rejects_common_binding_drift_and_duplicate_pairs(
    tmp_path: Path,
) -> None:
    registry, candidate_id, _candidate_dir, authorizations = _prepared_candidate(tmp_path)
    tls_run = tmp_path / "controlled-run-tls"
    _write_controlled_run(
        tls_run,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="tls",
    )
    quic_timeout_drift = tmp_path / "controlled-run-quic-timeout-drift"
    _write_controlled_run(
        quic_timeout_drift,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="quic",
        timeout_s=600.0,
    )
    with pytest.raises(ValueError, match="project/security/timeout bindings"):
        build_evaluation_bundle_from_runs(
            registry,
            (
                (tls_run, authorizations["tls"]),
                (quic_timeout_drift, authorizations["quic"]),
            ),
            candidate_id=candidate_id,
        )

    quic_duplicate_pairs = tmp_path / "controlled-run-quic-duplicate-pairs"
    _write_controlled_run(
        quic_duplicate_pairs,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="quic",
        condition_identity_transport="tls",
    )
    with pytest.raises(ValueError, match="duplicate sample/condition pairs"):
        build_evaluation_bundle_from_runs(
            registry,
            (
                (tls_run, authorizations["tls"]),
                (quic_duplicate_pairs, authorizations["quic"]),
            ),
            candidate_id=candidate_id,
        )


def test_evaluation_bundle_rejects_missing_required_network_evidence(tmp_path: Path) -> None:
    registry, candidate_id, _candidate_dir, authorizations = _prepared_candidate(tmp_path)
    run = tmp_path / "controlled-run-tls"
    _write_controlled_run(
        run,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="tls",
    )
    (run / "netem_cleanup.json").unlink()
    with pytest.raises(ValueError, match="missing or unsafe"):
        build_evaluation_bundle(
            registry,
            run,
            candidate_id=candidate_id,
            authorizations=(authorizations["tls"],),
        )


def test_evaluation_bundle_rejects_semantically_tampered_qdisc_evidence(
    tmp_path: Path,
) -> None:
    registry, candidate_id, _candidate_dir, authorizations = _prepared_candidate(tmp_path)
    run = tmp_path / "controlled-run-quic"
    _write_controlled_run(
        run,
        registry=registry,
        candidate_id=candidate_id,
        authorizations=authorizations,
        transport="quic",
    )
    snapshots_path = run / "qdisc_snapshots.jsonl"
    snapshots = [json.loads(line) for line in snapshots_path.read_text(encoding="utf-8").splitlines()]
    snapshots[0]["segment_attestations"][0]["condition_attestation"][
        "qdisc_seed_attestation"
    ]["server_to_client"]["matched"] = False
    atomic_write_text(
        snapshots_path,
        "".join(canonical_json_bytes(row).decode("utf-8") + "\n" for row in snapshots),
    )
    # Rehashing the derived file proves the semantic validator is responsible
    # for rejection; this is not merely a stale-manifest checksum failure.
    _refresh_manifest_entry(run, "qdisc_snapshots.jsonl")
    with pytest.raises(ValueError, match="qdisc seed attestation failed"):
        build_evaluation_bundle(
            registry,
            run,
            candidate_id=candidate_id,
            authorizations=(authorizations["quic"],),
        )
