from __future__ import annotations

import copy
import csv
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
import tracemalloc
from types import SimpleNamespace

import pytest

from scripts import run_with_storage_sidecar as sidecar
from sacf_rl.experiments.matrix_plan import PLAN_HASH_DOMAIN, domain_hash


FIXTURE_TASK_KEY = "c" * 64
FIXTURE_STRUCTURED_BYTES_PER_BLOCK = 13_441_302_528
FIXTURE_NETEM_CONDITIONS = {
    "bandwidth_mbps": 10.0,
    "delay_ms": 0.0,
    "duplicate_rate": 0.0,
    "jitter_ms": 0.0,
    "loss_rate": 0.0,
    "reorder_rate": 0.0,
}
FIXTURE_NETEM_SCHEDULE = {
    "profile": "steady",
    "comparison_seed": 1,
    "segments": [
        {
            "segment": 0,
            "start_s": 0.0,
            "end_s": 900.0,
            "netem_seed": 2,
            "conditions": FIXTURE_NETEM_CONDITIONS,
        }
    ],
}
FIXTURE_NETEM_SCHEDULE_HASH = domain_hash(
    "sacf-linux-netem-schedule-v1", FIXTURE_NETEM_SCHEDULE
)
FIXTURE_CONDITION = {
    "execution_scope": "linux_three_namespace_netem",
    "domain_label": "fixture.example",
    "network_profile": "steady",
    "file_size_mib": 1,
    "file_size_bytes": 1024**2,
    "data_type": "mixed",
    "compressibility": 0.55,
    "entropy_bits": 5.5,
    "transport": "quic",
    "repetition": 0,
    "comparison_seed": 1,
    "superblock_size": 1024**2,
    "netem_schedule_hash": FIXTURE_NETEM_SCHEDULE_HASH,
    "netem_schedule_hash_domain": "sacf-linux-netem-schedule-v1",
}
FIXTURE_CONDITION_HASH = domain_hash(
    "sacf-real-protocol-condition-v1", FIXTURE_CONDITION
)
FIXTURE_SCENARIO_ID = f"linux-netem-{FIXTURE_CONDITION_HASH}"
FIXTURE_NETEM_TC_HASH = "8" * 64
FIXTURE_NAMESPACES = {
    "client": "fixture-client",
    "router": "fixture-router",
    "server": "fixture-server",
}
FIXTURE_OFFLOADS = {
    "client_endpoint": {
        "namespace": FIXTURE_NAMESPACES["client"],
        "interface": "veth-client",
        "after": {"tso": "off", "gso": "off", "gro": "off"},
        "after_raw": "tso: off\ngso: off\ngro: off",
    },
    "router_to_client": {
        "namespace": FIXTURE_NAMESPACES["router"],
        "interface": "veth-router-client",
        "after": {"tso": "off", "gso": "off", "gro": "off"},
        "after_raw": "tso: off\ngso: off\ngro: off",
    },
    "server_endpoint": {
        "namespace": FIXTURE_NAMESPACES["server"],
        "interface": "veth-server",
        "after": {"tso": "off", "gso": "off", "gro": "off"},
        "after_raw": "tso: off\ngso: off\ngro: off",
    },
    "router_to_server": {
        "namespace": FIXTURE_NAMESPACES["router"],
        "interface": "veth-router-server",
        "after": {"tso": "off", "gso": "off", "gro": "off"},
        "after_raw": "tso: off\ngso: off\ngro: off",
    },
}


def _fixture_condition_attestation(*, base_seed: int = 2) -> dict[str, object]:
    from sacf_rl.experiments.netem import LinuxNetemTopology

    directional = LinuxNetemTopology.directional_seeds(base_seed)
    return {
        "condition": {
            "base_seed": base_seed,
            "directional_seeds": directional,
            "conditions": copy.deepcopy(FIXTURE_NETEM_CONDITIONS),
        },
        "offloads": copy.deepcopy(FIXTURE_OFFLOADS),
        "qdisc_seed_attestation": {
            "server_to_client": {
                "expected_seed": directional["server_to_client"],
                "observed_seed": directional["server_to_client"],
                "matched": True,
                "interface": FIXTURE_OFFLOADS["router_to_client"]["interface"],
                "raw": f"qdisc netem root seed {directional['server_to_client']}",
            },
            "client_to_server": {
                "expected_seed": directional["client_to_server"],
                "observed_seed": directional["client_to_server"],
                "matched": True,
                "interface": FIXTURE_OFFLOADS["router_to_server"]["interface"],
                "raw": f"qdisc netem root seed {directional['client_to_server']}",
            },
        },
        "seed_capability": {
            "tc_binary_sha256": FIXTURE_NETEM_TC_HASH,
            "tc_binary": "/usr/sbin/tc",
            "tc_binary_version": "tc fixture",
            "tc_binary_version_returncode": 0,
            "returncode": 0,
            "cleanup_returncode": 0,
            "userspace_seed_syntax_supported": True,
            "seed_syntax_supported": True,
            "kernel_seed_support_tested": True,
            "kernel_seed_support": True,
            "kernel_release": "fixture-wsl2-kernel",
        },
    }


def test_formal_attempt_schema_cardinalities_are_frozen() -> None:
    assert len(sidecar.ATTEMPT_TASK_FIELDS) == 24
    assert len(sidecar.TRANSFER_EXACT_FIELDS) == 101
    assert len(sidecar.BLOCK_EXACT_FIELDS) == 124


def _fixture_cgroup_record() -> dict[str, object]:
    return {
        "version": 2,
        "path": "/sys/fs/cgroup/sacf-sidecar-123-456",
        "parent_path": "/sys/fs/cgroup",
        "st_dev": 1,
        "st_ino": 2,
        "events_after_launch": {"populated": 1},
        "events_before_removal": {"populated": 0},
        "parent_controllers": ["cpu", "io", "memory", "pids"],
        "leaf_controllers": ["cpu", "io", "memory", "pids"],
        "populated_before_postflight": False,
        "removed_before_postflight": True,
        "runner_pid": 4321,
        "residue_detected": False,
        "termination_reason": None,
        "kill_escalated": False,
        "requested_signal": None,
    }


class _FakeCgroupScope:
    join_fd = 999

    def __init__(self, *, populated: bool) -> None:
        self.populated = populated
        self.terminated = False
        self.events_after_launch: dict[str, int] | None = None

    def child_preexec(self) -> None:
        pass

    def mark_launched(self, _runner_pid: int) -> None:
        self.events_after_launch = {"populated": int(self.populated)}

    def terminate_all(self) -> tuple[int | None, bool]:
        if not self.populated:
            return None, False
        self.terminated = True
        self.populated = False
        return int(sidecar.signal.SIGTERM), False

    def wait_empty(self, _timeout_seconds: float) -> bool:
        return not self.populated

    def finish(self) -> dict[str, object]:
        record = _fixture_cgroup_record()
        record["events_after_launch"] = dict(
            self.events_after_launch or {"populated": 0}
        )
        return record

    def abort_empty(self) -> None:
        self.populated = False


def _fixture_storage_plan(tasks: list[dict[str, object]]) -> dict[str, object]:
    from sacf_rl.experiments.linux_netem_runner import _storage_estimate

    return _storage_estimate(
        tasks,
        journal=None,
        superblock_size=1024**2,
        qlog_reserve_ratio=2.0,
        structured_bytes_per_block=FIXTURE_STRUCTURED_BYTES_PER_BLOCK,
        safety_factor=1.25,
        timeout_s=900.0,
    )


def _windows_payload(*, free_bytes: int = 150_000_000_000) -> dict[str, object]:
    return {
        "schema_version": 1,
        "recorded_utc": "2026-08-22T00:00:00.0000000Z",
        "powershell_version": "5.1.26100.1",
        "powershell_edition": "Desktop",
        "backing": {
            "requested_path": "D:\\store\\evidence.btrfs",
            "final_path": "D:\\store\\evidence.btrfs",
            "volume_root": "D:\\",
            "volume_serial_hex": "1234abcd",
            "file_id_hex": "000000001234abcd",
            "attributes_uint32": 544,
            "sparse": True,
            "reparse_point": False,
            "logical_bytes": 640 * 1024**3,
            "allocated_bytes": 900_000_000,
            "creation_time_utc": "2026-08-22T00:00:00.0000000Z",
            "last_write_time_utc": "2026-08-22T00:00:01.0000000Z",
        },
        "drive": {
            "root": "D:\\",
            "filesystem": "NTFS",
            "cluster_bytes": 4096,
            "total_bytes": 300 * 1024**3,
            "available_free_bytes": free_bytes,
        },
    }


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")


def _write_qlog(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _build_run_root(
    tmp_path: Path,
    *,
    config_hash: str = "b" * 64,
    git_commit: str = "a" * 40,
    legacy_environment_v1_diagnostic: bool = False,
) -> tuple[Path, str]:
    root = tmp_path / "run"
    root.mkdir()
    environment: dict[str, object] = {
        "created_utc": "2026-08-22T00:00:00+00:00",
        "platform_class": "WSL2",
        "kernel_release": "fixture-wsl2-kernel",
        "cpu": "fixture-cpu",
        "logical_cpu_count": 4,
        "memory_total_bytes": 8 * 1024**3,
        "python": "3.12.0",
        "packages": {"sacf-rl": "0.1.0"},
    }
    if not legacy_environment_v1_diagnostic:
        environment.update(
            {
                "environment_schema_version": 2,
                "environment_binding_domain": sidecar.WSL_ENVIRONMENT_BINDING_DOMAIN,
            }
        )
    environment_binding_hash = sidecar.environment_binding(environment)
    environment["environment_binding_hash"] = environment_binding_hash
    _write_json(root / "environment.json", environment)
    _write_json(
        root / "namespace_topology.json",
        {
            "data_path": [
                FIXTURE_NAMESPACES["client"],
                FIXTURE_NAMESPACES["router"],
                FIXTURE_NAMESPACES["server"],
            ],
            "uses_loopback_data_path": False,
            "uses_wsl_eth0_data_path": False,
            "offloads": copy.deepcopy(FIXTURE_OFFLOADS),
        },
    )
    _write_json(
        root / "netem_initial_validation.json",
        _fixture_condition_attestation(),
    )
    from sacf_rl.control_plane.actions import ActionCodec

    fixture_codec = ActionCodec()
    fixture_action_id = fixture_codec.encode(0, 1024**2, "AES_256_GCM")
    fixture_action_mask = [False] * len(fixture_codec)
    fixture_action_mask[fixture_action_id] = True
    fixture_next_action_mask = [False] * len(fixture_codec)
    task = {
        "action_schema_hash": fixture_codec.schema_hash,
        "candidate_evaluation_authorization_hash": None,
        "task_key": FIXTURE_TASK_KEY,
        "transport": "quic",
        "method": "Baseline",
        "method_order": ["Baseline"],
        "method_order_index": 0,
        "network_profile": "steady",
        "scenario_id": FIXTURE_SCENARIO_ID,
        "domain_label": "fixture.example",
        "file_size_mib": 1,
        "data_type": "mixed",
        "comparison_seed": 1,
        "condition_hash": FIXTURE_CONDITION_HASH,
        "repetition": 0,
        "config_hash": config_hash,
        "git_commit": git_commit,
        "model_binding_hash": "3" * 64,
        "project_config_hash": "4" * 64,
        "security_policy_hash": "5" * 64,
        "state_schema_hash": "6" * 64,
        "state_stats_hash": "7" * 64,
        "timeout_s": 900.0,
        "global_index": 0,
    }
    plan: dict[str, object] = {
        "schema_version": 1,
        "git_commit": git_commit,
        "config_hash": config_hash,
        "timeout_s": 900.0,
        "execution_scope": "linux_three_namespace_netem",
        "network_execution": "linux_netns_veth_tc_netem",
        "measurement_class": "controlled_emulation",
        "platform_class_required": "WSL2_or_native_linux",
        "project_config_hash": task["project_config_hash"],
        "security_policy_hash": task["security_policy_hash"],
        "deployable_transfer_count": 1,
        "analysis_only_count": 0,
        "tasks": [task],
        "analysis_only": [],
    }
    plan["plan_hash"] = domain_hash(PLAN_HASH_DOMAIN, plan)
    _write_json(root / "full_matrix_plan.json", plan)
    _write_json(
        root / "selection_scope.json",
        {
            "schema_version": 1,
            "plan_hash": plan["plan_hash"],
            "selected_task_count": 1,
            "selected_analysis_only_count": 0,
            "selected_task_keys": [FIXTURE_TASK_KEY],
            "selected_analysis_ids": [],
            "timeout_s": 900.0,
            "updated_utc": "2026-08-22T00:00:00+00:00",
        },
    )
    _write_json(
        root / "resolved_config.json",
        {
            "schema_version": 1,
            "apply_requested": True,
            "execution_scope": "linux_three_namespace_netem",
            "plan_hash": plan["plan_hash"],
            "project_config_hash": task["project_config_hash"],
            "security_policy_hash": task["security_policy_hash"],
            "timeout_s": 900.0,
        },
    )
    task_key = FIXTURE_TASK_KEY
    source = root / "sources" / f"{FIXTURE_SCENARIO_ID}.bin"
    source.parent.mkdir()
    source.write_bytes(b"s" * 1024**2)
    source_hash = sidecar.sha256_file(source)
    attempt_dir = root / "attempts" / task_key / "attempt-0000"
    transfer_id = f"n0000000-quic-baseline-{task_key[:8]}-a0000"
    capabilities = {
        "confidentiality": True,
        "data_integrity": True,
        "data_authentication": True,
        "forward_secrecy": True,
    }
    client_security = {
        "profile": "QUIC_TLS13",
        "negotiated_protocol": "QUICv1/TLS1.3",
        "endpoint_role": "client",
        "evidence_source": "aioquic-client-verified-handshake",
        "test_only": False,
        "forward_secrecy_verified": True,
        "negotiated_quic_version": 1,
        "peer_identity_verified": True,
        "capabilities": {**capabilities, "peer_authentication": True},
    }
    server_security = {
        "profile": "QUIC_TLS13",
        "negotiated_protocol": "QUICv1/TLS1.3",
        "endpoint_role": "server",
        "evidence_source": "aioquic-server-verified-handshake",
        "test_only": False,
        "forward_secrecy_verified": True,
        "negotiated_quic_version": 1,
        "peer_identity_verified": False,
        "capabilities": {**capabilities, "peer_authentication": False},
    }
    action_mask_hash = hashlib.sha256(
        bytes(int(item) for item in fixture_action_mask)
    ).hexdigest()
    action_trace_hash = hashlib.sha256(
        json.dumps(
            [
                {
                    "block_id": 0,
                    "base_action_mask_hash": action_mask_hash,
                    "effective_action_mask_hash": action_mask_hash,
                }
            ],
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    transfer: dict[str, object] = {field: None for field in sidecar.TRANSFER_EXACT_FIELDS}
    transfer.update({
        "ablation_invocation_hash": None,
        "ablation_invocation_hash_domain": None,
        "ablation_reference": None,
        "ablation_spec_hash": None,
        "ablation_variant": None,
        "action_mask_trace_hash": action_trace_hash,
        "action_schema_hash": task["action_schema_hash"],
        "task_key": task_key,
        "global_index": 0,
        "transfer_id": transfer_id,
        "attempt_number": 0,
        "attempt_wall_elapsed_s": 2.0,
        "authentication_failures": 0,
        "backend": "quic_linux_netem",
        "base_action_mask_hashes": json.dumps([action_mask_hash], separators=(",", ":")),
        "bytes_in_flight": 0,
        "candidate_evaluation_authorization_hash": None,
        "candidate_id": None,
        "candidate_model_hash": None,
        "client_security_evidence": json.dumps(client_security, sort_keys=True, separators=(",", ":")),
        "transport": "quic",
        "method": "Baseline",
        "method_order": '["Baseline"]',
        "method_order_index": 0,
        "network_profile": "steady",
        "scenario_id": FIXTURE_SCENARIO_ID,
        "scenario_path": "scenario.json",
        "condition_hash": task["condition_hash"],
        "condition_hash_domain": "sacf-real-protocol-condition-v1",
        "domain_label": "fixture.example",
        "file_size_mib": 1,
        "data_type": "mixed",
        "comparison_seed": 1,
        "seed": 1,
        "repetition": 0,
        "config_hash": config_hash,
        "git_commit": git_commit,
        "model_binding_hash": task["model_binding_hash"],
        "project_config_hash": task["project_config_hash"],
        "security_policy_hash": task["security_policy_hash"],
        "state_schema_hash": task["state_schema_hash"],
        "state_stats_hash": task["state_stats_hash"],
        "reward_schema_hash": sidecar.EXPECTED_REWARD_SCHEMA_HASH,
        "netem_schedule_hash": FIXTURE_NETEM_SCHEDULE_HASH,
        "netem_schedule_hash_domain": "sacf-linux-netem-schedule-v1",
        "timeout_s": 900.0,
        "status": "ok",
        "completed": True,
        "completion_rate": 1.0,
        "timed_out": False,
        "elapsed_s": 1.0,
        "handshake_s": 0.1,
        "blocks": 1,
        "receiver_confirmed_blocks": 1,
        "dynamic_policy_decisions": 1,
        "source_cache_path": source.resolve().as_posix(),
        "source_sha256": source_hash,
        "destination_sha256": source_hash,
        "hash_match": True,
        "received_payload_retained": False,
        "goodput_bps": float(source.stat().st_size * 8),
        "goodput_mbps": source.stat().st_size * 8 / 1_000_000,
        "wire_bytes": source.stat().st_size,
        "fallback_count": 0,
        "switch_count": 0,
        "policy_inference_p50_ms": 0.0,
        "policy_inference_p95_ms": 0.0,
        "cpu_percent_peak": None,
        "host_cpu_percent_peak": 0.0,
        "process_rss_mib_peak": 1.0,
        "retransmissions": None,
        "pto_count": None,
        "cwnd_bytes": 0,
        "key_mode": "secure_random",
        "predictable_test_key": False,
        "security_claim_eligible": True,
        "security_evidence_complete": True,
        "profile_exposure_complete": True,
        "dynamic_claim_eligible": True,
        "netem_segments_expected": 1,
        "netem_segments_observed": 1,
        "netem_segments_applied": 1,
        "netem_segment_indices_expected": "[0]",
        "netem_segment_indices_observed": "[0]",
        "netem_segment_indices_applied": "[0]",
        "base_action_mask_hashes": json.dumps([action_mask_hash], separators=(",", ":")),
        "effective_action_mask_hashes": json.dumps([action_mask_hash], separators=(",", ":")),
        "environment_binding_hash": environment_binding_hash,
        "execution_scope": "linux_three_namespace_netem",
        "platform_class_required": "WSL2_or_native_linux",
        "platform_class": "WSL2",
        "result_class": "wsl2_netns_netem_real_protocol",
        "network_execution": "linux_netns_veth_tc_netem",
        "measurement_class": "controlled_emulation",
        "policy_version": "fixture:Baseline",
        "guard_registry_events": "[]",
        "timing": json.dumps(
            {
                "profile_conditioned_monotonic_ns": 1_000_000_000,
                "profile_conditioned_wall_time_ns": 1_787_356_795_000_000_000,
                "client_handshake_start_monotonic_ns": 2_000_000_000,
                "client_handshake_start_wall_time_ns": 1_787_356_796_000_000_000,
                "client_handshake_end_monotonic_ns": 2_100_000_000,
                "client_handshake_end_wall_time_ns": 1_787_356_796_100_000_000,
                "profile_start_monotonic_ns": 3_000_000_000,
                "profile_start_wall_time_ns": 1_787_356_797_000_000_000,
                "client_transfer_start_monotonic_ns": 4_000_000_000,
                "client_transfer_start_wall_time_ns": 1_787_356_798_000_000_000,
                "client_transfer_end_monotonic_ns": 5_000_000_000,
                "client_transfer_end_wall_time_ns": 1_787_356_799_000_000_000,
            },
            sort_keys=True,
            separators=(",", ":"),
        ),
        "client_security_evidence": json.dumps(client_security, sort_keys=True, separators=(",", ":")),
        "server_security_evidence": json.dumps(server_security, sort_keys=True, separators=(",", ":")),
        "pre_telemetry_path": "pre_telemetry.json",
        "security_violations": 0,
        "illegal_actions": 0,
        "hash_failures": 0,
        "authentication_failures": 0,
    })
    block: dict[str, object] = {field: None for field in sidecar.BLOCK_EXACT_FIELDS}
    block.update({
        "task_key": task_key,
        "global_index": 0,
        "transfer_id": transfer_id,
        "attempt_number": 0,
        "ablation_reference": None,
        "ablation_spec_hash": None,
        "ablation_variant": None,
        "action_mask": json.dumps(fixture_action_mask, separators=(",", ":")),
        "next_action_mask": json.dumps(
            fixture_next_action_mask, separators=(",", ":")
        ),
        "action_mask_hash": action_mask_hash,
        "base_action_mask_hash": action_mask_hash,
        "effective_action_mask_hash": action_mask_hash,
        "action_schema_hash": task["action_schema_hash"],
        "authentication_failures": 0,
        "backend": "quic_linux_netem",
        "bandwidth_setting_mbps": 10.0,
        "baseline_action_id": fixture_action_id,
        "baseline_reference_bps": None,
        "block_start_elapsed_s": 0.0,
        "block_start_monotonic_ns": 4_000_000_000,
        "block_end_monotonic_ns": 5_000_000_000,
        "block_start_wall_time_ns": 1_787_356_798_000_000_000,
        "block_end_wall_time_ns": 1_787_356_799_000_000_000,
        "bytes_in_flight": 0,
        "candidate_evaluation_authorization_hash": None,
        "candidate_id": None,
        "compressed_bytes": None,
        "compression_id": 0,
        "compression_ms": None,
        "condition_hash": task["condition_hash"],
        "condition_hash_domain": "sacf-real-protocol-condition-v1",
        "crypto_ms": None,
        "crypto_profile": "AES_256_GCM",
        "cwnd_bytes": 0,
        "block_id": 0,
        "transport": "quic",
        "method": "Baseline",
        "method_order": '["Baseline"]',
        "method_order_index": 0,
        "network_profile": "steady",
        "scenario_id": FIXTURE_SCENARIO_ID,
        "scenario_path": "scenario.json",
        "domain_label": "fixture.example",
        "file_size_mib": 1,
        "data_type": "mixed",
        "comparison_seed": 1,
        "seed": 1,
        "repetition": 0,
        "config_hash": config_hash,
        "git_commit": git_commit,
        "model_binding_hash": task["model_binding_hash"],
        "project_config_hash": task["project_config_hash"],
        "security_policy_hash": task["security_policy_hash"],
        "state_schema_hash": task["state_schema_hash"],
        "state_stats_hash": task["state_stats_hash"],
        "reward_schema_hash": transfer["reward_schema_hash"],
        "netem_schedule_hash": transfer["netem_schedule_hash"],
        "netem_schedule_hash_domain": "sacf-linux-netem-schedule-v1",
        "timeout_s": 900.0,
        "delay_setting_ms": 0.0,
        "delivery_rate_bps": None,
        "duplicate_setting": 0.0,
        "duration_s": 1.0,
        "elapsed_s": 1.0,
        "environment_binding_hash": transfer["environment_binding_hash"],
        "executed_action_id": fixture_action_id,
        "execution_scope": "linux_three_namespace_netem",
        "fallback_reasons": "[]",
        "fallback_used": False,
        "fragment_size": source.stat().st_size,
        "goodput_bps": float(source.stat().st_size * 8),
        "granularity": "receiver_confirmed_superblock_closed_loop",
        "hash_failures": 0,
        "host_cpu_percent": 0.0,
        "illegal_actions": 0,
        "inference_ms": 0.0,
        "jitter_setting_ms": 0.0,
        "learning_state_app_feedback_delay_ms": None,
        "learning_state_cpu_percent": None,
        "learning_state_exclusions": '["app_feedback_delay_ms","cpu_percent","memory_mib"]',
        "learning_state_memory_mib": None,
        "legal_action_count": 1,
        "loss_rate": None,
        "loss_setting": 0.0,
        "measurement_class": "controlled_emulation",
        "min_rtt_ms": 0.0,
        "netem_conditions": '{"bandwidth_mbps":10.0,"delay_ms":0.0,"duplicate_rate":0.0,"jitter_ms":0.0,"loss_rate":0.0,"reorder_rate":0.0}',
        "netem_segment": 0,
        "netem_segment_overlap": (
            '[{"conditions":{"bandwidth_mbps":10.0,"delay_ms":0.0,'
            '"duplicate_rate":0.0,"jitter_ms":0.0,"loss_rate":0.0,'
            '"reorder_rate":0.0},"fraction":1.0,"overlap_ns":1000000000,'
            '"overlap_s":1.0,"segment":0}]'
        ),
        "network_execution": "linux_netns_veth_tc_netem",
        "next_observation_hash": hashlib.sha256(b"[]").hexdigest(),
        "observation_hash": hashlib.sha256(b"[]").hexdigest(),
        "ood_score": None,
        "plain_bytes": source.stat().st_size,
        "platform_class": "WSL2",
        "platform_class_required": "WSL2_or_native_linux",
        "policy_inference_ms": 0.0,
        "process_rss_mib": 1.0,
        "proposed_action_id": fixture_action_id,
        "pto_count": None,
        "receipt_plain_bytes": source.stat().st_size,
        "receipt_file_id": transfer_id,
        "receipt_block_id": 0,
        "receipt_accepted": True,
        "receipt_block_sha256": source_hash,
        "receipt_config_version": 1,
        "receipt_processing_ns": 1_000_000,
        "receipt_reason": "",
        "receipt_version": 2,
        "receiver_confirmed_block_duration_s": 1.0,
        "receiver_processing_s": 0.001,
        "reorder_setting": 0.0,
        "result_class": "wsl2_netns_netem_real_protocol",
        "retransmissions": None,
        "reward": -1.0,
        "reward_action_id": fixture_action_id,
        "reward_components": '{"receiver_confirmed_duration":-1.0}',
        "rttvar_ms": 0.0,
        "security_violations": 0,
        "source_cache_path": source.resolve().as_posix(),
        "srtt_ms": 0.0,
        "timeout_count": None,
        "transport_metrics": "{}",
        "wire_bytes": source.stat().st_size,
    })
    assert set(transfer) == set(sidecar.TRANSFER_EXACT_FIELDS)
    assert set(block) == set(sidecar.BLOCK_EXACT_FIELDS)
    attempt: dict[str, object] = {
        "schema_version": 1,
        "created_utc": "2026-08-22T00:00:00+00:00",
        "attempt_number": 0,
        "task": task,
        "transfer": transfer,
        "blocks": [block],
    }
    attempt["record_hash"] = domain_hash("sacf-linux-netem-attempt-v1", attempt)
    _write_json(
        attempt_dir / "scenario.json",
        {
            "scenario_id": FIXTURE_SCENARIO_ID,
            "condition_hash": FIXTURE_CONDITION_HASH,
            "condition_hash_domain": "sacf-real-protocol-condition-v1",
            "netem_schedule_hash": FIXTURE_NETEM_SCHEDULE_HASH,
            "netem_schedule_hash_domain": "sacf-linux-netem-schedule-v1",
            "domain_label": "fixture.example",
            "comparison_seed": 1,
            "condition": copy.deepcopy(FIXTURE_CONDITION),
            "netem_schedule": copy.deepcopy(FIXTURE_NETEM_SCHEDULE),
        },
    )
    _write_json(
        attempt_dir / "netem_schedule.json",
        [
            {
                "segment": 0,
                "scheduled_start_s": 0.0,
                "applied_elapsed_s": 0.0,
                "applied_monotonic_ns": 3_000_000_000,
                "applied_wall_time_ns": 1_787_356_797_000_000_000,
                "netem_seed": 2,
                "conditions": copy.deepcopy(FIXTURE_NETEM_CONDITIONS),
                "condition_attestation": _fixture_condition_attestation(),
            }
        ],
    )
    client_payload = {
            "status": "ok",
            "execution_scope": "linux_three_namespace_netem",
            "network_profile": "steady",
            "candidate_id": None,
            "candidate_evaluation_authorization_hash": None,
            "scenario": {
                "scenario_id": FIXTURE_SCENARIO_ID,
                "condition_hash": FIXTURE_CONDITION_HASH,
                "condition_hash_domain": "sacf-real-protocol-condition-v1",
                "netem_schedule_hash": FIXTURE_NETEM_SCHEDULE_HASH,
                "netem_schedule_hash_domain": "sacf-linux-netem-schedule-v1",
                "domain_label": "fixture.example",
                "comparison_seed": 1,
            },
            "security_evidence": copy.deepcopy(client_security),
            "result": {
                "completed": True,
                "source_sha256": source_hash,
                "destination_sha256": source_hash,
            },
            "blocks": 1,
            "bytes_framed": source.stat().st_size,
            "elapsed_s": 1.0,
            "handshake_s": 0.1,
            "timing": json.loads(str(transfer["timing"])),
            "learning_state_telemetry_semantics": copy.deepcopy(
                __import__(
                    "sacf_rl.experiments.real_policy",
                    fromlist=["REAL_LEARNING_TELEMETRY_SEMANTICS"],
                ).REAL_LEARNING_TELEMETRY_SEMANTICS
            ),
            "block_records": [
                {
                    "block_id": 0,
                    "started_monotonic_ns": 4_000_000_000,
                    "completed_monotonic_ns": 5_000_000_000,
                    "duration_s": 1.0,
                    "config": {
                        "compression_id": 0,
                        "fragment_size": source.stat().st_size,
                        "crypto_profile": "AES_256_GCM",
                    },
                    "receipt": {
                        "accepted": True,
                        "version": 2,
                        "file_id": transfer_id,
                        "block_id": 0,
                        "config_version": 1,
                        "block_sha256": source_hash,
                        "reason": "",
                        "plain_bytes": source.stat().st_size,
                        "processing_ns": 1_000_000,
                    },
                    "bytes_framed": source.stat().st_size,
                    "compressed_bytes": None,
                    "compression_ms": None,
                    "crypto_ms": None,
                    "transport_metrics": {},
                }
            ],
            "decisions": [
                {
                    "block_id": 0,
                    "proposed_action_id": fixture_action_id,
                    "baseline_action_id": fixture_action_id,
                    "executed_action_id": fixture_action_id,
                    "inference_ms": 0.0,
                    "fallback_used": False,
                    "fallback_reasons": [],
                    "action_mask_hash": action_mask_hash,
                    "base_action_mask_hash": action_mask_hash,
                    "effective_action_mask_hash": action_mask_hash,
                    "ablation_spec_hash": None,
                    "ablation_variant": None,
                    "ablation_reference": None,
                    "legal_action_count": 1,
                    "baseline_reference_bps": None,
                    "ood_score": None,
                }
            ],
            "transitions": [
                {
                    "scenario_id": FIXTURE_SCENARIO_ID,
                    "action_mask": fixture_action_mask,
                    "next_action_mask": fixture_next_action_mask,
                    "reward": -1.0,
                    "reward_action_id": fixture_action_id,
                    "observation": [],
                    "next_observation": [],
                    "action_schema_hash": task["action_schema_hash"],
                    "state_schema_hash": task["state_schema_hash"],
                    "state_stats_hash": task["state_stats_hash"],
                    "reward_schema_hash": sidecar.EXPECTED_REWARD_SCHEMA_HASH,
                    "security_violations": 0,
                    "invalid_actions": 0,
                    "authentication_failures": 0,
                    "hash_failures": 0,
                }
            ],
            "outcome_snapshots": [
                {
                    "goodput_bps": float(source.stat().st_size * 8),
                    "srtt_ms": 0.0,
                    "rttvar_ms": 0.0,
                    "min_rtt_ms": 0.0,
                    "loss_rate": None,
                    "retransmissions": None,
                    "timeout_count": None,
                    "pto_count": None,
                    "cwnd_bytes": 0,
                    "bytes_in_flight": 0,
                    "delivery_rate_bps": None,
                    "app_feedback_delay_ms": None,
                    "cpu_percent": None,
                    "memory_mib": None,
                }
            ],
            "runtime_audit_metrics": [
                {
                    "block_id": 0,
                    "receiver_confirmed_block_duration_s": 1.0,
                    "host_cpu_percent": 0.0,
                    "process_rss_mib": 1.0,
                    "learning_state_exclusions": [
                        "app_feedback_delay_ms",
                        "cpu_percent",
                        "memory_mib",
                    ],
                }
            ],
            "pre_telemetry": {"block_id": 0, "transport": "quic"},
            "pre_transport_metrics": {},
            "transport_runtime": {},
            "candidate_evaluation": False,
            "ablation": None,
            "trajectory_path": (attempt_dir / "transitions.jsonl").resolve().as_posix(),
            "trajectory_count": 1,
            "qlog_path": (attempt_dir / "client.qlog.json").resolve().as_posix(),
            "evidence_schema_version": 2,
            "partial": False,
            "recoverable_evidence": True,
            "final_transport_metrics": {
                "retransmissions": None,
                "pto_count": None,
                "cwnd_bytes": 0,
                "bytes_in_flight": 0,
            },
        }
    _write_json(attempt_dir / "client.json", client_payload)
    server_payload = {
            "status": "ok",
            "execution_scope": "linux_three_namespace_netem",
            "scenario": {
                "scenario_id": FIXTURE_SCENARIO_ID,
                "condition_hash": FIXTURE_CONDITION_HASH,
                "condition_hash_domain": "sacf-real-protocol-condition-v1",
                "netem_schedule_hash": FIXTURE_NETEM_SCHEDULE_HASH,
                "netem_schedule_hash_domain": "sacf-linux-netem-schedule-v1",
                "domain_label": "fixture.example",
                "comparison_seed": 1,
            },
            "security_evidence": copy.deepcopy(server_security),
            "result": {
                "completed": True,
                "source_sha256": source_hash,
                "destination_sha256": source_hash,
            },
        }
    _write_json(attempt_dir / "server.json", server_payload)
    from sacf_rl.experiments.netem import LinuxNetemTopology

    fixture_directional = LinuxNetemTopology.directional_seeds(2)
    command_common = (
        "root netem limit 20000 rate 10.000000mbit delay 0.000ms 0.000ms "
        "loss random 0.000000% 25% reorder 0.000000% duplicate 0.000000%"
    )
    _write_json(
        attempt_dir / "netem_commands.json",
        [
            {
                "segment": 0,
                "netem_seed": 2,
                "commands": [
                    (
                        "/usr/bin/ip netns exec fixture-router /usr/sbin/tc qdisc "
                        "replace dev veth-router-client "
                        f"{command_common} seed {fixture_directional['server_to_client']}"
                    ),
                    (
                        "/usr/bin/ip netns exec fixture-router /usr/sbin/tc qdisc "
                        "replace dev veth-router-server "
                        f"{command_common} seed {fixture_directional['client_to_server']}"
                    ),
                ],
            }
        ],
    )
    _write_json(attempt_dir / "pre_telemetry.json", client_payload["pre_telemetry"])
    (attempt_dir / "client.stdout.log").write_text(
        json.dumps(client_payload, sort_keys=True) + "\n", encoding="utf-8"
    )
    (attempt_dir / "server.log").write_text(
        json.dumps(server_payload, sort_keys=True) + "\n", encoding="utf-8"
    )
    (attempt_dir / "transitions.jsonl").write_text(
        "".join(
            json.dumps(row, sort_keys=True, separators=(",", ":")) + "\n"
            for row in client_payload["transitions"]
        ),
        encoding="utf-8",
    )
    checkpoint_timing = {
        key: value
        for key, value in client_payload["timing"].items()
        if key
        not in {
            "client_transfer_end_monotonic_ns",
            "client_transfer_end_wall_time_ns",
        }
    }
    _write_json(
        attempt_dir / "block_checkpoints" / "block-00000000.json",
        {
            "evidence_schema_version": 2,
            "status": "block_complete",
            "block_id": 0,
            "block_record": client_payload["block_records"][0],
            "decision": client_payload["decisions"][0],
            "transition": client_payload["transitions"][0],
            "outcome_snapshot": client_payload["outcome_snapshots"][0],
            "security_evidence": client_payload["security_evidence"],
            "transport_runtime": client_payload["transport_runtime"],
            "pre_transport_metrics": client_payload["pre_transport_metrics"],
            "scenario": client_payload["scenario"],
            "timing": checkpoint_timing,
            "candidate_evaluation_authorization_hash": None,
            "candidate_evaluation": False,
            "ablation": None,
        },
    )
    _write_json(attempt_dir / "attempt.json", attempt)
    _write_qlog(
        attempt_dir / "client.qlog.json",
        {
            "qlog_format": "JSON",
            "qlog_version": "0.3",
            "traces": [
                {
                    "common_fields": {"ODCID": "0123456789abcdef"},
                    "events": [
                        {
                            "data": {"chosen_version": 1, "client_versions": [1]},
                            "name": "transport:version_information",
                            "time": 1.0,
                        }
                    ],
                    "vantage_point": {"name": "aioquic", "type": "client"},
                }
            ],
        },
    )
    _write_json(
        attempt_dir / "received_cleanup.json",
        {
            "bytes": source.stat().st_size,
            "deleted": True,
            "hash_verified": True,
            "path": "received.bin",
            "sha256": source_hash,
        },
    )
    (root / "per_transfer.csv").write_bytes(
        sidecar._csv_projection_bytes([transfer], empty_fields=())
    )
    (root / "per_block.csv").write_bytes(
        sidecar._csv_projection_bytes([block], empty_fields=())
    )
    attempt_csv_row = dict(transfer)
    attempt_csv_row["attempt_record_hash"] = attempt["record_hash"]
    (root / "attempts.csv").write_bytes(
        sidecar._csv_projection_bytes([attempt_csv_row], empty_fields=())
    )
    _write_json(root / "skipped.json", [])
    _write_json(root / "failures.json", [])
    _write_json(
        root / "netem_cleanup.json",
        {
            "attempts": [
                {"kind": "namespace", "name": "ns0", "returncode": 0, "stderr": ""},
                {"kind": "root_veth", "name": "veth0", "returncode": 0, "stderr": ""},
            ],
            "owned_namespaces": ["ns0"],
            "owned_veths": ["veth0"],
            "remaining_owned_namespaces": [],
            "remaining_root_veths": [],
            "verified": True,
        },
    )
    (root / ".runner.lock").write_text("locked-and-released\n", encoding="utf-8")
    attempt_files: dict[str, object] = {}
    for path in sorted(attempt_dir.rglob("*")):
        if path.is_file():
            attempt_files[path.relative_to(attempt_dir).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": sidecar.sha256_file(path),
            }
    attempt_manifest = attempt_dir / "attempt_manifest.json"
    _write_json(
        attempt_manifest,
        {
            "schema_version": 1,
            "created_utc": "2026-08-22T00:00:01+00:00",
            "files": attempt_files,
        },
    )
    files: dict[str, object] = {}
    for relative in (
        "full_matrix_plan.json",
        "selection_scope.json",
        "resolved_config.json",
        "environment.json",
        "namespace_topology.json",
        "netem_initial_validation.json",
        "per_transfer.csv",
        "per_block.csv",
        "attempts.csv",
        "skipped.json",
        "failures.json",
        "netem_cleanup.json",
    ):
        path = root / relative
        files[relative] = {
            "bytes": path.stat().st_size,
            "sha256": sidecar.sha256_file(path),
        }
    attempt_index_row = {
        "task_key": task_key,
        "attempt_number": 0,
        "status": "ok",
        "completed": True,
        "record_hash": attempt["record_hash"],
        "attempt_path": f"attempts/{task_key}/attempt-0000/attempt.json",
        "attempt_manifest_path": (
            f"attempts/{task_key}/attempt-0000/attempt_manifest.json"
        ),
        "attempt_manifest_sha256": sidecar.sha256_file(attempt_manifest),
    }
    manifest: dict[str, object] = {
            "schema_version": 1,
            "created_utc": "2026-08-22T00:00:00+00:00",
            "updated_utc": "2026-08-22T00:00:01+00:00",
            "plan_hash": plan["plan_hash"],
            "environment_binding_hash": environment_binding_hash,
            "execution_scope": "linux_three_namespace_netem",
            "network_execution": "linux_netns_veth_tc_netem",
            "measurement_class": "controlled_emulation",
            "platform_class_required": "WSL2_or_native_linux",
            "platform_class": "WSL2",
            "result_class": "wsl2_netns_netem_real_protocol",
            "project_config_hash": task["project_config_hash"],
            "security_policy_hash": task["security_policy_hash"],
            "timeout_s": 900.0,
            "planning_only": False,
            "attempt_index": "attempts/*/attempt-*/attempt_manifest.json",
            "attempt_count": 1,
            "failed_attempt_count": 0,
            "effective_task_count": 1,
            "effective_transfer_count": 1,
            "completed_transfer_count": 1,
            "skipped_task_count": 0,
            "planned_deployable_transfers": 1,
            "planned_analysis_only": 0,
            "selected_deployable_transfers": 1,
            "selected_analysis_only": 0,
            "latest_attempt": copy.deepcopy(attempt_index_row),
            "files": files,
            "sources": {
                FIXTURE_SCENARIO_ID: {
                    "path": f"sources/{FIXTURE_SCENARIO_ID}.bin",
                    "bytes": source.stat().st_size,
                    "sha256": sidecar.sha256_file(source),
                }
            },
            "attempts": {task_key: [attempt_index_row]},
        }
    if not legacy_environment_v1_diagnostic:
        manifest.update(
            {
                "environment_schema_version": 2,
                "environment_binding_domain": sidecar.WSL_ENVIRONMENT_BINDING_DOMAIN,
            }
        )
    _write_json(root / "manifest.json", manifest)
    return root, str(plan["plan_hash"])


def _refresh_root_manifest_file(root: Path, relative: str) -> None:
    path = root / relative
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"][relative] = {
        "bytes": path.stat().st_size,
        "sha256": sidecar.sha256_file(path),
    }
    _write_json(manifest_path, manifest)


def _refresh_attempt_manifest_file(root: Path, relative: str) -> None:
    attempt_dir = next(root.glob("attempts/*/attempt-0000"))
    path = attempt_dir / relative
    attempt_manifest_path = attempt_dir / "attempt_manifest.json"
    attempt_manifest = json.loads(attempt_manifest_path.read_text(encoding="utf-8"))
    attempt_manifest["files"][relative] = {
        "bytes": path.stat().st_size,
        "sha256": sidecar.sha256_file(path),
    }
    _write_json(attempt_manifest_path, attempt_manifest)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = manifest["attempts"][FIXTURE_TASK_KEY][0]
    index["attempt_manifest_sha256"] = sidecar.sha256_file(attempt_manifest_path)
    manifest["latest_attempt"] = copy.deepcopy(index)
    _write_json(manifest_path, manifest)


def _resign_attempt(root: Path, attempt: dict[str, object]) -> None:
    attempt_path = next(root.glob("attempts/*/attempt-0000/attempt.json"))
    attempt.pop("record_hash", None)
    attempt["record_hash"] = domain_hash("sacf-linux-netem-attempt-v1", attempt)
    _write_json(attempt_path, attempt)
    attempt_manifest_path = attempt_path.parent / "attempt_manifest.json"
    attempt_manifest = json.loads(attempt_manifest_path.read_text(encoding="utf-8"))
    attempt_manifest["files"]["attempt.json"] = {
        "bytes": attempt_path.stat().st_size,
        "sha256": sidecar.sha256_file(attempt_path),
    }
    _write_json(attempt_manifest_path, attempt_manifest)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = manifest["attempts"][FIXTURE_TASK_KEY][0]
    index["record_hash"] = attempt["record_hash"]
    index["attempt_manifest_sha256"] = sidecar.sha256_file(attempt_manifest_path)
    manifest["latest_attempt"] = copy.deepcopy(index)
    _write_json(manifest_path, manifest)


def _resign_attempt_and_csv(root: Path, attempt: dict[str, object]) -> None:
    _resign_attempt(root, attempt)
    (root / "per_transfer.csv").write_bytes(
        sidecar._csv_projection_bytes([attempt["transfer"]], empty_fields=())
    )
    (root / "per_block.csv").write_bytes(
        sidecar._csv_projection_bytes(attempt["blocks"], empty_fields=())
    )
    attempt_csv_row = dict(attempt["transfer"])
    attempt_csv_row["attempt_record_hash"] = attempt["record_hash"]
    (root / "attempts.csv").write_bytes(
        sidecar._csv_projection_bytes([attempt_csv_row], empty_fields=())
    )
    _refresh_root_manifest_file(root, "per_transfer.csv")
    _refresh_root_manifest_file(root, "per_block.csv")
    _refresh_root_manifest_file(root, "attempts.csv")


def _collect_fixture_run(
    root: Path,
    plan_hash: str,
    *,
    diagnostic_allow_legacy_environment_v1: bool = False,
) -> dict[str, object]:
    return sidecar._collect_run_artifacts(
        root,
        expected_plan_hash=plan_hash,
        expected_selected=1,
        expected_qlogs=1,
        expected_task_keys=[FIXTURE_TASK_KEY],
        expected_qlog_task_keys=[FIXTURE_TASK_KEY],
        diagnostic_allow_legacy_environment_v1=(
            diagnostic_allow_legacy_environment_v1
        ),
    )


def _storage_identity() -> dict[str, object]:
    return _sealed_storage_snapshot()


def _sealed_storage_snapshot() -> dict[str, object]:
    logical_bytes = 640 * 1024**3
    snapshot: dict[str, object] = {
        "hash_domain": sidecar.SNAPSHOT_HASH_DOMAIN,
        "windows_host": _windows_payload(),
        "wsl_backing": {
            "path": "/mnt/d/store/evidence.btrfs",
            "wslpath_windows": "D:\\store\\evidence.btrfs",
            "regular": True,
            "symlink": False,
            "st_dev": 1,
            "st_ino": 2,
            "st_size": logical_bytes,
            "st_blksize": 4096,
        },
        "loop": {
            "path": "/dev/loop0",
            "major_minor": "7:0",
            "back_file_reported": "/mnt/d/store/evidence.btrfs",
            "sysfs_backing_file": "/mnt/d/store/evidence.btrfs",
            "offset_bytes": 0,
            "sizelimit_bytes": 0,
            "size_bytes": logical_bytes,
            "logical_sector_bytes": 512,
            "read_only": False,
            "autoclear": False,
        },
        "btrfs": {
            "uuid": "59743bcc-e470-43bf-815e-32a544d33b48",
            "label": "sacf-evidence",
            "device_uuid": "3f4c1aaf-873e-46c9-a811-62c0501a46dc",
            "device": "/dev/loop0",
            "total_bytes": logical_bytes,
            "statvfs_available_bytes": 100 * 1024**3,
        },
        "mount": {
            "target": "/evidence",
            "source": "/dev/loop0",
            "fstype": "btrfs",
            "fsroot": "/",
            "uuid": "59743bcc-e470-43bf-815e-32a544d33b48",
            "label": "sacf-evidence",
            "major_minor": "7:0",
            "options_exact": sorted(sidecar.REQUIRED_MOUNT_OPTIONS),
            "required_options": sorted(sidecar.REQUIRED_MOUNT_OPTIONS),
        },
        "discard": {
            "granularity_bytes": 0,
            "max_bytes": 0,
            "supported": False,
            "reclamation_assumed": False,
        },
        "device_errors": {name: 0 for name in sidecar.DEVICE_ERROR_NAMES},
        "raw_linux_probes": {
            name: {}
            for name in (
                "wslpath_script",
                "wslpath_backing",
                "powershell",
                "findmnt",
                "losetup",
                "losetup_join",
                "lsblk_discard",
                "blkid",
                "btrfs_dump_super_backing",
                "btrfs_dump_super_loop",
                "btrfs_device_stats",
                "btrfs_filesystem_usage",
                "sysfs_loop_size",
                "sysfs_logical_sector",
                "sysfs_discard_granularity",
                "sysfs_discard_max",
                "sysfs_backing_file",
            )
        },
    }
    sidecar._domain_seal(
        snapshot, field="snapshot_hash", domain=sidecar.SNAPSHOT_HASH_DOMAIN
    )
    return snapshot


def _dry_run_binding(
    tmp_path: Path,
) -> tuple[dict[str, object], dict[str, object], dict[str, object], Path]:
    repository = tmp_path / "repo"
    repository.mkdir()
    config = repository / "config.yaml"
    config.write_text(
        "\n".join(
            (
                "superblock_size: 1048576",
                "artifact_policy:",
                "  qlog_reserve_ratio: 2.0",
                f"  structured_bytes_per_block: {FIXTURE_STRUCTURED_BYTES_PER_BLOCK}",
                "  disk_safety_factor: 1.25",
                "",
            )
        ),
        encoding="utf-8",
    )
    dry_root = tmp_path / "dry"
    dry_root.mkdir()
    task = {
        "task_key": FIXTURE_TASK_KEY,
        "transport": "quic",
        "scenario_id": "scenario-1",
        "file_size_mib": 1,
        "global_index": 0,
    }
    plan: dict[str, object] = {
        "schema_version": 1,
        "git_commit": "a" * 40,
        "config_hash": sidecar.sha256_file(config),
        "timeout_s": 900.0,
        "tasks": [task],
        "analysis_only": [],
    }
    plan["plan_hash"] = domain_hash(PLAN_HASH_DOMAIN, plan)
    selection = {
        "plan_hash": plan["plan_hash"],
        "selected_task_count": 1,
        "selected_analysis_only_count": 0,
        "start_index": 0,
        "only_profile": [],
        "only_transport": ["quic"],
        "only_method": [],
        "only_size": [],
        "only_content": [],
        "only_repetition": [],
        "candidate_evaluation_authorization_hash": None,
        "timeout_s": 900.0,
    }
    scope = {
        "schema_version": 1,
        "plan_hash": plan["plan_hash"],
        "timeout_s": 900.0,
        "updated_utc": "2026-08-22T00:00:00+00:00",
        "selected_task_count": 1,
        "selected_analysis_only_count": 0,
        "selected_task_keys": [FIXTURE_TASK_KEY],
        "selected_analysis_ids": [],
    }
    files = {
        "dry_full_matrix_plan": ("full_matrix_plan.json", plan),
        "dry_storage_plan": (
            "storage_plan.json",
            _fixture_storage_plan([task]),
        ),
        "dry_selection": ("selection.json", selection),
        "dry_selection_scope": ("selection_scope.json", scope),
    }
    records: dict[str, object] = {}
    for field, (filename, payload) in files.items():
        path = dry_root / filename
        _write_json(path, payload)
        records[field] = sidecar._file_record(path, label=field)
    binding: dict[str, object] = {
        "dry_root": dry_root.resolve().as_posix(),
        "expected_plan_hash": plan["plan_hash"],
        "expected_commit": "a" * 40,
        "selected_task_count": 1,
        "selected_analysis_only_count": 0,
        "selected_task_keys": [FIXTURE_TASK_KEY],
        "expected_qlog_count": 1,
        "expected_qlog_task_keys": [FIXTURE_TASK_KEY],
        "planned_required_free_bytes": 16_806_871_040,
        **records,
    }
    capacity = sidecar._capacity_policy(
        planned_required=16_806_871_040,
        host_required=31_657_328_640,
        floor=30 * 1024**3,
        minimum_host_required=16_806_871_040,
    )
    invocation = {
        "runner_argv_exact": [
            sys.executable,
            "-m",
            "sacf_rl.experiments.linux_netem_runner",
            "--config",
            str(config),
            "--output",
            str(tmp_path / "run"),
            "--timeout-s",
            "900",
            "--only-transport",
            "quic",
            "--apply",
        ]
    }
    return binding, capacity, invocation, repository


def _synthetic_wsl_environment() -> dict[str, object]:
    stdout = "WSL version: 2.5.9.0\r\n".encode("utf-16-le")
    stderr = b""
    provenance = {
        "schema_version": sidecar.WSL_APPLICATION_PROVENANCE_SCHEMA_VERSION,
        "source": sidecar.WSL_APPLICATION_PROVENANCE_SOURCE,
        "executable_path": "/mnt/c/Windows/System32/wsl.exe",
        "executable_bytes": 123,
        "executable_sha256": "f" * 64,
        "argv": ["/mnt/c/Windows/System32/wsl.exe", "--version"],
        "returncode": 0,
        "stdout_encoding": "utf-16-le",
        "stdout_raw_base64": __import__("base64").b64encode(stdout).decode("ascii"),
        "stderr_raw_base64": "",
        "stdout_sha256": __import__("hashlib").sha256(stdout).hexdigest(),
        "stderr_sha256": __import__("hashlib").sha256(stderr).hexdigest(),
        "stdout_lines": ["WSL version: 2.5.9.0"],
        "stderr_lines": [],
        "parsed_version": "2.5.9.0",
    }
    value: dict[str, object] = {
        "created_utc": "2026-08-22T00:00:00+00:00",
        "platform_class": "WSL2",
        "network_execution": "linux_netns_veth_tc_netem",
        "measurement_class": "controlled_emulation",
        "is_wsl2": True,
        "wsl_application_version": "2.5.9.0",
        "wsl_version_output": ["WSL version: 2.5.9.0"],
        "system": "Linux",
        "kernel_release": "6.6.87.2-microsoft-standard-WSL2",
        "kernel_version": "#1 SMP microsoft WSL2",
        "proc_version": "Linux version microsoft-standard-WSL2",
        "python": sys.version,
        "python_executable": sys.executable,
        "os_release": {"ID": "ubuntu", "PRETTY_NAME": "Ubuntu 24.04"},
        "ubuntu_version": "Ubuntu 24.04",
        "cpu": "fixture CPU",
        "logical_cpu_count": 8,
        "physical_cpu_count": 4,
        "memory_total_bytes": 16 * 1024**3,
        "memory_available_bytes": 8 * 1024**3,
        "swap_total_bytes": 4 * 1024**3,
        "swap_used_bytes": 0,
        "load_average_1_5_15": [0.1, 0.2, 0.3],
        "packages": {"sacf-rl": "0.1", "torch": "2.0", "aioquic": "1.2.0"},
        "environment_schema_version": 2,
        "environment_binding_domain": sidecar.WSL_ENVIRONMENT_BINDING_DOMAIN,
        "wsl_application_provenance": provenance,
    }
    value["environment_binding_hash"] = sidecar.environment_binding(value)
    return value


def _command_fixture(
    executable: Path,
    cwd: Path,
    *,
    argv: list[str] | None = None,
    stdout: bytes = b"",
    stderr: bytes = b"",
) -> dict[str, object]:
    return {
        "executable": sidecar._file_record(executable, label="fixture executable"),
        "argv": [str(executable)] if argv is None else argv,
        "cwd": cwd.resolve().as_posix(),
        "environment": dict(sidecar.FIXED_PROBE_ENVIRONMENT),
        "returncode": 0,
        "stdout_encoding": "raw_bytes_base64",
        "stdout_raw_base64": base64.b64encode(stdout).decode("ascii"),
        "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
        "stderr_raw_base64": base64.b64encode(stderr).decode("ascii"),
        "stderr_sha256": hashlib.sha256(stderr).hexdigest(),
    }


def _synthetic_raw_probes(
    snapshot: dict[str, object],
    *,
    repository: Path,
    mountpoint: Path,
    backing: Path,
    loop: Path,
    executable: Path,
) -> dict[str, object]:
    exe = str(executable)
    script = repository / "scripts" / "probe_windows_sparse_file.ps1"
    script_windows = r"C:\fixture\probe_windows_sparse_file.ps1"
    backing_windows = r"D:\store\evidence.btrfs"
    logical_bytes = 640 * 1024**3
    fs_uuid = "59743bcc-e470-43bf-815e-32a544d33b48"
    device_uuid = "3f4c1aaf-873e-46c9-a811-62c0501a46dc"

    def record(argv: list[str], stdout: str) -> dict[str, object]:
        return _command_fixture(
            executable,
            repository,
            argv=argv,
            stdout=stdout.encode("utf-8"),
        )

    dump_super = "\n".join(
        (
            f"fsid {fs_uuid}",
            "label sacf-evidence",
            f"total_bytes {logical_bytes}",
            f"dev_item.uuid {device_uuid}",
            f"dev_item.fsid {fs_uuid}",
            f"dev_item.total_bytes {logical_bytes}",
        )
    )
    device_stats = "\n".join(
        f"[{loop}].{name} 0" for name in sidecar.DEVICE_ERROR_NAMES
    )
    filesystem_usage = "\n".join(
        (
            f"Device size: {logical_bytes}",
            "Device missing: 0",
            "Device slack: 0",
            f"Free (statfs, df): {100 * 1024**3}",
        )
    )
    sysfs_paths = {
        "sysfs_loop_size": Path(f"/sys/class/block/{loop.name}/size"),
        "sysfs_logical_sector": Path(
            f"/sys/class/block/{loop.name}/queue/logical_block_size"
        ),
        "sysfs_discard_granularity": Path(
            f"/sys/class/block/{loop.name}/queue/discard_granularity"
        ),
        "sysfs_discard_max": Path(
            f"/sys/class/block/{loop.name}/queue/discard_max_bytes"
        ),
        "sysfs_backing_file": Path(
            f"/sys/class/block/{loop.name}/loop/backing_file"
        ),
    }
    probes: dict[str, object] = {
        "wslpath_script": record([exe, "-w", str(script)], f"{script_windows}\n"),
        "wslpath_backing": record(
            [exe, "-w", str(backing)], f"{backing_windows}\n"
        ),
        "powershell": record(
            [
                exe,
                "-NoLogo",
                "-NoProfile",
                "-NonInteractive",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                script_windows,
                "-BackingPath",
                backing_windows,
                "-DriveRoot",
                "D:\\",
            ],
            json.dumps(snapshot["windows_host"], sort_keys=True),
        ),
        "findmnt": record(
            [
                exe,
                "--json",
                "--target",
                str(mountpoint),
                "--output",
                "TARGET,SOURCE,FSTYPE,OPTIONS,FSROOT,UUID,LABEL,MAJ:MIN",
            ],
            json.dumps(
                {
                    "filesystems": [
                        {
                            "target": str(mountpoint),
                            "source": str(loop),
                            "fstype": "btrfs",
                            "options": ",".join(sorted(sidecar.REQUIRED_MOUNT_OPTIONS)),
                            "fsroot": "/",
                            "uuid": fs_uuid,
                            "label": "sacf-evidence",
                            "maj:min": "7:0",
                        }
                    ]
                },
                sort_keys=True,
            ),
        ),
        "losetup": record(
            [
                exe,
                "--json",
                "--list",
                "--output",
                "NAME,BACK-FILE,MAJ:MIN,OFFSET,SIZELIMIT,RO,AUTOCLEAR",
                str(loop),
            ],
            json.dumps(
                {
                    "loopdevices": [
                        {
                            "name": str(loop),
                            "back-file": str(backing),
                            "maj:min": "7:0",
                            "offset": 0,
                            "sizelimit": 0,
                            "ro": False,
                            "autoclear": False,
                        }
                    ]
                },
                sort_keys=True,
            ),
        ),
        "losetup_join": record(
            [exe, "-j", str(backing)], f"{loop}: []:0 ({backing})\n"
        ),
        "lsblk_discard": record(
            [
                exe,
                "--json",
                "--bytes",
                "--discard",
                "--output",
                "NAME,PATH,MAJ:MIN,DISC-GRAN,DISC-MAX,DISC-ZERO",
                str(loop),
            ],
            json.dumps(
                {
                    "blockdevices": [
                        {
                            "name": loop.name,
                            "path": str(loop),
                            "maj:min": "7:0",
                            "disc-gran": 0,
                            "disc-max": 0,
                            "disc-zero": False,
                        }
                    ]
                },
                sort_keys=True,
            ),
        ),
        "blkid": record(
            [exe, "-o", "export", str(loop)],
            "\n".join(
                (
                    f"DEVNAME={loop}",
                    f"UUID={fs_uuid}",
                    f"UUID_SUB={device_uuid}",
                    "TYPE=btrfs",
                    "LABEL=sacf-evidence",
                )
            ),
        ),
        "btrfs_dump_super_backing": record(
            [exe, "inspect-internal", "dump-super", "-f", str(backing)],
            dump_super,
        ),
        "btrfs_dump_super_loop": record(
            [exe, "inspect-internal", "dump-super", "-f", str(loop)], dump_super
        ),
        "btrfs_device_stats": record(
            [exe, "device", "stats", "--check", str(mountpoint)], device_stats
        ),
        "btrfs_filesystem_usage": record(
            [exe, "filesystem", "usage", "--raw", str(mountpoint)],
            filesystem_usage,
        ),
    }
    sysfs_values = {
        "sysfs_loop_size": str(logical_bytes // 512),
        "sysfs_logical_sector": "512",
        "sysfs_discard_granularity": "0",
        "sysfs_discard_max": "0",
        "sysfs_backing_file": str(backing),
    }
    for name, path in sysfs_paths.items():
        probes[name] = record([exe, str(path)], f"{sysfs_values[name]}\n")
    return probes


def _build_full_sidecar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, dict[str, object]]:
    repository = tmp_path / "repo"
    repository.mkdir()
    for relative in sidecar.SOURCE_RELATIVE_PATHS:
        path = repository / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"fixture:{relative}\n", encoding="utf-8")
    config = repository / "config.yaml"
    config.write_text(
        "\n".join(
            (
                "superblock_size: 1048576",
                "artifact_policy:",
                "  qlog_reserve_ratio: 2.0",
                f"  structured_bytes_per_block: {FIXTURE_STRUCTURED_BYTES_PER_BLOCK}",
                "  disk_safety_factor: 1.25",
                "",
            )
        ),
        encoding="utf-8",
    )
    commit = "a" * 40
    mountpoint = tmp_path / "mount"
    mountpoint.mkdir()
    run_root, plan_hash = _build_run_root(
        mountpoint,
        config_hash=sidecar.sha256_file(config),
        git_commit=commit,
    )
    plan = json.loads((run_root / "full_matrix_plan.json").read_text(encoding="utf-8"))
    dry_root = tmp_path / "dry"
    dry_root.mkdir()
    _write_json(dry_root / "full_matrix_plan.json", plan)
    runner_argv = [
        sys.executable,
        "-m",
        "sacf_rl.experiments.linux_netem_runner",
        "--config",
        str(config),
        "--output",
        str(run_root),
        "--timeout-s",
        "900",
        "--only-transport",
        "quic",
        "--apply",
    ]
    from sacf_rl.experiments.linux_netem_runner import build_parser as runner_parser

    parsed = runner_parser().parse_args(runner_argv[3:])
    selection = {
        "plan_hash": plan["plan_hash"],
        "selected_task_count": 1,
        "selected_analysis_only_count": 0,
        "start_index": int(parsed.start_index),
        "only_profile": sorted(parsed.only_profile or []),
        "only_transport": sorted(parsed.only_transport or []),
        "only_method": sorted(parsed.only_method or []),
        "only_size": sorted(parsed.only_size or []),
        "only_content": sorted(parsed.only_content or []),
        "only_repetition": sorted(parsed.only_repetition or []),
        "candidate_evaluation_authorization_hash": (
            parsed.candidate_evaluation_authorization_hash
        ),
        "timeout_s": float(parsed.timeout_s),
    }
    _write_json(dry_root / "selection.json", selection)
    _write_json(
        dry_root / "selection_scope.json",
        {
            "schema_version": 1,
            "plan_hash": plan["plan_hash"],
            "timeout_s": 900.0,
            "updated_utc": "2026-08-22T00:00:00+00:00",
            "selected_task_count": 1,
            "selected_analysis_only_count": 0,
            "selected_task_keys": [FIXTURE_TASK_KEY],
            "selected_analysis_ids": [],
        },
    )
    _write_json(
        dry_root / "storage_plan.json",
        _fixture_storage_plan(plan["tasks"]),
    )
    fixture_executable = Path(sys.executable).resolve(strict=True)
    monkeypatch.setenv("SACF_TC_BINARY", str(fixture_executable))
    for tool_name in sidecar.FIXED_LINUX_TOOLS:
        monkeypatch.setitem(
            sidecar.FIXED_LINUX_TOOLS, tool_name, fixture_executable
        )
    monkeypatch.setattr(sidecar, "POWERSHELL_PATH", fixture_executable)
    invocation = sidecar._runner_binding(
        runner_argv,
        repository=repository.resolve(),
        run_root=run_root.resolve(),
        plan=plan,
        selection=selection,
    )
    source_set = sidecar._source_set(repository.resolve())
    repository_record = {
        "root": repository.resolve().as_posix(),
        "commit": commit,
        "branch": "fixture",
        "dirty": False,
        "porcelain": [],
        "git_executable": sidecar._file_record(
            fixture_executable, label="fixture Git executable"
        ),
        "source_set": source_set,
    }
    monkeypatch.setattr(
        sidecar, "_repository_record", lambda _path: copy.deepcopy(repository_record)
    )
    real_file_record = sidecar._file_record

    def fixture_file_record(path: Path, *, label: str) -> dict[str, object]:
        if Path(path).as_posix() == "/mnt/c/Windows/System32/wsl.exe":
            return {
                "absolute_path": "/mnt/c/Windows/System32/wsl.exe",
                "bytes": 123,
                "sha256": "f" * 64,
            }
        return real_file_record(Path(path), label=label)

    monkeypatch.setattr(sidecar, "_file_record", fixture_file_record)
    environment = _synthetic_wsl_environment()
    monkeypatch.setattr(
        sidecar,
        "_capture_wsl_environment",
        lambda: copy.deepcopy(environment),
    )
    snapshot = _sealed_storage_snapshot()
    backing = tmp_path / "backing.btrfs"
    backing.write_bytes(b"fixture")
    loop = tmp_path / "loop0"
    loop.write_bytes(b"fixture")
    snapshot["wsl_backing"]["path"] = str(backing.resolve())  # type: ignore[index]
    snapshot["loop"]["path"] = str(loop.resolve())  # type: ignore[index]
    snapshot["loop"]["back_file_reported"] = str(backing.resolve())  # type: ignore[index]
    snapshot["loop"]["sysfs_backing_file"] = str(backing.resolve())  # type: ignore[index]
    snapshot["btrfs"]["device"] = str(loop.resolve())  # type: ignore[index]
    snapshot["mount"]["source"] = str(loop.resolve())  # type: ignore[index]
    snapshot["mount"]["target"] = str(mountpoint.resolve())  # type: ignore[index]
    monkeypatch.setattr(
        sidecar,
        "_wsl_backing_stat",
        lambda path: {
            "path": str(Path(path).absolute()),
            "regular": True,
            "symlink": False,
            "st_dev": 1,
            "st_ino": 2,
            "st_size": 640 * 1024**3,
            "st_blksize": 4096,
        },
    )
    monkeypatch.setattr(sidecar, "_loop_major_minor", lambda _path: "7:0")
    snapshot["raw_linux_probes"] = _synthetic_raw_probes(
        snapshot,
        repository=repository.resolve(),
        mountpoint=mountpoint.resolve(),
        backing=backing.resolve(),
        loop=loop.resolve(),
        executable=fixture_executable,
    )
    snapshot.pop("snapshot_hash")
    sidecar._domain_seal(
        snapshot, field="snapshot_hash", domain=sidecar.SNAPSHOT_HASH_DOMAIN
    )
    monkeypatch.setattr(
        sidecar,
        "_capture_storage_snapshot",
        lambda _args: copy.deepcopy(snapshot),
    )
    capacity = sidecar._capacity_policy(
        planned_required=16_806_871_040,
        host_required=31_657_328_640,
        floor=30 * 1024**3,
        minimum_host_required=16_806_871_040,
    )
    sidecar_root = tmp_path / "sidecar"
    run_binding = {
        "run_id": "fixture-run",
        "run_root": run_root.resolve().as_posix(),
        "sidecar_root": sidecar_root.resolve(strict=False).as_posix(),
        "dry_root": dry_root.resolve().as_posix(),
        "expected_plan_hash": plan_hash,
        "expected_commit": commit,
        "dry_full_matrix_plan": sidecar._file_record(
            dry_root / "full_matrix_plan.json", label="dry plan"
        ),
        "dry_storage_plan": sidecar._file_record(
            dry_root / "storage_plan.json", label="dry storage"
        ),
        "dry_selection": sidecar._file_record(
            dry_root / "selection.json", label="dry selection"
        ),
        "dry_selection_scope": sidecar._file_record(
            dry_root / "selection_scope.json", label="dry scope"
        ),
        "selected_task_count": 1,
        "selected_analysis_only_count": 0,
        "selected_task_keys": [FIXTURE_TASK_KEY],
        "expected_qlog_count": 1,
        "expected_qlog_task_keys": [FIXTURE_TASK_KEY],
        "planned_required_free_bytes": 16_806_871_040,
    }
    pre_checks = {
        "repository_clean": True,
        "commit_matches_plan": True,
        "source_set_bound": True,
        "dry_plan_domain_hash_valid": True,
        "runner_argv_valid": True,
        "fresh_apply_invocation": True,
        "sidecar_external": True,
        "backing_sparse_nonreparse": True,
        "mount_rw_options_match": True,
        "btrfs_device_errors_zero": True,
        "no_discard_observed": True,
        "host_capacity_no_discard_budget": True,
        "btrfs_capacity_dry_budget": True,
        "payload_retention_contract_scoped": True,
        "no_compression_reclamation_credit": True,
    }
    preflight: dict[str, object] = {
        "schema_version": 1,
        "record_type": "storage_preflight",
        "created_utc": "2026-08-22T00:00:00+00:00",
        "hash_domain": sidecar.PRE_HASH_DOMAIN,
        "continuous_process": {
            "boot_id": "11111111-1111-1111-1111-111111111111",
            "pid": 123,
            "monotonic_ns": 100,
        },
        "wsl_environment": environment,
        "repository": repository_record,
        "invocation": invocation,
        "run_binding": run_binding,
        "payload_retention_contract": sidecar._payload_material_contract(),
        "capacity_policy": capacity,
        "storage": snapshot,
        "gate": sidecar._gate(pre_checks),
    }
    sidecar._domain_seal(
        preflight, field="preflight_hash", domain=sidecar.PRE_HASH_DOMAIN
    )
    sidecar_root.mkdir()
    _write_json(sidecar_root / "preflight.json", preflight)
    artifacts = sidecar._collect_run_artifacts(
        run_root,
        expected_plan_hash=plan_hash,
        expected_selected=1,
        expected_qlogs=1,
        expected_task_keys=[FIXTURE_TASK_KEY],
        expected_qlog_task_keys=[FIXTURE_TASK_KEY],
    )
    monitor = {
        "source": "WSL shutil.disk_usage backing volume",
        "interval_seconds": 30.0,
        "runner_started_monotonic_ns": 105,
        "runner_finished_monotonic_ns": 195,
        "sample_count": 2,
        "minimum_available_free_bytes": 100_000_000_000,
        "threshold_bytes": 30 * 1024**3,
        "breached": False,
        "samples": [
            {"monotonic_ns": 110, "available_free_bytes": 110_000_000_000},
            {"monotonic_ns": 190, "available_free_bytes": 100_000_000_000},
        ],
        "cgroup_v2": _fixture_cgroup_record(),
        "limitations": list(sidecar.MONITOR_LIMITATIONS),
    }
    tools_after = {
        "runner_executable": invocation["runner_executable"],
        "tc_binary": invocation["tc_binary"],
        "git_executable": repository_record["git_executable"],
        "sidecar_source_set": source_set,
    }
    post_checks = {
        "same_boot_and_wrapper_process": True,
        "runner_returncode_zero": True,
        "runner_execution_error_absent": True,
        "post_containment_signal_absent": True,
        "host_free_monitor_semantics_valid": True,
        "host_floor_never_breached": True,
        "runner_cgroup_empty_and_removed": True,
        "storage_after_captured": True,
        "pre_post_storage_identity_same": True,
        "probe_tools_stable": True,
        "mount_options_stable": True,
        "btrfs_device_errors_zero": True,
        "host_floor_held_at_postflight": True,
        "run_manifest_exact_closure": True,
        "actual_plan_matches_preflight": True,
        "selected_task_coverage_complete": True,
        "all_transfers_ok_completed": True,
        "no_failures_skips_or_retries": True,
        "qlog_set_exact": True,
        "source_set_nonempty": True,
        "received_payload_material_cleanup_verified": True,
        "netem_cleanup_and_residue_verified": True,
        "wsl_environment_stable": True,
        "execution_tools_stable": True,
    }
    preflight_file = sidecar._file_record(
        sidecar_root / "preflight.json", label="fixture preflight"
    )
    postflight: dict[str, object] = {
        "schema_version": 1,
        "record_type": "storage_postflight",
        "created_utc": "2026-08-22T00:00:01+00:00",
        "hash_domain": sidecar.POST_HASH_DOMAIN,
        "preflight": {
            "path": "preflight.json",
            "bytes": preflight_file["bytes"],
            "sha256": preflight_file["sha256"],
            "preflight_hash": preflight["preflight_hash"],
        },
        "continuous_process": {
            "boot_id": "11111111-1111-1111-1111-111111111111",
            "pid": 123,
            "started_monotonic_ns": 100,
            "finished_monotonic_ns": 200,
            "elapsed_monotonic_ns": 100,
        },
        "runner_result": {
            "argv_hash": invocation["runner_argv_hash"],
            "returncode": 0,
            "termination_signal": None,
            "status": "complete",
        },
        "runner_execution_error": None,
        "post_containment_signal": None,
        "payload_retention_contract": sidecar._payload_material_contract(),
        "host_free_monitor": monitor,
        "storage_after": copy.deepcopy(snapshot),
        "storage_after_error": None,
        "storage_delta": {
            "windows_allocated_bytes": 0,
            "windows_available_free_bytes": 0,
            "btrfs_available_bytes": 0,
            "run_tree_logical_bytes": artifacts["root_manifest"][
                "registered_total_bytes"
            ],
        },
        "run_artifacts": artifacts,
        "run_artifacts_error": None,
        "wsl_environment_after": copy.deepcopy(environment),
        "wsl_environment_after_error": None,
        "execution_tools_after": tools_after,
        "execution_tools_after_error": None,
        "gate": sidecar._gate(post_checks),
    }
    sidecar._domain_seal(
        postflight, field="postflight_hash", domain=sidecar.POST_HASH_DOMAIN
    )
    _write_json(sidecar_root / "postflight.json", postflight)
    kwargs: dict[str, object] = {
        "expected_commit": commit,
        "expected_plan_hash": plan_hash,
        "expected_run_id": "fixture-run",
        "expected_repository": repository,
        "expected_run_root": run_root,
        "expected_dry_root": dry_root,
        "expected_mountpoint": mountpoint,
        "expected_backing_wsl": backing,
        "expected_backing_windows": "D:\\store\\evidence.btrfs",
        "expected_loop_device": loop,
        "expected_fs_uuid": "59743bcc-e470-43bf-815e-32a544d33b48",
        "expected_fs_label": "sacf-evidence",
    }
    return sidecar_root, kwargs


def _resign_sidecar(
    root: Path,
    *,
    record_name: str,
    mutate: object,
) -> None:
    path = root / record_name
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert callable(mutate)
    mutate(payload)
    hash_field, domain = (
        ("preflight_hash", sidecar.PRE_HASH_DOMAIN)
        if record_name == "preflight.json"
        else ("postflight_hash", sidecar.POST_HASH_DOMAIN)
    )
    payload.pop(hash_field, None)
    sidecar._domain_seal(payload, field=hash_field, domain=domain)
    _write_json(path, payload)
    if record_name == "preflight.json":
        post_path = root / "postflight.json"
        post = json.loads(post_path.read_text(encoding="utf-8"))
        record = sidecar._file_record(path, label="resigned preflight")
        post["preflight"] = {
            "path": "preflight.json",
            "bytes": record["bytes"],
            "sha256": record["sha256"],
            "preflight_hash": payload["preflight_hash"],
        }
        post.pop("postflight_hash", None)
        sidecar._domain_seal(
            post, field="postflight_hash", domain=sidecar.POST_HASH_DOMAIN
        )
        _write_json(post_path, post)


def test_capacity_policy_uses_no_discard_cumulative_receiver_budget() -> None:
    policy = sidecar._capacity_policy(
        planned_required=16_806_871_040,
        host_required=31_657_328_640,
        floor=30 * 1024**3,
        minimum_host_required=31_657_328_640,
    )
    assert policy == {
        "dry_planned_required_free_bytes": 16_806_871_040,
        "host_required_free_bytes": 31_657_328_640,
        "host_free_floor_bytes": 32_212_254_720,
        "host_required_preflight_free_bytes": 63_869_583_360,
        "basis": "no_discard_cumulative_receiver",
        "compression_credit_bytes": 0,
        "reclamation_credit_bytes": 0,
        "discard_credit_bytes": 0,
    }


def test_full_verify_sidecar_positive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, kwargs = _build_full_sidecar(tmp_path, monkeypatch)
    result = sidecar.verify_sidecar(root, **kwargs)
    assert result["status"] == "PASS"


def test_build_postflight_seals_fail_for_oversized_monitor_gap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, kwargs = _build_full_sidecar(tmp_path, monkeypatch)
    monkeypatch.setattr(
        sidecar, "_boot_id", lambda: "11111111-1111-1111-1111-111111111111"
    )
    preflight_path = root / "preflight.json"
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    prior_postflight = json.loads(
        (root / "postflight.json").read_text(encoding="utf-8")
    )
    monitor = prior_postflight["host_free_monitor"]
    first_sample = monitor["samples"][0]["monotonic_ns"]
    monitor["samples"][1]["monotonic_ns"] = first_sample + 32_000_000_000
    monitor["runner_finished_monotonic_ns"] = monitor["samples"][1][
        "monotonic_ns"
    ]
    args = SimpleNamespace(
        repository=kwargs["expected_repository"],
        mountpoint=kwargs["expected_mountpoint"],
        backing_wsl=kwargs["expected_backing_wsl"],
        backing_windows=kwargs["expected_backing_windows"],
        loop_device=kwargs["expected_loop_device"],
        expected_fs_uuid=kwargs["expected_fs_uuid"],
        expected_fs_label=kwargs["expected_fs_label"],
        host_free_floor_bytes=sidecar.DEFAULT_HOST_FREE_FLOOR_BYTES,
    )
    rebuilt = sidecar._build_postflight(
        args,
        preflight=preflight,
        preflight_path=preflight_path,
        returncode=0,
        termination_signal=None,
        monitor=monitor,
        runner_execution_error=None,
        post_containment_signal=None,
    )
    assert rebuilt["gate"]["status"] == "FAIL"
    assert rebuilt["gate"]["checks"]["host_free_monitor_semantics_valid"] is False
    assert any(
        str(reason).startswith("host_free_monitor:StorageSidecarError:")
        for reason in rebuilt["gate"]["reasons"]
    )
    sidecar._verify_domain_seal(
        rebuilt,
        field="postflight_hash",
        domain=sidecar.POST_HASH_DOMAIN,
        label="oversized-gap postflight",
    )


@pytest.mark.parametrize(
    "signal_name",
    [
        "SIGTERM",
        pytest.param(
            "SIGQUIT",
            marks=pytest.mark.skipif(
                not hasattr(sidecar.signal, "SIGQUIT"), reason="SIGQUIT unavailable"
            ),
        ),
    ],
)
def test_full_verify_accepts_sealed_post_containment_signal_as_formal_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signal_name: str
) -> None:
    root, kwargs = _build_full_sidecar(tmp_path, monkeypatch)
    post_path = root / "postflight.json"
    postflight = json.loads(post_path.read_text(encoding="utf-8"))
    postflight["post_containment_signal"] = {
        "phase": "post_containment_sealing",
        "signal": int(getattr(sidecar.signal, signal_name)),
    }
    checks = postflight["gate"]["checks"]
    checks["post_containment_signal_absent"] = False
    postflight["gate"] = sidecar._gate(checks)
    postflight.pop("postflight_hash")
    sidecar._domain_seal(
        postflight, field="postflight_hash", domain=sidecar.POST_HASH_DOMAIN
    )
    _write_json(post_path, postflight)

    result = sidecar.verify_sidecar(root, require_pass=False, **kwargs)
    assert result["status"] == "PASS"
    with pytest.raises(sidecar.StorageSidecarError, match="formal sidecar gates"):
        sidecar.verify_sidecar(root, **kwargs)


@pytest.mark.parametrize(
    "case",
    [
        "wsl_environment",
        "wsl_live_binding",
        "invocation",
        "functional_environment",
        "payload_contract",
        "repository_commit",
        "source_path_cross_binding",
        "probe_argv",
        "probe_environment",
        "probe_output",
        "probe_device_owner",
        "probe_fsroot",
        "snapshot_bool_zero",
        "snapshot_unknown_field",
        "joint_storage_identity",
        "dry_storage_plan",
        "continuous_process",
        "runner_result",
        "post_containment_signal_gate",
        "post_containment_signal_shape",
        "monitor",
        "monitor_gap",
        "monitor_endpoint_gap",
        "monitor_outside_process",
        "cgroup_reason",
        "cgroup_requested_signal",
        "cgroup_kill_state",
        "storage_delta",
        "post_wsl_inode",
        "error_value",
        "execution_tools",
        "capacity_gate",
    ],
)
def test_full_verify_rejects_resigned_semantic_fabrication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    root, kwargs = _build_full_sidecar(tmp_path, monkeypatch)
    record_name = "preflight.json" if case in {
        "wsl_environment",
        "wsl_live_binding",
        "invocation",
        "functional_environment",
        "payload_contract",
        "repository_commit",
        "source_path_cross_binding",
        "probe_argv",
        "probe_environment",
        "probe_output",
        "probe_device_owner",
        "probe_fsroot",
        "snapshot_bool_zero",
        "snapshot_unknown_field",
        "joint_storage_identity",
        "dry_storage_plan",
        "capacity_gate",
    } else "postflight.json"

    def mutate(payload: dict[str, object]) -> None:
        if case == "wsl_environment":
            environment = payload["wsl_environment"]
            assert isinstance(environment, dict)
            environment["platform_class"] = "native_linux"
            environment["environment_binding_hash"] = sidecar.environment_binding(
                environment
            )
        elif case == "wsl_live_binding":
            environment = payload["wsl_environment"]
            assert isinstance(environment, dict)
            environment["cpu"] = "fabricated but structurally valid CPU"
            environment["environment_binding_hash"] = sidecar.environment_binding(
                environment
            )
        elif case == "invocation":
            payload["invocation"]["runner_cwd"] = "/tmp/attacker"  # type: ignore[index]
        elif case == "functional_environment":
            payload["invocation"]["runner_environment"][  # type: ignore[index]
                "LD_PRELOAD"
            ] = "/tmp/attacker.so"
        elif case == "payload_contract":
            payload["payload_retention_contract"][  # type: ignore[index]
                "covert_channel_free_claimed"
            ] = True
        elif case == "repository_commit":
            payload["repository"]["commit"] = "f" * 40  # type: ignore[index]
        elif case == "source_path_cross_binding":
            files = payload["repository"]["source_set"]["files"]  # type: ignore[index]
            keys = sorted(files)
            files[keys[0]] = copy.deepcopy(files[keys[1]])
            payload["repository"]["source_set"]["hash"] = sidecar.domain_hash(  # type: ignore[index]
                sidecar.SOURCE_SET_HASH_DOMAIN, files
            )
        elif case in {
            "probe_argv",
            "probe_environment",
            "probe_output",
            "probe_device_owner",
            "probe_fsroot",
        }:
            storage = payload["storage"]
            probe_name = (
                "btrfs_device_stats"
                if case == "probe_device_owner"
                else "findmnt"
            )
            probe = storage["raw_linux_probes"][probe_name]
            if case == "probe_argv":
                probe["argv"].append("--fabricated")
            elif case == "probe_environment":
                probe["environment"]["LD_PRELOAD"] = "/tmp/attacker.so"
            else:
                raw = base64.b64decode(probe["stdout_raw_base64"], validate=True)
                if case == "probe_device_owner":
                    changed = raw.replace(
                        str(kwargs["expected_loop_device"]).encode("utf-8"),
                        b"/dev/evil",
                    )
                else:
                    parsed = json.loads(raw.decode("utf-8"))
                    if case == "probe_fsroot":
                        parsed["filesystems"][0]["fsroot"] = "/evil"
                        storage["mount"]["fsroot"] = "/evil"
                    else:
                        parsed["filesystems"][0]["target"] = "/fabricated"
                    changed = json.dumps(parsed, sort_keys=True).encode("utf-8")
                probe["stdout_raw_base64"] = base64.b64encode(changed).decode("ascii")
                probe["stdout_sha256"] = hashlib.sha256(changed).hexdigest()
            storage.pop("snapshot_hash")
            sidecar._domain_seal(
                storage,
                field="snapshot_hash",
                domain=sidecar.SNAPSHOT_HASH_DOMAIN,
            )
        elif case in {"snapshot_bool_zero", "snapshot_unknown_field"}:
            storage = payload["storage"]
            if case == "snapshot_bool_zero":
                storage["loop"]["offset_bytes"] = False
            else:
                storage["btrfs"]["primary_superblock_sha256"] = "0" * 64
            storage.pop("snapshot_hash")
            sidecar._domain_seal(
                storage,
                field="snapshot_hash",
                domain=sidecar.SNAPSHOT_HASH_DOMAIN,
            )
        elif case == "joint_storage_identity":
            def forge_file_id(storage: dict[str, object]) -> None:
                storage["windows_host"]["backing"]["file_id_hex"] = "e" * 16
                probe = storage["raw_linux_probes"]["powershell"]
                observed = json.loads(
                    base64.b64decode(
                        probe["stdout_raw_base64"], validate=True
                    ).decode("utf-8")
                )
                observed["backing"]["file_id_hex"] = "e" * 16
                raw = json.dumps(observed, sort_keys=True).encode("utf-8")
                probe["stdout_raw_base64"] = base64.b64encode(raw).decode("ascii")
                probe["stdout_sha256"] = hashlib.sha256(raw).hexdigest()
                storage.pop("snapshot_hash")
                sidecar._domain_seal(
                    storage,
                    field="snapshot_hash",
                    domain=sidecar.SNAPSHOT_HASH_DOMAIN,
                )

            forge_file_id(payload["storage"])
            post_path = root / "postflight.json"
            post = json.loads(post_path.read_text(encoding="utf-8"))
            forge_file_id(post["storage_after"])
            _write_json(post_path, post)
        elif case == "dry_storage_plan":
            binding = payload["run_binding"]
            storage_path = Path(
                binding["dry_storage_plan"]["absolute_path"]
            )
            storage_plan = json.loads(storage_path.read_text(encoding="utf-8"))
            storage_plan["required_free_bytes"] -= 1
            _write_json(storage_path, storage_plan)
            binding["dry_storage_plan"] = sidecar._file_record(
                storage_path, label="mutated dry storage plan"
            )
            binding["planned_required_free_bytes"] -= 1
            payload["capacity_policy"]["dry_planned_required_free_bytes"] -= 1
        elif case == "continuous_process":
            payload["continuous_process"]["elapsed_monotonic_ns"] = 999  # type: ignore[index]
        elif case == "runner_result":
            payload["runner_result"]["returncode"] = 999  # type: ignore[index]
            payload["runner_result"]["status"] = "failed"  # type: ignore[index]
        elif case == "post_containment_signal_gate":
            payload["post_containment_signal"] = {
                "phase": "post_containment_sealing",
                "signal": int(sidecar.signal.SIGTERM),
            }
        elif case == "post_containment_signal_shape":
            payload["post_containment_signal"] = {
                "phase": "runner_execution",
                "signal": False,
            }
        elif case == "monitor":
            payload["host_free_monitor"]["breached"] = True  # type: ignore[index]
        elif case == "monitor_gap":
            process = payload["continuous_process"]
            process["finished_monotonic_ns"] = 50_000_000_000
            process["elapsed_monotonic_ns"] = 50_000_000_000 - process[  # type: ignore[operator]
                "started_monotonic_ns"
            ]
            payload["host_free_monitor"]["samples"][1][  # type: ignore[index]
                "monotonic_ns"
            ] = 40_000_000_000
        elif case == "monitor_endpoint_gap":
            process = payload["continuous_process"]
            process["finished_monotonic_ns"] = 50_000_000_000
            process["elapsed_monotonic_ns"] = 50_000_000_000 - process[  # type: ignore[operator]
                "started_monotonic_ns"
            ]
            monitor = payload["host_free_monitor"]
            monitor["runner_started_monotonic_ns"] = 100
            monitor["runner_finished_monotonic_ns"] = 40_000_000_100
            monitor["samples"][0]["monotonic_ns"] = 40_000_000_000
            monitor["samples"][1]["monotonic_ns"] = 40_000_000_080
        elif case == "monitor_outside_process":
            payload["host_free_monitor"]["samples"][1][  # type: ignore[index]
                "monotonic_ns"
            ] = 201
        elif case == "cgroup_reason":
            payload["host_free_monitor"]["cgroup_v2"][  # type: ignore[index]
                "termination_reason"
            ] = "descendant_residue_after_leader_exit"
        elif case == "cgroup_requested_signal":
            payload["host_free_monitor"]["cgroup_v2"][  # type: ignore[index]
                "requested_signal"
            ] = int(sidecar.signal.SIGTERM)
        elif case == "cgroup_kill_state":
            payload["host_free_monitor"]["cgroup_v2"][  # type: ignore[index]
                "kill_escalated"
            ] = True
        elif case == "storage_delta":
            payload["storage_delta"]["run_tree_logical_bytes"] += 1  # type: ignore[index,operator]
        elif case == "post_wsl_inode":
            storage = payload["storage_after"]
            storage["wsl_backing"]["st_ino"] = 999999
            storage.pop("snapshot_hash")
            sidecar._domain_seal(
                storage,
                field="snapshot_hash",
                domain=sidecar.SNAPSHOT_HASH_DOMAIN,
            )
        elif case == "error_value":
            payload["storage_after_error"] = "fabricated:error"
        elif case == "execution_tools":
            payload["execution_tools_after"]["tc_binary"]["sha256"] = "0" * 64  # type: ignore[index]
        elif case == "capacity_gate":
            policy = payload["capacity_policy"]
            assert isinstance(policy, dict)
            policy["host_required_free_bytes"] = 140_000_000_000
            policy["host_required_preflight_free_bytes"] = (
                140_000_000_000 + 30 * 1024**3
            )
        else:  # pragma: no cover - parameter list is closed.
            raise AssertionError(case)

    _resign_sidecar(root, record_name=record_name, mutate=mutate)
    with pytest.raises(sidecar.StorageSidecarError):
        sidecar.verify_sidecar(root, **kwargs)


def test_full_verify_accepts_historical_runner_environment_from_prior_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, kwargs = _build_full_sidecar(tmp_path, monkeypatch)
    different_home = tmp_path / "different-current-home"
    different_home.mkdir()
    monkeypatch.setenv("HOME", str(different_home.resolve()))
    if sys.platform.startswith("linux"):
        monkeypatch.setenv("WSL_INTEROP", "/run/WSL/999999_interop")

    assert sidecar.verify_sidecar(root, **kwargs)["status"] == "PASS"


def test_full_verify_requires_external_commit_plan_and_run_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, kwargs = _build_full_sidecar(tmp_path, monkeypatch)
    wrong_repository = tmp_path / "wrong-repository"
    wrong_repository.mkdir()
    wrong_run_root = Path(kwargs["expected_mountpoint"]) / "wrong-run"
    wrong_run_root.mkdir()
    wrong_dry_root = tmp_path / "wrong-dry"
    wrong_dry_root.mkdir()
    wrong_mountpoint = tmp_path / "wrong-mount"
    wrong_mountpoint.mkdir()
    wrong_backing = tmp_path / "wrong-backing.btrfs"
    wrong_backing.write_bytes(b"wrong")
    wrong_loop = tmp_path / "wrong-loop"
    wrong_loop.write_bytes(b"wrong")
    for key, value in (
        ("expected_commit", "f" * 40),
        ("expected_plan_hash", "e" * 64),
        ("expected_run_id", "different-run"),
        ("expected_repository", wrong_repository),
        ("expected_run_root", wrong_run_root),
        ("expected_dry_root", wrong_dry_root),
        ("expected_mountpoint", wrong_mountpoint),
        ("expected_backing_wsl", wrong_backing),
        ("expected_backing_windows", r"D:\store\wrong.btrfs"),
        ("expected_loop_device", wrong_loop),
        ("expected_fs_uuid", "00000000-0000-0000-0000-000000000000"),
        ("expected_fs_label", "wrong-label"),
    ):
        changed = dict(kwargs)
        changed[key] = value
        with pytest.raises(sidecar.StorageSidecarError):
            sidecar.verify_sidecar(root, **changed)


def test_capacity_policy_rejects_host_budget_below_dry_plan() -> None:
    with pytest.raises(sidecar.StorageSidecarError, match="cannot be below"):
        sidecar._capacity_policy(
            planned_required=16_806_871_040,
            host_required=16_806_871_039,
            floor=30 * 1024**3,
            minimum_host_required=16_806_871_040,
        )


def test_capacity_policy_rejects_floor_below_mandatory_30_gib() -> None:
    with pytest.raises(sidecar.StorageSidecarError, match="host free floor"):
        sidecar._capacity_policy(
            planned_required=16_806_871_040,
            host_required=31_657_328_640,
            floor=30 * 1024**3 - 1,
            minimum_host_required=31_657_328_640,
        )


def test_capacity_policy_accepts_full_corrected_highwater() -> None:
    policy = sidecar._capacity_policy(
        planned_required=496_161_259_520,
        host_required=935_991_705_600,
        floor=30 * 1024**3,
        minimum_host_required=935_991_705_600,
    )
    assert policy["host_required_preflight_free_bytes"] == 968_203_960_320


def test_windows_probe_payload_requires_sparse_nonreparse_ntfs() -> None:
    sidecar._validate_windows_probe_payload(
        _windows_payload(), expected_path="d:\\STORE\\evidence.btrfs"
    )
    for field, value in (("sparse", False), ("reparse_point", True)):
        payload = _windows_payload()
        payload["backing"][field] = value  # type: ignore[index]
        with pytest.raises(sidecar.StorageSidecarError):
            sidecar._validate_windows_probe_payload(
                payload, expected_path="D:\\store\\evidence.btrfs"
            )


def test_windows_probe_payload_rejects_bool_or_oversized_allocation() -> None:
    payload = _windows_payload()
    payload["backing"]["logical_bytes"] = True  # type: ignore[index]
    with pytest.raises(sidecar.StorageSidecarError, match="logical bytes"):
        sidecar._validate_windows_probe_payload(
            payload, expected_path="D:\\store\\evidence.btrfs"
        )
    payload = _windows_payload()
    payload["backing"]["allocated_bytes"] = 700 * 1024**3  # type: ignore[index]
    with pytest.raises(sidecar.StorageSidecarError, match="exceed"):
        sidecar._validate_windows_probe_payload(
            payload, expected_path="D:\\store\\evidence.btrfs"
        )


def test_domain_seal_detects_tampering_and_extra_fields() -> None:
    payload: dict[str, object] = {
        "schema_version": 1,
        "hash_domain": sidecar.PRE_HASH_DOMAIN,
        "value": 7,
    }
    sidecar._domain_seal(payload, field="preflight_hash", domain=sidecar.PRE_HASH_DOMAIN)
    sidecar._verify_domain_seal(
        payload,
        field="preflight_hash",
        domain=sidecar.PRE_HASH_DOMAIN,
        label="fixture",
    )
    payload["extra"] = "not excluded"
    with pytest.raises(sidecar.StorageSidecarError, match="hash mismatch"):
        sidecar._verify_domain_seal(
            payload,
            field="preflight_hash",
            domain=sidecar.PRE_HASH_DOMAIN,
            label="fixture",
        )


@pytest.mark.parametrize(
    "raw,match",
    [
        (b'{"key":1,"key":2}', "duplicate JSON key"),
        (b'{"key":NaN}', "non-finite JSON value"),
        (b'{"key":Infinity}', "non-finite JSON value"),
    ],
)
def test_strict_json_rejects_duplicate_and_nonfinite_before_verification(
    tmp_path: Path, raw: bytes, match: str
) -> None:
    path = tmp_path / "unsafe.json"
    path.write_bytes(raw)
    with pytest.raises(sidecar.StorageSidecarError, match=match):
        sidecar._json_object(path)


def test_strict_json_rejects_symlink_leaf(tmp_path: Path) -> None:
    target = tmp_path / "target.json"
    target.write_text('{"safe":true}', encoding="utf-8")
    link = tmp_path / "link.json"
    try:
        link.symlink_to(target)
    except OSError as exc:
        pytest.skip(f"symlink creation is unavailable: {exc}")
    with pytest.raises(sidecar.StorageSidecarError, match="non-symlink"):
        sidecar._json_object(link)


@pytest.mark.skipif(os.name == "nt", reason="POSIX FIFO semantics")
def test_strict_json_rejects_special_file(tmp_path: Path) -> None:
    fifo = tmp_path / "sidecar.fifo"
    os.mkfifo(fifo)
    with pytest.raises(sidecar.StorageSidecarError, match="regular non-symlink"):
        sidecar._json_object(fifo)


def test_exclusive_json_publish_has_exactly_one_concurrent_winner(
    tmp_path: Path,
) -> None:
    destination = tmp_path / "published.json"
    writer_count = 12
    barrier = threading.Barrier(writer_count)
    successes: list[int] = []
    failures: list[BaseException] = []
    result_lock = threading.Lock()

    def publish(index: int) -> None:
        barrier.wait()
        try:
            sidecar._publish_json_exclusive(destination, {"writer": index})
        except BaseException as exc:
            with result_lock:
                failures.append(exc)
        else:
            with result_lock:
                successes.append(index)

    threads = [
        threading.Thread(target=publish, args=(index,))
        for index in range(writer_count)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)
        assert not thread.is_alive()
    assert len(successes) == 1
    assert len(failures) == writer_count - 1
    assert all(isinstance(exc, FileExistsError) for exc in failures)
    assert json.loads(destination.read_text(encoding="utf-8")) == {
        "writer": successes[0]
    }


def test_exclusive_json_publish_never_overwrites_existing_bytes(tmp_path: Path) -> None:
    destination = tmp_path / "published.json"
    sentinel = b"not-json sentinel bytes\n"
    destination.write_bytes(sentinel)
    with pytest.raises(FileExistsError):
        sidecar._publish_json_exclusive(destination, {"forged": True})
    assert destination.read_bytes() == sentinel


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(sidecar.signal, "pthread_sigmask"),
    reason="POSIX pending-signal durability semantics",
)
@pytest.mark.parametrize("name", ["preflight.json", "postflight.json"])
@pytest.mark.parametrize("signal_name", ["SIGTERM", "SIGQUIT"])
def test_exclusive_json_publish_defers_signal_until_two_directory_fsyncs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, signal_name: str
) -> None:
    destination = tmp_path / name
    signum = int(getattr(sidecar.signal, signal_name))
    original_handler = sidecar.signal.getsignal(signum)
    original_mask = sidecar.signal.pthread_sigmask(sidecar.signal.SIG_BLOCK, set())
    sidecar.signal.pthread_sigmask(sidecar.signal.SIG_UNBLOCK, {signum})
    real_link = sidecar.os.link
    real_fsync = sidecar.os.fsync
    directory_fsyncs = 0
    observed: list[tuple[int, bool, list[str]]] = []

    def record_fsync(descriptor: int) -> None:
        nonlocal directory_fsyncs
        real_fsync(descriptor)
        if sidecar.stat.S_ISDIR(sidecar.os.fstat(descriptor).st_mode):
            directory_fsyncs += 1

    def link_then_signal(
        source: os.PathLike[str], target: os.PathLike[str], **kwargs: object
    ) -> None:
        real_link(source, target, **kwargs)
        sidecar.signal.raise_signal(signum)

    def terminate_after_unmask(received: int, _frame: object) -> None:
        observed.append(
            (
                directory_fsyncs,
                destination.exists(),
                sorted(path.name for path in tmp_path.glob(f".{name}.*.tmp")),
            )
        )
        raise sidecar._ExternalTermination(received)

    monkeypatch.setattr(sidecar.os, "fsync", record_fsync)
    monkeypatch.setattr(sidecar.os, "link", link_then_signal)
    sidecar.signal.signal(signum, terminate_after_unmask)
    try:
        with pytest.raises(sidecar._ExternalTermination):
            sidecar._publish_json_exclusive(destination, {"durable": True})
    finally:
        sidecar.signal.signal(signum, original_handler)
        sidecar.signal.pthread_sigmask(sidecar.signal.SIG_SETMASK, original_mask)
    assert observed == [(2, True, [])]
    assert json.loads(destination.read_text(encoding="utf-8")) == {"durable": True}


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(sidecar.signal, "pthread_sigmask"),
    reason="POSIX pending-signal durability semantics",
)
@pytest.mark.parametrize("name", ["preflight.json", "postflight.json"])
@pytest.mark.parametrize("stage", ["write", "file_fsync"])
def test_exclusive_json_publish_masks_signal_from_temporary_creation_through_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    stage: str,
) -> None:
    destination = tmp_path / name
    signum = int(sidecar.signal.SIGTERM)
    original_handler = sidecar.signal.getsignal(signum)
    original_mask = sidecar.signal.pthread_sigmask(sidecar.signal.SIG_BLOCK, set())
    sidecar.signal.pthread_sigmask(sidecar.signal.SIG_UNBLOCK, {signum})
    real_write = sidecar.os.write
    real_fsync = sidecar.os.fsync
    signal_sent = False
    directory_fsyncs = 0
    observed: list[tuple[int, bool, list[str]]] = []

    def write_then_signal(descriptor: int, value: object) -> int:
        nonlocal signal_sent
        written = real_write(descriptor, value)
        if stage == "write" and not signal_sent:
            signal_sent = True
            sidecar.signal.raise_signal(signum)
        return written

    def fsync_then_signal(descriptor: int) -> None:
        nonlocal signal_sent, directory_fsyncs
        real_fsync(descriptor)
        mode = sidecar.os.fstat(descriptor).st_mode
        if sidecar.stat.S_ISDIR(mode):
            directory_fsyncs += 1
        elif stage == "file_fsync" and not signal_sent:
            signal_sent = True
            sidecar.signal.raise_signal(signum)

    def terminate_after_unmask(received: int, _frame: object) -> None:
        observed.append(
            (
                directory_fsyncs,
                destination.exists(),
                sorted(path.name for path in tmp_path.glob(f".{name}.*.tmp")),
            )
        )
        raise sidecar._ExternalTermination(received)

    monkeypatch.setattr(sidecar.os, "write", write_then_signal)
    monkeypatch.setattr(sidecar.os, "fsync", fsync_then_signal)
    sidecar.signal.signal(signum, terminate_after_unmask)
    try:
        with pytest.raises(sidecar._ExternalTermination):
            sidecar._publish_json_exclusive(destination, {"durable": True})
    finally:
        sidecar.signal.signal(signum, original_handler)
        sidecar.signal.pthread_sigmask(sidecar.signal.SIG_SETMASK, original_mask)
    assert signal_sent is True
    assert observed == [(2, True, [])]
    assert json.loads(destination.read_text(encoding="utf-8")) == {"durable": True}


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(sidecar.signal, "pthread_sigmask"),
    reason="POSIX pending-signal durability semantics",
)
def test_exclusive_publish_durability_error_precedes_pending_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    destination = tmp_path / "postflight.json"
    signum = int(sidecar.signal.SIGTERM)
    original_handler = sidecar.signal.getsignal(signum)
    original_mask = sidecar.signal.pthread_sigmask(sidecar.signal.SIG_BLOCK, set())
    sidecar.signal.pthread_sigmask(sidecar.signal.SIG_UNBLOCK, {signum})
    real_link = sidecar.os.link
    real_fsync = sidecar.os.fsync
    directory_calls = 0
    delivered: list[int] = []

    def link_then_signal(
        source: os.PathLike[str], target: os.PathLike[str], **kwargs: object
    ) -> None:
        real_link(source, target, **kwargs)
        sidecar.signal.raise_signal(signum)

    def fail_first_directory_fsync(descriptor: int) -> None:
        nonlocal directory_calls
        if sidecar.stat.S_ISDIR(sidecar.os.fstat(descriptor).st_mode):
            directory_calls += 1
            if directory_calls == 1:
                raise OSError("injected directory fsync failure")
        real_fsync(descriptor)

    def terminate_after_unmask(received: int, _frame: object) -> None:
        delivered.append(received)
        raise sidecar._ExternalTermination(received)

    monkeypatch.setattr(sidecar.os, "link", link_then_signal)
    monkeypatch.setattr(sidecar.os, "fsync", fail_first_directory_fsync)
    sidecar.signal.signal(signum, terminate_after_unmask)
    try:
        with pytest.raises(OSError, match="injected directory fsync failure"):
            sidecar._publish_json_exclusive(destination, {"durable": False})
    finally:
        sidecar.signal.signal(signum, original_handler)
        sidecar.signal.pthread_sigmask(sidecar.signal.SIG_SETMASK, original_mask)
    assert delivered == [signum]
    assert destination.exists() is False
    assert list(tmp_path.glob(".postflight.json.*.tmp")) == []


def test_full_verify_rejects_nonexact_or_symlink_sidecar_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, kwargs = _build_full_sidecar(tmp_path, monkeypatch)
    extra = root / "unexpected-directory"
    extra.mkdir()
    with pytest.raises(sidecar.StorageSidecarError, match="closure is not exact"):
        sidecar.verify_sidecar(root, **kwargs)
    extra.rmdir()
    link = tmp_path / "sidecar-link"
    try:
        link.symlink_to(root, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"directory symlink creation is unavailable: {exc}")
    with pytest.raises(sidecar.StorageSidecarError, match="non-symlink directory"):
        sidecar.verify_sidecar(link, **kwargs)


def test_resigned_preflight_cannot_swap_same_count_dry_selected_keys(
    tmp_path: Path,
) -> None:
    binding, capacity, invocation, repository = _dry_run_binding(tmp_path)
    selected, qlogs, selected_count, qlog_count, _plan, _selection = (
        sidecar._validate_dry_run_binding(
            binding,
            capacity,
            invocation=invocation,
            repository=repository,
        )
    )
    assert (selected, qlogs, selected_count, qlog_count) == (
        [FIXTURE_TASK_KEY],
        [FIXTURE_TASK_KEY],
        1,
        1,
    )
    wrong_key = "d" * 64
    binding["selected_task_keys"] = [wrong_key]
    binding["expected_qlog_task_keys"] = [wrong_key]
    with pytest.raises(sidecar.StorageSidecarError, match="bound dry selection"):
        sidecar._validate_dry_run_binding(
            binding,
            capacity,
            invocation=invocation,
            repository=repository,
        )


def test_command_probe_uses_fixed_argv_and_shell_false(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    observed: dict[str, object] = {}

    def fake_run(argv: list[str], **kwargs: object) -> subprocess.CompletedProcess[bytes]:
        observed["argv"] = argv
        observed.update(kwargs)
        return subprocess.CompletedProcess(argv, 0, stdout=b"ok", stderr=b"")

    monkeypatch.setattr(sidecar.subprocess, "run", fake_run)
    record = sidecar._command_record(
        [sys.executable, "--version"], cwd=tmp_path, environment={"A": "B"}
    )
    assert observed["shell"] is False
    assert isinstance(observed["argv"], list)
    assert record["argv"][1:] == ["--version"]  # type: ignore[index]
    assert record["environment"] == {"A": "B"}


@pytest.mark.skipif(os.name == "nt", reason="POSIX executable replacement semantics")
def test_command_probe_rejects_self_replacing_executable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    executable = tmp_path / "fixed-probe"
    executable.write_bytes(b"benign-tool-image")

    def replace_during_run(
        argv: list[str], **_kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        replacement = tmp_path / "replacement"
        replacement.write_bytes(b"different-malicious-tool-image")
        os.replace(replacement, executable)
        return subprocess.CompletedProcess(argv, 0, stdout=b"forged", stderr=b"")

    monkeypatch.setattr(sidecar.subprocess, "run", replace_during_run)
    with pytest.raises(sidecar.StorageSidecarError, match="changed during execution"):
        sidecar._command_record([str(executable)], cwd=tmp_path)


@pytest.mark.skipif(os.name == "nt", reason="POSIX held-fd execution semantics")
def test_command_probe_executes_held_verified_fd_across_replace_restore(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    executable = tmp_path / "fixed-probe"
    original = b"benign-tool-image"
    executable.write_bytes(original)

    def replace_restore(
        argv: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[bytes]:
        descriptor = kwargs["pass_fds"][0]  # type: ignore[index]
        held_path = tmp_path / "held-original"
        malicious = tmp_path / "malicious"
        os.replace(executable, held_path)
        malicious.write_bytes(b"different-malicious-tool-image")
        os.replace(malicious, executable)
        observed = os.pread(descriptor, len(original), 0)
        os.replace(held_path, executable)
        assert kwargs["executable"] == f"/proc/self/fd/{descriptor}"
        return subprocess.CompletedProcess(argv, 0, stdout=observed, stderr=b"")

    monkeypatch.setattr(sidecar.subprocess, "run", replace_restore)
    record = sidecar._command_record([str(executable)], cwd=tmp_path)
    assert base64.b64decode(record["stdout_raw_base64"]) == original


def test_linux_probe_allowlist_is_fixed_and_absolute() -> None:
    assert sidecar.FIXED_LINUX_TOOLS == {
        "git": Path("/usr/bin/git"),
        "wslpath": Path("/usr/bin/wslpath"),
        "findmnt": Path("/usr/bin/findmnt"),
        "losetup": Path("/usr/sbin/losetup"),
        "lsblk": Path("/usr/bin/lsblk"),
        "blkid": Path("/usr/sbin/blkid"),
        "btrfs": Path("/usr/bin/btrfs"),
        "cat": Path("/usr/bin/cat"),
    }
    assert all(path.as_posix().startswith("/") for path in sidecar.FIXED_LINUX_TOOLS.values())


@pytest.mark.skipif(os.name == "nt", reason="production Git descriptor execution is POSIX/WSL")
def test_repository_record_rejects_assume_unchanged_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    git_name = shutil.which("git")
    if git_name is None:
        pytest.skip("Git executable is unavailable")
    git = Path(git_name).resolve()
    repository = tmp_path / "repo"
    repository.mkdir()
    source_repository = Path(__file__).resolve().parents[2]
    for relative in sidecar.SOURCE_RELATIVE_PATHS:
        destination = repository / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((source_repository / relative).read_bytes())

    def run_git(*arguments: str) -> None:
        subprocess.run(
            [str(git), "-C", str(repository), *arguments],
            check=True,
            capture_output=True,
            shell=False,
        )

    run_git("init")
    run_git("config", "user.email", "fixture@example.invalid")
    run_git("config", "user.name", "Fixture")
    run_git("add", "--", *sidecar.SOURCE_RELATIVE_PATHS)
    run_git("commit", "-m", "fixture")
    target = repository / sidecar.SOURCE_RELATIVE_PATHS[0]
    original = target.read_bytes()
    run_git("update-index", "--assume-unchanged", "--", sidecar.SOURCE_RELATIVE_PATHS[0])
    try:
        target.write_bytes(original + b"\nforged but status-hidden\n")
        monkeypatch.setitem(sidecar.FIXED_LINUX_TOOLS, "git", git)
        with pytest.raises(sidecar.StorageSidecarError, match="committed HEAD"):
            sidecar._repository_record(repository)
    finally:
        target.write_bytes(original)
        run_git(
            "update-index",
            "--no-assume-unchanged",
            "--",
            sidecar.SOURCE_RELATIVE_PATHS[0],
        )


def test_monitor_stops_process_group_when_floor_is_breached(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class FakeProcess:
        pid = 4321
        returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: int | None = None) -> int:
            self.returncode = -int(sidecar.signal.SIGTERM)
            return self.returncode

    process = FakeProcess()

    def fake_popen(argv: list[str], **kwargs: object) -> FakeProcess:
        assert argv == [sys.executable, "-c", "pass"]
        assert kwargs["shell"] is False
        assert kwargs["start_new_session"] is True
        return process

    monkeypatch.setattr(sidecar.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        sidecar.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=99),
    )
    monkeypatch.setattr(
        sidecar,
        "_create_cgroup_scope",
        lambda: _FakeCgroupScope(populated=True),
    )
    returncode, termination_signal, monitor = sidecar._run_monitored(
        [sys.executable, "-c", "pass"],
        cwd=tmp_path,
        backing_wsl=tmp_path,
        floor_bytes=100,
        interval_seconds=30,
    )
    assert returncode == -int(sidecar.signal.SIGTERM)
    assert termination_signal == sidecar.signal.SIGTERM
    assert monitor["breached"] is True
    assert monitor["minimum_available_free_bytes"] == 99
    assert monitor["cgroup_v2"]["populated_before_postflight"] is False


def test_runner_launch_uses_only_exact_sanitized_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class FinishedProcess:
        pid = 4321
        returncode = 0

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    for name, value in {
        "LD_PRELOAD": "/tmp/attacker.so",
        "LD_LIBRARY_PATH": "/tmp/attacker-lib",
        "PYTHONPATH": "/tmp/attacker-python",
        "PYTHONHOME": "/tmp/attacker-home",
        "UNRELATED_SECRET": "must-not-cross-exec",
        "WSLENV": "PYTHONPATH/u",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv("SACF_TC_BINARY", str(Path(sys.executable).resolve()))
    expected_environment = sidecar._runner_environment(require_tc=True)
    other_home = tmp_path / "different-shell-home"
    other_home.mkdir()
    monkeypatch.setenv("HOME", str(other_home))
    if sys.platform == "linux":
        monkeypatch.setenv("WSL_INTEROP", "/run/WSL/different_interop")
    captured: dict[str, object] = {}

    def fake_popen(_argv: list[str], **kwargs: object) -> FinishedProcess:
        captured.update(kwargs)
        return FinishedProcess()

    monkeypatch.setattr(sidecar.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(
        sidecar, "_create_cgroup_scope", lambda: _FakeCgroupScope(populated=False)
    )
    monkeypatch.setattr(
        sidecar.shutil, "disk_usage", lambda _path: SimpleNamespace(free=1_000)
    )
    sidecar._run_monitored(
        [sys.executable, "-c", "pass"],
        cwd=tmp_path,
        backing_wsl=tmp_path,
        floor_bytes=100,
        interval_seconds=30,
        expected_environment=expected_environment,
    )
    assert captured["env"] == expected_environment
    assert captured["shell"] is False
    for forbidden in (
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "PYTHONPATH",
        "PYTHONHOME",
        "UNRELATED_SECRET",
        "WSLENV",
    ):
        assert forbidden not in expected_environment


def test_historical_runner_environment_does_not_rebind_ambient_transients(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    historical_home = tmp_path / "historical-home"
    historical_home.mkdir()
    current_home = tmp_path / "current-home"
    current_home.mkdir()
    recorded = {
        **sidecar.FIXED_RUNNER_ENVIRONMENT,
        "HOME": historical_home.resolve().as_posix(),
        "SACF_TC_BINARY": Path(sys.executable).resolve().as_posix(),
    }
    if sys.platform == "linux":
        recorded["WSL_INTEROP"] = "/run/WSL/100001_interop"
        monkeypatch.setenv("WSL_INTEROP", "/run/WSL/200002_interop")
    monkeypatch.setenv("HOME", current_home.resolve().as_posix())
    assert sidecar._validate_runner_environment_record(
        recorded,
        require_tc=True,
        require_live=False,
    ) == dict(sorted(recorded.items()))


@pytest.mark.parametrize(
    "case",
    ["extra", "fixed", "home_relative", "home_parent", "interop"],
)
def test_historical_runner_environment_rejects_forged_mapping(
    tmp_path: Path, case: str
) -> None:
    recorded = {
        **sidecar.FIXED_RUNNER_ENVIRONMENT,
        "HOME": tmp_path.resolve().as_posix(),
        "SACF_TC_BINARY": Path(sys.executable).resolve().as_posix(),
    }
    if sys.platform == "linux":
        recorded["WSL_INTEROP"] = "/run/WSL/100001_interop"
    if case == "extra":
        recorded["PYTHONPATH"] = "/tmp/attacker"
    elif case == "fixed":
        recorded["PATH"] = "/tmp/attacker"
    elif case == "home_relative":
        recorded["HOME"] = "relative/home"
    elif case == "home_parent":
        recorded["HOME"] = f"{tmp_path.resolve().as_posix()}/../escape"
    elif case == "interop":
        if sys.platform != "linux":
            recorded["WSL_INTEROP"] = "/run/WSL/100001_interop"
        else:
            recorded["WSL_INTEROP"] = "/tmp/fabricated_interop"
    with pytest.raises(sidecar.StorageSidecarError):
        sidecar._validate_runner_environment_record(
            recorded,
            require_tc=True,
            require_live=False,
        )


def test_immediate_prelaunch_recheck_rejects_identity_drift_and_existing_run_root(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mountpoint = tmp_path / "evidence"
    mountpoint.mkdir()
    run_root = mountpoint / "formal-run"
    sidecar_root = tmp_path / "external-sidecar"
    sidecar_root.mkdir()
    (sidecar_root / "preflight.json").write_text("{}\n", encoding="utf-8")
    before = _sealed_storage_snapshot()
    live = copy.deepcopy(before)
    monkeypatch.setattr(
        sidecar, "_capture_storage_snapshot", lambda _args: copy.deepcopy(live)
    )
    monkeypatch.setattr(sidecar, "_validate_snapshot_record", lambda *_args, **_kwargs: None)
    args = SimpleNamespace(
        repository=tmp_path,
        run_root=run_root,
        sidecar_root=sidecar_root,
        mountpoint=mountpoint,
        backing_wsl=tmp_path / "backing.btrfs",
        backing_windows="D:\\store\\evidence.btrfs",
        loop_device=tmp_path / "loop0",
        expected_fs_uuid="59743bcc-e470-43bf-815e-32a544d33b48",
        expected_fs_label="sacf-evidence",
    )
    preflight = {
        "storage": before,
        "capacity_policy": sidecar._capacity_policy(
            planned_required=16_806_871_040,
            host_required=31_657_328_640,
            floor=sidecar.DEFAULT_HOST_FREE_FLOOR_BYTES,
            minimum_host_required=31_657_328_640,
        ),
    }
    sidecar._prelaunch_storage_recheck(args, preflight)
    live["loop"]["major_minor"] = "7:999"
    with pytest.raises(sidecar.StorageSidecarError, match="identity changed"):
        sidecar._prelaunch_storage_recheck(args, preflight)
    live["loop"]["major_minor"] = before["loop"]["major_minor"]
    run_root.mkdir()
    with pytest.raises(sidecar.StorageSidecarError, match="already exists"):
        sidecar._prelaunch_storage_recheck(args, preflight)


@pytest.mark.parametrize("interval", [0.0, -1.0, 30.000001, float("nan"), float("inf")])
def test_monitor_interval_is_fail_closed_and_bounded(
    tmp_path: Path, interval: float
) -> None:
    with pytest.raises(sidecar.StorageSidecarError, match=r"in \(0, 30\]"):
        sidecar._run_monitored(
            [sys.executable, "-c", "pass"],
            cwd=tmp_path,
            backing_wsl=tmp_path,
            floor_bytes=100,
            interval_seconds=interval,
        )
    assert (
        "uncatchable_synchronous_fatal_or_unhandled_async_signal_can_prevent_postflight_and_leave_cgroup"
        in sidecar.MONITOR_LIMITATIONS
    )


def test_runner_is_never_spawned_when_cgroup_prelaunch_gate_fails(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spawned = False

    def forbidden_popen(*_args: object, **_kwargs: object) -> object:
        nonlocal spawned
        spawned = True
        raise AssertionError("runner was spawned without containment")

    monkeypatch.setattr(sidecar.subprocess, "Popen", forbidden_popen)
    monkeypatch.setattr(
        sidecar,
        "_create_cgroup_scope",
        lambda: (_ for _ in ()).throw(
            sidecar.StorageSidecarError("cgroup-v2 unavailable")
        ),
    )
    with pytest.raises(sidecar.StorageSidecarError, match="cgroup-v2 unavailable"):
        sidecar._run_monitored(
            [sys.executable, "-c", "pass"],
            cwd=tmp_path,
            backing_wsl=tmp_path,
            floor_bytes=100,
            interval_seconds=30,
        )
    assert spawned is False


def test_monitor_post_exit_floor_breach_is_self_consistent_fail_record(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class FinishedProcess:
        pid = 4321
        returncode = 0

        def poll(self) -> int:
            return 0

        def wait(self, timeout: int | None = None) -> int:
            return 0

    monkeypatch.setattr(
        sidecar.subprocess,
        "Popen",
        lambda *_args, **_kwargs: FinishedProcess(),
    )
    monkeypatch.setattr(
        sidecar.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=99),
    )
    monkeypatch.setattr(
        sidecar,
        "_create_cgroup_scope",
        lambda: _FakeCgroupScope(populated=False),
    )
    returncode, termination_signal, monitor = sidecar._run_monitored(
        [sys.executable, "-c", "pass"],
        cwd=tmp_path,
        backing_wsl=tmp_path,
        floor_bytes=100,
        interval_seconds=30,
    )
    assert (returncode, termination_signal, monitor["breached"]) == (0, None, True)
    sidecar._validate_monitor_record(
        monitor,
        floor_bytes=100,
        returncode=0,
        termination_signal=None,
        runner_execution_error=None,
    )


def test_monitor_marks_and_terminates_descendant_residue_after_leader_exit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class FinishedLeader:
        pid = 4321
        returncode = 0

        def poll(self) -> int:
            return 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

    scope = _FakeCgroupScope(populated=True)
    monkeypatch.setattr(sidecar.subprocess, "Popen", lambda *_args, **_kwargs: FinishedLeader())
    monkeypatch.setattr(sidecar, "_create_cgroup_scope", lambda: scope)
    monkeypatch.setattr(
        sidecar.shutil, "disk_usage", lambda _path: SimpleNamespace(free=1_000)
    )
    returncode, termination_signal, monitor = sidecar._run_monitored(
        [sys.executable, "-c", "pass"],
        cwd=tmp_path,
        backing_wsl=tmp_path,
        floor_bytes=100,
        interval_seconds=30,
    )
    assert returncode == 0
    assert termination_signal == int(sidecar.signal.SIGTERM)
    assert scope.terminated is True
    assert monitor["cgroup_v2"]["residue_detected"] is True
    assert isinstance(monitor["cgroup_v2"]["parent_controllers"], list)
    assert isinstance(monitor["cgroup_v2"]["leaf_controllers"], list)
    assert (
        monitor["cgroup_v2"]["termination_reason"]
        == "descendant_residue_after_leader_exit"
    )


def test_monitor_records_cgroup_kill_escalation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class EscalatingScope(_FakeCgroupScope):
        def terminate_all(self) -> tuple[int | None, bool]:
            self.terminated = True
            self.populated = False
            return int(getattr(sidecar.signal, "SIGKILL", 9)), True

    class RunningProcess:
        pid = 4321
        returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            self.returncode = -int(getattr(sidecar.signal, "SIGKILL", 9))
            return self.returncode

    scope = EscalatingScope(populated=True)
    monkeypatch.setattr(sidecar.subprocess, "Popen", lambda *_args, **_kwargs: RunningProcess())
    monkeypatch.setattr(sidecar, "_create_cgroup_scope", lambda: scope)
    monkeypatch.setattr(
        sidecar.shutil, "disk_usage", lambda _path: SimpleNamespace(free=99)
    )
    returncode, termination_signal, monitor = sidecar._run_monitored(
        [sys.executable, "-c", "pass"],
        cwd=tmp_path,
        backing_wsl=tmp_path,
        floor_bytes=100,
        interval_seconds=30,
    )
    assert returncode == -int(getattr(sidecar.signal, "SIGKILL", 9))
    assert termination_signal == int(getattr(sidecar.signal, "SIGKILL", 9))
    assert monitor["cgroup_v2"]["kill_escalated"] is True


@pytest.mark.parametrize(
    "signal_name",
    [
        "SIGTERM",
        pytest.param(
            "SIGQUIT",
            marks=pytest.mark.skipif(
                not hasattr(sidecar.signal, "SIGQUIT"), reason="SIGQUIT unavailable"
            ),
        ),
    ],
)
def test_external_signal_interrupt_cleans_containment_and_preserves_monitor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, signal_name: str
) -> None:
    class RunningProcess:
        pid = 4321
        returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            self.returncode = -int(sidecar.signal.SIGTERM)
            return self.returncode

    scope = _FakeCgroupScope(populated=True)
    requested_signal = int(getattr(sidecar.signal, signal_name))
    monkeypatch.setattr(sidecar.subprocess, "Popen", lambda *_args, **_kwargs: RunningProcess())
    monkeypatch.setattr(sidecar, "_create_cgroup_scope", lambda: scope)
    calls = 0

    def interrupt_once(_path: Path) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise sidecar._ExternalTermination(requested_signal)
        return SimpleNamespace(free=1_000)

    monkeypatch.setattr(sidecar.shutil, "disk_usage", interrupt_once)
    with pytest.raises(sidecar._MonitoredInterruption) as raised:
        sidecar._run_monitored(
            [sys.executable, "-c", "pass"],
            cwd=tmp_path,
            backing_wsl=tmp_path,
            floor_bytes=100,
            interval_seconds=30,
        )
    assert isinstance(raised.value.cause, sidecar._ExternalTermination)
    assert raised.value.monitor["cgroup_v2"]["populated_before_postflight"] is False
    assert raised.value.monitor["cgroup_v2"]["termination_reason"] == "external_signal"
    assert raised.value.monitor["cgroup_v2"]["requested_signal"] == requested_signal
    assert scope.terminated is True


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(sidecar.signal, "pthread_sigmask"),
    reason="POSIX post-loop pending-signal semantics",
)
@pytest.mark.parametrize("stage", ["leader_wait", "cgroup_finish"])
def test_post_loop_signal_waits_for_complete_containment_monitor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, stage: str
) -> None:
    signum = int(sidecar.signal.SIGTERM)
    original_handler = sidecar.signal.getsignal(signum)
    original_mask = sidecar.signal.pthread_sigmask(sidecar.signal.SIG_BLOCK, set())
    sidecar.signal.pthread_sigmask(sidecar.signal.SIG_UNBLOCK, {signum})
    signal_sent = False

    class Process:
        pid = 4321
        returncode: int | None = None if stage == "leader_wait" else 0

        def poll(self) -> int | None:
            return self.returncode

        def wait(self, timeout: float | None = None) -> int:
            nonlocal signal_sent
            if stage == "leader_wait" and not signal_sent:
                signal_sent = True
                sidecar.signal.raise_signal(signum)
            self.returncode = -signum if stage == "leader_wait" else 0
            return self.returncode

    class Scope(_FakeCgroupScope):
        def finish(self) -> dict[str, object]:
            nonlocal signal_sent
            if stage == "cgroup_finish" and not signal_sent:
                signal_sent = True
                sidecar.signal.raise_signal(signum)
            return super().finish()

    scope = Scope(populated=stage == "leader_wait")
    monkeypatch.setattr(sidecar.subprocess, "Popen", lambda *_args, **_kwargs: Process())
    monkeypatch.setattr(sidecar, "_create_cgroup_scope", lambda: scope)
    monkeypatch.setattr(
        sidecar.shutil,
        "disk_usage",
        lambda _path: SimpleNamespace(free=99 if stage == "leader_wait" else 1_000),
    )

    def terminate(received: int, _frame: object) -> None:
        raise sidecar._ExternalTermination(received)

    sidecar.signal.signal(signum, terminate)
    try:
        with pytest.raises(sidecar._MonitoredInterruption) as raised:
            sidecar._run_monitored(
                [sys.executable, "-c", "pass"],
                cwd=tmp_path,
                backing_wsl=tmp_path,
                floor_bytes=100,
                interval_seconds=30,
            )
    finally:
        sidecar.signal.signal(signum, original_handler)
        sidecar.signal.pthread_sigmask(sidecar.signal.SIG_SETMASK, original_mask)
    assert signal_sent is True
    assert isinstance(raised.value.cause, sidecar._ExternalTermination)
    monitor = raised.value.monitor
    assert monitor["cgroup_v2"]["removed_before_postflight"] is True
    assert monitor["cgroup_v2"]["populated_before_postflight"] is False
    assert monitor["cgroup_v2"]["termination_reason"] == "external_signal"
    assert monitor["cgroup_v2"]["requested_signal"] == signum
    sidecar._validate_monitor_record(
        monitor,
        floor_bytes=100,
        returncode=raised.value.returncode,
        termination_signal=raised.value.termination_signal,
        runner_execution_error=(
            f"runner_execution:_ExternalTermination:wrapper received signal {signum}"
        ),
    )


@pytest.mark.parametrize(
    "signal_name",
    [
        "SIGTERM",
        pytest.param(
            "SIGQUIT",
            marks=pytest.mark.skipif(
                not hasattr(sidecar.signal, "SIGQUIT"), reason="SIGQUIT unavailable"
            ),
        ),
    ],
)
def test_execute_signal_path_publishes_fail_and_restores_handlers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, signal_name: str
) -> None:
    preflight: dict[str, object] = {
        "gate": {"status": "PASS", "reasons": [], "checks": {"ready": True}},
        "invocation": {"runner_executable": {}, "runner_environment": {}},
    }
    sidecar._domain_seal(
        preflight, field="preflight_hash", domain=sidecar.PRE_HASH_DOMAIN
    )
    observed: dict[str, object] = {}
    termination = int(getattr(sidecar.signal, signal_name))
    previous_handler = sidecar.signal.getsignal(termination)

    def interrupted_run(*_args: object, **_kwargs: object) -> object:
        sidecar.signal.raise_signal(termination)
        raise AssertionError("installed signal handler did not interrupt the runner")

    def build_failed_postflight(
        _args: object, **kwargs: object
    ) -> dict[str, object]:
        observed["runner_execution_error"] = kwargs["runner_execution_error"]
        observed["post_containment_signal"] = kwargs["post_containment_signal"]
        observed["returncode"] = kwargs["returncode"]
        # Signals received while sealing must not interrupt either the builder or publisher.
        sidecar.signal.raise_signal(termination)
        sidecar.signal.raise_signal(termination)
        return {"gate": {"status": "FAIL", "reasons": ["external_signal"]}}

    monkeypatch.setattr(sidecar, "_build_preflight", lambda *_args, **_kwargs: preflight)
    monkeypatch.setattr(sidecar, "_prelaunch_storage_recheck", lambda *_args: None)
    monkeypatch.setattr(sidecar, "_run_monitored", interrupted_run)
    monkeypatch.setattr(sidecar, "_build_postflight", build_failed_postflight)
    sidecar_root = tmp_path / "sidecar"
    args = SimpleNamespace(
        runner_argv=["--", sys.executable, "-c", "pass"],
        sidecar_root=sidecar_root,
        repository=tmp_path,
        backing_wsl=tmp_path,
        host_free_floor_bytes=sidecar.DEFAULT_HOST_FREE_FLOOR_BYTES,
        monitor_interval_seconds=30.0,
    )
    with pytest.raises(SystemExit) as raised:
        sidecar.execute(args)
    assert raised.value.code == 128 + termination
    assert "_ExternalTermination" in str(observed["runner_execution_error"])
    assert observed["post_containment_signal"] is None
    assert observed["returncode"] == -1
    assert (sidecar_root / "preflight.json").is_file()
    assert (sidecar_root / "postflight.json").is_file()
    assert sidecar.signal.getsignal(termination) == previous_handler


def test_postflight_durable_handoff_closes_return_assignment_signal_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preflight: dict[str, object] = {
        "gate": {"status": "PASS", "reasons": [], "checks": {"ready": True}},
        "invocation": {"runner_executable": {}, "runner_environment": {}},
    }
    sidecar._domain_seal(
        preflight, field="preflight_hash", domain=sidecar.PRE_HASH_DOMAIN
    )
    termination = int(sidecar.signal.SIGTERM)
    real_publish = sidecar._publish_json_exclusive
    postflight_publish_calls = 0

    def publish_then_signal(
        path: Path,
        payload: object,
        **kwargs: object,
    ) -> None:
        nonlocal postflight_publish_calls
        real_publish(path, payload, **kwargs)
        if path.name == "postflight.json":
            postflight_publish_calls += 1
            sidecar.signal.raise_signal(termination)

    monkeypatch.setattr(sidecar, "_build_preflight", lambda *_args, **_kwargs: preflight)
    monkeypatch.setattr(sidecar, "_prelaunch_storage_recheck", lambda *_args: None)
    monkeypatch.setattr(sidecar, "_run_monitored", lambda *_args, **_kwargs: (0, None, {}))
    monkeypatch.setattr(
        sidecar,
        "_build_postflight",
        lambda *_args, **_kwargs: {
            "gate": {"status": "PASS", "reasons": [], "checks": {"done": True}}
        },
    )
    monkeypatch.setattr(sidecar, "_publish_json_exclusive", publish_then_signal)
    sidecar_root = tmp_path / "sidecar"
    args = SimpleNamespace(
        runner_argv=["--", sys.executable, "-c", "pass"],
        sidecar_root=sidecar_root,
        repository=tmp_path,
        backing_wsl=tmp_path,
        host_free_floor_bytes=sidecar.DEFAULT_HOST_FREE_FLOOR_BYTES,
        monitor_interval_seconds=30.0,
    )

    with pytest.raises(SystemExit) as raised:
        sidecar.execute(args)

    assert raised.value.code == 128 + termination
    assert postflight_publish_calls == 1
    assert (sidecar_root / "postflight.json").is_file()
    assert list(sidecar_root.glob(".postflight.json.*.tmp")) == []


def test_first_signal_during_sealing_rebuilds_fail_and_exits_by_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preflight: dict[str, object] = {
        "gate": {"status": "PASS", "reasons": [], "checks": {"ready": True}},
        "invocation": {"runner_executable": {}, "runner_environment": {}},
    }
    sidecar._domain_seal(
        preflight, field="preflight_hash", domain=sidecar.PRE_HASH_DOMAIN
    )
    termination = int(sidecar.signal.SIGTERM)
    build_calls = 0

    def build_postflight(_args: object, **kwargs: object) -> dict[str, object]:
        nonlocal build_calls
        build_calls += 1
        if build_calls == 1:
            sidecar.signal.raise_signal(termination)
            raise AssertionError("first sealing signal was swallowed")
        assert kwargs["runner_execution_error"] is None
        assert kwargs["post_containment_signal"] == {
            "phase": "post_containment_sealing",
            "signal": termination,
        }
        return {"gate": {"status": "FAIL", "reasons": ["external_signal"]}}

    monkeypatch.setattr(sidecar, "_build_preflight", lambda *_args, **_kwargs: preflight)
    monkeypatch.setattr(sidecar, "_prelaunch_storage_recheck", lambda *_args: None)
    monkeypatch.setattr(sidecar, "_run_monitored", lambda *_args, **_kwargs: (0, None, {}))
    monkeypatch.setattr(sidecar, "_build_postflight", build_postflight)
    sidecar_root = tmp_path / "sidecar"
    args = SimpleNamespace(
        runner_argv=["--", sys.executable, "-c", "pass"],
        sidecar_root=sidecar_root,
        repository=tmp_path,
        backing_wsl=tmp_path,
        host_free_floor_bytes=sidecar.DEFAULT_HOST_FREE_FLOOR_BYTES,
        monitor_interval_seconds=30.0,
    )
    with pytest.raises(SystemExit) as raised:
        sidecar.execute(args)
    assert raised.value.code == 128 + termination
    assert build_calls == 2
    published = json.loads((sidecar_root / "postflight.json").read_text(encoding="utf-8"))
    assert published["gate"]["status"] == "FAIL"


def test_unproven_containment_forbids_postflight_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preflight: dict[str, object] = {
        "gate": {"status": "PASS", "reasons": [], "checks": {"ready": True}},
        "invocation": {"runner_executable": {}, "runner_environment": {}},
    }
    sidecar._domain_seal(
        preflight, field="preflight_hash", domain=sidecar.PRE_HASH_DOMAIN
    )
    monkeypatch.setattr(sidecar, "_build_preflight", lambda *_args, **_kwargs: preflight)
    monkeypatch.setattr(sidecar, "_prelaunch_storage_recheck", lambda *_args: None)
    monkeypatch.setattr(
        sidecar,
        "_run_monitored",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            sidecar._ContainmentUnproven("active writer state is unknown")
        ),
    )
    monkeypatch.setattr(
        sidecar,
        "_build_postflight",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("postflight must not start")
        ),
    )
    sidecar_root = tmp_path / "sidecar"
    args = SimpleNamespace(
        runner_argv=["--", sys.executable, "-c", "pass"],
        sidecar_root=sidecar_root,
        repository=tmp_path,
        backing_wsl=tmp_path,
        host_free_floor_bytes=sidecar.DEFAULT_HOST_FREE_FLOOR_BYTES,
        monitor_interval_seconds=30.0,
    )
    with pytest.raises(sidecar._ContainmentUnproven):
        sidecar.execute(args)
    assert (sidecar_root / "preflight.json").is_file()
    assert not (sidecar_root / "postflight.json").exists()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux /proc cgroup identity")
def test_mark_launched_rejects_live_runner_absent_from_cgroup() -> None:
    scope = object.__new__(sidecar._CgroupV2Scope)
    scope.hierarchy_path = "/definitely-not-the-current-cgroup"
    scope.events_after_launch = None
    scope.close_join_fd = lambda: None
    scope.events = lambda: {"populated": 0}
    scope.processes = lambda: []
    with pytest.raises(sidecar.StorageSidecarError, match="exact cgroup leaf"):
        scope.mark_launched(os.getpid())


@pytest.mark.skipif(sys.platform != "linux", reason="requires writable Linux cgroup v2")
def test_live_cgroup_contains_setsid_descendant_after_leader_exit(tmp_path: Path) -> None:
    marker = tmp_path / "escaped-writer.txt"
    program = (
        "import os,time\n"
        "pid=os.fork()\n"
        "if pid==0:\n"
        " os.setsid()\n"
        " time.sleep(0.8)\n"
        f" open({str(marker)!r},'w').write('escaped')\n"
        " os._exit(0)\n"
        "os._exit(0)\n"
    )
    try:
        returncode, termination_signal, monitor = sidecar._run_monitored(
            [sys.executable, "-c", program],
            cwd=tmp_path,
            backing_wsl=tmp_path,
            floor_bytes=0,
            interval_seconds=0.05,
        )
    except OSError as exc:
        if getattr(exc, "errno", None) in {1, 13, 30}:
            pytest.skip(f"writable cgroup-v2 leaf unavailable: {exc}")
        raise
    assert returncode == 0
    assert termination_signal in {int(sidecar.signal.SIGTERM), int(sidecar.signal.SIGKILL)}
    assert monitor["cgroup_v2"]["residue_detected"] is True
    time.sleep(0.9)
    assert not marker.exists()


def test_run_artifact_closure_binds_qlogs_sources_and_attempts(tmp_path: Path) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    artifacts = sidecar._collect_run_artifacts(
        root,
        expected_plan_hash=plan_hash,
        expected_selected=1,
        expected_qlogs=1,
        expected_task_keys=[FIXTURE_TASK_KEY],
        expected_qlog_task_keys=[FIXTURE_TASK_KEY],
    )
    assert artifacts["qlogs"]["count"] == 1  # type: ignore[index]
    assert artifacts["sources"]["count"] == 1  # type: ignore[index]
    assert artifacts["attempt_count"] == 1
    assert artifacts["per_transfer"]["ok_count"] == 1  # type: ignore[index]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("completed_transfer_count", 999),
        ("effective_task_count", 999),
        ("effective_transfer_count", 999),
        ("skipped_task_count", 999),
        ("execution_scope", "fabricated"),
        ("planning_only", True),
        ("apply_requested", True),
    ],
)
def test_run_artifact_closure_rejects_resigned_root_manifest_metadata(
    tmp_path: Path, field: str, value: object
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest[field] = value
    _write_json(manifest_path, manifest)
    with pytest.raises(sidecar.StorageSidecarError, match="run manifest"):
        _collect_fixture_run(root, plan_hash)


def test_run_artifact_closure_rejects_missing_root_manifest_metadata(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.pop("result_class")
    _write_json(manifest_path, manifest)
    with pytest.raises(sidecar.StorageSidecarError, match="run manifest fields differ"):
        _collect_fixture_run(root, plan_hash)


@pytest.mark.parametrize(
    ("field", "value", "missing", "error"),
    [
        (
            "environment_schema_version",
            None,
            True,
            "run manifest fields differ",
        ),
        (
            "environment_schema_version",
            True,
            False,
            "schema-v2 binding differs",
        ),
        (
            "environment_schema_version",
            3,
            False,
            "schema-v2 binding differs",
        ),
        (
            "environment_binding_domain",
            "fabricated-environment-domain",
            False,
            "schema-v2 binding differs",
        ),
    ],
)
def test_run_artifact_closure_rejects_root_manifest_environment_contract_errors(
    tmp_path: Path,
    field: str,
    value: object,
    missing: bool,
    error: str,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if missing:
        manifest.pop(field)
    else:
        manifest[field] = value
    _write_json(manifest_path, manifest)
    with pytest.raises(sidecar.StorageSidecarError, match=error):
        _collect_fixture_run(root, plan_hash)


@pytest.mark.parametrize("coherent_forgery", [False, True])
def test_run_artifact_closure_rejects_fully_resigned_environment_contract(
    tmp_path: Path,
    coherent_forgery: bool,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    environment_path = root / "environment.json"
    environment = json.loads(environment_path.read_text(encoding="utf-8"))
    environment["environment_schema_version"] = 3
    environment["environment_binding_domain"] = "fabricated-environment-domain"
    environment.pop("environment_binding_hash")
    environment["environment_binding_hash"] = sidecar.environment_binding(environment)
    _write_json(environment_path, environment)

    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["environment_binding_hash"] = environment["environment_binding_hash"]
    if coherent_forgery:
        manifest["environment_schema_version"] = environment[
            "environment_schema_version"
        ]
        manifest["environment_binding_domain"] = environment[
            "environment_binding_domain"
        ]
    manifest["files"]["environment.json"] = {
        "bytes": environment_path.stat().st_size,
        "sha256": sidecar.sha256_file(environment_path),
    }
    _write_json(manifest_path, manifest)

    with pytest.raises(
        sidecar.StorageSidecarError,
        match="schema-v2 binding differs",
    ):
        _collect_fixture_run(root, plan_hash)


def test_legacy_environment_v1_root_is_diagnostic_only(tmp_path: Path) -> None:
    root, plan_hash = _build_run_root(
        tmp_path,
        legacy_environment_v1_diagnostic=True,
    )
    with pytest.raises(sidecar.StorageSidecarError, match="run manifest fields differ"):
        _collect_fixture_run(root, plan_hash)

    artifacts = _collect_fixture_run(
        root,
        plan_hash,
        diagnostic_allow_legacy_environment_v1=True,
    )
    assert artifacts["attempt_count"] == 1


def test_run_artifact_closure_rejects_resigned_nonapply_resolved_config(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    resolved_path = root / "resolved_config.json"
    resolved = json.loads(resolved_path.read_text(encoding="utf-8"))
    resolved["apply_requested"] = False
    _write_json(resolved_path, resolved)
    _refresh_root_manifest_file(root, "resolved_config.json")
    with pytest.raises(
        sidecar.StorageSidecarError,
        match="resolved config production binding differs",
    ):
        _collect_fixture_run(root, plan_hash)


def test_run_artifact_closure_rejects_unregistered_extra_file(tmp_path: Path) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    (root / "unregistered.txt").write_text("not closed", encoding="utf-8")
    with pytest.raises(sidecar.StorageSidecarError, match="closure differs"):
        sidecar._collect_run_artifacts(
            root,
            expected_plan_hash=plan_hash,
            expected_selected=1,
            expected_qlogs=1,
            expected_task_keys=[FIXTURE_TASK_KEY],
            expected_qlog_task_keys=[FIXTURE_TASK_KEY],
        )


def test_run_artifact_closure_rejects_qlog_mutation(tmp_path: Path) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    qlog = next(root.glob("attempts/*/attempt-0000/client.qlog.json"))
    qlog.write_text('{"events":["tampered"]}', encoding="utf-8")
    with pytest.raises(sidecar.StorageSidecarError, match="changed"):
        sidecar._collect_run_artifacts(
            root,
            expected_plan_hash=plan_hash,
            expected_selected=1,
            expected_qlogs=1,
            expected_task_keys=[FIXTURE_TASK_KEY],
            expected_qlog_task_keys=[FIXTURE_TASK_KEY],
        )


def test_run_artifact_closure_rejects_same_count_wrong_task_and_qlog_keys(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    wrong_key = "d" * 64
    with pytest.raises(sidecar.StorageSidecarError, match="absent from actual plan"):
        sidecar._collect_run_artifacts(
            root,
            expected_plan_hash=plan_hash,
            expected_selected=1,
            expected_qlogs=1,
            expected_task_keys=[wrong_key],
            expected_qlog_task_keys=[wrong_key],
        )


def test_run_artifact_closure_rejects_resigned_attempt_task_mismatch(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    attempt_path = next(root.glob("attempts/*/attempt-0000/attempt.json"))
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    attempt["task"]["timeout_s"] = 901.0
    attempt.pop("record_hash")
    attempt["record_hash"] = domain_hash("sacf-linux-netem-attempt-v1", attempt)
    _write_json(attempt_path, attempt)

    attempt_manifest_path = attempt_path.parent / "attempt_manifest.json"
    attempt_manifest = json.loads(
        attempt_manifest_path.read_text(encoding="utf-8")
    )
    attempt_manifest["files"]["attempt.json"] = {
        "bytes": attempt_path.stat().st_size,
        "sha256": sidecar.sha256_file(attempt_path),
    }
    _write_json(attempt_manifest_path, attempt_manifest)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = manifest["attempts"][FIXTURE_TASK_KEY][0]
    index["record_hash"] = attempt["record_hash"]
    index["attempt_manifest_sha256"] = sidecar.sha256_file(attempt_manifest_path)
    manifest["latest_attempt"] = copy.deepcopy(index)
    _write_json(manifest_path, manifest)

    with pytest.raises(sidecar.StorageSidecarError, match="attempt record"):
        sidecar._collect_run_artifacts(
            root,
            expected_plan_hash=plan_hash,
            expected_selected=1,
            expected_qlogs=1,
            expected_task_keys=[FIXTURE_TASK_KEY],
            expected_qlog_task_keys=[FIXTURE_TASK_KEY],
        )


def test_run_artifact_closure_rejects_resigned_csv_task_mismatch(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    csv_path = root / "per_transfer.csv"
    csv_path.write_text(
        csv_path.read_text(encoding="utf-8").replace(FIXTURE_TASK_KEY, "d" * 64),
        encoding="utf-8",
    )
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["per_transfer.csv"] = {
        "bytes": csv_path.stat().st_size,
        "sha256": sidecar.sha256_file(csv_path),
    }
    _write_json(manifest_path, manifest)
    with pytest.raises(sidecar.StorageSidecarError, match="exact attempt-record CSV"):
        sidecar._collect_run_artifacts(
            root,
            expected_plan_hash=plan_hash,
            expected_selected=1,
            expected_qlogs=1,
            expected_task_keys=[FIXTURE_TASK_KEY],
            expected_qlog_task_keys=[FIXTURE_TASK_KEY],
        )


def test_run_artifact_closure_rejects_fully_resigned_transfer_field(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    attempt_path = next(root.glob("attempts/*/attempt-0000/attempt.json"))
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    attempt["transfer"]["scenario_id"] = "forged-scenario"
    _resign_attempt(root, attempt)
    (root / "per_transfer.csv").write_bytes(
        sidecar._csv_projection_bytes([attempt["transfer"]], empty_fields=())
    )
    _refresh_root_manifest_file(root, "per_transfer.csv")
    with pytest.raises(sidecar.StorageSidecarError, match="dry-task field differs"):
        _collect_fixture_run(root, plan_hash)


def test_run_artifact_closure_rejects_fully_resigned_block_field(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    attempt_path = next(root.glob("attempts/*/attempt-0000/attempt.json"))
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    attempt["blocks"][0]["receipt_file_id"] = "forged-transfer"
    _resign_attempt(root, attempt)
    (root / "per_block.csv").write_bytes(
        sidecar._csv_projection_bytes(attempt["blocks"], empty_fields=())
    )
    _refresh_root_manifest_file(root, "per_block.csv")
    with pytest.raises(sidecar.StorageSidecarError, match="block binding differs"):
        _collect_fixture_run(root, plan_hash)


@pytest.mark.parametrize(
    ("mutation", "error"),
    [
        (
            "receipt_hash",
            "client/attempt block projection differs|receipt block hash differs from source slice",
        ),
        ("negative_transfer_elapsed", "transfer elapsed_s is outside"),
        ("negative_block_duration", "attempt block duration_s is outside"),
        (
            "extra_transfer_claim",
            "attempt transfer .* fields differ|exact attempt-record CSV",
        ),
        ("claim_type", "profile exposure/dynamic claim differs"),
        ("timing_extra", "transfer timing fields are invalid"),
        (
            "timing_wall_zero",
            "initial netem event/profile-start binding differs|transfer wall-clock evidence differs",
        ),
        ("reward_formula", "reward components differ"),
        ("reward_component_type", "reward component .* must be a finite number"),
        ("reward_schema", "transfer reward schema differs"),
        ("netem_segment_type", "netem active segment differs"),
    ],
)
def test_run_artifact_closure_rejects_fully_resigned_strict_attempt_mutations(
    tmp_path: Path, mutation: str, error: str
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    attempt_path = next(root.glob("attempts/*/attempt-0000/attempt.json"))
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    if mutation == "receipt_hash":
        attempt["blocks"][0]["receipt_block_sha256"] = "0" * 64
    elif mutation == "negative_transfer_elapsed":
        attempt["transfer"]["elapsed_s"] = -1.0
    elif mutation == "negative_block_duration":
        attempt["blocks"][0]["duration_s"] = -1.0
    elif mutation == "extra_transfer_claim":
        attempt["transfer"]["fabricated_audit_claim"] = "accepted"
    elif mutation == "claim_type":
        attempt["transfer"]["dynamic_claim_eligible"] = "true"
    elif mutation == "timing_extra":
        timing = json.loads(attempt["transfer"]["timing"])
        timing["fabricated_wall_time_ns"] = 1
        attempt["transfer"]["timing"] = json.dumps(
            timing, sort_keys=True, separators=(",", ":")
        )
    elif mutation == "timing_wall_zero":
        timing = json.loads(attempt["transfer"]["timing"])
        for field in list(timing):
            if field.endswith("_wall_time_ns"):
                timing[field] = 0
        attempt["transfer"]["timing"] = json.dumps(
            timing, sort_keys=True, separators=(",", ":")
        )
    elif mutation == "reward_formula":
        attempt["blocks"][0]["reward"] = -2.0
        attempt["blocks"][0]["reward_components"] = (
            '{"receiver_confirmed_duration":-2.0}'
        )
    elif mutation == "reward_component_type":
        attempt["blocks"][0]["reward_components"] = (
            '{"receiver_confirmed_duration":"-1.0"}'
        )
    elif mutation == "netem_segment_type":
        attempt["blocks"][0]["netem_segment"] = "0"
    else:
        attempt["transfer"]["reward_schema_hash"] = "f" * 64
        attempt["blocks"][0]["reward_schema_hash"] = "f" * 64
    _resign_attempt_and_csv(root, attempt)
    with pytest.raises(sidecar.StorageSidecarError, match=error):
        _collect_fixture_run(root, plan_hash)


def test_profile_exposure_contract_accepts_honest_incomplete_prefix() -> None:
    sidecar._validate_profile_exposure(
        expected=[0, 1],
        applied=[0],
        observed=[0],
        profile_complete=False,
        dynamic_eligible=False,
        task_key=FIXTURE_TASK_KEY,
    )


@pytest.mark.parametrize(
    ("expected", "applied", "observed", "complete", "eligible"),
    [
        ([0], [0], [0], False, False),
        ([0, 1], [0], [0], True, True),
        ([0, 1, 2], [0, 2], [0], False, False),
        ([0, 1], [0], [1], False, False),
    ],
)
def test_profile_exposure_contract_rejects_false_or_nonprefix_claims(
    expected: list[int],
    applied: list[int],
    observed: list[int],
    complete: bool,
    eligible: bool,
) -> None:
    with pytest.raises(sidecar.StorageSidecarError, match="profile exposure"):
        sidecar._validate_profile_exposure(
            expected=expected,
            applied=applied,
            observed=observed,
            profile_complete=complete,
            dynamic_eligible=eligible,
            task_key=FIXTURE_TASK_KEY,
        )


def test_scenario_segment_count_cannot_be_resigned_out_of_expected_set(
    tmp_path: Path,
) -> None:
    root, _plan_hash = _build_run_root(tmp_path)
    scenario_path = next(root.glob("attempts/*/attempt-0000/scenario.json"))
    scenario = json.loads(scenario_path.read_text(encoding="utf-8"))
    descriptor = scenario["netem_schedule"]
    descriptor["segments"].append(
        {
            "segment": 1,
            "start_s": 900.0,
            "end_s": 1800.0,
            "netem_seed": 3,
            "conditions": copy.deepcopy(FIXTURE_NETEM_CONDITIONS),
        }
    )
    schedule_hash = domain_hash("sacf-linux-netem-schedule-v1", descriptor)
    scenario["netem_schedule_hash"] = schedule_hash
    scenario["condition"]["netem_schedule_hash"] = schedule_hash
    condition_hash = domain_hash(
        "sacf-real-protocol-condition-v1", scenario["condition"]
    )
    scenario["condition_hash"] = condition_hash
    scenario["scenario_id"] = f"linux-netem-{condition_hash}"
    _write_json(scenario_path, scenario)
    task = json.loads(
        next(root.glob("attempts/*/attempt-0000/attempt.json")).read_text(
            encoding="utf-8"
        )
    )["task"]
    task["condition_hash"] = condition_hash
    task["scenario_id"] = scenario["scenario_id"]
    snapshot = sidecar._snapshot_run_tree(root)
    environment = json.loads((root / "environment.json").read_text(encoding="utf-8"))
    with pytest.raises(sidecar.StorageSidecarError, match="expected netem segments"):
        sidecar._validate_scenario_schedule_evidence(
            snapshot,
            task_key=FIXTURE_TASK_KEY,
            task=task,
            expected_segments=[0],
            applied_segments=[0],
            environment=environment,
            namespaces=FIXTURE_NAMESPACES,
            expected_offloads=FIXTURE_OFFLOADS,
            expected_tc_hash=FIXTURE_NETEM_TC_HASH,
        )


def test_run_artifact_closure_rejects_resigned_attempts_csv_field(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    path = root / "attempts.csv"
    path.write_bytes(path.read_bytes().replace(b"Baseline", b"Forged", 1))
    _refresh_root_manifest_file(root, "attempts.csv")
    with pytest.raises(sidecar.StorageSidecarError, match="exact attempt-record CSV"):
        _collect_fixture_run(root, plan_hash)


@pytest.mark.parametrize("endpoint", ["client", "server"])
def test_run_artifact_closure_rejects_resigned_endpoint_mismatch(
    tmp_path: Path, endpoint: str
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    path = next(root.glob(f"attempts/*/attempt-0000/{endpoint}.json"))
    payload = json.loads(path.read_text(encoding="utf-8"))
    if endpoint == "client":
        payload["elapsed_s"] = 0.5
    else:
        payload["security_evidence"]["peer_identity_verified"] = True
    _write_json(path, payload)
    _refresh_attempt_manifest_file(root, path.name)
    with pytest.raises(sidecar.StorageSidecarError, match="client/transfer projection"):
        _collect_fixture_run(root, plan_hash)


@pytest.mark.parametrize("mutation", ["qdisc", "seed", "offload"])
def test_run_artifact_closure_rejects_resigned_condition_attestation(
    tmp_path: Path, mutation: str
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    path = next(root.glob("attempts/*/attempt-0000/netem_schedule.json"))
    schedule = json.loads(path.read_text(encoding="utf-8"))
    attestation = schedule[0]["condition_attestation"]
    if mutation == "qdisc":
        attestation["qdisc_seed_attestation"]["server_to_client"][
            "observed_seed"
        ] = 999
    elif mutation == "seed":
        attestation["condition"]["base_seed"] = 999
    else:
        attestation["offloads"]["client_endpoint"]["after"]["tso"] = "on"
    _write_json(path, schedule)
    _refresh_attempt_manifest_file(root, path.name)
    with pytest.raises(sidecar.StorageSidecarError, match="condition attestation|condition/seed"):
        _collect_fixture_run(root, plan_hash)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("switch_count", 999),
        ("policy_inference_p95_ms", 999.0),
        ("host_cpu_percent_peak", 99.0),
        ("process_rss_mib_peak", 99.0),
    ],
)
def test_run_artifact_closure_rejects_resigned_transfer_aggregate(
    tmp_path: Path, field: str, value: object
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    attempt_path = next(root.glob("attempts/*/attempt-0000/attempt.json"))
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    attempt["transfer"][field] = value
    _resign_attempt_and_csv(root, attempt)
    with pytest.raises(sidecar.StorageSidecarError, match="transfer/block aggregate"):
        _collect_fixture_run(root, plan_hash)


def test_run_artifact_closure_rejects_resigned_illegal_executed_action(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    attempt_path = next(root.glob("attempts/*/attempt-0000/attempt.json"))
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    attempt["blocks"][0]["executed_action_id"] = 999
    attempt["blocks"][0]["reward_action_id"] = 999
    client_path = attempt_path.parent / "client.json"
    client = json.loads(client_path.read_text(encoding="utf-8"))
    client["decisions"][0]["executed_action_id"] = 999
    client["transitions"][0]["reward_action_id"] = 999
    _write_json(client_path, client)
    _refresh_attempt_manifest_file(root, "client.json")
    _resign_attempt_and_csv(root, attempt)
    with pytest.raises(
        sidecar.StorageSidecarError,
        match="outside the canonical schema|action mask evidence",
    ):
        _collect_fixture_run(root, plan_hash)


def test_run_artifact_closure_rejects_resigned_action_config_mismatch(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    attempt_path = next(root.glob("attempts/*/attempt-0000/attempt.json"))
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    attempt["blocks"][0]["compression_id"] = 1
    client_path = attempt_path.parent / "client.json"
    client = json.loads(client_path.read_text(encoding="utf-8"))
    client["block_records"][0]["config"]["compression_id"] = 1
    _write_json(client_path, client)
    _refresh_attempt_manifest_file(root, "client.json")
    _resign_attempt_and_csv(root, attempt)
    with pytest.raises(sidecar.StorageSidecarError, match="action mask evidence"):
        _collect_fixture_run(root, plan_hash)


def test_run_artifact_closure_accepts_transfer_wall_origin_drift(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    attempt_path = next(root.glob("attempts/*/attempt-0000/attempt.json"))
    attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
    timing = json.loads(attempt["transfer"]["timing"])
    drift = 30 * 1_000_000_000
    for field in (
        "client_transfer_start_wall_time_ns",
        "client_transfer_end_wall_time_ns",
    ):
        timing[field] += drift
    attempt["transfer"]["timing"] = json.dumps(
        timing, sort_keys=True, separators=(",", ":")
    )
    for field in ("block_start_wall_time_ns", "block_end_wall_time_ns"):
        attempt["blocks"][0][field] += drift
    client_path = attempt_path.parent / "client.json"
    client = json.loads(client_path.read_text(encoding="utf-8"))
    client["timing"] = timing
    _write_json(client_path, client)
    _refresh_attempt_manifest_file(root, "client.json")
    client_log_path = attempt_path.parent / "client.stdout.log"
    client_log_path.write_text(
        json.dumps(client, sort_keys=True) + "\n", encoding="utf-8"
    )
    _refresh_attempt_manifest_file(root, "client.stdout.log")
    checkpoint_path = (
        attempt_path.parent / "block_checkpoints" / "block-00000000.json"
    )
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    checkpoint["timing"] = {
        key: value
        for key, value in timing.items()
        if key
        not in {
            "client_transfer_end_monotonic_ns",
            "client_transfer_end_wall_time_ns",
        }
    }
    _write_json(checkpoint_path, checkpoint)
    _refresh_attempt_manifest_file(root, "block_checkpoints/block-00000000.json")
    _resign_attempt_and_csv(root, attempt)
    assert _collect_fixture_run(root, plan_hash)["attempt_count"] == 1


@pytest.mark.parametrize("mutation", ["field", "missing", "extra", "duplicate"])
def test_run_artifact_closure_rejects_exact_csv_projection_mutations(
    tmp_path: Path, mutation: str
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    csv_path = root / "per_block.csv"
    raw = csv_path.read_bytes()
    lines = raw.splitlines(keepends=True)
    assert len(lines) == 2
    if mutation == "field":
        raw = raw.replace(b"Baseline", b"Forged", 1)
    elif mutation == "missing":
        raw = lines[0]
    elif mutation == "extra":
        raw = b"".join([*lines, lines[1]])
    else:
        raw = b"".join([lines[0], lines[1], lines[1]])
    csv_path.write_bytes(raw)
    _refresh_root_manifest_file(root, "per_block.csv")
    with pytest.raises(sidecar.StorageSidecarError, match="exact attempt-record CSV"):
        _collect_fixture_run(root, plan_hash)


def test_run_artifact_closure_rejects_registered_retained_payload_copy(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    source = root / "sources" / f"{FIXTURE_SCENARIO_ID}.bin"
    attempt_dir = next(root.glob("attempts/*/attempt-0000"))
    retained = attempt_dir / "retained-copy.bin"
    retained.write_bytes(source.read_bytes())
    attempt_manifest_path = attempt_dir / "attempt_manifest.json"
    attempt_manifest = json.loads(attempt_manifest_path.read_text(encoding="utf-8"))
    attempt_manifest["files"][retained.name] = {
        "bytes": retained.stat().st_size,
        "sha256": sidecar.sha256_file(retained),
    }
    _write_json(attempt_manifest_path, attempt_manifest)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    index = manifest["attempts"][FIXTURE_TASK_KEY][0]
    index["attempt_manifest_sha256"] = sidecar.sha256_file(attempt_manifest_path)
    manifest["latest_attempt"] = copy.deepcopy(index)
    _write_json(manifest_path, manifest)
    with pytest.raises(
        sidecar.StorageSidecarError, match="producer child set|source-equivalent"
    ):
        _collect_fixture_run(root, plan_hash)


def test_run_artifact_closure_rejects_resigned_split_source_children(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    source = next((root / "sources").glob("*.bin")).read_bytes()
    attempt_dir = next(root.glob("attempts/*/attempt-0000"))
    midpoint = len(source) // 2
    for name, raw in (
        ("retained-part-000.bin", source[:midpoint]),
        ("retained-part-001.bin", source[midpoint:]),
    ):
        (attempt_dir / name).write_bytes(raw)
        _refresh_attempt_manifest_file(root, name)
    with pytest.raises(sidecar.StorageSidecarError, match="producer child set"):
        _collect_fixture_run(root, plan_hash)


def test_run_artifact_closure_rejects_split_source_hidden_in_allowed_logs(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    source = next((root / "sources").glob("*.bin")).read_bytes()
    attempt_dir = next(root.glob("attempts/*/attempt-0000"))
    midpoint = len(source) // 2
    (attempt_dir / "client.stdout.log").write_bytes(source[:midpoint])
    (attempt_dir / "server.log").write_bytes(source[midpoint:])
    _refresh_attempt_manifest_file(root, "client.stdout.log")
    _refresh_attempt_manifest_file(root, "server.log")
    with pytest.raises(sidecar.StorageSidecarError, match="JSON|endpoint log"):
        _collect_fixture_run(root, plan_hash)


@pytest.mark.parametrize(
    "name",
    [
        "received.bin",
        "received.bin.partial",
        "received.bin.tmp",
        ".received.bin.1234.tmp",
        "received.partial",
    ],
)
def test_run_artifact_closure_rejects_destination_partial_or_temp_payload_material(
    tmp_path: Path, name: str
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    source = next((root / "sources").glob("*.bin")).read_bytes()
    attempt_dir = next(root.glob("attempts/*/attempt-0000"))
    (attempt_dir / name).write_bytes(source[: len(source) // 2])
    _refresh_attempt_manifest_file(root, name)

    with pytest.raises(
        sidecar.StorageSidecarError, match="destination payload material remains"
    ):
        _collect_fixture_run(root, plan_hash)


@pytest.mark.parametrize("location", ["root", "event", "data"])
def test_run_artifact_closure_rejects_encoded_source_hidden_in_qlog(
    tmp_path: Path, location: str
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    source = next((root / "sources").glob("*.bin")).read_bytes()
    attempt_dir = next(root.glob("attempts/*/attempt-0000"))
    qlog_path = attempt_dir / "client.qlog.json"
    qlog = json.loads(qlog_path.read_text(encoding="utf-8"))
    retained = base64.b64encode(source).decode("ascii")
    if location == "root":
        qlog["retained_payload_b64"] = retained
    elif location == "event":
        qlog["traces"][0]["events"][0]["retained_payload_b64"] = retained
    else:
        qlog["traces"][0]["events"][0]["data"]["retained_payload_b64"] = retained
    _write_qlog(qlog_path, qlog)
    _refresh_attempt_manifest_file(root, "client.qlog.json")

    with pytest.raises(sidecar.StorageSidecarError, match="qlog"):
        _collect_fixture_run(root, plan_hash)


def test_qlog_diagnostic_reason_chunks_are_outside_payload_material_contract(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    source = next((root / "sources").glob("*.bin")).read_bytes()
    attempt_dir = next(root.glob("attempts/*/attempt-0000"))
    qlog_path = attempt_dir / "client.qlog.json"
    qlog = json.loads(qlog_path.read_text(encoding="utf-8"))
    encoded = base64.b64encode(source).decode("ascii")
    events = qlog["traces"][0]["events"]
    for index, start in enumerate(range(0, len(encoded), 1024), start=1):
        events.append(
            {
                "data": {
                    "frames": [
                        {
                            "error_code": 0,
                            "error_space": "application",
                            "frame_type": "connection_close",
                            "raw_error_code": 0,
                            "reason": encoded[start : start + 1024],
                        }
                    ],
                    "header": {
                        "dcid": "",
                        "packet_number": index,
                        "packet_type": "1RTT",
                        "scid": "",
                    },
                    "raw": {"length": 1},
                },
                "name": "transport:packet_sent",
                "time": float(index + 1),
            }
        )
    _write_qlog(qlog_path, qlog)
    _refresh_attempt_manifest_file(root, "client.qlog.json")

    artifacts = _collect_fixture_run(root, plan_hash)
    assert artifacts["payload_material_cleanup"] == {
        "contract_id": sidecar.PAYLOAD_MATERIAL_CONTRACT_ID,
        "verified": True,
        "verified_attempt_count": 1,
        "remaining_destination_payload_material_count": 0,
        "covert_channel_free_claimed": False,
    }


def test_payload_material_contract_and_cli_help_are_explicitly_narrow() -> None:
    contract = sidecar._payload_material_contract()
    assert contract["covert_channel_free_claimed"] is False
    assert contract["limitations"] == list(sidecar.PAYLOAD_MATERIAL_LIMITATIONS)
    assert "raw qlog" in str(contract["retained_diagnostics_policy"])
    help_text = sidecar.build_parser().format_help()
    assert "destination payload-material cleanup" in help_text
    assert "not covert-channel freedom" in help_text


@pytest.mark.parametrize(
    "relative",
    [
        "netem_commands.json",
        "pre_telemetry.json",
        "transitions.jsonl",
        "block_checkpoints/block-00000000.json",
        "client.qlog.json",
    ],
)
def test_run_artifact_closure_semantically_consumes_every_auxiliary_class(
    tmp_path: Path, relative: str
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    attempt_dir = next(root.glob("attempts/*/attempt-0000"))
    path = attempt_dir / relative
    if relative == "netem_commands.json":
        value = json.loads(path.read_text(encoding="utf-8"))
        value[0]["commands"][0] += " fabricated"
        _write_json(path, value)
    elif relative == "pre_telemetry.json":
        value = json.loads(path.read_text(encoding="utf-8"))
        value["fabricated"] = True
        _write_json(path, value)
    elif relative == "transitions.jsonl":
        value = json.loads(path.read_text(encoding="utf-8"))
        value["reward"] = -999.0
        path.write_text(
            json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    elif relative.startswith("block_checkpoints/"):
        value = json.loads(path.read_text(encoding="utf-8"))
        value["fabricated"] = True
        _write_json(path, value)
    else:
        _write_json(path, {"events": []})
    _refresh_attempt_manifest_file(root, relative)
    with pytest.raises(sidecar.StorageSidecarError):
        _collect_fixture_run(root, plan_hash)


def test_run_artifact_closure_rejects_extra_empty_directory(tmp_path: Path) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    (root / "empty-unregistered").mkdir()
    with pytest.raises(sidecar.StorageSidecarError, match="extra_dirs"):
        _collect_fixture_run(root, plan_hash)


@pytest.mark.skipif(os.name == "nt", reason="POSIX FIFO semantics")
def test_run_artifact_snapshot_rejects_fifo(tmp_path: Path) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    os.mkfifo(root / "artifact.fifo")
    with pytest.raises(sidecar.StorageSidecarError, match="special file"):
        _collect_fixture_run(root, plan_hash)


def test_run_artifact_snapshot_rejects_replaced_root_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    original_snapshot = sidecar._snapshot_run_tree
    calls = 0

    def replace_after_first(path: Path) -> dict[str, object]:
        nonlocal calls
        snapshot = original_snapshot(path)
        calls += 1
        if calls == 1:
            displaced = root.with_name("run-displaced")
            root.rename(displaced)
            shutil.copytree(displaced, root)
        return snapshot

    monkeypatch.setattr(sidecar, "_snapshot_run_tree", replace_after_first)
    with pytest.raises(
        sidecar.StorageSidecarError, match="tree snapshot|changed between"
    ):
        _collect_fixture_run(root, plan_hash)


def test_run_artifact_snapshot_rejects_file_swap_before_final_recheck(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    original_snapshot = sidecar._snapshot_run_tree
    calls = 0

    def mutate_after_first(path: Path) -> dict[str, object]:
        nonlocal calls
        snapshot = original_snapshot(path)
        calls += 1
        if calls == 1:
            (root / ".runner.lock").write_text("swapped\n", encoding="utf-8")
        return snapshot

    monkeypatch.setattr(sidecar, "_snapshot_run_tree", mutate_after_first)
    with pytest.raises(sidecar.StorageSidecarError, match="changed between"):
        _collect_fixture_run(root, plan_hash)


def test_run_tree_snapshot_streams_without_retaining_file_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "large-tree"
    root.mkdir()
    large = root / "large.bin"
    with large.open("wb") as stream:
        stream.truncate(64 * 1024**2)
    real_read = sidecar.os.read
    maximum_requested = 0

    def bounded_read(descriptor: int, count: int) -> bytes:
        nonlocal maximum_requested
        assert 0 < count <= sidecar.STREAM_CHUNK_BYTES
        maximum_requested = max(maximum_requested, count)
        return real_read(descriptor, count)

    monkeypatch.setattr(sidecar.os, "read", bounded_read)
    tracemalloc.start()
    try:
        snapshot = sidecar._snapshot_run_tree(root)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert maximum_requested == sidecar.STREAM_CHUNK_BYTES
    assert peak < 12 * 1024**2
    assert snapshot["files"]["large.bin"]["bytes"] == 64 * 1024**2
    assert all("raw" not in entry for entry in snapshot["files"].values())


def test_qlog_semantic_validation_streams_events_with_bounded_memory(
    tmp_path: Path,
) -> None:
    root = tmp_path / "qlog-tree"
    root.mkdir()
    qlog = root / "client.qlog.json"
    event = {
        "data": {"chosen_version": 1, "client_versions": [1]},
        "name": "transport:version_information",
        "time": 1.0,
    }
    canonical = (json.dumps(event, indent=2, sort_keys=True) + "\n").splitlines(
        keepends=True
    )
    indented = "".join("        " + line for line in canonical)
    repeated = indented[:-2] + "},\n"
    with qlog.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(
            "{\n"
            '  "qlog_format": "JSON",\n'
            '  "qlog_version": "0.3",\n'
            '  "traces": [\n'
            "    {\n"
            '      "common_fields": {\n'
            '        "ODCID": "0123456789abcdef"\n'
            "      },\n"
            '      "events": [\n'
        )
        for _ in range(24_999):
            stream.write(repeated)
        stream.write(indented)
        stream.write(
            "      ],\n"
            '      "vantage_point": {\n'
            '        "name": "aioquic",\n'
            '        "type": "client"\n'
            "      }\n"
            "    }\n"
            "  ]\n"
            "}\n"
        )
    snapshot = sidecar._snapshot_run_tree(root)
    assert snapshot["files"]["client.qlog.json"]["bytes"] > 5 * 1024**2

    tracemalloc.start()
    try:
        sidecar._validate_qlog_stream(
            snapshot,
            relative="client.qlog.json",
            task_key=FIXTURE_TASK_KEY,
        )
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 12 * 1024**2


def test_run_artifact_closure_rejects_resigned_source_scenario_set(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sources"] = {
        "scenario-2": manifest["sources"][FIXTURE_SCENARIO_ID]
    }
    _write_json(manifest_path, manifest)
    with pytest.raises(sidecar.StorageSidecarError, match="scenario set differs"):
        sidecar._collect_run_artifacts(
            root,
            expected_plan_hash=plan_hash,
            expected_selected=1,
            expected_qlogs=1,
            expected_task_keys=[FIXTURE_TASK_KEY],
            expected_qlog_task_keys=[FIXTURE_TASK_KEY],
        )


def test_run_artifact_closure_rejects_extra_registered_source_file(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    extra = root / "sources" / "extra.bin"
    extra.write_bytes(b"registered but not selected")
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["sources/extra.bin"] = {
        "bytes": extra.stat().st_size,
        "sha256": sidecar.sha256_file(extra),
    }
    _write_json(manifest_path, manifest)
    with pytest.raises(sidecar.StorageSidecarError, match="cannot shadow"):
        sidecar._collect_run_artifacts(
            root,
            expected_plan_hash=plan_hash,
            expected_selected=1,
            expected_qlogs=1,
            expected_task_keys=[FIXTURE_TASK_KEY],
            expected_qlog_task_keys=[FIXTURE_TASK_KEY],
        )


def test_run_artifact_closure_rejects_resigned_cleanup_residue(
    tmp_path: Path,
) -> None:
    root, plan_hash = _build_run_root(tmp_path)
    cleanup_path = root / "netem_cleanup.json"
    cleanup = json.loads(cleanup_path.read_text(encoding="utf-8"))
    cleanup["remaining_owned_namespaces"] = ["ns0"]
    _write_json(cleanup_path, cleanup)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files"]["netem_cleanup.json"] = {
        "bytes": cleanup_path.stat().st_size,
        "sha256": sidecar.sha256_file(cleanup_path),
    }
    _write_json(manifest_path, manifest)
    with pytest.raises(sidecar.StorageSidecarError, match="residue semantics"):
        sidecar._collect_run_artifacts(
            root,
            expected_plan_hash=plan_hash,
            expected_selected=1,
            expected_qlogs=1,
            expected_task_keys=[FIXTURE_TASK_KEY],
            expected_qlog_task_keys=[FIXTURE_TASK_KEY],
        )


def test_mount_option_policy_rejects_any_extra_or_missing_option() -> None:
    exact = sorted(sidecar.REQUIRED_MOUNT_OPTIONS)
    assert sidecar._mount_options_match(exact)
    assert not sidecar._mount_options_match([*exact, "discard=async"])
    assert not sidecar._mount_options_match(
        [value for value in exact if value != "noatime"]
    )


def test_resigned_snapshot_cannot_hide_extra_mount_option(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sidecar, "_validate_command_record", lambda *_args, **_kwargs: None)
    snapshot = _sealed_storage_snapshot()
    sidecar._validate_snapshot_record(snapshot, label="fixture")
    mount = snapshot["mount"]
    assert isinstance(mount, dict)
    mount["options_exact"] = sorted(
        [*sidecar.REQUIRED_MOUNT_OPTIONS, "discard=async"]
    )
    snapshot.pop("snapshot_hash")
    sidecar._domain_seal(
        snapshot, field="snapshot_hash", domain=sidecar.SNAPSHOT_HASH_DOMAIN
    )
    with pytest.raises(sidecar.StorageSidecarError, match="cross-binding"):
        sidecar._validate_snapshot_record(snapshot, label="fixture")


def test_storage_identity_requires_windows_btrfs_mount_and_loop_stability() -> None:
    before = _storage_identity()
    assert sidecar._storage_identity_equal(before, copy.deepcopy(before))
    for path, field, changed in (
        (("windows_host", "backing"), "file_id_hex", "ffffffffffffffff"),
        (("btrfs",), "device_uuid", "00000000-0000-0000-0000-000000000000"),
        (("mount",), "source", "/dev/loop1"),
        (("loop",), "size_bytes", 1),
    ):
        after = copy.deepcopy(before)
        target: dict[str, object] = after
        for component in path:
            target = target[component]  # type: ignore[assignment]
        target[field] = changed
        assert not sidecar._storage_identity_equal(before, after)


def test_gate_validation_rejects_boolean_like_or_inconsistent_records() -> None:
    sidecar._validate_gate_record(
        {"status": "PASS", "reasons": [], "checks": {"one": True}},
        label="preflight",
    )
    with pytest.raises(sidecar.StorageSidecarError):
        sidecar._validate_gate_record(
            {"status": "PASS", "reasons": [], "checks": {"one": 1}},
            label="preflight",
        )
    with pytest.raises(sidecar.StorageSidecarError):
        sidecar._validate_gate_record(
            {"status": "PASS", "reasons": [], "checks": {"one": False}},
            label="preflight",
        )


def test_powershell_probe_is_fixed_file_and_avoids_expression_evaluation() -> None:
    source = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "probe_windows_sparse_file.ps1"
    ).read_text(encoding="utf-8")
    assert "GetCompressedFileSizeW" not in source
    assert "Get-Item" not in source
    assert "GetFileInformationByHandleEx" in source
    assert "GetFinalPathNameByHandleW" in source
    assert "FILE_SHARE_DELETE" not in source
    assert "public byte DeletePending" in source
    assert "public byte Directory" in source
    assert source.count("Get-HandleSnapshot $handle") == 2
    assert "Assert-SameHandleSnapshot $information $finalInformation" in source
    assert "FILE_SHARE_READ -bor [SacfStorageNative]::FILE_SHARE_WRITE" in source
    assert "GetDiskFreeSpaceExW" in source
    assert "GetFileInformationByHandle" in source
    assert "Invoke-Expression" not in source


@pytest.mark.skipif(os.name != "nt", reason="Windows handle-information ABI")
def test_windows_probe_single_handle_abi_and_generation_check(tmp_path: Path) -> None:
    backing = tmp_path / "ordinary-probe-file.bin"
    backing.write_bytes(b"x" * 8192)
    drive_root = f"{backing.drive}\\"
    script = Path(__file__).resolve().parents[2] / "scripts" / "probe_windows_sparse_file.ps1"
    result = subprocess.run(
        [
            r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-BackingPath",
            str(backing),
            "-DriveRoot",
            drive_root,
        ],
        check=True,
        capture_output=True,
        text=True,
        shell=False,
        timeout=60,
    )
    payload = json.loads(result.stdout)
    assert payload["backing"]["logical_bytes"] == 8192
    assert payload["backing"]["final_path"].lower() == str(backing).lower()
    assert payload["backing"]["reparse_point"] is False
    assert payload["backing"]["allocated_bytes"] >= 8192


@pytest.mark.skipif(
    os.name != "nt" or not os.environ.get("SACF_STORAGE_SIDECAR_LIVE_BACKING_WINDOWS"),
    reason="opt-in read-only Windows sparse-file probe",
)
def test_live_windows_sparse_file_probe_is_read_only_and_parseable() -> None:
    backing = os.environ["SACF_STORAGE_SIDECAR_LIVE_BACKING_WINDOWS"]
    match = __import__("re").match(r"^([A-Za-z]:\\)", backing)
    assert match is not None
    script = Path(__file__).resolve().parents[2] / "scripts" / "probe_windows_sparse_file.ps1"
    result = subprocess.run(
        [
            r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
            "-NoLogo",
            "-NoProfile",
            "-NonInteractive",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(script),
            "-BackingPath",
            backing,
            "-DriveRoot",
            match.group(1),
        ],
        check=True,
        capture_output=True,
        text=True,
        shell=False,
        timeout=120,
    )
    payload = json.loads(result.stdout)
    sidecar._validate_windows_probe_payload(payload, expected_path=backing)
    assert payload["backing"]["sparse"] is True


@pytest.mark.skipif(
    sys.platform != "linux" or not os.environ.get("SACF_STORAGE_SIDECAR_LIVE_WSL"),
    reason="opt-in read-only WSL loop/Btrfs/Windows cross-probe",
)
def test_live_historical_runner_environment_validates_in_new_wsl_shell() -> None:
    repository = Path(__file__).resolve().parents[2]
    wsl_executable = Path("/mnt/c/Windows/System32/wsl.exe")
    distro = os.environ.get("WSL_DISTRO_NAME")
    assert wsl_executable.is_file()
    assert isinstance(distro, str) and distro
    recorded = sidecar._runner_environment(require_tc=True)
    encoded = base64.b64encode(
        json.dumps(recorded, sort_keys=True).encode("utf-8")
    ).decode("ascii")
    child_code = (
        "import base64,json,os,sys;"
        "from scripts import run_with_storage_sidecar as sidecar;"
        "value=json.loads(base64.b64decode(sys.argv[1],validate=True));"
        "sidecar._validate_runner_environment_record("
        "value,require_tc=True,require_live=False);"
        "print(os.environ['WSL_INTEROP'])"
    )
    launch_environment = {
        **sidecar.FIXED_PROBE_ENVIRONMENT,
        "WSL_INTEROP": os.environ["WSL_INTEROP"],
    }
    result = subprocess.run(
        [
            str(wsl_executable),
            "--distribution",
            distro,
            "--cd",
            repository.as_posix(),
            "--exec",
            sys.executable,
            "-c",
            child_code,
            encoded,
        ],
        cwd=repository,
        env=launch_environment,
        check=True,
        capture_output=True,
        text=False,
        shell=False,
        timeout=60,
    )
    child_interop = result.stdout.decode("utf-8", errors="strict").strip()
    assert re.fullmatch(r"/run/WSL/[A-Za-z0-9_.-]+", child_interop)
    assert child_interop != recorded["WSL_INTEROP"]


@pytest.mark.skipif(
    sys.platform != "linux" or not os.environ.get("SACF_STORAGE_SIDECAR_LIVE_WSL"),
    reason="opt-in read-only WSL loop/Btrfs/Windows cross-probe",
)
def test_live_wsl_storage_snapshot_cross_binds_all_layers() -> None:
    args = SimpleNamespace(
        repository=Path(__file__).resolve().parents[2],
        mountpoint=Path(os.environ["SACF_STORAGE_SIDECAR_LIVE_MOUNTPOINT"]),
        backing_wsl=Path(os.environ["SACF_STORAGE_SIDECAR_LIVE_BACKING_WSL"]),
        backing_windows=os.environ["SACF_STORAGE_SIDECAR_LIVE_BACKING_WINDOWS"],
        loop_device=Path(os.environ["SACF_STORAGE_SIDECAR_LIVE_LOOP"]),
        expected_fs_uuid=os.environ["SACF_STORAGE_SIDECAR_LIVE_UUID"],
        expected_fs_label=os.environ["SACF_STORAGE_SIDECAR_LIVE_LABEL"],
    )
    snapshot = sidecar._capture_storage_snapshot(args)
    sidecar._validate_snapshot_record(
        snapshot,
        label="live fixture",
        expected_repository=args.repository,
        expected_mountpoint=args.mountpoint,
        expected_backing_wsl=args.backing_wsl,
        expected_backing_windows=args.backing_windows,
        expected_loop_device=args.loop_device,
        expected_fs_uuid=args.expected_fs_uuid,
        expected_fs_label=args.expected_fs_label,
    )
    assert snapshot["discard"] == {
        "granularity_bytes": 0,
        "max_bytes": 0,
        "supported": False,
        "reclamation_assumed": False,
    }
    assert snapshot["mount"]["target"] == str(args.mountpoint)
    assert all(value == 0 for value in snapshot["device_errors"].values())


@pytest.mark.skipif(
    sys.platform != "linux"
    or not os.environ.get("SACF_STORAGE_SIDECAR_LIVE_RUN_ROOT")
    or not os.environ.get("SACF_STORAGE_SIDECAR_LIVE_RUN_TASK_KEYS")
    or not os.environ.get("SACF_STORAGE_SIDECAR_LIVE_RUN_QLOG_TASK_KEYS"),
    reason="opt-in read-only completed-run closure verification",
)
def test_live_completed_run_manifest_qlog_source_closure() -> None:
    artifacts = sidecar._collect_run_artifacts(
        Path(os.environ["SACF_STORAGE_SIDECAR_LIVE_RUN_ROOT"]),
        expected_plan_hash=os.environ["SACF_STORAGE_SIDECAR_LIVE_RUN_PLAN_HASH"],
        expected_selected=int(os.environ["SACF_STORAGE_SIDECAR_LIVE_RUN_SELECTED"]),
        expected_qlogs=int(os.environ["SACF_STORAGE_SIDECAR_LIVE_RUN_QLOGS"]),
        expected_task_keys=os.environ[
            "SACF_STORAGE_SIDECAR_LIVE_RUN_TASK_KEYS"
        ].split(","),
        expected_qlog_task_keys=os.environ[
            "SACF_STORAGE_SIDECAR_LIVE_RUN_QLOG_TASK_KEYS"
        ].split(","),
        diagnostic_allow_legacy_environment_v1=(
            os.environ.get(
                "SACF_STORAGE_SIDECAR_LIVE_RUN_LEGACY_ENVIRONMENT_V1_DIAGNOSTIC"
            )
            == "1"
        ),
    )
    assert artifacts["per_transfer"]["failed_count"] == 0
    assert artifacts["qlogs"]["count"] == int(
        os.environ["SACF_STORAGE_SIDECAR_LIVE_RUN_QLOGS"]
    )
    assert artifacts["sources"]["count"] > 0
