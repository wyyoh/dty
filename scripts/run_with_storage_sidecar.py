#!/usr/bin/env python3
"""Run a formal Linux netem matrix inside a fail-closed storage envelope.

The runner's exact argument vector is executed without a shell.  Before that
child is started, this wrapper freezes the Git/plan/invocation bindings and the
complete Windows sparse-file -> loop -> Btrfs mount identity in an external
sidecar directory.  A second, chained record is published after execution and
binds the exact run closure, QUIC qlogs, generated sources, capacity floor, and
post-run storage state.

The sidecar intentionally lives outside both the experiment root and the
Btrfs evidence mount.  It therefore cannot become a recursive member of the
run manifest that it verifies.

``received_payload_retained=false`` has a deliberately narrow meaning here:
the verified ``received.bin`` destination and producer partial/temp payload
material were deleted after source/destination SHA-256 equality.  Raw qlog and
required diagnostic logs are retained and verified; this is not a claim that
their valid diagnostic fields are free of covert encodings.
"""

from __future__ import annotations

import argparse
import base64
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import threading
import time
from typing import Callable, Iterator, Mapping, Sequence

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sacf_rl.common.hashing import sha256_file
from sacf_rl.experiments.matrix_artifacts import (
    WSL_APPLICATION_PROVENANCE_SCHEMA_VERSION,
    WSL_APPLICATION_PROVENANCE_SOURCE,
    WSL_ENVIRONMENT_BINDING_DOMAIN,
    environment_binding,
    environment_metadata,
)
from sacf_rl.experiments.matrix_plan import (
    PLAN_HASH_DOMAIN,
    domain_hash,
    select_plan_tasks,
)


SCHEMA_VERSION = 1
PRE_HASH_DOMAIN = "sacf-wsl2-btrfs-storage-preflight-v1"
POST_HASH_DOMAIN = "sacf-wsl2-btrfs-storage-postflight-v1"
SNAPSHOT_HASH_DOMAIN = "sacf-wsl2-btrfs-storage-snapshot-v1"
ARTIFACT_SET_HASH_DOMAIN = "sacf-wsl2-btrfs-storage-artifact-set-v1"
ARGV_HASH_DOMAIN = "sacf-wsl2-btrfs-runner-argv-v1"
SOURCE_SET_HASH_DOMAIN = "sacf-wsl2-btrfs-sidecar-source-set-v1"
TREE_HASH_DOMAIN = "sacf-wsl2-btrfs-run-tree-v1"
DEFAULT_HOST_FREE_FLOOR_BYTES = 30 * 1024**3
DEFAULT_MONITOR_INTERVAL_SECONDS = 30.0
MONITOR_SCHEDULING_SLACK_SECONDS = 1.0
EXPECTED_CAPACITY_BASIS = "no_discard_cumulative_receiver"
EXPECTED_REWARD_SCHEMA_HASH = (
    "ddeee3a04ce7331f19fba7ad0e5f34def3cd58f1eedbc95b1fc302d53c083382"
)
NETEM_CONDITION_TO_BLOCK_FIELD = {
    "bandwidth_mbps": "bandwidth_setting_mbps",
    "delay_ms": "delay_setting_ms",
    "duplicate_rate": "duplicate_setting",
    "jitter_ms": "jitter_setting_ms",
    "loss_rate": "loss_setting",
    "reorder_rate": "reorder_setting",
}
OUTER_LAUNCHER_CLAIM_BOUNDARY = (
    "Linux child runner argv exact; outer wrapper/Windows launcher argv not claimed"
)
POWERSHELL_PATH = Path(
    "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
)
FIXED_LINUX_TOOLS = {
    "git": Path("/usr/bin/git"),
    "wslpath": Path("/usr/bin/wslpath"),
    "findmnt": Path("/usr/bin/findmnt"),
    "losetup": Path("/usr/sbin/losetup"),
    "lsblk": Path("/usr/bin/lsblk"),
    "blkid": Path("/usr/sbin/blkid"),
    "btrfs": Path("/usr/bin/btrfs"),
    "cat": Path("/usr/bin/cat"),
}
FIXED_GIT_ENVIRONMENT = {
    "GIT_CONFIG_GLOBAL": "/dev/null",
    "GIT_CONFIG_NOSYSTEM": "1",
    "GIT_OPTIONAL_LOCKS": "0",
    "GIT_TERMINAL_PROMPT": "0",
    "LANG": "C",
    "LC_ALL": "C",
}
FIXED_PROBE_ENVIRONMENT = {
    "LANG": "C",
    "LC_ALL": "C",
    "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
}
FIXED_RUNNER_ENVIRONMENT = {
    "LANG": "C.UTF-8",
    "LC_ALL": "C.UTF-8",
    "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
}
SOURCE_RELATIVE_PATHS = (
    "scripts/run_with_storage_sidecar.py",
    "scripts/probe_windows_sparse_file.ps1",
    "sacf_rl/common/hashing.py",
    "sacf_rl/experiments/matrix_artifacts.py",
    "sacf_rl/experiments/matrix_plan.py",
    "sacf_rl/experiments/linux_netem_runner.py",
)
REQUIRED_MOUNT_OPTIONS = frozenset(
    {
        "rw",
        "noatime",
        "compress-force=zstd:3",
        "ssd",
        "space_cache=v2",
        "subvolid=5",
        "subvol=/",
    }
)
DEVICE_ERROR_NAMES = (
    "write_io_errs",
    "read_io_errs",
    "flush_io_errs",
    "corruption_errs",
    "generation_errs",
)
FUNCTIONAL_ENVIRONMENT_NAMES = (
    "SACF_TC_BINARY",
    "PYTHONHASHSEED",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "CUDA_VISIBLE_DEVICES",
)
MONITOR_LIMITATIONS = (
    "uncatchable_synchronous_fatal_or_unhandled_async_signal_can_prevent_postflight_and_leave_cgroup",
    "sampling_cannot_observe_between_interval_minima",
    "sample_gap_rejected_above_requested_interval_plus_one_second",
    "trusted_runner_must_not_move_processes_outside_its_dedicated_cgroup",
    "trusted_privileged_host_must_not_mutate_mount_or_output_path_during_launch_or_run",
)
PAYLOAD_MATERIAL_CONTRACT_ID = "sacf-received-payload-material-cleanup-v1"
PAYLOAD_MATERIAL_LIMITATIONS = (
    "received_payload_retained_false_is_limited_to_destination_payload_material_cleanup",
    "retained_qlog_and_diagnostic_logs_are_not_claimed_covert_channel_free",
)
WSL_APPLICATION_PROVENANCE_FIELDS = frozenset(
    {
        "schema_version",
        "source",
        "executable_path",
        "executable_bytes",
        "executable_sha256",
        "argv",
        "returncode",
        "stdout_encoding",
        "stdout_raw_base64",
        "stderr_raw_base64",
        "stdout_sha256",
        "stderr_sha256",
        "stdout_lines",
        "stderr_lines",
        "parsed_version",
    }
)
WSL_ENVIRONMENT_FIELDS = frozenset(
    {
        "created_utc",
        "platform_class",
        "network_execution",
        "measurement_class",
        "is_wsl2",
        "wsl_application_version",
        "wsl_version_output",
        "system",
        "kernel_release",
        "kernel_version",
        "proc_version",
        "python",
        "python_executable",
        "os_release",
        "ubuntu_version",
        "cpu",
        "logical_cpu_count",
        "physical_cpu_count",
        "memory_total_bytes",
        "memory_available_bytes",
        "swap_total_bytes",
        "swap_used_bytes",
        "load_average_1_5_15",
        "packages",
        "environment_schema_version",
        "environment_binding_domain",
        "wsl_application_provenance",
        "environment_binding_hash",
    }
)
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_UUID = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
)
_ATTEMPT_PATH = re.compile(r"^attempts/([0-9a-f]{64})/attempt-([0-9]{4})/attempt\.json$")
_QLOG_PATH = re.compile(
    r"^attempts/([0-9a-f]{64})/attempt-0000/client\.qlog\.json$"
)
ATTEMPT_FIXED_CHILDREN = frozenset(
    {
        "attempt.json",
        "client.json",
        "client.stdout.log",
        "netem_commands.json",
        "netem_schedule.json",
        "pre_telemetry.json",
        "received_cleanup.json",
        "scenario.json",
        "server.json",
        "server.log",
        "transitions.jsonl",
    }
)
MAX_RUN_JSON_FILE_BYTES = 256 * 1024**2
MAX_RUN_SEMANTIC_JSON_TOTAL_BYTES = 16 * 1024**3
STREAM_CHUNK_BYTES = 1024 * 1024
MAX_QLOG_EVENT_BYTES = 1024 * 1024
ATTEMPT_TASK_FIELDS = frozenset(
    {
        "action_schema_hash", "candidate_evaluation_authorization_hash",
        "comparison_seed", "condition_hash", "config_hash", "data_type",
        "domain_label", "file_size_mib", "git_commit", "global_index",
        "method", "method_order", "method_order_index", "model_binding_hash",
        "network_profile", "project_config_hash", "repetition", "scenario_id",
        "security_policy_hash", "state_schema_hash", "state_stats_hash",
        "task_key", "timeout_s", "transport",
    }
)
TRANSFER_EXACT_FIELDS = frozenset(
    {
        "ablation_invocation_hash", "ablation_invocation_hash_domain",
        "ablation_reference", "ablation_spec_hash", "ablation_variant",
        "action_mask_trace_hash", "action_schema_hash", "attempt_number",
        "attempt_wall_elapsed_s", "authentication_failures", "backend",
        "base_action_mask_hashes", "blocks", "bytes_in_flight",
        "candidate_evaluation_authorization_hash", "candidate_id",
        "candidate_model_hash", "client_security_evidence", "comparison_seed",
        "completed", "completion_rate", "condition_hash",
        "condition_hash_domain", "config_hash", "cpu_percent_peak",
        "cwnd_bytes", "data_type", "destination_sha256", "domain_label",
        "dynamic_claim_eligible", "dynamic_policy_decisions",
        "effective_action_mask_hashes", "elapsed_s", "environment_binding_hash",
        "execution_scope", "fallback_count", "file_size_mib", "git_commit",
        "global_index", "goodput_bps", "goodput_mbps", "guard_registry_events",
        "handshake_s", "hash_failures", "hash_match", "host_cpu_percent_peak",
        "illegal_actions", "key_mode", "measurement_class", "method",
        "method_order", "method_order_index", "model_binding_hash",
        "netem_schedule_hash", "netem_schedule_hash_domain",
        "netem_segment_indices_applied", "netem_segment_indices_expected",
        "netem_segment_indices_observed", "netem_segments_applied",
        "netem_segments_expected", "netem_segments_observed",
        "network_execution", "network_profile", "platform_class",
        "platform_class_required", "policy_inference_p50_ms",
        "policy_inference_p95_ms", "policy_version", "pre_telemetry_path",
        "predictable_test_key", "process_rss_mib_peak",
        "profile_exposure_complete", "project_config_hash", "pto_count",
        "received_payload_retained", "receiver_confirmed_blocks", "repetition",
        "result_class", "retransmissions", "reward_schema_hash", "scenario_id",
        "scenario_path", "security_claim_eligible", "security_evidence_complete",
        "security_policy_hash", "security_violations", "seed",
        "server_security_evidence", "source_cache_path", "source_sha256",
        "state_schema_hash", "state_stats_hash", "status", "switch_count",
        "task_key", "timed_out", "timeout_s", "timing", "transfer_id",
        "transport", "wire_bytes",
    }
)
BLOCK_EXACT_FIELDS = frozenset(
    {
        "ablation_reference", "ablation_spec_hash", "ablation_variant",
        "action_mask", "action_mask_hash", "action_schema_hash",
        "attempt_number", "authentication_failures", "backend",
        "bandwidth_setting_mbps", "base_action_mask_hash", "baseline_action_id",
        "baseline_reference_bps", "block_end_monotonic_ns",
        "block_end_wall_time_ns", "block_id", "block_start_elapsed_s",
        "block_start_monotonic_ns", "block_start_wall_time_ns",
        "bytes_in_flight", "candidate_evaluation_authorization_hash",
        "candidate_id", "comparison_seed", "compressed_bytes", "compression_id",
        "compression_ms", "condition_hash", "condition_hash_domain", "config_hash",
        "crypto_ms", "crypto_profile", "cwnd_bytes", "data_type",
        "delay_setting_ms", "delivery_rate_bps", "domain_label",
        "duplicate_setting", "duration_s", "effective_action_mask_hash",
        "elapsed_s", "environment_binding_hash", "executed_action_id",
        "execution_scope", "fallback_reasons", "fallback_used", "file_size_mib",
        "fragment_size", "git_commit", "global_index", "goodput_bps",
        "granularity", "hash_failures", "host_cpu_percent", "illegal_actions",
        "inference_ms", "jitter_setting_ms", "learning_state_app_feedback_delay_ms",
        "learning_state_cpu_percent", "learning_state_exclusions",
        "learning_state_memory_mib", "legal_action_count", "loss_rate",
        "loss_setting", "measurement_class", "method", "method_order",
        "method_order_index", "min_rtt_ms", "model_binding_hash",
        "netem_conditions", "netem_schedule_hash", "netem_schedule_hash_domain",
        "netem_segment", "netem_segment_overlap", "network_execution",
        "network_profile", "next_action_mask", "next_observation_hash",
        "observation_hash", "ood_score", "plain_bytes", "platform_class",
        "platform_class_required", "policy_inference_ms", "process_rss_mib",
        "project_config_hash", "proposed_action_id", "pto_count",
        "receipt_accepted", "receipt_block_id", "receipt_block_sha256",
        "receipt_config_version", "receipt_file_id", "receipt_plain_bytes",
        "receipt_processing_ns", "receipt_reason", "receipt_version",
        "receiver_confirmed_block_duration_s", "receiver_processing_s",
        "reorder_setting", "repetition", "result_class", "retransmissions",
        "reward", "reward_action_id", "reward_components", "reward_schema_hash",
        "rttvar_ms", "scenario_id", "scenario_path", "security_policy_hash",
        "security_violations", "seed", "source_cache_path", "srtt_ms",
        "state_schema_hash", "state_stats_hash", "task_key", "timeout_count",
        "timeout_s", "transfer_id", "transport", "transport_metrics", "wire_bytes",
    }
)
ROOT_MANIFEST_EXACT_FIELDS = frozenset(
    {
        "attempt_count", "attempt_index", "attempts", "completed_transfer_count",
        "created_utc", "effective_task_count", "effective_transfer_count",
        "environment_binding_domain", "environment_binding_hash",
        "environment_schema_version", "execution_scope", "failed_attempt_count",
        "files", "latest_attempt", "measurement_class", "network_execution",
        "plan_hash", "planned_analysis_only", "planned_deployable_transfers",
        "planning_only", "platform_class", "platform_class_required",
        "project_config_hash", "result_class", "schema_version",
        "security_policy_hash", "selected_analysis_only",
        "selected_deployable_transfers", "skipped_task_count", "sources",
        "timeout_s", "updated_utc",
    }
)
ROOT_MANIFEST_ENVIRONMENT_FIELDS = frozenset(
    {"environment_schema_version", "environment_binding_domain"}
)


class StorageSidecarError(RuntimeError):
    """The storage envelope cannot be trusted or safely executed."""


class _ExternalTermination(BaseException):
    def __init__(self, signum: int) -> None:
        super().__init__(f"wrapper received signal {signum}")
        self.signum = int(signum)


class _DurablePublicationInterrupted(_ExternalTermination):
    """A handled signal delivered after an exclusive publish became durable."""


class _MonitoredInterruption(BaseException):
    def __init__(
        self,
        cause: BaseException,
        *,
        returncode: int,
        termination_signal: int | None,
        monitor: Mapping[str, object],
    ) -> None:
        super().__init__(str(cause))
        self.cause = cause
        self.returncode = int(returncode)
        self.termination_signal = termination_signal
        self.monitor = dict(monitor)


class _ContainmentUnproven(BaseException):
    """A launched runner may still have live writers; postflight is forbidden."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _strict_int(value: object, *, label: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise StorageSidecarError(f"{label} must be an integer >= {minimum}")
    return value


def _require_exact_keys(
    value: Mapping[str, object], expected: set[str], *, label: str
) -> None:
    actual = set(value)
    if actual != expected:
        raise StorageSidecarError(
            f"{label} fields differ: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}"
        )


def _payload_material_contract() -> dict[str, object]:
    """Return the exact, deliberately narrow received-payload cleanup contract."""

    return {
        "schema_version": 1,
        "contract_id": PAYLOAD_MATERIAL_CONTRACT_ID,
        "received_payload_retained_false_means": (
            "received.bin and producer destination partial/temp payload material are "
            "absent after source/destination SHA-256 equality"
        ),
        "direct_payload_material_policy": (
            "exact producer child closure and semantic projections reject direct "
            "complete/split payload file copies and schema fields that explicitly "
            "carry application payload bytes"
        ),
        "retained_diagnostics_policy": (
            "raw qlog and required diagnostic logs remain retained, fully hashed, "
            "owned, and schema/semantic validated"
        ),
        "covert_channel_free_claimed": False,
        "limitations": list(PAYLOAD_MATERIAL_LIMITATIONS),
    }


def _validate_payload_material_contract(value: object, *, label: str) -> None:
    if value != _payload_material_contract():
        raise StorageSidecarError(f"{label} payload-material contract differs")


def _is_sha256(value: object) -> bool:
    return isinstance(value, str) and _SHA256.fullmatch(value) is not None


def _stat_identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(stat.S_IFMT(value.st_mode)),
        int(value.st_size),
        int(value.st_mtime_ns),
    )


def _stable_read_regular(
    path: Path, *, label: str
) -> tuple[Path, bytes, os.stat_result]:
    lexical = path.absolute()
    try:
        path_before = lexical.lstat()
    except OSError as exc:
        raise StorageSidecarError(f"{label} is unavailable: {path}") from exc
    if stat.S_ISLNK(path_before.st_mode) or not stat.S_ISREG(path_before.st_mode):
        raise StorageSidecarError(f"{label} must be a regular non-symlink file")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    flags |= getattr(os, "O_BINARY", 0)
    try:
        descriptor = os.open(lexical, flags)
    except OSError as exc:
        raise StorageSidecarError(f"{label} cannot be opened safely") from exc
    try:
        descriptor_before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(descriptor_before.st_mode)
            or _stat_identity(path_before) != _stat_identity(descriptor_before)
        ):
            raise StorageSidecarError(f"{label} changed before stable read")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        descriptor_after = os.fstat(descriptor)
        path_after = lexical.lstat()
        if (
            _stat_identity(descriptor_before) != _stat_identity(descriptor_after)
            or _stat_identity(descriptor_after) != _stat_identity(path_after)
        ):
            raise StorageSidecarError(f"{label} changed during stable read")
        raw = b"".join(chunks)
        if len(raw) != descriptor_after.st_size:
            raise StorageSidecarError(f"{label} stable read length differs")
        return lexical.resolve(strict=True), raw, descriptor_after
    except OSError as exc:
        raise StorageSidecarError(f"{label} changed during stable read") from exc
    finally:
        os.close(descriptor)


def _strict_json_bytes(raw: bytes, *, label: str) -> object:
    def reject_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise StorageSidecarError(f"{label} contains duplicate JSON key: {key}")
            result[key] = value
        return result

    def reject_nonfinite(value: str) -> object:
        raise StorageSidecarError(f"{label} contains non-finite JSON value: {value}")

    try:
        return json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=reject_duplicates,
            parse_constant=reject_nonfinite,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise StorageSidecarError(f"{label} is not strict UTF-8 JSON") from exc


def _publish_json_exclusive(
    path: Path,
    payload: object,
    *,
    on_durable: Callable[[], None] | None = None,
) -> None:
    """Durably publish canonical JSON exactly once without replacement."""
    parent = path.parent
    parent.mkdir(parents=True, exist_ok=True)
    if os.name != "nt" and not hasattr(signal, "pthread_sigmask"):
        raise StorageSidecarError(
            "POSIX durable publication requires pthread_sigmask"
        )
    raw = (
        json.dumps(
            payload,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    temporary = parent / (
        f".{path.name}.{os.getpid()}.{threading.get_ident()}."
        f"{time.monotonic_ns()}.tmp"
    )
    blocked_signals = {
        int(getattr(signal, name))
        for name in ("SIGTERM", "SIGHUP", "SIGINT", "SIGQUIT")
        if hasattr(signal, name)
    }
    previous_mask: set[signal.Signals] | None = None
    if os.name != "nt":
        # The temporary name is part of the durable transaction.  Block every
        # handled termination signal before it can be created, not merely
        # around the final link, so interruption cannot strand an unregistered
        # name that makes the exact sidecar-directory closure fail.
        previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, blocked_signals)
    temporary_exists = False
    target_created = False
    durable_success = False
    transaction_error: BaseException | None = None
    cleanup_error: BaseException | None = None
    pending_after_unmask: BaseException | None = None

    def fsync_parent() -> None:
        directory_fd = os.open(
            parent,
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_CLOEXEC", 0),
        )
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    try:
        try:
            flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_CLOEXEC", 0)
            )
            flags |= getattr(os, "O_BINARY", 0)
            descriptor = os.open(temporary, flags, 0o600)
            temporary_exists = True
            try:
                view = memoryview(raw)
                while view:
                    written = os.write(descriptor, view)
                    if written <= 0:
                        raise OSError("short write while publishing sidecar JSON")
                    view = view[written:]
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
            if os.name == "nt":
                import ctypes

                move_file = ctypes.WinDLL("kernel32", use_last_error=True).MoveFileExW
                move_file.argtypes = [
                    ctypes.c_wchar_p,
                    ctypes.c_wchar_p,
                    ctypes.c_uint32,
                ]
                move_file.restype = ctypes.c_int
                if not move_file(str(temporary), str(path), 0x00000008):
                    error = ctypes.get_last_error()
                    if error in {80, 183}:
                        raise FileExistsError(path)
                    raise OSError(
                        error,
                        "MoveFileExW(MOVEFILE_WRITE_THROUGH) failed",
                        path,
                    )
                temporary_exists = False
                durable_success = True
                if on_durable is not None:
                    on_durable()
            else:
                os.link(temporary, path, follow_symlinks=False)
                target_created = True
                fsync_parent()
                temporary.unlink()
                temporary_exists = False
                fsync_parent()
                # This is the sole POSIX durable-success boundary.  A pending
                # handled signal remains blocked until after this assignment.
                durable_success = True
                if on_durable is not None:
                    on_durable()
        except BaseException as exc:
            transaction_error = exc

        if transaction_error is not None:
            cleanup_changed = False
            if target_created:
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                except BaseException as exc:
                    cleanup_error = exc
                else:
                    cleanup_changed = True
                    target_created = False
            if temporary_exists:
                try:
                    temporary.unlink()
                except FileNotFoundError:
                    pass
                except BaseException as exc:
                    if cleanup_error is None:
                        cleanup_error = exc
                else:
                    cleanup_changed = True
                    temporary_exists = False
            if os.name != "nt" and cleanup_changed:
                try:
                    fsync_parent()
                except BaseException as exc:
                    if cleanup_error is None:
                        cleanup_error = exc
    finally:
        if previous_mask is not None:
            # Capture delivery on unmask so it cannot replace a publication or
            # rollback error already observed inside the critical section.
            try:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
            except BaseException as exc:
                pending_after_unmask = exc

    if transaction_error is not None:
        if cleanup_error is not None:
            transaction_error.add_note(
                f"exclusive-publish cleanup also failed: {cleanup_error!r}"
            )
        if pending_after_unmask is not None:
            transaction_error.add_note(
                f"signal/exception delivered after failed publication: "
                f"{pending_after_unmask!r}"
            )
        raise transaction_error
    if cleanup_error is not None:
        if pending_after_unmask is not None:
            cleanup_error.add_note(
                f"signal/exception delivered after failed cleanup: "
                f"{pending_after_unmask!r}"
            )
        raise cleanup_error
    if pending_after_unmask is not None:
        if durable_success and isinstance(pending_after_unmask, _ExternalTermination):
            raise _DurablePublicationInterrupted(
                pending_after_unmask.signum
            ) from pending_after_unmask
        raise pending_after_unmask
    if not durable_success:
        raise StorageSidecarError("exclusive publication ended without durability proof")


def _json_object(path: Path) -> dict[str, object]:
    _resolved, raw, _details = _stable_read_regular(path, label=f"JSON artifact {path}")
    value = _strict_json_bytes(raw, label=f"JSON artifact {path}")
    if not isinstance(value, dict):
        raise StorageSidecarError(f"JSON root is not an object: {path}")
    return value


def _safe_relative_path(value: object, *, label: str) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise StorageSidecarError(f"{label} is not a safe POSIX relative path")
    path = PurePosixPath(value)
    if path.is_absolute() or value != path.as_posix() or ".." in path.parts:
        raise StorageSidecarError(f"{label} is not a safe POSIX relative path")
    return value


def _resolved_regular(path: Path, *, label: str) -> Path:
    resolved, _raw, _details = _stable_read_regular(path, label=label)
    return resolved


def _file_record(path: Path, *, label: str) -> dict[str, object]:
    resolved, raw, details = _stable_read_regular(path, label=label)
    return {
        "absolute_path": resolved.as_posix(),
        "bytes": int(details.st_size),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _relative_file_record(path: Path, *, root: Path) -> dict[str, object]:
    resolved_root = root.resolve(strict=True)
    resolved = _resolved_regular(path, label=f"artifact {path}")
    if not resolved.is_relative_to(resolved_root):
        raise StorageSidecarError(f"artifact escapes its root: {path}")
    return {
        "path": resolved.relative_to(resolved_root).as_posix(),
        "bytes": resolved.stat().st_size,
        "sha256": sha256_file(resolved),
    }


def _source_set(repository: Path) -> dict[str, object]:
    files = {
        relative: _file_record(repository / relative, label=f"sidecar source {relative}")
        for relative in SOURCE_RELATIVE_PATHS
    }
    payload: dict[str, object] = {
        "hash_domain": SOURCE_SET_HASH_DOMAIN,
        "files": files,
    }
    payload["hash"] = domain_hash(SOURCE_SET_HASH_DOMAIN, files)
    return payload


def _source_set_at_commit(repository: Path, commit: str) -> dict[str, object]:
    files: dict[str, object] = {}
    for relative in SOURCE_RELATIVE_PATHS:
        resolved, raw, details = _stable_read_regular(
            repository / relative, label=f"sidecar source {relative}"
        )
        tree_row = _git(
            repository,
            "ls-tree",
            "--full-tree",
            commit,
            "--",
            relative,
        )
        match = re.fullmatch(
            r"(100644|100755) blob ([0-9a-f]{40})\t(.+)", tree_row
        )
        live_blob = hashlib.sha1(
            f"blob {len(raw)}\0".encode("ascii") + raw
        ).hexdigest()
        if (
            match is None
            or match.group(3) != relative
            or match.group(2) != live_blob
        ):
            raise StorageSidecarError(
                f"sidecar source bytes differ from committed HEAD: {relative}"
            )
        files[relative] = {
            "absolute_path": resolved.as_posix(),
            "bytes": int(details.st_size),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    payload: dict[str, object] = {
        "hash_domain": SOURCE_SET_HASH_DOMAIN,
        "files": files,
    }
    payload["hash"] = domain_hash(SOURCE_SET_HASH_DOMAIN, files)
    return payload


def _git(repository: Path, *arguments: str) -> str:
    executable = FIXED_LINUX_TOOLS["git"]
    (
        lexical,
        resolved,
        descriptor,
        before,
        identity,
    ) = _open_bound_executable(str(executable), label="fixed Git executable")
    try:
        result = subprocess.run(
            [str(lexical), "-C", str(repository), *arguments],
            env=dict(FIXED_GIT_ENVIRONMENT),
            executable=f"/proc/self/fd/{descriptor}",
            pass_fds=(descriptor,),
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise StorageSidecarError("Git provenance probe failed") from exc
    finally:
        _finish_bound_executable(
            resolved=resolved,
            descriptor=descriptor,
            record=before,
            identity=identity,
            label="fixed Git executable",
        )
    if result.returncode != 0:
        raise StorageSidecarError(f"Git provenance probe failed: {result.stderr.strip()}")
    return result.stdout.strip()


def _repository_record(repository: Path) -> dict[str, object]:
    root = repository.resolve(strict=True)
    git_before = _file_record(FIXED_LINUX_TOOLS["git"], label="fixed Git executable")
    top_level = Path(_git(root, "rev-parse", "--show-toplevel")).resolve(strict=True)
    if top_level != root:
        raise StorageSidecarError("Git top-level differs from the expected repository")
    status_before = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    commit = _git(root, "rev-parse", "HEAD").lower()
    if _GIT_COMMIT.fullmatch(commit) is None:
        raise StorageSidecarError("repository HEAD is not a full SHA-1 object ID")
    branch = _git(root, "branch", "--show-current")
    source_set = _source_set_at_commit(root, commit)
    status_after = _git(root, "status", "--porcelain=v1", "--untracked-files=all")
    git_after = _file_record(FIXED_LINUX_TOOLS["git"], label="fixed Git executable")
    if (
        status_after != status_before
        or git_after != git_before
        or _source_set(root) != source_set
    ):
        raise StorageSidecarError("repository or fixed Git executable changed during capture")
    return {
        "root": root.as_posix(),
        "commit": commit,
        "branch": branch,
        "dirty": bool(status_after),
        "porcelain": status_after.splitlines(),
        "git_executable": git_after,
        "source_set": source_set,
    }


def _domain_seal(payload: dict[str, object], *, field: str, domain: str) -> None:
    if field in payload:
        raise StorageSidecarError(f"refusing to reseal payload field {field}")
    payload[field] = domain_hash(domain, payload)


def _verify_domain_seal(
    payload: Mapping[str, object], *, field: str, domain: str, label: str
) -> None:
    claimed = payload.get(field)
    unsigned = dict(payload)
    unsigned.pop(field, None)
    if not _is_sha256(claimed) or claimed != domain_hash(domain, unsigned):
        raise StorageSidecarError(f"{label} domain hash mismatch")


def _resolve_executable(name: str) -> Path:
    candidate = Path(name)
    if not candidate.is_absolute():
        raise StorageSidecarError(f"executable path must be fixed and absolute: {name}")
    lexical = candidate.absolute()
    try:
        resolved = lexical.resolve(strict=True)
    except OSError as exc:
        raise StorageSidecarError(f"executable is unavailable: {name}") from exc
    _resolved_regular(resolved, label=f"resolved executable {name}")
    # Preserve argv[0] semantics for multi-call/symlinked tools such as WSL's
    # /usr/bin/wslpath -> /init, while binding the resolved executable bytes.
    return lexical


def _open_bound_executable(
    name: str, *, label: str
) -> tuple[Path, Path, int, dict[str, object], tuple[int, int, int, int, int]]:
    """Open and hash the exact executable inode that the kernel will receive."""
    lexical = _resolve_executable(name)
    resolved = lexical.resolve(strict=True)
    try:
        path_before = resolved.lstat()
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        flags |= getattr(os, "O_BINARY", 0)
        descriptor = os.open(resolved, flags)
    except OSError as exc:
        raise StorageSidecarError(f"{label} cannot be opened by stable descriptor") from exc
    try:
        descriptor_before = os.fstat(descriptor)
        identity = _stat_identity(descriptor_before)
        if (
            not stat.S_ISREG(descriptor_before.st_mode)
            or identity != _stat_identity(path_before)
        ):
            raise StorageSidecarError(f"{label} changed before descriptor binding")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        os.lseek(descriptor, 0, os.SEEK_SET)
        descriptor_after = os.fstat(descriptor)
        path_after = resolved.lstat()
        raw = b"".join(chunks)
        if (
            _stat_identity(descriptor_after) != identity
            or _stat_identity(path_after) != identity
            or len(raw) != descriptor_after.st_size
        ):
            raise StorageSidecarError(f"{label} changed during descriptor binding")
        record = {
            "absolute_path": resolved.as_posix(),
            "bytes": int(descriptor_after.st_size),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        return lexical, resolved, descriptor, record, identity
    except BaseException:
        os.close(descriptor)
        raise


def _finish_bound_executable(
    *,
    resolved: Path,
    descriptor: int,
    record: Mapping[str, object],
    identity: tuple[int, int, int, int, int],
    label: str,
) -> None:
    try:
        if _stat_identity(os.fstat(descriptor)) != identity:
            raise StorageSidecarError(f"{label} descriptor changed during execution")
        if (
            _stat_identity(resolved.lstat()) != identity
            or _file_record(resolved, label=f"{label} after") != dict(record)
        ):
            raise StorageSidecarError(f"{label} path changed during execution")
    finally:
        os.close(descriptor)


def _probe_environment(executable: Path) -> dict[str, str]:
    """Return the complete, sanitized environment used by a storage probe."""
    environment = dict(FIXED_PROBE_ENVIRONMENT)
    if executable == POWERSHELL_PATH:
        interop = os.environ.get("WSL_INTEROP")
        if interop is not None:
            if not re.fullmatch(r"/run/WSL/[A-Za-z0-9_.-]+", interop):
                raise StorageSidecarError("WSL_INTEROP is malformed for PowerShell probe")
            environment["WSL_INTEROP"] = interop
    return environment


def _validate_probe_environment(
    environment: Mapping[str, object], *, executable: Path
) -> None:
    expected = dict(FIXED_PROBE_ENVIRONMENT)
    if executable == POWERSHELL_PATH and "WSL_INTEROP" in environment:
        interop = environment.get("WSL_INTEROP")
        if not isinstance(interop, str) or re.fullmatch(
            r"/run/WSL/[A-Za-z0-9_.-]+", interop
        ) is None:
            raise StorageSidecarError("PowerShell probe WSL_INTEROP is malformed")
        expected["WSL_INTEROP"] = interop
    if dict(environment) != expected:
        raise StorageSidecarError("probe environment differs from sanitized allowlist")


def _runner_environment(*, require_tc: bool) -> dict[str, str]:
    """Build the complete allowlisted environment inherited by the runner."""

    environment = dict(FIXED_RUNNER_ENVIRONMENT)
    raw_home = os.environ.get("HOME") or (
        os.environ.get("USERPROFILE") if os.name == "nt" else None
    )
    if not isinstance(raw_home, str) or not raw_home or "\x00" in raw_home:
        raise StorageSidecarError("formal runner HOME is missing or malformed")
    home = Path(raw_home)
    try:
        home_details = home.lstat()
    except OSError as exc:
        raise StorageSidecarError("formal runner HOME is unavailable") from exc
    if (
        not home.is_absolute()
        or stat.S_ISLNK(home_details.st_mode)
        or not stat.S_ISDIR(home_details.st_mode)
    ):
        raise StorageSidecarError("formal runner HOME must be an absolute real directory")
    environment["HOME"] = home.resolve(strict=True).as_posix()

    if sys.platform == "linux":
        interop = os.environ.get("WSL_INTEROP")
        if not isinstance(interop, str) or re.fullmatch(
            r"/run/WSL/[A-Za-z0-9_.-]+", interop
        ) is None:
            raise StorageSidecarError("formal runner WSL_INTEROP is malformed")
        interop_path = Path(interop)
        try:
            interop_details = interop_path.lstat()
        except OSError as exc:
            raise StorageSidecarError("formal runner WSL_INTEROP is unavailable") from exc
        if not interop_path.is_absolute() or not stat.S_ISSOCK(interop_details.st_mode):
            raise StorageSidecarError(
                "formal runner WSL_INTEROP must be an absolute non-symlink socket"
            )
        environment["WSL_INTEROP"] = interop

    for name in FUNCTIONAL_ENVIRONMENT_NAMES:
        item = os.environ.get(name)
        if item is not None:
            if "\x00" in item:
                raise StorageSidecarError(f"formal runner {name} contains NUL")
            environment[name] = item
    tc_path = environment.get("SACF_TC_BINARY")
    if require_tc and (
        not isinstance(tc_path, str)
        or not tc_path
        or not Path(tc_path).is_absolute()
    ):
        raise StorageSidecarError("formal execution requires absolute SACF_TC_BINARY")
    return dict(sorted(environment.items()))


def _validate_runner_environment_record(
    value: object,
    *,
    require_tc: bool,
    require_live: bool,
) -> dict[str, str]:
    """Validate a recorded sanitized environment without rebinding transients.

    HOME and WSL_INTEROP identify the environment used for the recorded launch.
    A later verifier may run in a different WSL login whose ambient values are
    necessarily different, so historical verification checks their canonical
    syntax only.  The launch path additionally proves that the *recorded*
    directory/socket is live immediately before passing the exact mapping to
    Popen.
    """

    if not isinstance(value, dict) or any(
        not isinstance(key, str)
        or not isinstance(item, str)
        or "\x00" in item
        for key, item in value.items()
    ):
        raise StorageSidecarError("runner environment record is malformed")
    environment = dict(value)
    allowed = set(FIXED_RUNNER_ENVIRONMENT) | {"HOME"} | set(
        FUNCTIONAL_ENVIRONMENT_NAMES
    )
    required = set(FIXED_RUNNER_ENVIRONMENT) | {"HOME"}
    if sys.platform == "linux":
        allowed.add("WSL_INTEROP")
        required.add("WSL_INTEROP")
    if require_tc:
        required.add("SACF_TC_BINARY")
    if not required.issubset(environment) or not set(environment).issubset(allowed):
        raise StorageSidecarError("runner environment differs from sanitized allowlist")
    if any(
        environment.get(name) != expected
        for name, expected in FIXED_RUNNER_ENVIRONMENT.items()
    ):
        raise StorageSidecarError("runner environment fixed values differ")

    home_value = environment["HOME"]
    home = Path(home_value)
    if (
        not home.is_absolute()
        or home.as_posix() != home_value
        or ".." in home.parts
        or "." in home.parts
    ):
        raise StorageSidecarError("runner environment HOME is not canonical absolute")
    if require_live:
        try:
            home_details = home.lstat()
        except OSError as exc:
            raise StorageSidecarError("recorded runner HOME is unavailable") from exc
        if (
            stat.S_ISLNK(home_details.st_mode)
            or not stat.S_ISDIR(home_details.st_mode)
            or home.resolve(strict=True).as_posix() != home_value
        ):
            raise StorageSidecarError("recorded runner HOME is not a real directory")

    if sys.platform == "linux":
        interop_value = environment["WSL_INTEROP"]
        if re.fullmatch(r"/run/WSL/[A-Za-z0-9_.-]+", interop_value) is None:
            raise StorageSidecarError("runner environment WSL_INTEROP is malformed")
        if require_live:
            interop = Path(interop_value)
            try:
                interop_details = interop.lstat()
            except OSError as exc:
                raise StorageSidecarError(
                    "recorded runner WSL_INTEROP is unavailable"
                ) from exc
            if not stat.S_ISSOCK(interop_details.st_mode):
                raise StorageSidecarError(
                    "recorded runner WSL_INTEROP is not a socket"
                )

    tc_value = environment.get("SACF_TC_BINARY")
    if require_tc and (
        not isinstance(tc_value, str)
        or not tc_value
        or not Path(tc_value).is_absolute()
    ):
        raise StorageSidecarError("recorded runner SACF_TC_BINARY is not absolute")
    return dict(sorted(environment.items()))


def _command_record(
    argv: Sequence[str],
    *,
    cwd: Path,
    timeout: float = 60.0,
    environment: Mapping[str, str] | None = None,
) -> dict[str, object]:
    if not argv:
        raise StorageSidecarError("empty probe argv")
    (
        executable,
        resolved_executable,
        executable_fd,
        executable_before,
        executable_identity,
    ) = _open_bound_executable(argv[0], label=f"probe executable {argv[0]}")
    command = [str(executable), *map(str, argv[1:])]
    env = (
        _probe_environment(executable)
        if environment is None
        else dict(environment)
    )
    try:
        result = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            executable=f"/proc/self/fd/{executable_fd}",
            pass_fds=(executable_fd,),
            check=False,
            capture_output=True,
            text=False,
            timeout=timeout,
            shell=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise StorageSidecarError(f"probe could not execute: {command[0]}") from exc
    finally:
        _finish_bound_executable(
            resolved=resolved_executable,
            descriptor=executable_fd,
            record=executable_before,
            identity=executable_identity,
            label=f"probe executable {executable}",
        )
    stdout = bytes(result.stdout)
    stderr = bytes(result.stderr)
    return {
        "executable": executable_before,
        "argv": command,
        "cwd": cwd.resolve().as_posix(),
        "environment": dict(sorted(env.items())),
        "returncode": int(result.returncode),
        "stdout_encoding": "raw_bytes_base64",
        "stdout_raw_base64": base64.b64encode(stdout).decode("ascii"),
        "stdout_sha256": hashlib.sha256(stdout).hexdigest(),
        "stderr_raw_base64": base64.b64encode(stderr).decode("ascii"),
        "stderr_sha256": hashlib.sha256(stderr).hexdigest(),
    }


def _command_stdout(record: Mapping[str, object], *, label: str) -> bytes:
    if record.get("returncode") != 0:
        raise StorageSidecarError(f"{label} returned non-zero status")
    raw = record.get("stdout_raw_base64")
    if not isinstance(raw, str):
        raise StorageSidecarError(f"{label} stdout record is malformed")
    try:
        value = base64.b64decode(raw, validate=True)
    except ValueError as exc:
        raise StorageSidecarError(f"{label} stdout is not canonical base64") from exc
    if hashlib.sha256(value).hexdigest() != record.get("stdout_sha256"):
        raise StorageSidecarError(f"{label} stdout hash mismatch")
    return value


def _decode_utf8_stdout(record: Mapping[str, object], *, label: str) -> str:
    try:
        return _command_stdout(record, label=label).decode("utf-8-sig", errors="strict")
    except UnicodeDecodeError as exc:
        raise StorageSidecarError(f"{label} stdout is not UTF-8") from exc


def _wslpath_windows(path: Path, *, cwd: Path) -> tuple[str, dict[str, object]]:
    record = _command_record(
        [str(FIXED_LINUX_TOOLS["wslpath"]), "-w", str(path)], cwd=cwd
    )
    value = _decode_utf8_stdout(record, label="wslpath").strip()
    if not re.fullmatch(r"[A-Za-z]:\\.+|\\\\[^\\]+\\[^\\]+\\.+", value):
        raise StorageSidecarError("wslpath did not return an absolute Windows path")
    return value, record


def _windows_path_key(value: str) -> str:
    return value.replace("/", "\\").rstrip("\\").casefold()


def _windows_probe(
    *, repository: Path, backing_wsl: Path, backing_windows: str
) -> tuple[dict[str, object], dict[str, object]]:
    script = repository / "scripts" / "probe_windows_sparse_file.ps1"
    script_windows, script_wslpath = _wslpath_windows(script, cwd=repository)
    observed_backing_windows, backing_wslpath = _wslpath_windows(
        backing_wsl, cwd=repository
    )
    if _windows_path_key(observed_backing_windows) != _windows_path_key(backing_windows):
        raise StorageSidecarError("explicit Windows and WSL backing paths are not cross-bound")
    drive_match = re.match(r"^([A-Za-z]:\\)", backing_windows)
    if drive_match is None:
        raise StorageSidecarError("Windows backing path must use a drive-letter root")
    argv = [
        str(POWERSHELL_PATH),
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
        drive_match.group(1),
    ]
    record = _command_record(argv, cwd=repository, timeout=120)
    text = _decode_utf8_stdout(record, label="Windows sparse-file probe").strip()
    payload = _strict_json_bytes(
        text.encode("utf-8"), label="Windows sparse-file probe stdout"
    )
    if not isinstance(payload, dict):
        raise StorageSidecarError("Windows sparse-file probe root is not an object")
    _validate_windows_probe_payload(payload, expected_path=backing_windows)
    return payload, {
        "powershell": record,
        "script_wslpath": script_wslpath,
        "backing_wslpath": backing_wslpath,
    }


def _validate_windows_probe_payload(
    payload: Mapping[str, object], *, expected_path: str
) -> None:
    _require_exact_keys(
        payload,
        {
            "schema_version",
            "recorded_utc",
            "powershell_version",
            "powershell_edition",
            "backing",
            "drive",
        },
        label="Windows sparse-file probe",
    )
    if type(payload.get("schema_version")) is not int or payload.get("schema_version") != 1:
        raise StorageSidecarError("Windows sparse-file probe schema is unsupported")
    backing = payload.get("backing")
    drive = payload.get("drive")
    if not isinstance(backing, dict) or not isinstance(drive, dict):
        raise StorageSidecarError("Windows sparse-file collections are malformed")
    _require_exact_keys(
        backing,
        {
            "requested_path",
            "final_path",
            "volume_root",
            "volume_serial_hex",
            "file_id_hex",
            "attributes_uint32",
            "sparse",
            "reparse_point",
            "logical_bytes",
            "allocated_bytes",
            "creation_time_utc",
            "last_write_time_utc",
        },
        label="Windows sparse-file backing",
    )
    _require_exact_keys(
        drive,
        {
            "root",
            "filesystem",
            "cluster_bytes",
            "total_bytes",
            "available_free_bytes",
        },
        label="Windows sparse-file drive",
    )
    _parse_utc(payload.get("recorded_utc"), label="Windows probe recorded_utc")
    if any(
        not isinstance(payload.get(name), str) or not payload.get(name)
        for name in ("powershell_version", "powershell_edition")
    ):
        raise StorageSidecarError("Windows PowerShell identity is malformed")
    creation = _parse_utc(
        backing.get("creation_time_utc"), label="Windows backing creation_time_utc"
    )
    last_write = _parse_utc(
        backing.get("last_write_time_utc"), label="Windows backing last_write_time_utc"
    )
    attributes = _strict_int(
        backing.get("attributes_uint32"),
        label="Windows backing attributes",
    )
    expected_drive = re.match(r"^([A-Za-z]:\\)", expected_path)
    volume_root = backing.get("volume_root")
    drive_root = drive.get("root")
    if (
        expected_drive is None
        or _windows_path_key(str(backing.get("requested_path", "")))
        != _windows_path_key(expected_path)
        or _windows_path_key(str(backing.get("final_path", "")))
        != _windows_path_key(expected_path)
        or backing.get("sparse") is not True
        or backing.get("reparse_point") is not False
        or (attributes & 0x200) == 0
        or (attributes & 0x400) != 0
        or attributes > 0xFFFFFFFF
        or not isinstance(volume_root, str)
        or not isinstance(drive_root, str)
        or _windows_path_key(volume_root) != _windows_path_key(expected_drive.group(1))
        or _windows_path_key(drive_root) != _windows_path_key(expected_drive.group(1))
        or str(drive.get("filesystem", "")).upper() != "NTFS"
        or not re.fullmatch(r"[0-9a-f]{8}", str(backing.get("volume_serial_hex", "")))
        or not re.fullmatch(r"[0-9a-f]{16}", str(backing.get("file_id_hex", "")))
    ):
        raise StorageSidecarError("Windows sparse-file identity is invalid")
    logical = _strict_int(backing.get("logical_bytes"), label="Windows logical bytes", minimum=1)
    allocated = _strict_int(backing.get("allocated_bytes"), label="Windows allocated bytes")
    if allocated > logical or last_write < creation:
        raise StorageSidecarError("Windows allocated bytes exceed sparse logical bytes")
    cluster = _strict_int(
        drive.get("cluster_bytes"), label="Windows drive cluster_bytes", minimum=1
    )
    total = _strict_int(
        drive.get("total_bytes"), label="Windows drive total_bytes", minimum=1
    )
    available = _strict_int(
        drive.get("available_free_bytes"),
        label="Windows drive available_free_bytes",
    )
    if cluster & (cluster - 1) or available > total:
        raise StorageSidecarError("Windows drive size semantics are invalid")


def _parse_json_stdout(record: Mapping[str, object], *, label: str) -> dict[str, object]:
    value = _strict_json_bytes(_command_stdout(record, label=label), label=f"{label} stdout")
    if not isinstance(value, dict):
        raise StorageSidecarError(f"{label} JSON root is not an object")
    return value


def _only_row(value: object, *, label: str) -> dict[str, object]:
    if not isinstance(value, list) or len(value) != 1 or not isinstance(value[0], dict):
        raise StorageSidecarError(f"{label} must contain exactly one row")
    return value[0]


def _pread_sha256(path: Path, *, offset: int, length: int) -> str:
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise StorageSidecarError(f"cannot open superblock source: {path}") from exc
    try:
        data = os.pread(descriptor, length, offset)
    finally:
        os.close(descriptor)
    if len(data) != length:
        raise StorageSidecarError(f"short Btrfs superblock read: {path}")
    return hashlib.sha256(data).hexdigest()


def _parse_blkid(record: Mapping[str, object]) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in _decode_utf8_stdout(record, label="blkid").splitlines():
        if "=" not in line:
            raise StorageSidecarError("blkid export contains an invalid line")
        key, value = line.split("=", 1)
        if key in values or not key:
            raise StorageSidecarError("blkid export contains duplicate/empty keys")
        values[key] = value
    for required in ("DEVNAME", "UUID", "UUID_SUB", "TYPE", "LABEL"):
        if required not in values:
            raise StorageSidecarError(f"blkid export omits {required}")
    return values


def _parse_device_errors(
    record: Mapping[str, object], *, expected_device: str
) -> dict[str, int]:
    observed: dict[str, int] = {}
    devices: set[str] = set()
    pattern = re.compile(r"^\[([^]]+)\]\.(\w+)\s+(\d+)$")
    for line in _decode_utf8_stdout(record, label="btrfs device stats").splitlines():
        match = pattern.fullmatch(line.strip())
        if match is None:
            raise StorageSidecarError("Btrfs device stats contain an invalid line")
        device, name, raw = match.groups()
        devices.add(device)
        if name in observed:
            raise StorageSidecarError("Btrfs device stats contain duplicate counters")
        observed[name] = int(raw)
    if set(observed) != set(DEVICE_ERROR_NAMES) or devices != {expected_device}:
        raise StorageSidecarError("Btrfs device error counter coverage is incomplete")
    return {name: observed[name] for name in DEVICE_ERROR_NAMES}


def _mount_row(record: Mapping[str, object]) -> dict[str, object]:
    payload = _parse_json_stdout(record, label="findmnt")
    row = _only_row(payload.get("filesystems"), label="findmnt filesystems")
    required = {"target", "source", "fstype", "options", "fsroot", "uuid", "label", "maj:min"}
    if not required <= set(row):
        raise StorageSidecarError("findmnt row omits required identity fields")
    return row


def _loop_row(record: Mapping[str, object]) -> dict[str, object]:
    payload = _parse_json_stdout(record, label="losetup")
    row = _only_row(payload.get("loopdevices"), label="losetup devices")
    _require_exact_keys(
        row,
        {"name", "back-file", "maj:min", "offset", "sizelimit", "ro", "autoclear"},
        label="losetup row",
    )
    if (
        not all(isinstance(row.get(name), str) and row.get(name) for name in ("name", "back-file", "maj:min"))
        or type(row.get("offset")) is not int
        or type(row.get("sizelimit")) is not int
        or type(row.get("ro")) is not bool
        or type(row.get("autoclear")) is not bool
    ):
        raise StorageSidecarError("losetup row field types are malformed")
    return row


def _discard_row(record: Mapping[str, object]) -> dict[str, object]:
    payload = _parse_json_stdout(record, label="lsblk discard")
    row = _only_row(payload.get("blockdevices"), label="lsblk devices")
    _require_exact_keys(
        row,
        {"name", "path", "maj:min", "disc-gran", "disc-max", "disc-zero"},
        label="lsblk discard row",
    )
    if (
        not all(isinstance(row.get(name), str) and row.get(name) for name in ("name", "path", "maj:min"))
        or type(row.get("disc-gran")) is not int
        or type(row.get("disc-max")) is not int
        or type(row.get("disc-zero")) is not bool
    ):
        raise StorageSidecarError("lsblk discard row field types are malformed")
    return row


def _wsl_backing_stat(path: Path) -> dict[str, object]:
    lexical = path.absolute()
    try:
        details = lexical.lstat()
    except OSError as exc:
        raise StorageSidecarError("WSL backing identity is unavailable") from exc
    if stat.S_ISLNK(details.st_mode) or not stat.S_ISREG(details.st_mode):
        raise StorageSidecarError("WSL backing image must be a regular non-symlink file")
    return {
        "path": str(lexical),
        "regular": True,
        "symlink": False,
        "st_dev": int(details.st_dev),
        "st_ino": int(details.st_ino),
        "st_size": int(details.st_size),
        "st_blksize": int(details.st_blksize),
    }


def _loop_major_minor(path: Path) -> str:
    lexical = path.absolute()
    try:
        details = lexical.lstat()
    except OSError as exc:
        raise StorageSidecarError("loop device identity is unavailable") from exc
    if stat.S_ISLNK(details.st_mode) or not stat.S_ISBLK(details.st_mode):
        raise StorageSidecarError("loop device must be a block device")
    return f"{os.major(details.st_rdev)}:{os.minor(details.st_rdev)}"


def _capture_storage_snapshot(args: argparse.Namespace) -> dict[str, object]:
    repository = Path(args.repository).resolve(strict=True)
    mountpoint = Path(args.mountpoint).resolve(strict=True)
    backing = Path(args.backing_wsl).absolute()
    loop = Path(args.loop_device).absolute()
    backing_identity = _wsl_backing_stat(backing)
    live_loop_major_minor = _loop_major_minor(loop)

    windows, windows_records = _windows_probe(
        repository=repository,
        backing_wsl=backing,
        backing_windows=str(args.backing_windows),
    )
    findmnt = _command_record(
        [
            str(FIXED_LINUX_TOOLS["findmnt"]),
            "--json",
            "--target",
            str(mountpoint),
            "--output",
            "TARGET,SOURCE,FSTYPE,OPTIONS,FSROOT,UUID,LABEL,MAJ:MIN",
        ],
        cwd=repository,
    )
    losetup = _command_record(
        [
            str(FIXED_LINUX_TOOLS["losetup"]),
            "--json",
            "--list",
            "--output",
            "NAME,BACK-FILE,MAJ:MIN,OFFSET,SIZELIMIT,RO,AUTOCLEAR",
            str(loop),
        ],
        cwd=repository,
    )
    losetup_join = _command_record(
        [str(FIXED_LINUX_TOOLS["losetup"]), "-j", str(backing)], cwd=repository
    )
    lsblk = _command_record(
        [
            str(FIXED_LINUX_TOOLS["lsblk"]),
            "--json",
            "--bytes",
            "--discard",
            "--output",
            "NAME,PATH,MAJ:MIN,DISC-GRAN,DISC-MAX,DISC-ZERO",
            str(loop),
        ],
        cwd=repository,
    )
    blkid = _command_record(
        [str(FIXED_LINUX_TOOLS["blkid"]), "-o", "export", str(loop)],
        cwd=repository,
    )
    dump_backing = _command_record(
        [
            str(FIXED_LINUX_TOOLS["btrfs"]),
            "inspect-internal",
            "dump-super",
            "-f",
            str(backing),
        ],
        cwd=repository,
    )
    dump_loop = _command_record(
        [
            str(FIXED_LINUX_TOOLS["btrfs"]),
            "inspect-internal",
            "dump-super",
            "-f",
            str(loop),
        ],
        cwd=repository,
    )
    device_stats = _command_record(
        [
            str(FIXED_LINUX_TOOLS["btrfs"]),
            "device",
            "stats",
            "--check",
            str(mountpoint),
        ],
        cwd=repository,
    )
    filesystem_usage = _command_record(
        [
            str(FIXED_LINUX_TOOLS["btrfs"]),
            "filesystem",
            "usage",
            "--raw",
            str(mountpoint),
        ],
        cwd=repository,
    )

    mount = _mount_row(findmnt)
    loop_row = _loop_row(losetup)
    discard_row = _discard_row(lsblk)
    blkid_values = _parse_blkid(blkid)
    errors = _parse_device_errors(device_stats, expected_device=str(loop))
    loop_size_path = Path(f"/sys/class/block/{loop.name}/size")
    logical_sector_path = Path(f"/sys/class/block/{loop.name}/queue/logical_block_size")
    discard_granularity_path = Path(f"/sys/class/block/{loop.name}/queue/discard_granularity")
    discard_max_path = Path(f"/sys/class/block/{loop.name}/queue/discard_max_bytes")
    sysfs_backing_path = Path(f"/sys/class/block/{loop.name}/loop/backing_file")
    sysfs_records = {
        "sysfs_loop_size": _command_record(
            [str(FIXED_LINUX_TOOLS["cat"]), str(loop_size_path)], cwd=repository
        ),
        "sysfs_logical_sector": _command_record(
            [str(FIXED_LINUX_TOOLS["cat"]), str(logical_sector_path)], cwd=repository
        ),
        "sysfs_discard_granularity": _command_record(
            [str(FIXED_LINUX_TOOLS["cat"]), str(discard_granularity_path)],
            cwd=repository,
        ),
        "sysfs_discard_max": _command_record(
            [str(FIXED_LINUX_TOOLS["cat"]), str(discard_max_path)], cwd=repository
        ),
        "sysfs_backing_file": _command_record(
            [str(FIXED_LINUX_TOOLS["cat"]), str(sysfs_backing_path)], cwd=repository
        ),
    }
    try:
        loop_size = int(
            _decode_utf8_stdout(sysfs_records["sysfs_loop_size"], label="loop size").strip()
        ) * 512
        logical_sector = int(
            _decode_utf8_stdout(
                sysfs_records["sysfs_logical_sector"], label="logical sector"
            ).strip()
        )
        discard_granularity = int(
            _decode_utf8_stdout(
                sysfs_records["sysfs_discard_granularity"],
                label="discard granularity",
            ).strip()
        )
        discard_max = int(
            _decode_utf8_stdout(
                sysfs_records["sysfs_discard_max"], label="discard maximum"
            ).strip()
        )
        sysfs_backing = _decode_utf8_stdout(
            sysfs_records["sysfs_backing_file"], label="sysfs backing file"
        ).strip()
    except ValueError as exc:
        raise StorageSidecarError("loop sysfs identity is unavailable") from exc
    if logical_sector <= 0:
        raise StorageSidecarError("loop logical sector size is invalid")

    mount_options = sorted(set(str(mount.get("options", "")).split(",")))
    statvfs = os.statvfs(mountpoint)
    superblock_backing = _pread_sha256(backing, offset=64 * 1024, length=4096)
    superblock_loop = _pread_sha256(loop, offset=64 * 1024, length=4096)
    if superblock_backing != superblock_loop:
        raise StorageSidecarError("backing and loop primary superblocks differ")

    join_text = _decode_utf8_stdout(losetup_join, label="losetup backing lookup")
    joined_devices = [
        line.split(":", 1)[0]
        for line in join_text.splitlines()
        if line.strip()
    ]
    if joined_devices != [str(loop)]:
        raise StorageSidecarError("backing image does not map uniquely to the expected loop")

    windows_backing = windows["backing"]
    assert isinstance(windows_backing, dict)
    if int(windows_backing["logical_bytes"]) != backing_identity["st_size"]:
        raise StorageSidecarError("Windows and WSL backing logical sizes differ")
    if loop_size != backing_identity["st_size"]:
        raise StorageSidecarError("loop and backing logical sizes differ")
    if (
        blkid_values["TYPE"] != "btrfs"
        or blkid_values["UUID"] != args.expected_fs_uuid
        or blkid_values["LABEL"] != args.expected_fs_label
    ):
        raise StorageSidecarError("Btrfs UUID/label/type differ from the expected store")
    if (
        str(mount.get("target")) != mountpoint.as_posix()
        or str(mount.get("source")) != loop.as_posix()
        or mount.get("fstype") != "btrfs"
        or mount.get("uuid") != args.expected_fs_uuid
        or mount.get("label") != args.expected_fs_label
    ):
        raise StorageSidecarError("mounted Btrfs identity is not exact")

    loop_name = loop_row.get("name")
    loop_back_file = loop_row.get("back-file")
    if (
        loop_name != loop.as_posix()
        or not isinstance(loop_back_file, str)
        or str(loop_row.get("maj:min")) != live_loop_major_minor
    ):
        raise StorageSidecarError("losetup identity is malformed")
    if int(loop_row.get("offset", -1)) != 0 or int(loop_row.get("sizelimit", -1)) != 0:
        raise StorageSidecarError("loop offset or size limit is non-zero")
    if loop_row.get("ro") is not False or loop_row.get("autoclear") is not False:
        raise StorageSidecarError("formal storage loop must be rw and non-autoclear")

    discard_row_granularity = int(discard_row.get("disc-gran", -1))
    discard_row_max = int(discard_row.get("disc-max", -1))
    if (
        discard_granularity != 0
        or discard_max != 0
        or discard_row_granularity != 0
        or discard_row_max != 0
        or discard_row.get("disc-zero") is not False
    ):
        raise StorageSidecarError("storage policy requires the observed no-discard loop")

    snapshot: dict[str, object] = {
        "hash_domain": SNAPSHOT_HASH_DOMAIN,
        "windows_host": windows,
        "wsl_backing": {
            **backing_identity,
            "wslpath_windows": _decode_utf8_stdout(
                windows_records["backing_wslpath"], label="backing wslpath"
            ).strip(),
        },
        "loop": {
            "path": loop.as_posix(),
            "major_minor": str(loop_row.get("maj:min")),
            "back_file_reported": loop_back_file,
            "sysfs_backing_file": sysfs_backing,
            "offset_bytes": 0,
            "sizelimit_bytes": 0,
            "size_bytes": loop_size,
            "logical_sector_bytes": logical_sector,
            "read_only": False,
            "autoclear": False,
        },
        "btrfs": {
            "uuid": blkid_values["UUID"],
            "label": blkid_values["LABEL"],
            "device_uuid": blkid_values["UUID_SUB"],
            "device": blkid_values["DEVNAME"],
            "total_bytes": loop_size,
            "statvfs_available_bytes": int(statvfs.f_bavail * statvfs.f_frsize),
        },
        "mount": {
            "target": str(mount["target"]),
            "source": str(mount["source"]),
            "fstype": str(mount["fstype"]),
            "fsroot": str(mount["fsroot"]),
            "uuid": str(mount["uuid"]),
            "label": str(mount["label"]),
            "major_minor": str(mount["maj:min"]),
            "options_exact": mount_options,
            "required_options": sorted(REQUIRED_MOUNT_OPTIONS),
        },
        "discard": {
            "granularity_bytes": discard_granularity,
            "max_bytes": discard_max,
            "supported": False,
            "reclamation_assumed": False,
        },
        "device_errors": errors,
        "raw_linux_probes": {
            "wslpath_script": windows_records["script_wslpath"],
            "wslpath_backing": windows_records["backing_wslpath"],
            "powershell": windows_records["powershell"],
            "findmnt": findmnt,
            "losetup": losetup,
            "losetup_join": losetup_join,
            "lsblk_discard": lsblk,
            "blkid": blkid,
            "btrfs_dump_super_backing": dump_backing,
            "btrfs_dump_super_loop": dump_loop,
            "btrfs_device_stats": device_stats,
            "btrfs_filesystem_usage": filesystem_usage,
            **sysfs_records,
        },
    }
    _domain_seal(snapshot, field="snapshot_hash", domain=SNAPSHOT_HASH_DOMAIN)
    return snapshot


def _validate_plan(path: Path) -> dict[str, object]:
    plan = _json_object(path)
    return _validate_plan_value(plan, label="dry full matrix plan")


def _validate_plan_value(
    plan: Mapping[str, object], *, label: str
) -> dict[str, object]:
    plan = dict(plan)
    claimed = plan.get("plan_hash")
    unsigned = dict(plan)
    unsigned.pop("plan_hash", None)
    if not _is_sha256(claimed) or claimed != domain_hash(PLAN_HASH_DOMAIN, unsigned):
        raise StorageSidecarError(f"{label} domain hash is invalid")
    return plan


def _selected_tasks(
    plan: Mapping[str, object], selection_scope: Mapping[str, object]
) -> list[dict[str, object]]:
    tasks = plan.get("tasks")
    keys = selection_scope.get("selected_task_keys")
    if not isinstance(tasks, list) or not isinstance(keys, list):
        raise StorageSidecarError("dry plan/selection scope task collections are malformed")
    if not all(isinstance(key, str) and _is_sha256(key) for key in keys):
        raise StorageSidecarError("dry selection scope contains invalid task keys")
    selected = [row for row in tasks if isinstance(row, dict) and row.get("task_key") in set(keys)]
    if len(selected) != len(keys) or len(keys) != len(set(keys)):
        raise StorageSidecarError("dry selection scope does not map exactly onto the plan")
    return selected


def _validate_selection_and_scope(
    *,
    plan: Mapping[str, object],
    selection: Mapping[str, object],
    selection_scope: Mapping[str, object],
    selected_tasks: Sequence[Mapping[str, object]],
) -> list[str]:
    _require_exact_keys(
        selection,
        {
            "plan_hash",
            "selected_task_count",
            "selected_analysis_only_count",
            "start_index",
            "only_profile",
            "only_transport",
            "only_method",
            "only_size",
            "only_content",
            "only_repetition",
            "candidate_evaluation_authorization_hash",
            "timeout_s",
        },
        label="dry selection",
    )
    _require_exact_keys(
        selection_scope,
        {
            "schema_version",
            "plan_hash",
            "timeout_s",
            "updated_utc",
            "selected_task_count",
            "selected_analysis_only_count",
            "selected_task_keys",
            "selected_analysis_ids",
        },
        label="dry selection scope",
    )
    timeout = plan.get("timeout_s")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(float(timeout))
        or float(timeout) <= 0
    ):
        raise StorageSidecarError("dry plan timeout is malformed")
    task_keys = sorted(str(task["task_key"]) for task in selected_tasks)
    analysis_rows = plan.get("analysis_only")
    if not isinstance(analysis_rows, list):
        raise StorageSidecarError("dry plan analysis-only collection is malformed")
    selected_scenarios = {str(task.get("scenario_id")) for task in selected_tasks}
    analysis_ids = sorted(
        str(row["analysis_id"])
        for row in analysis_rows
        if isinstance(row, dict) and str(row.get("scenario_id")) in selected_scenarios
    )
    if not all(_is_sha256(value) for value in analysis_ids):
        raise StorageSidecarError("dry analysis-only identities are malformed")
    for field, item_type in (
        ("only_profile", str),
        ("only_transport", str),
        ("only_method", str),
        ("only_size", int),
        ("only_content", str),
        ("only_repetition", int),
    ):
        values = selection.get(field)
        if (
            not isinstance(values, list)
            or values != sorted(set(values))
            or any(type(item) is not item_type or (isinstance(item, str) and not item) for item in values)
        ):
            raise StorageSidecarError(f"dry selection {field} is malformed")
    raw_plan_tasks = plan.get("tasks")
    if not isinstance(raw_plan_tasks, list):
        raise StorageSidecarError("dry plan task collection is malformed")

    def selector(name: str) -> set[object] | None:
        values = selection[name]
        assert isinstance(values, list)
        return None if not values else set(values)

    recomputed_tasks = select_plan_tasks(
        raw_plan_tasks,
        only_profiles=selector("only_profile"),  # type: ignore[arg-type]
        only_transports=selector("only_transport"),  # type: ignore[arg-type]
        only_methods=selector("only_method"),  # type: ignore[arg-type]
        only_sizes=selector("only_size"),  # type: ignore[arg-type]
        only_contents=selector("only_content"),  # type: ignore[arg-type]
        only_repetitions=selector("only_repetition"),  # type: ignore[arg-type]
        start_index=_strict_int(
            selection.get("start_index"), label="dry selection start index"
        ),
    )
    if sorted(str(task["task_key"]) for task in recomputed_tasks) != task_keys:
        raise StorageSidecarError("dry selection scope differs from selector recomputation")
    authorization = selection.get("candidate_evaluation_authorization_hash")
    if authorization is not None and not _is_sha256(authorization):
        raise StorageSidecarError("dry selection candidate authorization is malformed")
    _parse_utc(selection_scope.get("updated_utc"), label="dry selection scope updated_utc")
    if (
        selection.get("plan_hash") != plan.get("plan_hash")
        or selection_scope.get("schema_version") != 1
        or selection_scope.get("plan_hash") != plan.get("plan_hash")
        or selection.get("timeout_s") != timeout
        or selection_scope.get("timeout_s") != timeout
        or selection.get("selected_task_count") != len(task_keys)
        or selection_scope.get("selected_task_count") != len(task_keys)
        or selection.get("selected_analysis_only_count") != len(analysis_ids)
        or selection_scope.get("selected_analysis_only_count") != len(analysis_ids)
        or selection_scope.get("selected_task_keys") != task_keys
        or selection_scope.get("selected_analysis_ids") != analysis_ids
    ):
        raise StorageSidecarError("dry selection/scope semantics differ from the plan")
    return analysis_ids


def _validate_dry_storage_plan(
    value: Mapping[str, object],
    *,
    selected_tasks: Sequence[Mapping[str, object]],
    invocation: Mapping[str, object],
    repository: Path,
    plan: Mapping[str, object],
) -> dict[str, object]:
    _require_exact_keys(
        value,
        {
            "remaining_tasks",
            "planned_transfer_payload_bytes",
            "new_source_bytes",
            "quic_qlog_reserve_bytes",
            "structured_reserve_bytes",
            "temporary_received_bytes",
            "qlog_reserve_ratio",
            "structured_bytes_per_block",
            "safety_factor",
            "required_free_bytes",
            "serial_timeout_upper_bound_seconds",
            "serial_timeout_upper_bound_hours",
            "serial_timeout_upper_bound_days",
            "runtime_bound_note",
        },
        label="dry storage plan",
    )
    argv = invocation.get("runner_argv_exact")
    if (
        not isinstance(argv, list)
        or len(argv) < 4
        or not all(isinstance(item, str) and item for item in argv)
    ):
        raise StorageSidecarError("dry storage invocation argv is malformed")
    try:
        from sacf_rl.experiments.linux_netem_runner import (
            _storage_estimate,
            build_parser,
        )

        parsed = build_parser().parse_args(argv[3:])
    except SystemExit as exc:
        raise StorageSidecarError("dry storage invocation cannot be parsed") from exc
    config_path = Path(parsed.config)
    config_path = config_path if config_path.is_absolute() else repository / config_path
    _resolved, config_raw, _details = _stable_read_regular(
        config_path, label="runner experiment config"
    )
    if hashlib.sha256(config_raw).hexdigest() != plan.get("config_hash"):
        raise StorageSidecarError("dry storage config differs from the plan")
    try:
        raw_config = yaml.safe_load(config_raw.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, yaml.YAMLError) as exc:
        raise StorageSidecarError("runner experiment config cannot be parsed") from exc
    if not isinstance(raw_config, dict):
        raise StorageSidecarError("runner experiment config root is malformed")
    artifact_policy = raw_config.get("artifact_policy", {})
    if not isinstance(artifact_policy, dict):
        raise StorageSidecarError("runner artifact policy is malformed")
    superblock_size = raw_config.get("superblock_size")
    if type(superblock_size) is not int or superblock_size not in {
        1_048_576,
        2_097_152,
        4_194_304,
        8_388_608,
    }:
        raise StorageSidecarError("runner superblock size is malformed")
    qlog_ratio = float(
        parsed.qlog_reserve_ratio
        if parsed.qlog_reserve_ratio is not None
        else artifact_policy.get("qlog_reserve_ratio", 2.0)
    )
    structured_bytes = (
        parsed.structured_bytes_per_block
        if parsed.structured_bytes_per_block is not None
        else artifact_policy.get("structured_bytes_per_block", 65_536)
    )
    safety_factor = float(
        parsed.disk_safety_factor
        if parsed.disk_safety_factor is not None
        else artifact_policy.get("disk_safety_factor", 1.25)
    )
    if type(structured_bytes) is not int:
        raise StorageSidecarError("runner structured storage reserve is malformed")
    try:
        recomputed = _storage_estimate(
            list(selected_tasks),
            journal=None,
            superblock_size=superblock_size,
            qlog_reserve_ratio=qlog_ratio,
            structured_bytes_per_block=structured_bytes,
            safety_factor=safety_factor,
            timeout_s=float(plan["timeout_s"]),
        )
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise StorageSidecarError("dry storage estimate cannot be recomputed") from exc
    if dict(value) != recomputed:
        raise StorageSidecarError("dry storage plan differs from independent recomputation")
    return recomputed


def _runner_binding(
    argv: Sequence[str],
    *,
    repository: Path,
    run_root: Path,
    plan: Mapping[str, object],
    selection: Mapping[str, object],
) -> dict[str, object]:
    values = list(argv)
    if values and values[0] == "--":
        values = values[1:]
    if len(values) < 4 or values[1:3] != ["-m", "sacf_rl.experiments.linux_netem_runner"]:
        raise StorageSidecarError("runner argv must use Python -m sacf_rl.experiments.linux_netem_runner")
    lexical_python = Path(values[0])
    if not lexical_python.is_absolute():
        raise StorageSidecarError("runner Python path must be absolute")
    resolved_python = lexical_python.resolve(strict=True)
    if not resolved_python.is_file():
        raise StorageSidecarError("runner Python executable is not a file")
    runner_arguments = values[3:]
    duplicate_sensitive = (
        "--config",
        "--project-config",
        "--output",
        "--topology-prefix",
        "--start-index",
        "--ppo-model-dir",
        "--bc-model-path",
        "--candidate-registry-root",
        "--candidate-id",
        "--candidate-evaluation-authorization-hash",
        "--ood-detector-path",
        "--timeout-s",
        "--minimum-free-gib",
        "--qlog-reserve-ratio",
        "--structured-bytes-per-block",
        "--disk-safety-factor",
        "--bootstrap-replicates",
        "--profiles",
        "--only-profile",
        "--only-transport",
        "--only-method",
        "--only-size",
        "--only-content",
        "--only-repetition",
    )
    for flag in duplicate_sensitive:
        count = sum(value == flag or value.startswith(flag + "=") for value in runner_arguments)
        if count > 1:
            raise StorageSidecarError(f"runner argv repeats {flag}")
    if runner_arguments.count("--apply") != 1:
        raise StorageSidecarError("runner argv must contain exactly one --apply")
    if "--resume" in runner_arguments or "--retry-failed" in runner_arguments:
        raise StorageSidecarError("fresh formal sidecar execution forbids resume/retry")
    try:
        from sacf_rl.experiments.linux_netem_runner import build_parser

        parsed = build_parser().parse_args(runner_arguments)
    except SystemExit as exc:
        raise StorageSidecarError("runner argv is not parseable") from exc
    if not parsed.apply or parsed.resume or parsed.retry_failed:
        raise StorageSidecarError("runner argv execution mode is not a fresh apply")
    parsed_output = Path(parsed.output)
    parsed_output = parsed_output if parsed_output.is_absolute() else repository / parsed_output
    if parsed_output.resolve() != run_root:
        raise StorageSidecarError("runner --output differs from the sidecar run root")
    config_path = Path(parsed.config)
    config_path = config_path if config_path.is_absolute() else repository / config_path
    config_path = config_path.resolve(strict=True)
    if sha256_file(config_path) != plan.get("config_hash"):
        raise StorageSidecarError("runner config bytes differ from the dry plan")
    if not math.isclose(float(parsed.timeout_s), float(plan.get("timeout_s", -1)), rel_tol=0, abs_tol=0):
        raise StorageSidecarError("runner timeout differs from the dry plan")
    comparisons = {
        "start_index": int(parsed.start_index),
        "only_profile": sorted(parsed.only_profile or []),
        "only_transport": sorted(parsed.only_transport or []),
        "only_method": sorted(parsed.only_method or []),
        "only_size": sorted(parsed.only_size or []),
        "only_content": sorted(parsed.only_content or []),
        "only_repetition": sorted(parsed.only_repetition or []),
        "candidate_evaluation_authorization_hash": parsed.candidate_evaluation_authorization_hash,
        "timeout_s": float(parsed.timeout_s),
    }
    if any(selection.get(key) != value for key, value in comparisons.items()):
        raise StorageSidecarError("runner selectors/timeout differ from dry selection")
    runner_environment = _runner_environment(require_tc=True)
    tc_path = runner_environment["SACF_TC_BINARY"]
    tc_record = _file_record(Path(tc_path), label="SACF_TC_BINARY")
    binding: dict[str, object] = {
        "runner_cwd": repository.as_posix(),
        "runner_argv_exact": values,
        "runner_argv_hash_domain": ARGV_HASH_DOMAIN,
        "runner_argv_hash": domain_hash(ARGV_HASH_DOMAIN, values),
        "runner_executable": _file_record(resolved_python, label="runner Python executable"),
        "runner_environment": runner_environment,
        "tc_binary": tc_record,
        "outer_windows_launcher_captured": False,
        "outer_launcher_claim_boundary": OUTER_LAUNCHER_CLAIM_BOUNDARY,
    }
    return binding


def _validate_invocation_record(
    value: object,
    *,
    repository: Path,
    run_root: Path,
    plan: Mapping[str, object],
    selection: Mapping[str, object],
) -> str:
    if not isinstance(value, dict):
        raise StorageSidecarError("preflight invocation is malformed")
    _require_exact_keys(
        value,
        {
            "runner_cwd",
            "runner_argv_exact",
            "runner_argv_hash_domain",
            "runner_argv_hash",
            "runner_executable",
            "runner_environment",
            "tc_binary",
            "outer_windows_launcher_captured",
            "outer_launcher_claim_boundary",
        },
        label="preflight invocation",
    )
    argv = value.get("runner_argv_exact")
    if (
        value.get("runner_cwd") != repository.as_posix()
        or not isinstance(argv, list)
        or len(argv) < 4
        or not all(isinstance(item, str) and item for item in argv)
        or argv[1:3] != ["-m", "sacf_rl.experiments.linux_netem_runner"]
        or value.get("runner_argv_hash_domain") != ARGV_HASH_DOMAIN
        or value.get("runner_argv_hash") != domain_hash(ARGV_HASH_DOMAIN, argv)
        or value.get("outer_windows_launcher_captured") is not False
        or value.get("outer_launcher_claim_boundary") != OUTER_LAUNCHER_CLAIM_BOUNDARY
    ):
        raise StorageSidecarError("preflight invocation identity is inconsistent")
    python_path = Path(argv[0])
    if not python_path.is_absolute():
        raise StorageSidecarError("runner Python path is not absolute")
    runner_record = value.get("runner_executable")
    if not isinstance(runner_record, dict):
        raise StorageSidecarError("runner executable record is malformed")
    live_runner = _file_record(
        python_path.resolve(strict=True), label="runner Python executable"
    )
    if runner_record != live_runner:
        raise StorageSidecarError("runner executable differs from invocation")
    runner_environment = _validate_runner_environment_record(
        value.get("runner_environment"), require_tc=True, require_live=False
    )
    tc_path = runner_environment.get("SACF_TC_BINARY")
    tc_record = value.get("tc_binary")
    if (
        not isinstance(tc_path, str)
        or not Path(tc_path).is_absolute()
        or not isinstance(tc_record, dict)
        or tc_record != _file_record(Path(tc_path), label="SACF_TC_BINARY")
    ):
        raise StorageSidecarError("SACF_TC_BINARY invocation binding differs")
    runner_arguments = argv[3:]
    duplicate_sensitive = (
        "--config",
        "--project-config",
        "--output",
        "--topology-prefix",
        "--start-index",
        "--ppo-model-dir",
        "--bc-model-path",
        "--candidate-registry-root",
        "--candidate-id",
        "--candidate-evaluation-authorization-hash",
        "--ood-detector-path",
        "--timeout-s",
        "--minimum-free-gib",
        "--qlog-reserve-ratio",
        "--structured-bytes-per-block",
        "--disk-safety-factor",
        "--bootstrap-replicates",
        "--profiles",
        "--only-profile",
        "--only-transport",
        "--only-method",
        "--only-size",
        "--only-content",
        "--only-repetition",
    )
    if any(
        sum(item == flag or item.startswith(flag + "=") for item in runner_arguments) > 1
        for flag in duplicate_sensitive
    ):
        raise StorageSidecarError("runner invocation repeats a sensitive option")
    if runner_arguments.count("--apply") != 1 or any(
        flag in runner_arguments for flag in ("--resume", "--retry-failed")
    ):
        raise StorageSidecarError("runner invocation is not one fresh apply")
    try:
        from sacf_rl.experiments.linux_netem_runner import build_parser

        parsed = build_parser().parse_args(runner_arguments)
    except SystemExit as exc:
        raise StorageSidecarError("runner invocation cannot be parsed") from exc
    parsed_output = Path(parsed.output)
    parsed_output = parsed_output if parsed_output.is_absolute() else repository / parsed_output
    config_path = Path(parsed.config)
    config_path = config_path if config_path.is_absolute() else repository / config_path
    comparisons = {
        "start_index": int(parsed.start_index),
        "only_profile": sorted(parsed.only_profile or []),
        "only_transport": sorted(parsed.only_transport or []),
        "only_method": sorted(parsed.only_method or []),
        "only_size": sorted(parsed.only_size or []),
        "only_content": sorted(parsed.only_content or []),
        "only_repetition": sorted(parsed.only_repetition or []),
        "candidate_evaluation_authorization_hash": parsed.candidate_evaluation_authorization_hash,
        "timeout_s": float(parsed.timeout_s),
    }
    if (
        not parsed.apply
        or parsed.resume
        or parsed.retry_failed
        or parsed_output.resolve() != run_root
        or sha256_file(config_path.resolve(strict=True)) != plan.get("config_hash")
        or not math.isclose(
            float(parsed.timeout_s), float(plan.get("timeout_s", -1)), rel_tol=0, abs_tol=0
        )
        or any(selection.get(key) != item for key, item in comparisons.items())
    ):
        raise StorageSidecarError("runner invocation differs from dry plan/selection")
    return str(value["runner_argv_hash"])


def _boot_id() -> str:
    try:
        value = Path("/proc/sys/kernel/random/boot_id").read_text(encoding="ascii").strip()
    except OSError as exc:
        raise StorageSidecarError("Linux boot ID is unavailable") from exc
    if re.fullmatch(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", value) is None:
        raise StorageSidecarError("Linux boot ID is malformed")
    return value


def _parse_utc(value: object, *, label: str) -> datetime:
    if not isinstance(value, str) or not value:
        raise StorageSidecarError(f"{label} is not a UTC timestamp")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise StorageSidecarError(f"{label} is not an ISO timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise StorageSidecarError(f"{label} is not UTC")
    return parsed


def _capture_wsl_environment() -> dict[str, object]:
    value = environment_metadata(require_wsl_application_provenance=True)
    value["environment_binding_hash"] = environment_binding(value)
    _validate_wsl_environment(value, require_live_executable=True)
    return value


def _validate_wsl_environment(
    value: object, *, require_live_executable: bool
) -> dict[str, object]:
    if not isinstance(value, dict) or set(value) != set(WSL_ENVIRONMENT_FIELDS):
        raise StorageSidecarError("WSL environment schema is not exact v2")
    _parse_utc(value.get("created_utc"), label="WSL environment created_utc")
    text_fields = (
        "kernel_release",
        "kernel_version",
        "proc_version",
        "python",
        "python_executable",
        "cpu",
        "ubuntu_version",
    )
    if any(not isinstance(value.get(name), str) or not value.get(name) for name in text_fields):
        raise StorageSidecarError("WSL environment required text fields are malformed")
    kernel_identity = " ".join(
        str(value[name]) for name in ("kernel_release", "kernel_version", "proc_version")
    ).lower()
    if (
        type(value.get("environment_schema_version")) is not int
        or value.get("environment_schema_version") != 2
        or value.get("environment_binding_domain") != WSL_ENVIRONMENT_BINDING_DOMAIN
        or value.get("platform_class") != "WSL2"
        or value.get("is_wsl2") is not True
        or value.get("system") != "Linux"
        or value.get("network_execution") != "linux_netns_veth_tc_netem"
        or value.get("measurement_class") != "controlled_emulation"
        or "microsoft" not in kernel_identity
        or not Path(str(value.get("python_executable"))).is_absolute()
    ):
        raise StorageSidecarError("WSL environment platform binding is invalid")
    logical = _strict_int(
        value.get("logical_cpu_count"), label="WSL logical CPU count", minimum=1
    )
    physical = value.get("physical_cpu_count")
    if physical is not None:
        physical = _strict_int(physical, label="WSL physical CPU count", minimum=1)
        if physical > logical:
            raise StorageSidecarError("WSL physical CPU count exceeds logical count")
    memory_total = _strict_int(
        value.get("memory_total_bytes"), label="WSL memory total", minimum=1
    )
    memory_available = _strict_int(
        value.get("memory_available_bytes"), label="WSL memory available"
    )
    swap_total = _strict_int(value.get("swap_total_bytes"), label="WSL swap total")
    swap_used = _strict_int(value.get("swap_used_bytes"), label="WSL swap used")
    if memory_available > memory_total or swap_used > swap_total:
        raise StorageSidecarError("WSL memory/swap values are inconsistent")
    load = value.get("load_average_1_5_15")
    if load is not None and (
        not isinstance(load, list)
        or len(load) != 3
        or any(
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(float(item))
            or float(item) < 0
            for item in load
        )
    ):
        raise StorageSidecarError("WSL load average is malformed")
    packages = value.get("packages")
    os_release = value.get("os_release")
    if (
        not isinstance(packages, dict)
        or not packages
        or any(not isinstance(key, str) or not isinstance(item, str) for key, item in packages.items())
        or not isinstance(os_release, dict)
        or str(os_release.get("ID", "")).lower() != "ubuntu"
        or not isinstance(os_release.get("PRETTY_NAME"), str)
        or not os_release.get("PRETTY_NAME")
    ):
        raise StorageSidecarError("WSL package/OS provenance is malformed")
    provenance = value.get("wsl_application_provenance")
    if not isinstance(provenance, dict) or set(provenance) != set(
        WSL_APPLICATION_PROVENANCE_FIELDS
    ):
        raise StorageSidecarError("WSL application provenance schema is invalid")
    executable_path = "/mnt/c/Windows/System32/wsl.exe"
    if (
        type(provenance.get("schema_version")) is not int
        or provenance.get("schema_version") != WSL_APPLICATION_PROVENANCE_SCHEMA_VERSION
        or provenance.get("source") != WSL_APPLICATION_PROVENANCE_SOURCE
        or provenance.get("executable_path") != executable_path
        or provenance.get("argv") != [executable_path, "--version"]
        or type(provenance.get("returncode")) is not int
        or provenance.get("returncode") != 0
        or provenance.get("stdout_encoding") != "utf-16-le"
        or type(provenance.get("executable_bytes")) is not int
        or int(provenance.get("executable_bytes", 0)) <= 0
        or not _is_sha256(provenance.get("executable_sha256"))
    ):
        raise StorageSidecarError("WSL application executable binding is invalid")
    decoded_lines: dict[str, list[str]] = {}
    for stream in ("stdout", "stderr"):
        encoded = provenance.get(f"{stream}_raw_base64")
        claimed = provenance.get(f"{stream}_sha256")
        if not isinstance(encoded, str) or not _is_sha256(claimed):
            raise StorageSidecarError(f"WSL application {stream} is malformed")
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (TypeError, ValueError) as exc:
            raise StorageSidecarError(f"WSL application {stream} base64 is invalid") from exc
        if (
            base64.b64encode(raw).decode("ascii") != encoded
            or len(raw) > 1024 * 1024
            or hashlib.sha256(raw).hexdigest() != claimed
        ):
            raise StorageSidecarError(f"WSL application {stream} bytes are invalid")
        try:
            text = raw.decode("utf-16-le", errors="strict").lstrip("\ufeff")
        except UnicodeDecodeError as exc:
            raise StorageSidecarError(f"WSL application {stream} is not UTF-16LE") from exc
        if "\x00" in text:
            raise StorageSidecarError(f"WSL application {stream} contains NUL")
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if provenance.get(f"{stream}_lines") != lines:
            raise StorageSidecarError(f"WSL application {stream} lines differ")
        decoded_lines[stream] = lines
    stdout_lines = decoded_lines["stdout"]
    if not stdout_lines or re.match(r"^WSL(?=[^A-Za-z0-9]|$)", stdout_lines[0], re.I) is None:
        raise StorageSidecarError("WSL application product line is invalid")
    versions = re.findall(r"(?<![0-9.])(\d+\.\d+\.\d+(?:\.\d+)?)(?![0-9.])", stdout_lines[0])
    parsed_version = provenance.get("parsed_version")
    if (
        len(versions) != 1
        or parsed_version != versions[0]
        or value.get("wsl_application_version") != parsed_version
        or value.get("wsl_version_output") != stdout_lines
    ):
        raise StorageSidecarError("WSL application version cross-binding is invalid")
    if value.get("environment_binding_hash") != environment_binding(value):
        raise StorageSidecarError("WSL environment binding hash is invalid")
    if require_live_executable:
        live = _file_record(Path(executable_path), label="fixed WSL executable")
        if (
            live["bytes"] != provenance["executable_bytes"]
            or live["sha256"] != provenance["executable_sha256"]
        ):
            raise StorageSidecarError("fixed WSL executable differs from environment record")
    return value


def _path_containment_preflight(
    *,
    run_root: Path,
    sidecar_root: Path,
    mountpoint: Path,
    allow_published_preflight: bool = False,
) -> None:
    if run_root.exists():
        raise StorageSidecarError(f"fresh run root already exists: {run_root}")
    run_parent = run_root.parent.resolve(strict=True)
    mount = mountpoint.resolve(strict=True)
    sidecar_parent = sidecar_root.parent.resolve(strict=True)
    if not run_parent.is_relative_to(mount):
        raise StorageSidecarError("run root is not contained by the evidence mount")
    prospective_sidecar = sidecar_parent / sidecar_root.name
    if prospective_sidecar.is_relative_to(mount) or prospective_sidecar.is_relative_to(run_root):
        raise StorageSidecarError("sidecar root must be external to run root and evidence mount")
    if sidecar_root.exists():
        if not allow_published_preflight:
            raise StorageSidecarError(f"sidecar root already exists: {sidecar_root}")
        details = sidecar_root.lstat()
        if stat.S_ISLNK(details.st_mode) or not stat.S_ISDIR(details.st_mode):
            raise StorageSidecarError("published sidecar root identity is invalid")
        children = sorted(child.name for child in sidecar_root.iterdir())
        if children != ["preflight.json"]:
            raise StorageSidecarError("published sidecar root closure changed before launch")


def _prelaunch_storage_recheck(
    args: argparse.Namespace,
    preflight: Mapping[str, object],
) -> None:
    """Repeat the path, mount, device, and capacity gates immediately before Popen."""

    run_root = Path(args.run_root).absolute()
    sidecar_root = Path(args.sidecar_root).absolute()
    mountpoint = Path(args.mountpoint).resolve(strict=True)
    _path_containment_preflight(
        run_root=run_root,
        sidecar_root=sidecar_root,
        mountpoint=mountpoint,
        allow_published_preflight=True,
    )
    before = preflight.get("storage")
    capacity = preflight.get("capacity_policy")
    if not isinstance(before, dict) or not isinstance(capacity, dict):
        raise StorageSidecarError("preflight storage/capacity binding is malformed")
    live = _capture_storage_snapshot(args)
    _validate_snapshot_record(
        live,
        label="immediate prelaunch storage",
        expected_repository=Path(args.repository),
        expected_mountpoint=mountpoint,
        expected_backing_wsl=Path(args.backing_wsl),
        expected_backing_windows=str(args.backing_windows),
        expected_loop_device=Path(args.loop_device),
        expected_fs_uuid=str(args.expected_fs_uuid),
        expected_fs_label=str(args.expected_fs_label),
    )
    if not _storage_identity_equal(before, live):
        raise StorageSidecarError("storage identity changed between preflight and Popen")
    windows = live.get("windows_host")
    btrfs = live.get("btrfs")
    mount = live.get("mount")
    discard = live.get("discard")
    errors = live.get("device_errors")
    if not all(isinstance(item, dict) for item in (windows, btrfs, mount, discard, errors)):
        raise StorageSidecarError("immediate prelaunch storage policy is malformed")
    assert isinstance(windows, dict) and isinstance(windows.get("drive"), dict)
    assert isinstance(btrfs, dict) and isinstance(mount, dict)
    assert isinstance(discard, dict) and isinstance(errors, dict)
    host_required = _strict_int(
        capacity.get("host_required_free_bytes"),
        label="prelaunch host required free bytes",
        minimum=1,
    )
    floor = _strict_int(
        capacity.get("host_free_floor_bytes"),
        label="prelaunch host free floor",
        minimum=DEFAULT_HOST_FREE_FLOOR_BYTES,
    )
    planned = _strict_int(
        capacity.get("dry_planned_required_free_bytes"),
        label="prelaunch dry required free bytes",
        minimum=1,
    )
    drive = windows["drive"]
    assert isinstance(drive, dict)
    if (
        not _mount_options_match(mount.get("options_exact"))
        or discard.get("supported") is not False
        or discard.get("granularity_bytes") != 0
        or discard.get("max_bytes") != 0
        or set(errors) != set(DEVICE_ERROR_NAMES)
        or any(errors.get(name) != 0 for name in DEVICE_ERROR_NAMES)
        or _strict_int(
            drive.get("available_free_bytes"), label="prelaunch host free bytes"
        )
        < host_required + floor
        or _strict_int(
            btrfs.get("statvfs_available_bytes"), label="prelaunch Btrfs free bytes"
        )
        < planned
    ):
        raise StorageSidecarError("immediate prelaunch storage/capacity gate failed")


def _gate(statuses: Mapping[str, bool]) -> dict[str, object]:
    checks = dict(statuses)
    reasons = sorted(name for name, passed in checks.items() if passed is not True)
    return {
        "status": "PASS" if not reasons else "FAIL",
        "reasons": reasons,
        "checks": checks,
    }


def _mount_options_match(value: object) -> bool:
    return (
        isinstance(value, list)
        and all(isinstance(item, str) and item for item in value)
        and value == sorted(REQUIRED_MOUNT_OPTIONS)
    )


def _capacity_policy(
    *,
    planned_required: object,
    host_required: object,
    floor: object,
    minimum_host_required: object,
) -> dict[str, object]:
    planned = _strict_int(
        planned_required, label="dry planned required free bytes", minimum=1
    )
    host = _strict_int(host_required, label="host required free bytes", minimum=1)
    minimum_host = _strict_int(
        minimum_host_required,
        label="minimum no-discard host required free bytes",
        minimum=planned,
    )
    floor_bytes = _strict_int(
        floor,
        label="host free floor",
        minimum=DEFAULT_HOST_FREE_FLOOR_BYTES,
    )
    if host < minimum_host:
        raise StorageSidecarError(
            "host required free bytes cannot be below the cumulative no-discard requirement"
        )
    return {
        "dry_planned_required_free_bytes": planned,
        "host_required_free_bytes": host,
        "host_free_floor_bytes": floor_bytes,
        "host_required_preflight_free_bytes": host + floor_bytes,
        "basis": EXPECTED_CAPACITY_BASIS,
        "compression_credit_bytes": 0,
        "reclamation_credit_bytes": 0,
        "discard_credit_bytes": 0,
    }


def _minimum_no_discard_host_required(
    storage_plan: Mapping[str, object],
) -> int:
    subtotal = sum(
        _strict_int(storage_plan.get(name), label=f"dry storage {name}")
        for name in (
            "new_source_bytes",
            "quic_qlog_reserve_bytes",
            "structured_reserve_bytes",
            "planned_transfer_payload_bytes",
        )
    )
    safety = storage_plan.get("safety_factor")
    if (
        isinstance(safety, bool)
        or not isinstance(safety, (int, float))
        or not math.isfinite(float(safety))
        or float(safety) < 1
    ):
        raise StorageSidecarError("dry storage safety factor is malformed")
    return math.ceil(subtotal * float(safety))


def _build_preflight(args: argparse.Namespace, runner_argv: Sequence[str]) -> dict[str, object]:
    if getattr(args, "capacity_basis", None) != EXPECTED_CAPACITY_BASIS:
        raise StorageSidecarError("capacity basis must be no_discard_cumulative_receiver")
    repository = Path(args.repository).resolve(strict=True)
    run_root = Path(args.run_root).absolute()
    sidecar_root = Path(args.sidecar_root).absolute()
    mountpoint = Path(args.mountpoint).resolve(strict=True)
    _path_containment_preflight(
        run_root=run_root, sidecar_root=sidecar_root, mountpoint=mountpoint
    )
    if sidecar_root.resolve(strict=False).is_relative_to(repository):
        raise StorageSidecarError("sidecar root must be external to the Git repository")
    dry_root = Path(args.dry_root).resolve(strict=True)
    if sidecar_root.resolve(strict=False).is_relative_to(dry_root):
        raise StorageSidecarError("sidecar root must be external to the dry-run root")
    plan_path = dry_root / "full_matrix_plan.json"
    storage_plan_path = dry_root / "storage_plan.json"
    selection_path = dry_root / "selection.json"
    selection_scope_path = dry_root / "selection_scope.json"
    plan = _validate_plan(plan_path)
    storage_plan = _json_object(storage_plan_path)
    selection = _json_object(selection_path)
    selection_scope = _json_object(selection_scope_path)
    expected_plan_hash = str(args.expected_plan_hash)
    expected_commit = str(args.expected_commit).lower()
    if not _is_sha256(expected_plan_hash) or expected_plan_hash != plan.get("plan_hash"):
        raise StorageSidecarError("explicit expected plan hash differs from dry plan")
    if _GIT_COMMIT.fullmatch(expected_commit) is None or plan.get("git_commit") != expected_commit:
        raise StorageSidecarError("explicit expected commit differs from dry plan")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", str(args.run_id)) is None:
        raise StorageSidecarError("run ID is malformed")
    selected_tasks = _selected_tasks(plan, selection_scope)
    selected_analysis_ids = _validate_selection_and_scope(
        plan=plan,
        selection=selection,
        selection_scope=selection_scope,
        selected_tasks=selected_tasks,
    )
    selected_task_keys = sorted(str(task["task_key"]) for task in selected_tasks)
    expected_qlog_task_keys = sorted(
        str(task["task_key"])
        for task in selected_tasks
        if task.get("transport") == "quic"
    )
    selected_count = _strict_int(
        selection.get("selected_task_count"), label="selected task count", minimum=1
    )
    if selected_count != len(selected_tasks):
        raise StorageSidecarError("dry selection and selection scope counts differ")
    selected_analysis = len(selected_analysis_ids)
    invocation = _runner_binding(
        runner_argv,
        repository=repository,
        run_root=run_root,
        plan=plan,
        selection=selection,
    )
    validated_storage_plan = _validate_dry_storage_plan(
        storage_plan,
        selected_tasks=selected_tasks,
        invocation=invocation,
        repository=repository,
        plan=plan,
    )
    capacity_policy = _capacity_policy(
        planned_required=validated_storage_plan["required_free_bytes"],
        host_required=args.host_required_free_bytes,
        floor=args.host_free_floor_bytes,
        minimum_host_required=_minimum_no_discard_host_required(
            validated_storage_plan
        ),
    )
    planned_required = int(capacity_policy["dry_planned_required_free_bytes"])
    host_required = int(capacity_policy["host_required_free_bytes"])
    repository_record = _repository_record(repository)
    if repository_record["commit"] != expected_commit:
        raise StorageSidecarError("live repository differs from explicit expected commit")
    storage = _capture_storage_snapshot(args)
    _validate_snapshot_record(
        storage,
        label="captured preflight",
        expected_repository=repository,
        expected_mountpoint=mountpoint,
        expected_backing_wsl=Path(args.backing_wsl),
        expected_backing_windows=str(args.backing_windows),
        expected_loop_device=Path(args.loop_device),
        expected_fs_uuid=str(args.expected_fs_uuid),
        expected_fs_label=str(args.expected_fs_label),
    )
    windows = storage["windows_host"]
    btrfs = storage["btrfs"]
    mount = storage["mount"]
    discard = storage["discard"]
    errors = storage["device_errors"]
    assert isinstance(windows, dict) and isinstance(windows["drive"], dict)
    assert isinstance(btrfs, dict) and isinstance(mount, dict)
    assert isinstance(discard, dict) and isinstance(errors, dict)
    host_free = int(windows["drive"]["available_free_bytes"])
    btrfs_free = int(btrfs["statvfs_available_bytes"])
    floor = int(capacity_policy["host_free_floor_bytes"])
    checks = {
        "repository_clean": repository_record["dirty"] is False
        and repository_record["porcelain"] == [],
        "commit_matches_plan": repository_record["commit"] == plan.get("git_commit"),
        "source_set_bound": isinstance(repository_record["source_set"], dict),
        "dry_plan_domain_hash_valid": plan.get("plan_hash") == expected_plan_hash,
        "runner_argv_valid": _is_sha256(invocation["runner_argv_hash"]),
        "fresh_apply_invocation": True,
        "sidecar_external": not sidecar_root.resolve(strict=False).is_relative_to(mountpoint),
        "backing_sparse_nonreparse": windows["backing"]["sparse"] is True
        and windows["backing"]["reparse_point"] is False,
        "mount_rw_options_match": _mount_options_match(mount["options_exact"]),
        "btrfs_device_errors_zero": all(errors[name] == 0 for name in DEVICE_ERROR_NAMES),
        "no_discard_observed": discard["supported"] is False
        and discard["granularity_bytes"] == 0
        and discard["max_bytes"] == 0,
        "host_capacity_no_discard_budget": host_free >= host_required + floor,
        "btrfs_capacity_dry_budget": btrfs_free >= planned_required,
        "payload_retention_contract_scoped": (
            _payload_material_contract()["covert_channel_free_claimed"] is False
        ),
        "no_compression_reclamation_credit": all(
            capacity_policy[name] == 0
            for name in (
                "compression_credit_bytes",
                "reclamation_credit_bytes",
                "discard_credit_bytes",
            )
        ),
    }
    preflight: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "record_type": "storage_preflight",
        "created_utc": _utc_now(),
        "hash_domain": PRE_HASH_DOMAIN,
        "continuous_process": {
            "boot_id": _boot_id(),
            "pid": os.getpid(),
            "monotonic_ns": time.monotonic_ns(),
        },
        "wsl_environment": _capture_wsl_environment(),
        "repository": repository_record,
        "invocation": invocation,
        "run_binding": {
            "run_id": str(args.run_id),
            "run_root": run_root.as_posix(),
            "sidecar_root": sidecar_root.as_posix(),
            "dry_root": dry_root.as_posix(),
            "expected_plan_hash": expected_plan_hash,
            "expected_commit": expected_commit,
            "dry_full_matrix_plan": _file_record(plan_path, label="dry matrix plan"),
            "dry_storage_plan": _file_record(storage_plan_path, label="dry storage plan"),
            "dry_selection": _file_record(selection_path, label="dry selection"),
            "dry_selection_scope": _file_record(
                selection_scope_path, label="dry selection scope"
            ),
            "selected_task_count": selected_count,
            "selected_analysis_only_count": selected_analysis,
            "selected_task_keys": selected_task_keys,
            "expected_qlog_count": len(expected_qlog_task_keys),
            "expected_qlog_task_keys": expected_qlog_task_keys,
            "planned_required_free_bytes": planned_required,
        },
        "payload_retention_contract": _payload_material_contract(),
        "capacity_policy": capacity_policy,
        "storage": storage,
        "gate": _gate(checks),
    }
    _domain_seal(preflight, field="preflight_hash", domain=PRE_HASH_DOMAIN)
    return preflight


def _artifact_set(entries: Sequence[Mapping[str, object]]) -> dict[str, object]:
    normalized = [dict(entry) for entry in entries]
    normalized.sort(key=lambda row: str(row["path"]))
    payload: dict[str, object] = {
        "count": len(normalized),
        "total_bytes": sum(int(row["bytes"]) for row in normalized),
        "hash_domain": ARTIFACT_SET_HASH_DOMAIN,
        "files": normalized,
    }
    payload["hash"] = domain_hash(ARTIFACT_SET_HASH_DOMAIN, normalized)
    return payload


def _directory_identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
    return _stat_identity(value)


def _snapshot_file_entry(
    byte_count: int, sha256: str, details: os.stat_result
) -> dict[str, object]:
    return {
        "bytes": int(byte_count),
        "sha256": sha256,
        "identity": _stat_identity(details),
    }


def _snapshot_run_tree_posix(root: Path) -> dict[str, object]:
    files: dict[str, dict[str, object]] = {}
    directories: dict[str, dict[str, object]] = {}
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    directory_flags = flags | getattr(os, "O_DIRECTORY", 0)

    def walk(descriptor: int, relative: PurePosixPath) -> None:
        before = os.fstat(descriptor)
        if not stat.S_ISDIR(before.st_mode):
            raise StorageSidecarError("run tree directory descriptor is not a directory")
        members: list[tuple[str, str]] = []
        try:
            with os.scandir(descriptor) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
        except OSError as exc:
            raise StorageSidecarError("run tree directory cannot be enumerated safely") from exc
        for entry in entries:
            name = entry.name
            child_relative = relative / name
            child_name = child_relative.as_posix()
            try:
                initial = entry.stat(follow_symlinks=False)
            except OSError as exc:
                raise StorageSidecarError(f"run tree entry vanished: {child_name}") from exc
            mode = initial.st_mode
            if stat.S_ISLNK(mode):
                raise StorageSidecarError(f"run tree contains a symlink: {child_name}")
            if stat.S_ISDIR(mode):
                members.append((name, "directory"))
                try:
                    child_fd = os.open(name, directory_flags, dir_fd=descriptor)
                except OSError as exc:
                    raise StorageSidecarError(
                        f"run tree directory cannot be opened safely: {child_name}"
                    ) from exc
                try:
                    if _directory_identity(os.fstat(child_fd)) != _directory_identity(initial):
                        raise StorageSidecarError(
                            f"run tree directory changed before snapshot: {child_name}"
                        )
                    walk(child_fd, child_relative)
                    final = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                    if _directory_identity(final) != _directory_identity(initial):
                        raise StorageSidecarError(
                            f"run tree directory changed during snapshot: {child_name}"
                        )
                finally:
                    os.close(child_fd)
                continue
            if not stat.S_ISREG(mode):
                raise StorageSidecarError(
                    f"run tree contains a special file: {child_name}"
                )
            members.append((name, "file"))
            try:
                child_fd = os.open(name, flags, dir_fd=descriptor)
            except OSError as exc:
                raise StorageSidecarError(
                    f"run tree file cannot be opened safely: {child_name}"
                ) from exc
            try:
                opened = os.fstat(child_fd)
                if (
                    not stat.S_ISREG(opened.st_mode)
                    or _stat_identity(opened) != _stat_identity(initial)
                ):
                    raise StorageSidecarError(
                        f"run tree file changed before snapshot: {child_name}"
                    )
                digest = hashlib.sha256()
                byte_count = 0
                while True:
                    chunk = os.read(child_fd, STREAM_CHUNK_BYTES)
                    if not chunk:
                        break
                    digest.update(chunk)
                    byte_count += len(chunk)
                after = os.fstat(child_fd)
                final = os.stat(name, dir_fd=descriptor, follow_symlinks=False)
                if (
                    _stat_identity(opened) != _stat_identity(after)
                    or _stat_identity(after) != _stat_identity(final)
                ):
                    raise StorageSidecarError(
                        f"run tree file changed during snapshot: {child_name}"
                    )
                if byte_count != after.st_size:
                    raise StorageSidecarError(
                        f"run tree file length changed during snapshot: {child_name}"
                    )
                files[child_name] = _snapshot_file_entry(
                    byte_count, digest.hexdigest(), after
                )
            finally:
                os.close(child_fd)
        after = os.fstat(descriptor)
        if _directory_identity(before) != _directory_identity(after):
            raise StorageSidecarError(
                f"run tree directory changed during snapshot: {relative.as_posix()}"
            )
        directories["" if relative.as_posix() == "." else relative.as_posix()] = {
            "identity": _directory_identity(after),
            "members": tuple(members),
        }

    root_before = root.lstat()
    if stat.S_ISLNK(root_before.st_mode) or not stat.S_ISDIR(root_before.st_mode):
        raise StorageSidecarError("run root must be a non-symlink directory")
    root_fd = os.open(root, directory_flags)
    try:
        if _directory_identity(os.fstat(root_fd)) != _directory_identity(root_before):
            raise StorageSidecarError("run root changed before tree snapshot")
        walk(root_fd, PurePosixPath("."))
        root_after_fd = os.fstat(root_fd)
        root_after_path = root.lstat()
        if (
            _directory_identity(root_after_fd) != _directory_identity(root_before)
            or _directory_identity(root_after_path) != _directory_identity(root_before)
        ):
            raise StorageSidecarError("run root changed during tree snapshot")
    finally:
        os.close(root_fd)
    return {
        "root": root,
        "files": files,
        "directories": directories,
        "semantic_json_bytes": 0,
    }


def _snapshot_run_tree_portable(root: Path) -> dict[str, object]:
    files: dict[str, dict[str, object]] = {}
    directories: dict[str, dict[str, object]] = {}

    def walk(directory: Path, relative: PurePosixPath) -> None:
        before = directory.lstat()
        if stat.S_ISLNK(before.st_mode) or not stat.S_ISDIR(before.st_mode):
            raise StorageSidecarError("run tree contains an unsafe directory")
        try:
            children = sorted(directory.iterdir(), key=lambda path: path.name)
        except OSError as exc:
            raise StorageSidecarError("run tree directory cannot be enumerated safely") from exc
        members: list[tuple[str, str]] = []
        for child in children:
            child_relative = relative / child.name
            child_name = child_relative.as_posix()
            details = child.lstat()
            if stat.S_ISLNK(details.st_mode):
                raise StorageSidecarError(f"run tree contains a symlink: {child_name}")
            if stat.S_ISDIR(details.st_mode):
                members.append((child.name, "directory"))
                walk(child, child_relative)
            elif stat.S_ISREG(details.st_mode):
                members.append((child.name, "file"))
                flags = (
                    os.O_RDONLY
                    | getattr(os, "O_CLOEXEC", 0)
                    | getattr(os, "O_NOFOLLOW", 0)
                    | getattr(os, "O_BINARY", 0)
                )
                descriptor = os.open(child, flags)
                try:
                    opened = os.fstat(descriptor)
                    if _stat_identity(opened) != _stat_identity(details):
                        raise StorageSidecarError(
                            f"run tree file changed before snapshot: {child_name}"
                        )
                    digest = hashlib.sha256()
                    byte_count = 0
                    while True:
                        chunk = os.read(descriptor, STREAM_CHUNK_BYTES)
                        if not chunk:
                            break
                        digest.update(chunk)
                        byte_count += len(chunk)
                    final = os.fstat(descriptor)
                    path_final = child.lstat()
                    if (
                        _stat_identity(opened) != _stat_identity(final)
                        or _stat_identity(final) != _stat_identity(path_final)
                        or byte_count != final.st_size
                    ):
                        raise StorageSidecarError(
                            f"run tree file changed during snapshot: {child_name}"
                        )
                    files[child_name] = _snapshot_file_entry(
                        byte_count, digest.hexdigest(), final
                    )
                finally:
                    os.close(descriptor)
            else:
                raise StorageSidecarError(
                    f"run tree contains a special file: {child_name}"
                )
        after = directory.lstat()
        if _directory_identity(before) != _directory_identity(after):
            raise StorageSidecarError("run tree directory changed during snapshot")
        directories["" if relative.as_posix() == "." else relative.as_posix()] = {
            "identity": _directory_identity(after),
            "members": tuple(members),
        }

    walk(root, PurePosixPath("."))
    return {
        "root": root,
        "files": files,
        "directories": directories,
        "semantic_json_bytes": 0,
    }


def _snapshot_run_tree(root: Path) -> dict[str, object]:
    lexical = root.absolute()
    try:
        resolved = lexical.resolve(strict=True)
    except OSError as exc:
        raise StorageSidecarError("run root is unavailable") from exc
    if resolved != lexical:
        raise StorageSidecarError("run root must be an exact canonical path")
    if os.name == "posix" and hasattr(os, "O_NOFOLLOW"):
        return _snapshot_run_tree_posix(resolved)
    return _snapshot_run_tree_portable(resolved)


def _tree_snapshot_signature(snapshot: Mapping[str, object]) -> dict[str, object]:
    files = snapshot.get("files")
    directories = snapshot.get("directories")
    if not isinstance(files, dict) or not isinstance(directories, dict):
        raise StorageSidecarError("run tree snapshot is malformed")
    return {
        "root": Path(str(snapshot.get("root"))).as_posix(),
        "files": {
            name: {
                "bytes": entry["bytes"],
                "sha256": entry["sha256"],
                "identity": entry["identity"],
            }
            for name, entry in files.items()
            if isinstance(entry, dict)
        },
        "directories": directories,
    }


def _snapshot_entry(
    snapshot: Mapping[str, object], relative: object, *, label: str
) -> dict[str, object]:
    safe = _safe_relative_path(relative, label=f"{label} path")
    files = snapshot.get("files")
    if not isinstance(files, dict) or not isinstance(files.get(safe), dict):
        raise StorageSidecarError(f"{label} is absent from the run tree: {safe}")
    return files[safe]  # type: ignore[return-value]


@contextmanager
def _open_snapshot_regular(
    snapshot: Mapping[str, object], relative: object, *, label: str
) -> Iterator[tuple[int, dict[str, object]]]:
    safe = _safe_relative_path(relative, label=f"{label} path")
    entry = _snapshot_entry(snapshot, safe, label=label)
    root = snapshot.get("root")
    directories = snapshot.get("directories")
    if not isinstance(root, Path) or not isinstance(directories, dict):
        raise StorageSidecarError("run tree snapshot root/directories are malformed")
    expected_identity = entry.get("identity")
    if not isinstance(expected_identity, tuple):
        raise StorageSidecarError(f"{label} snapshot identity is malformed")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_BINARY", 0)
    )
    if os.name != "posix" or not hasattr(os, "O_NOFOLLOW"):
        lexical = root / PurePosixPath(safe)
        before = lexical.lstat()
        descriptor = os.open(lexical, flags)
        try:
            opened = os.fstat(descriptor)
            if (
                stat.S_ISLNK(before.st_mode)
                or not stat.S_ISREG(opened.st_mode)
                or _stat_identity(before) != expected_identity
                or _stat_identity(opened) != expected_identity
            ):
                raise StorageSidecarError(f"{label} differs from the tree snapshot")
            yield descriptor, entry
            final = os.fstat(descriptor)
            path_final = lexical.lstat()
            if (
                _stat_identity(final) != expected_identity
                or _stat_identity(path_final) != expected_identity
            ):
                raise StorageSidecarError(f"{label} changed during semantic read")
        finally:
            os.close(descriptor)
        return

    directory_flags = flags | getattr(os, "O_DIRECTORY", 0)
    directory_fds: list[tuple[int, str]] = []
    root_fd = os.open(root, directory_flags)
    directory_fds.append((root_fd, ""))
    descriptor: int | None = None
    try:
        current_fd = root_fd
        current_relative = PurePosixPath(".")
        for component in PurePosixPath(safe).parts[:-1]:
            current_relative /= component
            current_name = current_relative.as_posix()
            child_fd = os.open(component, directory_flags, dir_fd=current_fd)
            directory_fds.append((child_fd, current_name))
            current_fd = child_fd
        for directory_fd, directory_name in directory_fds:
            recorded = directories.get(directory_name)
            if (
                not isinstance(recorded, dict)
                or _directory_identity(os.fstat(directory_fd))
                != recorded.get("identity")
            ):
                raise StorageSidecarError(
                    f"{label} parent directory differs from the tree snapshot"
                )
        descriptor = os.open(
            PurePosixPath(safe).name, flags, dir_fd=directory_fds[-1][0]
        )
        opened = os.fstat(descriptor)
        if not stat.S_ISREG(opened.st_mode) or _stat_identity(opened) != expected_identity:
            raise StorageSidecarError(f"{label} differs from the tree snapshot")
        yield descriptor, entry
        final = os.fstat(descriptor)
        path_final = os.stat(
            PurePosixPath(safe).name,
            dir_fd=directory_fds[-1][0],
            follow_symlinks=False,
        )
        if (
            _stat_identity(final) != expected_identity
            or _stat_identity(path_final) != expected_identity
        ):
            raise StorageSidecarError(f"{label} changed during semantic read")
        for directory_fd, directory_name in directory_fds:
            recorded = directories[directory_name]
            if _directory_identity(os.fstat(directory_fd)) != recorded.get("identity"):
                raise StorageSidecarError(
                    f"{label} parent directory changed during semantic read"
                )
    finally:
        if descriptor is not None:
            os.close(descriptor)
        for directory_fd, _directory_name in reversed(directory_fds):
            os.close(directory_fd)


def _snapshot_read_bytes(
    snapshot: Mapping[str, object],
    relative: object,
    *,
    label: str,
    maximum_bytes: int,
) -> bytes:
    entry = _snapshot_entry(snapshot, relative, label=label)
    expected_bytes = _strict_int(entry.get("bytes"), label=f"{label} snapshot bytes")
    if expected_bytes > maximum_bytes:
        raise StorageSidecarError(f"{label} exceeds its semantic parse size limit")
    consumed = snapshot.get("semantic_json_bytes")
    if type(consumed) is not int or consumed < 0:
        raise StorageSidecarError("run tree semantic byte counter is malformed")
    if consumed + expected_bytes > MAX_RUN_SEMANTIC_JSON_TOTAL_BYTES:
        raise StorageSidecarError("run tree semantic JSON total exceeds its hard limit")
    chunks: list[bytes] = []
    digest = hashlib.sha256()
    byte_count = 0
    with _open_snapshot_regular(snapshot, relative, label=label) as (descriptor, _entry):
        while True:
            chunk = os.read(descriptor, STREAM_CHUNK_BYTES)
            if not chunk:
                break
            chunks.append(chunk)
            digest.update(chunk)
            byte_count += len(chunk)
    if (
        byte_count != expected_bytes
        or digest.hexdigest() != entry.get("sha256")
    ):
        raise StorageSidecarError(f"{label} content differs from the tree snapshot")
    if isinstance(snapshot, dict):
        snapshot["semantic_json_bytes"] = consumed + expected_bytes
    return b"".join(chunks)


def _snapshot_json_object(
    snapshot: Mapping[str, object], relative: object, *, label: str
) -> dict[str, object]:
    value = _snapshot_json_value(snapshot, relative, label=label)
    if not isinstance(value, dict):
        raise StorageSidecarError(f"{label} root is not an object")
    return value


def _snapshot_json_value(
    snapshot: Mapping[str, object], relative: object, *, label: str
) -> object:
    raw = _snapshot_read_bytes(
        snapshot,
        relative,
        label=label,
        maximum_bytes=MAX_RUN_JSON_FILE_BYTES,
    )
    return _strict_json_bytes(raw, label=label)


def _snapshot_file_record(
    snapshot: Mapping[str, object], relative: object, *, absolute: bool = False
) -> dict[str, object]:
    safe = _safe_relative_path(relative, label="snapshot file record path")
    entry = _snapshot_entry(snapshot, safe, label="snapshot file record")
    record: dict[str, object] = {
        "bytes": entry["bytes"],
        "sha256": entry["sha256"],
    }
    if absolute:
        root = snapshot.get("root")
        if not isinstance(root, Path):
            raise StorageSidecarError("run tree snapshot root is malformed")
        record["absolute_path"] = (root / PurePosixPath(safe)).as_posix()
    else:
        record["path"] = safe
    return record


def _verified_manifest_file(
    *, snapshot: Mapping[str, object], relative: object, raw: object, label: str
) -> dict[str, object]:
    safe = _safe_relative_path(relative, label=f"{label} path")
    if not isinstance(raw, dict):
        raise StorageSidecarError(f"{label} entry is malformed: {safe}")
    _require_exact_keys(raw, {"bytes", "sha256"}, label=f"{label} entry {safe}")
    expected_bytes = _strict_int(raw.get("bytes"), label=f"{label} bytes {safe}")
    expected_hash = raw.get("sha256")
    if not _is_sha256(expected_hash):
        raise StorageSidecarError(f"{label} hash is invalid: {safe}")
    entry = _snapshot_entry(snapshot, safe, label="registered run file")
    if entry.get("bytes") != expected_bytes or entry.get("sha256") != expected_hash:
        raise StorageSidecarError(f"registered run file changed: {safe}")
    return {"path": safe, "bytes": expected_bytes, "sha256": expected_hash}


def _verify_attempt_record(
    snapshot: Mapping[str, object],
    relative: str,
    *,
    task_key: str,
    expected_task: Mapping[str, object],
    expected_record_hash: str,
) -> dict[str, object]:
    record = _snapshot_json_object(snapshot, relative, label=f"attempt record {task_key}")
    _require_exact_keys(
        record,
        {
            "schema_version",
            "created_utc",
            "attempt_number",
            "task",
            "transfer",
            "blocks",
            "record_hash",
        },
        label=f"attempt record {task_key}",
    )
    claimed = record.get("record_hash")
    unsigned = dict(record)
    unsigned.pop("record_hash", None)
    task = record.get("task")
    transfer = record.get("transfer")
    if isinstance(task, dict):
        _require_exact_keys(
            task, set(ATTEMPT_TASK_FIELDS), label=f"attempt task {task_key}"
        )
    if (
        record.get("schema_version") != 1
        or _parse_utc(record.get("created_utc"), label="attempt created_utc") is None
        or type(record.get("attempt_number")) is not int
        or record.get("attempt_number") != 0
        or not isinstance(task, dict)
        or task != dict(expected_task)
        or task.get("task_key") != task_key
        or not isinstance(transfer, dict)
        or transfer.get("status") != "ok"
        or transfer.get("completed") is not True
        or not isinstance(record.get("blocks"), list)
        or claimed != domain_hash("sacf-linux-netem-attempt-v1", unsigned)
        or claimed != expected_record_hash
    ):
        raise StorageSidecarError(f"attempt record is incomplete or invalid: {task_key}")
    return record


def _is_received_destination_payload_material(
    relative: str, *, attempt_directory: str
) -> bool:
    prefix = f"{attempt_directory}/"
    if not relative.startswith(prefix):
        return False
    basename = PurePosixPath(relative[len(prefix) :]).name
    return (
        basename == "received.bin"
        or basename.startswith("received.bin.")
        or basename in {"received.part", "received.partial", "received.tmp"}
        or (basename.startswith(".received.bin.") and basename.endswith(".tmp"))
    )


def _manifest_entries(
    snapshot: Mapping[str, object],
    manifest: Mapping[str, object],
    *,
    expected_tasks: Mapping[str, Mapping[str, object]],
) -> tuple[
    list[dict[str, object]],
    dict[str, dict[str, object]],
    dict[str, dict[str, object]],
]:
    """Verify the journal's hierarchical root/source/attempt closure."""

    raw_files = manifest.get("files")
    raw_sources = manifest.get("sources")
    raw_attempts = manifest.get("attempts")
    if (
        not isinstance(raw_files, dict)
        or not isinstance(raw_sources, dict)
        or not isinstance(raw_attempts, dict)
        or manifest.get("attempt_index") != "attempts/*/attempt-*/attempt_manifest.json"
    ):
        raise StorageSidecarError("run manifest root/source/attempt mappings are malformed")
    if set(raw_attempts) != set(expected_tasks):
        raise StorageSidecarError("run manifest attempt keys differ from dry selected tasks")
    expected_scenarios: dict[str, int] = {}
    for task_key, task in expected_tasks.items():
        scenario_id = task.get("scenario_id")
        file_size_mib = task.get("file_size_mib")
        if (
            not isinstance(scenario_id, str)
            or not scenario_id
            or type(file_size_mib) is not int
            or file_size_mib <= 0
        ):
            raise StorageSidecarError(f"dry selected task scenario is malformed: {task_key}")
        expected_bytes = file_size_mib * 1024**2
        existing = expected_scenarios.setdefault(scenario_id, expected_bytes)
        if existing != expected_bytes:
            raise StorageSidecarError("one scenario has inconsistent selected source sizes")
    if set(raw_sources) != set(expected_scenarios):
        raise StorageSidecarError("run source scenario set differs from dry selected tasks")
    registered: list[dict[str, object]] = []
    for relative, raw in raw_files.items():
        safe_root_path = _safe_relative_path(
            relative, label="root manifest path"
        )
        if safe_root_path.startswith(("sources/", "attempts/")):
            raise StorageSidecarError(
                "root manifest files cannot shadow source/attempt namespaces"
            )
        registered.append(
            _verified_manifest_file(
                snapshot=snapshot,
                relative=safe_root_path,
                raw=raw,
                label="root manifest",
            )
        )

    source_paths: set[str] = set()
    source_records: dict[str, dict[str, object]] = {}
    for scenario_id, raw in raw_sources.items():
        if not isinstance(scenario_id, str) or not scenario_id:
            raise StorageSidecarError("source scenario identity is malformed")
        if not isinstance(raw, dict):
            raise StorageSidecarError(f"source record is malformed: {scenario_id}")
        _require_exact_keys(
            raw, {"path", "bytes", "sha256"}, label=f"source record {scenario_id}"
        )
        relative = _safe_relative_path(raw.get("path"), label=f"source path {scenario_id}")
        if (
            relative != f"sources/{scenario_id}.bin"
            or relative in source_paths
            or raw.get("bytes") != expected_scenarios[scenario_id]
        ):
            raise StorageSidecarError("source paths are duplicate or outside sources/")
        source_paths.add(relative)
        source_entry = _verified_manifest_file(
            snapshot=snapshot,
            relative=relative,
            raw={"bytes": raw.get("bytes"), "sha256": raw.get("sha256")},
            label="source manifest",
        )
        registered.append(source_entry)
        source_records[scenario_id] = source_entry

    attempt_keys: set[str] = set()
    attempt_records: dict[str, dict[str, object]] = {}
    ordered_attempt_keys = sorted(
        raw_attempts,
        key=lambda key: int(expected_tasks[str(key)]["global_index"]),
    )
    for task_key in ordered_attempt_keys:
        index_rows = raw_attempts[task_key]
        if not isinstance(task_key, str) or not _is_sha256(task_key):
            raise StorageSidecarError("attempt task key is malformed")
        if not isinstance(index_rows, list) or len(index_rows) != 1:
            raise StorageSidecarError("fresh formal run must contain one attempt per task")
        index = index_rows[0]
        if not isinstance(index, dict):
            raise StorageSidecarError(f"attempt index row is malformed: {task_key}")
        _require_exact_keys(
            index,
            {
                "task_key",
                "attempt_number",
                "status",
                "completed",
                "record_hash",
                "attempt_path",
                "attempt_manifest_path",
                "attempt_manifest_sha256",
            },
            label=f"attempt index {task_key}",
        )
        expected_dir = f"attempts/{task_key}/attempt-0000"
        expected_attempt = f"{expected_dir}/attempt.json"
        expected_manifest = f"{expected_dir}/attempt_manifest.json"
        if (
            index.get("task_key") != task_key
            or type(index.get("attempt_number")) is not int
            or index.get("attempt_number") != 0
            or index.get("status") != "ok"
            or index.get("completed") is not True
            or not _is_sha256(index.get("record_hash"))
            or index.get("attempt_path") != expected_attempt
            or index.get("attempt_manifest_path") != expected_manifest
            or not _is_sha256(index.get("attempt_manifest_sha256"))
        ):
            raise StorageSidecarError(f"attempt index is incomplete or invalid: {task_key}")
        manifest_entry = _snapshot_entry(
            snapshot, expected_manifest, label="attempt manifest"
        )
        if manifest_entry.get("sha256") != index["attempt_manifest_sha256"]:
            raise StorageSidecarError(f"attempt manifest hash mismatch: {task_key}")
        expected_task = expected_tasks[task_key]
        scenario_id = str(expected_task["scenario_id"])
        source_entry = source_records[scenario_id]
        attempt_manifest = _snapshot_json_object(
            snapshot, expected_manifest, label=f"attempt manifest {task_key}"
        )
        _require_exact_keys(
            attempt_manifest,
            {"schema_version", "created_utc", "files"},
            label=f"attempt manifest {task_key}",
        )
        child_files = attempt_manifest.get("files")
        if attempt_manifest.get("schema_version") != 1 or not isinstance(child_files, dict):
            raise StorageSidecarError(f"attempt manifest schema is invalid: {task_key}")
        closure_attempt = _verify_attempt_record(
            snapshot,
            expected_attempt,
            task_key=task_key,
            expected_task=expected_task,
            expected_record_hash=str(index["record_hash"]),
        )
        closure_blocks = closure_attempt.get("blocks")
        assert isinstance(closure_blocks, list)
        files = snapshot.get("files")
        assert isinstance(files, dict)
        remaining_payload_material = sorted(
            relative
            for relative in files
            if _is_received_destination_payload_material(
                str(relative), attempt_directory=expected_dir
            )
        )
        if remaining_payload_material:
            raise StorageSidecarError(
                f"attempt destination payload material remains: {task_key}: "
                f"{remaining_payload_material}"
            )
        expected_children = set(ATTEMPT_FIXED_CHILDREN)
        expected_children.update(
            f"block_checkpoints/block-{block_id:08d}.json"
            for block_id in range(len(closure_blocks))
        )
        if expected_task.get("transport") == "quic":
            expected_children.add("client.qlog.json")
        if set(child_files) != expected_children:
            raise StorageSidecarError(
                f"attempt producer child set differs: {task_key}"
            )
        del closure_attempt
        child_entries: list[dict[str, object]] = []
        for child_relative, child_raw in child_files.items():
            safe_child = _safe_relative_path(
                child_relative, label=f"attempt child {task_key}"
            )
            child_entries.append(
                _verified_manifest_file(
                    snapshot=snapshot,
                    relative=f"{expected_dir}/{safe_child}",
                    raw=child_raw,
                    label="attempt manifest",
                )
            )
        prefix = f"{expected_dir}/"
        actual_children = {
            relative[len(prefix) :]
            for relative in files
            if relative.startswith(prefix)
            and relative != expected_manifest
        }
        if actual_children != set(child_files):
            raise StorageSidecarError(f"attempt subtree closure differs: {task_key}")
        cleanup_relative = "received_cleanup.json"
        if cleanup_relative not in child_files:
            raise StorageSidecarError(f"attempt cleanup evidence is missing: {task_key}")
        cleanup = _snapshot_json_object(
            snapshot,
            f"{expected_dir}/{cleanup_relative}",
            label=f"attempt cleanup {task_key}",
        )
        _require_exact_keys(
            cleanup,
            {"bytes", "deleted", "hash_verified", "path", "sha256"},
            label=f"attempt cleanup {task_key}",
        )
        if (
            cleanup.get("bytes") != source_entry["bytes"]
            or cleanup.get("deleted") is not True
            or cleanup.get("hash_verified") is not True
            or cleanup.get("path") != "received.bin"
            or cleanup.get("sha256") != source_entry["sha256"]
            or f"{expected_dir}/received.bin" in files
        ):
            raise StorageSidecarError(f"attempt received payload cleanup differs: {task_key}")
        for child in child_entries:
            if (
                child["bytes"] == source_entry["bytes"]
                and child["sha256"] == source_entry["sha256"]
            ):
                raise StorageSidecarError(
                    f"attempt retains a source-equivalent payload copy: {task_key}"
                )
        registered.extend(child_entries)
        registered.append(
            {
                "path": expected_manifest,
                "bytes": manifest_entry["bytes"],
                "sha256": str(index["attempt_manifest_sha256"]),
            }
        )
        attempt_keys.add(task_key)
        attempt_records[task_key] = {
            "relative": expected_attempt,
            "record_hash": index["record_hash"],
        }

    attempt_count = _strict_int(
        manifest.get("attempt_count"), label="root manifest attempt count"
    )
    failed_attempt_count = _strict_int(
        manifest.get("failed_attempt_count"), label="root manifest failed attempt count"
    )
    if attempt_count != len(attempt_keys):
        raise StorageSidecarError("root manifest attempt count differs from attempt index")
    if failed_attempt_count != 0:
        raise StorageSidecarError("root manifest reports failed attempts")
    registered.append(_snapshot_file_record(snapshot, ".runner.lock"))

    files = snapshot.get("files")
    directories = snapshot.get("directories")
    assert isinstance(files, dict) and isinstance(directories, dict)
    actual = set(files) - {"manifest.json"}
    actual_directories = set(directories) - {""}
    expected = {str(entry["path"]) for entry in registered}
    expected_directories = {
        parent.as_posix()
        for relative in expected
        for parent in PurePosixPath(relative).parents
        if parent.as_posix() != "."
    }
    if len(expected) != len(registered):
        raise StorageSidecarError("hierarchical run manifests register duplicate paths")
    if actual != expected or actual_directories != expected_directories:
        raise StorageSidecarError(
            f"run tree closure differs: missing={sorted(expected - actual)}, "
            f"extra={sorted(actual - expected)}, "
            f"missing_dirs={sorted(expected_directories - actual_directories)}, "
            f"extra_dirs={sorted(actual_directories - expected_directories)}"
        )
    return (
        sorted(registered, key=lambda row: str(row["path"])),
        attempt_records,
        source_records,
    )


def _csv_projection_bytes(
    rows: Sequence[Mapping[str, object]], *, empty_fields: Sequence[str]
) -> bytes:
    values = [dict(row) for row in rows]
    fields = list(sorted({key for row in values for key in row}) if values else empty_fields)
    stream = io.StringIO(newline="")
    if fields:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="raise")
        writer.writeheader()
        writer.writerows({key: row.get(key, "") for key in fields} for row in values)
    return b"\xef\xbb\xbf" + stream.getvalue().encode("utf-8")


def _strict_finite_number(
    value: object,
    *,
    label: str,
    minimum: float | None = 0.0,
    maximum: float | None = None,
    allow_none: bool = False,
) -> float | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StorageSidecarError(f"{label} must be a finite number")
    number = float(value)
    if (
        not math.isfinite(number)
        or (minimum is not None and number < minimum)
        or (maximum is not None and number > maximum)
    ):
        raise StorageSidecarError(f"{label} is outside its numeric domain")
    return number


def _embedded_json(value: object, *, label: str, expected_type: type) -> object:
    if not isinstance(value, str):
        raise StorageSidecarError(f"{label} must be embedded JSON text")
    parsed = _strict_json_bytes(value.encode("utf-8"), label=label)
    if not isinstance(parsed, expected_type):
        raise StorageSidecarError(f"{label} embedded JSON has the wrong root type")
    return parsed


def _optional_sha256(value: object, *, label: str) -> None:
    if value is not None and not _is_sha256(value):
        raise StorageSidecarError(f"{label} must be null or SHA-256")


def _validate_source_receipt_hashes(
    snapshot: Mapping[str, object],
    *,
    source: Mapping[str, object],
    blocks: Sequence[Mapping[str, object]],
    task_key: str,
) -> None:
    relative = source.get("path")
    entry = _snapshot_entry(snapshot, relative, label=f"attempt source {task_key}")
    expected_bytes = _strict_int(source.get("bytes"), label="source bytes", minimum=1)
    whole_digest = hashlib.sha256()
    total = 0
    with _open_snapshot_regular(
        snapshot, relative, label=f"attempt source {task_key}"
    ) as (descriptor, _entry):
        for expected_block_id, block in enumerate(blocks):
            remaining = _strict_int(
                block.get("plain_bytes"),
                label=f"attempt block {expected_block_id} plain bytes",
                minimum=1,
            )
            block_digest = hashlib.sha256()
            while remaining:
                chunk = os.read(descriptor, min(STREAM_CHUNK_BYTES, remaining))
                if not chunk:
                    raise StorageSidecarError(
                        f"source ended before receipt block {expected_block_id}: {task_key}"
                    )
                remaining -= len(chunk)
                total += len(chunk)
                whole_digest.update(chunk)
                block_digest.update(chunk)
            if block_digest.hexdigest() != block.get("receipt_block_sha256"):
                raise StorageSidecarError(
                    f"receipt block hash differs from source slice: {task_key}:{expected_block_id}"
                )
        if os.read(descriptor, 1):
            raise StorageSidecarError(f"receipt blocks do not exhaust source: {task_key}")
    if (
        total != expected_bytes
        or entry.get("bytes") != expected_bytes
        or whole_digest.hexdigest() != source.get("sha256")
        or entry.get("sha256") != source.get("sha256")
    ):
        raise StorageSidecarError(f"source stream/manifest binding differs: {task_key}")


def _validate_netem_command_projection(
    snapshot: Mapping[str, object],
    *,
    task_key: str,
    intended_segments: Sequence[Mapping[str, object]],
    schedule_events: Sequence[Mapping[str, object]],
    namespaces: Mapping[str, str],
) -> None:
    relative = f"attempts/{task_key}/attempt-0000/netem_commands.json"
    rows = _snapshot_json_value(
        snapshot, relative, label=f"attempt netem commands {task_key}"
    )
    if (
        not isinstance(rows, list)
        or len(rows) != len(intended_segments)
        or not schedule_events
    ):
        raise StorageSidecarError(f"attempt netem command count differs: {task_key}")
    router = namespaces.get("router")
    if not isinstance(router, str) or not router:
        raise StorageSidecarError(f"attempt router namespace is malformed: {task_key}")
    directions = ("server_to_client", "client_to_server")
    anchor_attestation = schedule_events[0].get("condition_attestation")
    if not isinstance(anchor_attestation, dict):
        raise StorageSidecarError(f"attempt netem attestation is malformed: {task_key}")
    qdisc_evidence = anchor_attestation.get("qdisc_seed_attestation")
    seed_capability = anchor_attestation.get("seed_capability")
    tc_binary = seed_capability.get("tc_binary") if isinstance(seed_capability, dict) else None
    if (
        not isinstance(qdisc_evidence, dict)
        or set(qdisc_evidence) != set(directions)
        or not isinstance(tc_binary, str)
        or not PurePosixPath(tc_binary).is_absolute()
    ):
        raise StorageSidecarError(f"attempt netem command anchors differ: {task_key}")
    from sacf_rl.experiments.netem import LinuxNetemTopology

    for index, (row, intended) in enumerate(
        zip(rows, intended_segments, strict=True)
    ):
        if not isinstance(row, dict):
            raise StorageSidecarError(f"attempt netem command row is malformed: {task_key}")
        _require_exact_keys(
            row,
            {"segment", "netem_seed", "commands"},
            label=f"attempt netem command {task_key}:{index}",
        )
        netem_seed = _strict_int(
            intended.get("netem_seed"), label="intended netem command seed", minimum=1
        )
        directional_seeds = LinuxNetemTopology.directional_seeds(netem_seed)
        if index < len(schedule_events):
            event_attestation = schedule_events[index].get("condition_attestation")
            event_condition = (
                event_attestation.get("condition")
                if isinstance(event_attestation, dict)
                else None
            )
            if (
                not isinstance(event_condition, dict)
                or event_condition.get("directional_seeds") != directional_seeds
            ):
                raise StorageSidecarError(
                    f"attempt netem directional seeds differ: {task_key}:{index}"
                )
        conditions = intended.get("conditions")
        if not isinstance(conditions, dict):
            raise StorageSidecarError(f"attempt intended netem conditions differ: {task_key}")
        common = [
            "root", "netem", "limit", "20000",
            "rate", f"{float(conditions['bandwidth_mbps']):.6f}mbit",
            "delay", f"{float(conditions['delay_ms']):.3f}ms",
            f"{float(conditions['jitter_ms']):.3f}ms",
            "loss", "random", f"{float(conditions['loss_rate']) * 100:.6f}%",
            "25%", "reorder", f"{float(conditions['reorder_rate']) * 100:.6f}%",
            "duplicate", f"{float(conditions['duplicate_rate']) * 100:.6f}%",
        ]
        expected_commands: list[str] = []
        for direction in directions:
            qdisc_row = qdisc_evidence.get(direction)
            seed = directional_seeds.get(direction)
            if (
                not isinstance(qdisc_row, dict)
                or not isinstance(qdisc_row.get("interface"), str)
                or type(seed) is not int
                or seed < 1
            ):
                raise StorageSidecarError(
                    f"attempt netem directional command differs: {task_key}:{index}"
                )
            expected_commands.append(
                shlex.join(
                    [
                        "/usr/bin/ip", "netns", "exec", router, tc_binary,
                        "qdisc", "replace", "dev", str(qdisc_row["interface"]),
                        *common, "seed", str(seed),
                    ]
                )
            )
        if row != {
            "segment": index,
            "netem_seed": intended.get("netem_seed"),
            "commands": expected_commands,
        }:
            raise StorageSidecarError(
                f"attempt netem command projection differs: {task_key}:{index}"
            )


def _validate_scenario_schedule_evidence(
    snapshot: Mapping[str, object],
    *,
    task_key: str,
    task: Mapping[str, object],
    expected_segments: Sequence[object],
    applied_segments: Sequence[object],
    environment: Mapping[str, object],
    namespaces: Mapping[str, str],
    expected_offloads: object,
    expected_tc_hash: str,
) -> tuple[str, list[dict[str, object]]]:
    base = f"attempts/{task_key}/attempt-0000"
    scenario = _snapshot_json_object(
        snapshot, f"{base}/scenario.json", label=f"attempt scenario {task_key}"
    )
    _require_exact_keys(
        scenario,
        {
            "scenario_id", "condition_hash", "condition_hash_domain",
            "netem_schedule_hash", "netem_schedule_hash_domain", "domain_label",
            "comparison_seed", "condition", "netem_schedule",
        },
        label=f"attempt scenario {task_key}",
    )
    condition = scenario.get("condition")
    descriptor = scenario.get("netem_schedule")
    if not isinstance(condition, dict) or not isinstance(descriptor, dict):
        raise StorageSidecarError(f"scenario evidence is malformed: {task_key}")
    _require_exact_keys(
        condition,
        {
            "execution_scope", "domain_label", "network_profile", "file_size_mib",
            "file_size_bytes", "data_type", "compressibility", "entropy_bits",
            "transport", "repetition", "comparison_seed", "superblock_size",
            "netem_schedule_hash", "netem_schedule_hash_domain",
        },
        label=f"scenario condition {task_key}",
    )
    _require_exact_keys(
        descriptor,
        {"profile", "comparison_seed", "segments"},
        label=f"scenario schedule {task_key}",
    )
    schedule_hash = domain_hash("sacf-linux-netem-schedule-v1", descriptor)
    condition_hash = domain_hash("sacf-real-protocol-condition-v1", condition)
    scenario_id = f"linux-netem-{condition_hash}"
    task_condition_fields = {
        "domain_label": "domain_label",
        "network_profile": "network_profile",
        "file_size_mib": "file_size_mib",
        "data_type": "data_type",
        "transport": "transport",
        "repetition": "repetition",
        "comparison_seed": "comparison_seed",
    }
    if (
        scenario.get("scenario_id") != scenario_id
        or scenario_id != task.get("scenario_id")
        or scenario.get("condition_hash") != condition_hash
        or condition_hash != task.get("condition_hash")
        or scenario.get("condition_hash_domain") != "sacf-real-protocol-condition-v1"
        or scenario.get("netem_schedule_hash") != schedule_hash
        or scenario.get("netem_schedule_hash_domain") != "sacf-linux-netem-schedule-v1"
        or scenario.get("domain_label") != task.get("domain_label")
        or scenario.get("comparison_seed") != task.get("comparison_seed")
        or condition.get("execution_scope") != "linux_three_namespace_netem"
        or condition.get("file_size_bytes")
        != int(task["file_size_mib"]) * 1024**2
        or condition.get("netem_schedule_hash") != schedule_hash
        or condition.get("netem_schedule_hash_domain")
        != "sacf-linux-netem-schedule-v1"
        or descriptor.get("profile") != task.get("network_profile")
        or descriptor.get("comparison_seed") != task.get("comparison_seed")
        or any(condition.get(name) != task.get(task_name) for name, task_name in task_condition_fields.items())
    ):
        raise StorageSidecarError(f"scenario/task/hash binding differs: {task_key}")
    _strict_int(condition.get("superblock_size"), label="scenario superblock size", minimum=1)
    _strict_finite_number(
        condition.get("compressibility"),
        label="scenario compressibility",
        minimum=0.0,
        maximum=1.0,
    )
    _strict_finite_number(
        condition.get("entropy_bits"),
        label="scenario entropy bits",
        minimum=0.0,
        maximum=8.0,
    )
    raw_segments = descriptor.get("segments")
    if not isinstance(raw_segments, list) or not raw_segments:
        raise StorageSidecarError(f"scenario schedule segments are missing: {task_key}")
    intended: list[dict[str, object]] = []
    previous_end = 0.0
    for index, raw_segment in enumerate(raw_segments):
        if not isinstance(raw_segment, dict):
            raise StorageSidecarError(f"scenario schedule segment is malformed: {task_key}")
        _require_exact_keys(
            raw_segment,
            {"segment", "start_s", "end_s", "netem_seed", "conditions"},
            label=f"scenario schedule segment {task_key}:{index}",
        )
        start = _strict_finite_number(
            raw_segment.get("start_s"), label="scenario segment start"
        )
        end = _strict_finite_number(
            raw_segment.get("end_s"), label="scenario segment end", minimum=0.000000001
        )
        segment = _strict_int(raw_segment.get("segment"), label="scenario segment index")
        seed = _strict_int(raw_segment.get("netem_seed"), label="scenario netem seed", minimum=1)
        expected_seed = ((int(task["comparison_seed"]) + index) % 2_147_483_647) + 1
        conditions = raw_segment.get("conditions")
        if not isinstance(conditions, dict) or set(conditions) != set(
            NETEM_CONDITION_TO_BLOCK_FIELD
        ):
            raise StorageSidecarError(f"scenario segment conditions differ: {task_key}")
        if (
            start is None
            or end is None
            or segment != index
            or not math.isclose(start, previous_end, abs_tol=1e-12)
            or end <= start
            or seed != expected_seed
        ):
            raise StorageSidecarError(f"scenario schedule sequence differs: {task_key}")
        for name in NETEM_CONDITION_TO_BLOCK_FIELD:
            _strict_finite_number(
                conditions.get(name), label=f"scenario segment condition {name}"
            )
        intended.append(raw_segment)
        previous_end = end
    if list(expected_segments) != list(range(len(intended))):
        raise StorageSidecarError(
            f"transfer expected netem segments differ from scenario: {task_key}"
        )
    raw_applied = _snapshot_json_value(
        snapshot,
        f"{base}/netem_schedule.json",
        label=f"applied netem schedule {task_key}",
    )
    if not isinstance(raw_applied, list) or len(raw_applied) != len(applied_segments):
        raise StorageSidecarError(f"applied netem schedule count differs: {task_key}")
    events: list[dict[str, object]] = []
    first_monotonic: int | None = None
    for index, (raw_event, applied_segment) in enumerate(
        zip(raw_applied, applied_segments, strict=True)
    ):
        if not isinstance(raw_event, dict):
            raise StorageSidecarError(f"applied netem event is malformed: {task_key}")
        _require_exact_keys(
            raw_event,
            {
                "segment", "scheduled_start_s", "applied_elapsed_s",
                "applied_monotonic_ns", "applied_wall_time_ns", "netem_seed",
                "conditions", "condition_attestation",
            },
            label=f"applied netem event {task_key}:{index}",
        )
        segment = _strict_int(raw_event.get("segment"), label="applied netem segment")
        monotonic = _strict_int(
            raw_event.get("applied_monotonic_ns"),
            label="applied netem monotonic time",
            minimum=1,
        )
        _strict_int(
            raw_event.get("applied_wall_time_ns"),
            label="applied netem wall time",
            minimum=1,
        )
        elapsed = _strict_finite_number(
            raw_event.get("applied_elapsed_s"), label="applied netem elapsed"
        )
        intended_segment = intended[index]
        if first_monotonic is None:
            first_monotonic = monotonic
        if (
            segment != applied_segment
            or segment != index
            or raw_event.get("scheduled_start_s") != intended_segment["start_s"]
            or raw_event.get("netem_seed") != intended_segment["netem_seed"]
            or raw_event.get("conditions") != intended_segment["conditions"]
            or not isinstance(raw_event.get("condition_attestation"), dict)
            or elapsed is None
            or not math.isclose(
                elapsed, (monotonic - first_monotonic) / 1_000_000_000, abs_tol=1e-12
            )
            or (events and monotonic <= int(events[-1]["applied_monotonic_ns"]))
        ):
            raise StorageSidecarError(f"applied netem event binding differs: {task_key}")
        from sacf_rl.online.evaluation_builder import _verify_condition_attestation

        try:
            attested_seed, _directional_seeds, attested_tc_hash = (
                _verify_condition_attestation(
                    raw_event.get("condition_attestation"),
                    environment=environment,
                    namespaces=namespaces,
                    expected_offloads=expected_offloads,
                    expected_tc_hash=expected_tc_hash,
                    artifact=f"attempt {task_key} segment {index}",
                )
            )
        except ValueError as exc:
            raise StorageSidecarError(
                f"applied netem condition attestation differs: {task_key}:{index}"
            ) from exc
        attested_condition = raw_event["condition_attestation"].get("condition")
        if (
            attested_seed != raw_event.get("netem_seed")
            or attested_tc_hash != expected_tc_hash
            or not isinstance(attested_condition, dict)
            or attested_condition.get("conditions") != raw_event.get("conditions")
        ):
            raise StorageSidecarError(
                f"applied netem condition/seed binding differs: {task_key}:{index}"
            )
        events.append(raw_event)
    _validate_netem_command_projection(
        snapshot,
        task_key=task_key,
        intended_segments=intended,
        schedule_events=events,
        namespaces=namespaces,
    )
    return schedule_hash, events


def _validate_profile_exposure(
    *,
    expected: Sequence[object],
    applied: Sequence[object],
    observed: Sequence[object],
    profile_complete: object,
    dynamic_eligible: object,
    task_key: str,
) -> None:
    expected_values = list(expected)
    applied_values = list(applied)
    observed_values = list(observed)
    complete = (
        bool(expected_values)
        and expected_values == applied_values == observed_values
    )
    if (
        not expected_values
        or expected_values != list(range(len(expected_values)))
        or applied_values != expected_values[: len(applied_values)]
        or not set(observed_values) <= set(applied_values)
        or type(profile_complete) is not bool
        or type(dynamic_eligible) is not bool
        or profile_complete is not complete
        or dynamic_eligible is not complete
    ):
        raise StorageSidecarError(
            f"transfer profile exposure/dynamic claim differs: {task_key}"
        )


def _validate_netem_block_evidence(
    block: Mapping[str, object],
    *,
    applied_segments: Sequence[object],
    schedule_events: Sequence[Mapping[str, object]],
    task_key: str,
) -> set[int]:
    overlaps = _embedded_json(
        block.get("netem_segment_overlap"),
        label="netem segment overlap",
        expected_type=list,
    )
    weighted = _embedded_json(
        block.get("netem_conditions"),
        label="netem conditions",
        expected_type=dict,
    )
    assert isinstance(overlaps, list) and isinstance(weighted, dict)
    condition_fields = set(NETEM_CONDITION_TO_BLOCK_FIELD)
    if not overlaps or set(weighted) != condition_fields:
        raise StorageSidecarError(f"netem overlap/condition shape differs: {task_key}")
    block_start = _strict_int(
        block.get("block_start_monotonic_ns"), label="netem block start"
    )
    block_end = _strict_int(
        block.get("block_end_monotonic_ns"), label="netem block end"
    )
    duration_ns = block_end - block_start
    if duration_ns <= 0:
        raise StorageSidecarError(f"netem block duration is invalid: {task_key}")
    expected_overlaps: list[tuple[int, int, Mapping[str, object]]] = []
    for index, event in enumerate(schedule_events):
        event_start = int(event["applied_monotonic_ns"])
        event_end = (
            int(schedule_events[index + 1]["applied_monotonic_ns"])
            if index + 1 < len(schedule_events)
            else block_end
        )
        overlap_ns = max(min(block_end, event_end) - max(block_start, event_start), 0)
        if overlap_ns:
            event_conditions = event.get("conditions")
            if not isinstance(event_conditions, dict):
                raise StorageSidecarError(f"applied netem conditions are malformed: {task_key}")
            expected_overlaps.append((int(event["segment"]), overlap_ns, event_conditions))
    if len(expected_overlaps) != len(overlaps):
        raise StorageSidecarError(f"netem schedule replay coverage differs: {task_key}")
    allowed = set(applied_segments)
    segments: list[int] = []
    covered_ns = 0
    weighted_totals = {field: 0.0 for field in condition_fields}
    for index, (raw_overlap, expected_overlap) in enumerate(
        zip(overlaps, expected_overlaps, strict=True)
    ):
        if not isinstance(raw_overlap, dict):
            raise StorageSidecarError(f"netem overlap entry is malformed: {task_key}")
        _require_exact_keys(
            raw_overlap,
            {"segment", "overlap_ns", "overlap_s", "fraction", "conditions"},
            label=f"netem overlap entry {task_key}:{index}",
        )
        segment = _strict_int(
            raw_overlap.get("segment"), label="netem overlap segment"
        )
        overlap_ns = _strict_int(
            raw_overlap.get("overlap_ns"), label="netem overlap nanoseconds", minimum=1
        )
        overlap_s = _strict_finite_number(
            raw_overlap.get("overlap_s"), label="netem overlap seconds", minimum=0.000000001
        )
        fraction = _strict_finite_number(
            raw_overlap.get("fraction"),
            label="netem overlap fraction",
            minimum=0.000000001,
            maximum=1.0,
        )
        conditions = raw_overlap.get("conditions")
        if not isinstance(conditions, dict) or set(conditions) != condition_fields:
            raise StorageSidecarError(f"netem overlap conditions differ: {task_key}")
        if (
            segment not in allowed
            or segment != expected_overlap[0]
            or overlap_ns != expected_overlap[1]
            or conditions != expected_overlap[2]
            or overlap_s is None
            or fraction is None
            or not math.isclose(overlap_s, overlap_ns / 1_000_000_000, abs_tol=1e-12)
            or not math.isclose(fraction, overlap_ns / duration_ns, abs_tol=1e-12)
        ):
            raise StorageSidecarError(f"netem overlap semantics differ: {task_key}")
        segments.append(segment)
        covered_ns += overlap_ns
        for field in condition_fields:
            condition = _strict_finite_number(
                conditions.get(field), label=f"netem overlap condition {field}"
            )
            assert condition is not None
            weighted_totals[field] += condition * overlap_ns
    if (
        covered_ns != duration_ns
        or segments != list(range(segments[0], segments[-1] + 1))
        or not math.isclose(
            sum(float(item["fraction"]) for item in overlaps), 1.0, abs_tol=1e-12
        )
    ):
        raise StorageSidecarError(f"netem overlap coverage differs: {task_key}")
    active = block.get("netem_segment")
    if (len(segments) == 1 and active != segments[0]) or (
        len(segments) > 1 and active != "mixed"
    ):
        raise StorageSidecarError(f"netem active segment differs: {task_key}")
    for condition_field, block_field in NETEM_CONDITION_TO_BLOCK_FIELD.items():
        expected = weighted_totals[condition_field] / covered_ns
        actual_weighted = _strict_finite_number(
            weighted.get(condition_field), label=f"netem weighted condition {condition_field}"
        )
        actual_block = _strict_finite_number(
            block.get(block_field), label=f"netem block condition {block_field}"
        )
        if (
            actual_weighted is None
            or actual_block is None
            or not math.isclose(actual_weighted, expected, rel_tol=1e-12, abs_tol=1e-12)
            or not math.isclose(actual_block, expected, rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise StorageSidecarError(f"netem weighted conditions differ: {task_key}")
    return set(segments)


def _qlog_hex(
    value: object,
    *,
    label: str,
    maximum_characters: int,
    allow_empty: bool = False,
) -> None:
    if (
        not isinstance(value, str)
        or (not value and not allow_empty)
        or len(value) > maximum_characters
        or len(value) % 2 != 0
        or re.fullmatch(r"[0-9a-f]*", value) is None
    ):
        raise StorageSidecarError(f"{label} is not bounded lowercase hexadecimal")


def _validate_qlog_frame(value: object, *, label: str) -> None:
    if not isinstance(value, dict):
        raise StorageSidecarError(f"{label} is not an object")
    frame_type = value.get("frame_type")
    if not isinstance(frame_type, str):
        raise StorageSidecarError(f"{label} frame_type is malformed")

    exact_fields: dict[str, set[str]] = {
        "ack": {"ack_delay", "acked_ranges", "frame_type"},
        "crypto": {"frame_type", "length", "offset"},
        "handshake_done": {"frame_type"},
        "max_data": {"frame_type", "maximum"},
        "max_stream_data": {"frame_type", "maximum", "stream_id"},
        "new_connection_id": {
            "connection_id", "frame_type", "length", "reset_token",
            "retire_prior_to", "sequence_number",
        },
        "padding": {"frame_type"},
        "ping": {"frame_type"},
        "stream": {"fin", "frame_type", "length", "offset", "stream_id"},
    }
    if frame_type == "connection_close":
        base = {
            "error_code", "error_space", "frame_type", "raw_error_code", "reason",
        }
        actual = set(value)
        if actual != base:
            raise StorageSidecarError(f"{label} connection-close fields differ")
        if value.get("error_space") not in {"application", "transport"}:
            raise StorageSidecarError(f"{label} error space differs")
        reason = value.get("reason")
        if not isinstance(reason, str) or len(reason) > 1024 or "\x00" in reason:
            raise StorageSidecarError(f"{label} reason is malformed")
        for field in ("error_code", "raw_error_code"):
            _strict_int(value.get(field), label=f"{label} {field}")
        return
    expected = exact_fields.get(frame_type)
    if expected is None:
        raise StorageSidecarError(f"{label} frame type is not produced by aioquic QUIC")
    _require_exact_keys(value, expected, label=label)

    if frame_type == "ack":
        _strict_finite_number(value.get("ack_delay"), label=f"{label} ack delay")
        ranges = value.get("acked_ranges")
        if not isinstance(ranges, list) or len(ranges) > 4096:
            raise StorageSidecarError(f"{label} ACK ranges are malformed")
        for index, item in enumerate(ranges):
            if not isinstance(item, list) or len(item) != 2:
                raise StorageSidecarError(f"{label} ACK range {index} is malformed")
            start = _strict_int(item[0], label=f"{label} ACK range start")
            end = _strict_int(item[1], label=f"{label} ACK range end")
            if end < start:
                raise StorageSidecarError(f"{label} ACK range is reversed")
        return
    if frame_type == "new_connection_id":
        _qlog_hex(
            value.get("connection_id"),
            label=f"{label} connection id",
            maximum_characters=40,
        )
        _qlog_hex(
            value.get("reset_token"),
            label=f"{label} reset token",
            maximum_characters=32,
        )
        for field in ("length", "retire_prior_to", "sequence_number"):
            _strict_int(value.get(field), label=f"{label} {field}")
        if value["length"] * 2 != len(value["connection_id"]):
            raise StorageSidecarError(f"{label} connection-id length differs")
        return
    if frame_type == "stream":
        if type(value.get("fin")) is not bool:
            raise StorageSidecarError(f"{label} fin flag is not boolean")
    for field in expected - {"frame_type", "fin"}:
        _strict_int(value.get(field), label=f"{label} {field}")


def _validate_qlog_event(value: object, *, label: str) -> None:
    if not isinstance(value, dict):
        raise StorageSidecarError(f"{label} is not an object")
    _require_exact_keys(value, {"data", "name", "time"}, label=label)
    name = value.get("name")
    data = value.get("data")
    if not isinstance(name, str) or not isinstance(data, dict):
        raise StorageSidecarError(f"{label} name/data are malformed")
    _strict_finite_number(value.get("time"), label=f"{label} time", minimum=0.0)

    if name == "transport:version_information":
        _require_exact_keys(data, {"chosen_version", "client_versions"}, label=label)
        if data != {"chosen_version": 1, "client_versions": [1]}:
            raise StorageSidecarError(f"{label} QUIC v1 negotiation differs")
        return
    if name == "transport:alpn_information":
        _require_exact_keys(data, {"client_alpns"}, label=label)
        if data.get("client_alpns") != ["sacf-rl/2"]:
            raise StorageSidecarError(f"{label} ALPN differs")
        return
    if name == "transport:parameters_set":
        base = {
            "ack_delay_exponent", "active_connection_id_limit",
            "disable_active_migration", "initial_max_data",
            "initial_max_stream_data_bidi_local",
            "initial_max_stream_data_bidi_remote", "initial_max_stream_data_uni",
            "initial_max_streams_bidi", "initial_max_streams_uni",
            "initial_source_connection_id", "max_ack_delay", "max_idle_timeout",
            "owner",
        }
        optional_remote = {"original_destination_connection_id", "stateless_reset_token"}
        owner = data.get("owner")
        expected_fields = base | optional_remote if owner == "remote" else base
        if owner not in {"local", "remote"} or set(data) != expected_fields:
            raise StorageSidecarError(f"{label} transport-parameter fields differ")
        if type(data.get("disable_active_migration")) is not bool:
            raise StorageSidecarError(f"{label} migration flag is not boolean")
        for field in base - {
            "owner", "disable_active_migration", "initial_source_connection_id",
            "max_ack_delay", "max_idle_timeout",
        }:
            _strict_int(data.get(field), label=f"{label} {field}")
        for field in ("max_ack_delay", "max_idle_timeout"):
            _strict_finite_number(data.get(field), label=f"{label} {field}")
        _qlog_hex(
            data.get("initial_source_connection_id"),
            label=f"{label} initial source CID",
            maximum_characters=40,
        )
        if "original_destination_connection_id" in data:
            _qlog_hex(
                data.get("original_destination_connection_id"),
                label=f"{label} original destination CID",
                maximum_characters=40,
            )
            _qlog_hex(
                data.get("stateless_reset_token"),
                label=f"{label} stateless reset token",
                maximum_characters=32,
            )
        return
    if name in {"security:key_retired", "security:key_updated"}:
        _require_exact_keys(data, {"key_type", "trigger"}, label=label)
        if data.get("key_type") not in {
            "client_handshake_secret", "server_handshake_secret",
            "client_1rtt_secret", "server_1rtt_secret",
        } or data.get("trigger") != "tls":
            raise StorageSidecarError(f"{label} key transition differs")
        return
    if name == "connectivity:spin_bit_updated":
        _require_exact_keys(data, {"state"}, label=label)
        if type(data.get("state")) is not bool:
            raise StorageSidecarError(f"{label} spin state is not boolean")
        return
    if name == "recovery:metrics_updated":
        required = {"bytes_in_flight", "cwnd"}
        optional = {"latest_rtt", "min_rtt", "rtt_variance", "smoothed_rtt", "ssthresh"}
        if not required <= set(data) or not set(data) <= required | optional:
            raise StorageSidecarError(f"{label} recovery metric fields differ")
        for field, item in data.items():
            _strict_finite_number(item, label=f"{label} {field}")
        return
    if name == "recovery:packet_lost":
        _require_exact_keys(data, {"packet_number", "type"}, label=label)
        _strict_int(data.get("packet_number"), label=f"{label} packet number")
        if data.get("type") not in {"initial", "handshake", "1RTT"}:
            raise StorageSidecarError(f"{label} packet type differs")
        return
    if name in {"transport:datagrams_received", "transport:datagrams_sent"}:
        _require_exact_keys(data, {"count", "raw"}, label=label)
        if data.get("count") != 1:
            raise StorageSidecarError(f"{label} datagram count differs")
        raw = data.get("raw")
        if not isinstance(raw, list) or len(raw) != 1 or not isinstance(raw[0], dict):
            raise StorageSidecarError(f"{label} raw datagram shape differs")
        _require_exact_keys(raw[0], {"length", "payload_length"}, label=label)
        length = _strict_int(raw[0].get("length"), label=f"{label} length", minimum=1)
        payload = _strict_int(
            raw[0].get("payload_length"), label=f"{label} payload length", minimum=1
        )
        if length != payload + 8:
            raise StorageSidecarError(f"{label} UDP framing length differs")
        return
    if name == "transport:packet_dropped":
        _require_exact_keys(data, {"raw", "trigger"}, label=label)
        if data.get("trigger") not in {"header_parse_error", "key_unavailable"}:
            raise StorageSidecarError(f"{label} drop trigger differs")
        raw = data.get("raw")
        if not isinstance(raw, dict):
            raise StorageSidecarError(f"{label} dropped packet raw shape differs")
        _require_exact_keys(raw, {"length"}, label=label)
        _strict_int(raw.get("length"), label=f"{label} length", minimum=1)
        return
    if name in {"transport:packet_received", "transport:packet_sent"}:
        _require_exact_keys(data, {"frames", "header", "raw"}, label=label)
        frames = data.get("frames")
        header = data.get("header")
        raw = data.get("raw")
        if (
            not isinstance(frames, list)
            or len(frames) > 4096
            or not isinstance(header, dict)
            or not isinstance(raw, dict)
        ):
            raise StorageSidecarError(f"{label} packet structure differs")
        _require_exact_keys(
            header, {"dcid", "packet_number", "packet_type", "scid"}, label=label
        )
        _strict_int(header.get("packet_number"), label=f"{label} packet number")
        if header.get("packet_type") not in {"initial", "handshake", "1RTT"}:
            raise StorageSidecarError(f"{label} packet type differs")
        for field in ("dcid", "scid"):
            _qlog_hex(
                header.get(field),
                label=f"{label} {field}",
                maximum_characters=40,
                allow_empty=True,
            )
        _require_exact_keys(raw, {"length"}, label=label)
        _strict_int(raw.get("length"), label=f"{label} length", minimum=1)
        for index, frame in enumerate(frames):
            _validate_qlog_frame(frame, label=f"{label} frame {index}")
        return
    raise StorageSidecarError(f"{label} event name is not produced by formal aioquic")


def _validate_qlog_stream(
    snapshot: Mapping[str, object], *, relative: str, task_key: str
) -> None:
    label = f"attempt qlog {task_key}"
    with _open_snapshot_regular(snapshot, relative, label=label) as (descriptor, _entry):
        with os.fdopen(os.dup(descriptor), "rb", buffering=STREAM_CHUNK_BYTES) as stream:
            def require_line(expected: bytes) -> None:
                observed = stream.readline(MAX_QLOG_EVENT_BYTES + 1)
                if observed != expected:
                    raise StorageSidecarError(f"{label} canonical structure differs")

            require_line(b"{\n")
            require_line(b'  "qlog_format": "JSON",\n')
            require_line(b'  "qlog_version": "0.3",\n')
            require_line(b'  "traces": [\n')
            require_line(b"    {\n")
            require_line(b'      "common_fields": {\n')
            odcid_line = stream.readline(MAX_QLOG_EVENT_BYTES + 1)
            match = re.fullmatch(rb'        "ODCID": "([0-9a-f]{16})"\n', odcid_line)
            if match is None:
                raise StorageSidecarError(f"{label} ODCID differs")
            require_line(b"      },\n")
            require_line(b'      "events": [\n')
            event_count = 0
            while True:
                first = stream.readline(MAX_QLOG_EVENT_BYTES + 1)
                if first != b"        {\n":
                    raise StorageSidecarError(f"{label} event framing differs")
                chunks = [first]
                total = len(first)
                last_event = False
                while True:
                    line = stream.readline(MAX_QLOG_EVENT_BYTES + 1)
                    if not line:
                        raise StorageSidecarError(f"{label} event is truncated")
                    total += len(line)
                    if total > MAX_QLOG_EVENT_BYTES:
                        raise StorageSidecarError(f"{label} event exceeds bounded size")
                    chunks.append(line)
                    if line in {b"        },\n", b"        }\n"}:
                        last_event = line == b"        }\n"
                        break
                deindented = b"".join(line[8:] for line in chunks)
                if deindented.endswith(b"},\n"):
                    deindented = deindented[:-2] + b"\n"
                event = _strict_json_bytes(
                    deindented, label=f"{label} event {event_count}"
                )
                canonical = (
                    json.dumps(
                        event,
                        ensure_ascii=False,
                        allow_nan=False,
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n"
                ).encode("utf-8")
                if deindented != canonical:
                    raise StorageSidecarError(
                        f"{label} event {event_count} is not canonical producer JSON"
                    )
                _validate_qlog_event(event, label=f"{label} event {event_count}")
                event_count += 1
                if last_event:
                    break
            if event_count == 0:
                raise StorageSidecarError(f"{label} contains no producer events")
            for expected in (
                b"      ],\n",
                b'      "vantage_point": {\n',
                b'        "name": "aioquic",\n',
                b'        "type": "client"\n',
                b"      }\n",
                b"    }\n",
                b"  ]\n",
                b"}\n",
            ):
                require_line(expected)
            if stream.read(1) != b"":
                raise StorageSidecarError(f"{label} has trailing bytes")


def _validate_attempt_auxiliary_artifacts(
    snapshot: Mapping[str, object],
    *,
    task_key: str,
    transfer: Mapping[str, object],
    client: Mapping[str, object],
    server: Mapping[str, object],
    blocks: Sequence[Mapping[str, object]],
) -> None:
    base = f"attempts/{task_key}/attempt-0000"
    client_log = _snapshot_json_value(
        snapshot, f"{base}/client.stdout.log", label=f"attempt client stdout {task_key}"
    )
    server_log = _snapshot_json_value(
        snapshot, f"{base}/server.log", label=f"attempt server log {task_key}"
    )
    if client_log != dict(client) or server_log != dict(server):
        raise StorageSidecarError(f"endpoint log/result projection differs: {task_key}")

    transitions = client.get("transitions")
    decisions = client.get("decisions")
    block_records = client.get("block_records")
    outcomes = client.get("outcome_snapshots")
    if not all(
        isinstance(value, list) and len(value) == len(blocks)
        for value in (transitions, decisions, block_records, outcomes)
    ):
        raise StorageSidecarError(f"client checkpoint collections differ: {task_key}")
    assert isinstance(transitions, list)
    assert isinstance(decisions, list)
    assert isinstance(block_records, list)
    assert isinstance(outcomes, list)
    trajectory_raw = _snapshot_read_bytes(
        snapshot,
        f"{base}/transitions.jsonl",
        label=f"attempt transitions {task_key}",
        maximum_bytes=MAX_RUN_JSON_FILE_BYTES,
    )
    trajectory_lines = trajectory_raw.splitlines()
    if len(trajectory_lines) != len(transitions) or any(
        _strict_json_bytes(line, label=f"attempt transition {task_key}:{index}")
        != transitions[index]
        for index, line in enumerate(trajectory_lines)
    ):
        raise StorageSidecarError(f"trajectory/client projection differs: {task_key}")

    pre_telemetry = _snapshot_json_object(
        snapshot, f"{base}/pre_telemetry.json", label=f"attempt pre telemetry {task_key}"
    )
    if pre_telemetry != client.get("pre_telemetry"):
        raise StorageSidecarError(f"pre-telemetry/client projection differs: {task_key}")
    checkpoint_timing = client.get("timing")
    if not isinstance(checkpoint_timing, dict):
        raise StorageSidecarError(f"client checkpoint timing differs: {task_key}")
    checkpoint_timing = {
        key: value
        for key, value in checkpoint_timing.items()
        if key
        not in {
            "client_transfer_end_monotonic_ns",
            "client_transfer_end_wall_time_ns",
        }
    }
    for block_id in range(len(blocks)):
        checkpoint = _snapshot_json_object(
            snapshot,
            f"{base}/block_checkpoints/block-{block_id:08d}.json",
            label=f"attempt block checkpoint {task_key}:{block_id}",
        )
        expected_checkpoint = {
            "evidence_schema_version": 2,
            "status": "block_complete",
            "block_id": block_id,
            "block_record": block_records[block_id],
            "decision": decisions[block_id],
            "transition": transitions[block_id],
            "outcome_snapshot": outcomes[block_id],
            "security_evidence": client.get("security_evidence"),
            "transport_runtime": client.get("transport_runtime"),
            "pre_transport_metrics": client.get("pre_transport_metrics"),
            "scenario": client.get("scenario"),
            "timing": checkpoint_timing,
            "candidate_evaluation_authorization_hash": client.get(
                "candidate_evaluation_authorization_hash"
            ),
            "candidate_evaluation": client.get("candidate_evaluation"),
            "ablation": client.get("ablation"),
        }
        if checkpoint != expected_checkpoint:
            raise StorageSidecarError(
                f"block checkpoint/client projection differs: {task_key}:{block_id}"
            )

    root = snapshot.get("root")
    if not isinstance(root, Path):
        raise StorageSidecarError("run tree snapshot root is malformed")
    expected_trajectory = (root / PurePosixPath(base) / "transitions.jsonl").as_posix()
    expected_qlog = (root / PurePosixPath(base) / "client.qlog.json").as_posix()
    if (
        client.get("trajectory_path") != expected_trajectory
        or client.get("trajectory_count") != len(transitions)
    ):
        raise StorageSidecarError(f"client trajectory path/count differs: {task_key}")
    if transfer.get("transport") == "quic":
        if client.get("qlog_path") != expected_qlog:
            raise StorageSidecarError(f"client qlog path differs: {task_key}")
        _validate_qlog_stream(
            snapshot, relative=f"{base}/client.qlog.json", task_key=task_key
        )
    elif client.get("qlog_path") is not None:
        raise StorageSidecarError(f"TLS client unexpectedly binds a qlog: {task_key}")


def _validate_client_projection(
    snapshot: Mapping[str, object],
    *,
    task_key: str,
    transfer: Mapping[str, object],
    blocks: Sequence[Mapping[str, object]],
    schedule_events: Sequence[Mapping[str, object]],
) -> None:
    client = _snapshot_json_object(
        snapshot,
        f"attempts/{task_key}/attempt-0000/client.json",
        label=f"attempt client result {task_key}",
    )
    server = _snapshot_json_object(
        snapshot,
        f"attempts/{task_key}/attempt-0000/server.json",
        label=f"attempt server result {task_key}",
    )
    block_count = _strict_int(client.get("blocks"), label="client block count", minimum=1)
    bytes_framed = _strict_int(
        client.get("bytes_framed"), label="client framed bytes", minimum=1
    )
    elapsed = _strict_finite_number(
        client.get("elapsed_s"), label="client elapsed seconds", minimum=0.000000001
    )
    handshake = _strict_finite_number(
        client.get("handshake_s"), label="client handshake seconds", minimum=0.000000001
    )
    final_metrics = client.get("final_transport_metrics")
    client_result = client.get("result")
    server_result = server.get("result")
    scenario_reference = {
        field: transfer.get(field)
        for field in (
            "scenario_id", "condition_hash", "condition_hash_domain",
            "netem_schedule_hash", "netem_schedule_hash_domain", "domain_label",
            "comparison_seed",
        )
    }
    client_security = _embedded_json(
        transfer.get("client_security_evidence"),
        label="client security evidence",
        expected_type=dict,
    )
    server_security = _embedded_json(
        transfer.get("server_security_evidence"),
        label="server security evidence",
        expected_type=dict,
    )
    expected_hash = transfer.get("source_sha256")
    if (
        client.get("status") != "ok"
        or server.get("status") != "ok"
        or client.get("execution_scope") != transfer.get("execution_scope")
        or server.get("execution_scope") != transfer.get("execution_scope")
        or client.get("network_profile") != transfer.get("network_profile")
        or client.get("candidate_id") != transfer.get("candidate_id")
        or client.get("candidate_evaluation_authorization_hash")
        != transfer.get("candidate_evaluation_authorization_hash")
        or client.get("scenario") != scenario_reference
        or server.get("scenario") != scenario_reference
        or client.get("security_evidence") != client_security
        or server.get("security_evidence") != server_security
        or not isinstance(client_result, dict)
        or not isinstance(server_result, dict)
        or client_result.get("completed") is not True
        or server_result.get("completed") is not True
        or any(
            result.get(field) != expected_hash
            for result in (client_result, server_result)
            for field in ("source_sha256", "destination_sha256")
        )
        or block_count != len(blocks)
        or bytes_framed != transfer.get("wire_bytes")
        or elapsed != transfer.get("elapsed_s")
        or handshake != transfer.get("handshake_s")
        or not isinstance(final_metrics, dict)
        or any(
            transfer.get(field) != final_metrics.get(field)
            for field in ("retransmissions", "pto_count", "cwnd_bytes", "bytes_in_flight")
        )
    ):
        raise StorageSidecarError(f"client/transfer projection differs: {task_key}")
    client_timing = client.get("timing")
    transfer_timing = _embedded_json(
        transfer.get("timing"), label="transfer timing", expected_type=dict
    )
    if client_timing != transfer_timing:
        raise StorageSidecarError(f"client/transfer timing projection differs: {task_key}")
    from sacf_rl.experiments.linux_netem_runner import _flatten_blocks

    try:
        projected = _flatten_blocks(
            client,
            {},
            [dict(event) for event in schedule_events],
        )
    except (KeyError, TypeError, ValueError, RuntimeError) as exc:
        raise StorageSidecarError(
            f"client block evidence cannot be canonically projected: {task_key}"
        ) from exc
    if len(projected) != len(blocks):
        raise StorageSidecarError(f"client/attempt block count differs: {task_key}")
    for block_id, (expected, actual) in enumerate(zip(projected, blocks, strict=True)):
        if any(actual.get(field) != value for field, value in expected.items()):
            raise StorageSidecarError(
                f"client/attempt block projection differs: {task_key}:{block_id}"
            )
    _validate_attempt_auxiliary_artifacts(
        snapshot,
        task_key=task_key,
        transfer=transfer,
        client=client,
        server=server,
        blocks=blocks,
    )


def _validate_attempt_projection(
    *,
    task_key: str,
    task: Mapping[str, object],
    attempt: Mapping[str, object],
    source: Mapping[str, object],
    source_path: str,
    snapshot: Mapping[str, object],
    expected_environment_binding_hash: str,
    environment: Mapping[str, object],
    namespaces: Mapping[str, str],
    expected_offloads: object,
    expected_tc_hash: str,
) -> None:
    transfer = attempt.get("transfer")
    blocks = attempt.get("blocks")
    if not isinstance(transfer, dict) or not isinstance(blocks, list):
        raise StorageSidecarError(f"attempt projection is malformed: {task_key}")
    _require_exact_keys(
        transfer, set(TRANSFER_EXACT_FIELDS), label=f"attempt transfer {task_key}"
    )
    method = task.get("method")
    global_index = task.get("global_index")
    transport = task.get("transport")
    method_order = task.get("method_order")
    if (
        not isinstance(method, str)
        or not method
        or type(global_index) is not int
        or global_index < 0
        or transport not in {"tls", "quic"}
        or not isinstance(method_order, list)
        or not method_order
        or len(method_order) != len(set(method_order))
        or not all(isinstance(item, str) and item for item in method_order)
        or type(task.get("method_order_index")) is not int
        or not 0 <= int(task["method_order_index"]) < len(method_order)
        or method_order[int(task["method_order_index"])] != method
    ):
        raise StorageSidecarError(f"dry task execution identity is malformed: {task_key}")
    for field in (
        "task_key", "condition_hash", "config_hash", "model_binding_hash",
        "action_schema_hash", "state_schema_hash", "state_stats_hash",
        "project_config_hash", "security_policy_hash",
    ):
        if not _is_sha256(task.get(field)):
            raise StorageSidecarError(f"dry task {field} is not SHA-256: {task_key}")
    _optional_sha256(
        task.get("candidate_evaluation_authorization_hash"),
        label="dry task candidate authorization",
    )
    if not isinstance(task.get("git_commit"), str) or not _GIT_COMMIT.fullmatch(
        str(task["git_commit"])
    ):
        raise StorageSidecarError(f"dry task commit is malformed: {task_key}")
    for field in ("scenario_id", "domain_label", "network_profile", "data_type"):
        if not isinstance(task.get(field), str) or not task[field]:
            raise StorageSidecarError(f"dry task {field} is malformed: {task_key}")
    _strict_int(task.get("file_size_mib"), label="task file size", minimum=1)
    _strict_int(task.get("comparison_seed"), label="task comparison seed")
    _strict_int(task.get("repetition"), label="task repetition")
    _strict_finite_number(task.get("timeout_s"), label="task timeout", minimum=0.000001)
    expected_transfer_id = (
        f"n{global_index:07d}-{transport}-{method.lower()}-{task_key[:8]}-a0000"
    )
    direct_fields = ATTEMPT_TASK_FIELDS - {"method_order"}
    for field in direct_fields:
        if transfer.get(field) != task[field]:
            raise StorageSidecarError(
                f"attempt transfer dry-task field differs ({field}): {task_key}"
            )
    expected_method_order = json.dumps(method_order, separators=(",", ":"))
    if transfer.get("method_order") != expected_method_order:
        raise StorageSidecarError(
            f"attempt transfer method order differs: {task_key}"
        )
    scenario_id = task.get("scenario_id")
    expected_bytes = _strict_int(
        task.get("file_size_mib"), label=f"task file size {task_key}", minimum=1
    ) * 1024**2
    block_count = len(blocks)
    if (
        transfer.get("task_key") != task_key
        or transfer.get("transfer_id") != expected_transfer_id
        or type(transfer.get("attempt_number")) is not int
        or transfer.get("attempt_number") != 0
        or transfer.get("scenario_id") != scenario_id
        or transfer.get("status") != "ok"
        or transfer.get("completed") is not True
        or transfer.get("source_cache_path") != source_path
        or transfer.get("source_sha256") != source.get("sha256")
        or transfer.get("destination_sha256") != source.get("sha256")
        or transfer.get("hash_match") is not True
        or transfer.get("received_payload_retained") is not False
        or transfer.get("completion_rate") != 1.0
        or transfer.get("timed_out") is not False
        or transfer.get("security_claim_eligible") is not True
        or transfer.get("security_evidence_complete") is not True
        or transfer.get("predictable_test_key") is not False
        or transfer.get("key_mode") != "secure_random"
        or transfer.get("scenario_path") != "scenario.json"
        or transfer.get("pre_telemetry_path") != "pre_telemetry.json"
        or transfer.get("condition_hash_domain") != "sacf-real-protocol-condition-v1"
        or transfer.get("netem_schedule_hash_domain") != "sacf-linux-netem-schedule-v1"
        or transfer.get("execution_scope") != "linux_three_namespace_netem"
        or transfer.get("platform_class_required") != "WSL2_or_native_linux"
        or transfer.get("network_execution") != "linux_netns_veth_tc_netem"
        or transfer.get("measurement_class") != "controlled_emulation"
        or transfer.get("backend") != f"{transport}_linux_netem"
        or transfer.get("environment_binding_hash")
        != expected_environment_binding_hash
        or _strict_int(transfer.get("blocks"), label="transfer block count")
        != block_count
        or _strict_int(
            transfer.get("receiver_confirmed_blocks"),
            label="receiver-confirmed block count",
        )
        != block_count
        or _strict_int(
            transfer.get("dynamic_policy_decisions"),
            label="dynamic policy decision count",
        )
        != block_count
    ):
        raise StorageSidecarError(f"attempt transfer binding differs: {task_key}")
    platform_class = transfer.get("platform_class")
    if (
        platform_class not in {"WSL2", "native_linux"}
        or transfer.get("result_class")
        != (
            "wsl2_netns_netem_real_protocol"
            if platform_class == "WSL2"
            else "native_linux_netns_netem_real_protocol"
        )
    ):
        raise StorageSidecarError(f"attempt platform/result class differs: {task_key}")
    required_transfer_hashes = {
        "action_mask_trace_hash", "action_schema_hash", "condition_hash",
        "config_hash", "destination_sha256", "environment_binding_hash",
        "model_binding_hash", "netem_schedule_hash", "project_config_hash",
        "reward_schema_hash", "security_policy_hash", "source_sha256",
        "state_schema_hash", "state_stats_hash", "task_key",
    }
    for field in required_transfer_hashes:
        if not _is_sha256(transfer.get(field)):
            raise StorageSidecarError(f"attempt transfer {field} is invalid: {task_key}")
    for field in (
        "ablation_invocation_hash", "ablation_spec_hash",
        "candidate_evaluation_authorization_hash", "candidate_model_hash",
    ):
        _optional_sha256(transfer.get(field), label=f"attempt transfer {field}")
    if (
        transfer.get("ablation_invocation_hash") is None
    ) != (
        transfer.get("ablation_invocation_hash_domain") is None
    ):
        raise StorageSidecarError(f"attempt ablation hash/domain differs: {task_key}")
    elapsed = _strict_finite_number(
        transfer.get("elapsed_s"), label="transfer elapsed_s", minimum=0.000000001
    )
    wall_elapsed = _strict_finite_number(
        transfer.get("attempt_wall_elapsed_s"),
        label="transfer attempt_wall_elapsed_s",
        minimum=0.000000001,
    )
    handshake = _strict_finite_number(
        transfer.get("handshake_s"), label="transfer handshake_s"
    )
    assert elapsed is not None and wall_elapsed is not None and handshake is not None
    if wall_elapsed < elapsed:
        raise StorageSidecarError(f"attempt wall time is below transfer time: {task_key}")
    for field in (
        "goodput_bps", "goodput_mbps", "policy_inference_p50_ms",
        "policy_inference_p95_ms", "host_cpu_percent_peak", "process_rss_mib_peak",
    ):
        _strict_finite_number(transfer.get(field), label=f"transfer {field}")
    _strict_finite_number(
        transfer.get("cpu_percent_peak"),
        label="transfer cpu_percent_peak",
        maximum=100.0,
        allow_none=True,
    )
    _strict_finite_number(
        transfer.get("host_cpu_percent_peak"),
        label="transfer host_cpu_percent_peak",
        maximum=100.0,
    )
    p50 = float(transfer["policy_inference_p50_ms"])
    p95 = float(transfer["policy_inference_p95_ms"])
    if p95 < p50:
        raise StorageSidecarError(f"transfer inference percentiles differ: {task_key}")
    expected_goodput = expected_bytes * 8 / elapsed
    if (
        not math.isclose(float(transfer["goodput_bps"]), expected_goodput, rel_tol=1e-12)
        or not math.isclose(
            float(transfer["goodput_mbps"]), expected_goodput / 1_000_000,
            rel_tol=1e-12,
        )
    ):
        raise StorageSidecarError(f"transfer goodput differs from bytes/time: {task_key}")
    transfer_count_fields = (
        "authentication_failures", "blocks", "bytes_in_flight", "cwnd_bytes",
        "dynamic_policy_decisions", "fallback_count", "file_size_mib", "global_index",
        "hash_failures", "illegal_actions", "netem_segments_applied",
        "netem_segments_expected", "netem_segments_observed", "receiver_confirmed_blocks",
        "repetition", "security_violations", "seed", "switch_count", "wire_bytes",
    )
    for field in transfer_count_fields:
        _strict_int(transfer.get(field), label=f"transfer {field}")
    for field in ("pto_count", "retransmissions"):
        if transfer.get(field) is not None:
            _strict_int(transfer.get(field), label=f"transfer {field}")
    if transfer.get("seed") != task.get("comparison_seed"):
        raise StorageSidecarError(f"transfer seed binding differs: {task_key}")
    base_hashes = _embedded_json(
        transfer.get("base_action_mask_hashes"),
        label="transfer base action-mask hashes",
        expected_type=list,
    )
    effective_hashes = _embedded_json(
        transfer.get("effective_action_mask_hashes"),
        label="transfer effective action-mask hashes",
        expected_type=list,
    )
    for label, values in (("base", base_hashes), ("effective", effective_hashes)):
        assert isinstance(values, list)
        if values != sorted(set(values)) or not all(_is_sha256(item) for item in values):
            raise StorageSidecarError(f"transfer {label} mask hash set is invalid: {task_key}")
    indices: dict[str, list[object]] = {}
    for suffix in ("applied", "expected", "observed"):
        value = _embedded_json(
            transfer.get(f"netem_segment_indices_{suffix}"),
            label=f"transfer netem indices {suffix}",
            expected_type=list,
        )
        assert isinstance(value, list)
        if (
            len(value) != len(set(value))
            or not all(type(item) is int and item >= 0 for item in value)
            or value != sorted(value)
            or len(value) != transfer[f"netem_segments_{suffix}"]
        ):
            raise StorageSidecarError(f"transfer netem index set is invalid: {task_key}")
        indices[suffix] = value
    _validate_profile_exposure(
        expected=indices["expected"],
        applied=indices["applied"],
        observed=indices["observed"],
        profile_complete=transfer.get("profile_exposure_complete"),
        dynamic_eligible=transfer.get("dynamic_claim_eligible"),
        task_key=task_key,
    )
    schedule_hash, schedule_events = _validate_scenario_schedule_evidence(
        snapshot,
        task_key=task_key,
        task=task,
        expected_segments=indices["expected"],
        applied_segments=indices["applied"],
        environment=environment,
        namespaces=namespaces,
        expected_offloads=expected_offloads,
        expected_tc_hash=expected_tc_hash,
    )
    if transfer.get("netem_schedule_hash") != schedule_hash:
        raise StorageSidecarError(f"transfer scenario schedule hash differs: {task_key}")
    timing = _embedded_json(
        transfer.get("timing"), label="transfer timing", expected_type=dict
    )
    assert isinstance(timing, dict)
    monotonic_fields = (
        "profile_conditioned_monotonic_ns", "client_handshake_start_monotonic_ns",
        "client_handshake_end_monotonic_ns", "profile_start_monotonic_ns",
        "client_transfer_start_monotonic_ns", "client_transfer_end_monotonic_ns",
    )
    wall_fields = tuple(
        field.removesuffix("_monotonic_ns") + "_wall_time_ns"
        for field in monotonic_fields
    )
    timing_fields = (*monotonic_fields, *wall_fields)
    if set(timing) != set(timing_fields) or not all(
        type(timing.get(field)) is int and timing[field] >= 0
        for field in timing_fields
    ):
        raise StorageSidecarError(f"transfer timing fields are invalid: {task_key}")
    if (
        not schedule_events
        or schedule_events[0].get("applied_monotonic_ns")
        != timing["profile_start_monotonic_ns"]
        or schedule_events[0].get("applied_wall_time_ns")
        != timing["profile_start_wall_time_ns"]
    ):
        raise StorageSidecarError(
            f"initial netem event/profile-start binding differs: {task_key}"
        )
    monotonic_values = [int(timing[field]) for field in monotonic_fields]
    if monotonic_values != sorted(monotonic_values) or len(
        monotonic_values
    ) != len(set(monotonic_values)):
        raise StorageSidecarError(f"transfer timing order is invalid: {task_key}")
    created_utc = _parse_utc(
        attempt.get("created_utc"), label=f"attempt created_utc {task_key}"
    )
    created_ns = int(created_utc.timestamp() * 1_000_000_000)
    wall_slack_ns = 60 * 1_000_000_000
    wall_lower_ns = created_ns - int(
        (float(task["timeout_s"]) + 60.0) * 1_000_000_000
    )
    wall_upper_ns = created_ns + wall_slack_ns
    wall_values = [int(timing[field]) for field in wall_fields]
    # WSL wall time can step backwards while monotonic time remains sound.
    # Bind wall evidence to the attempt's UTC window without inventing ordering.
    if (
        any(value < wall_lower_ns or value > wall_upper_ns for value in wall_values)
        or timing["client_handshake_start_wall_time_ns"]
        == timing["client_handshake_end_wall_time_ns"]
        or timing["client_transfer_start_wall_time_ns"]
        == timing["client_transfer_end_wall_time_ns"]
    ):
        raise StorageSidecarError(f"transfer wall-clock evidence differs: {task_key}")
    handshake_from_timing = (
        int(timing["client_handshake_end_monotonic_ns"])
        - int(timing["client_handshake_start_monotonic_ns"])
    ) / 1_000_000_000
    elapsed_from_timing = (
        int(timing["client_transfer_end_monotonic_ns"])
        - int(timing["client_transfer_start_monotonic_ns"])
    ) / 1_000_000_000
    if not (0 < handshake <= handshake_from_timing and 0 < elapsed <= elapsed_from_timing):
        raise StorageSidecarError(f"transfer timing duration differs: {task_key}")
    if transfer.get("reward_schema_hash") != EXPECTED_REWARD_SCHEMA_HASH:
        raise StorageSidecarError(f"transfer reward schema differs: {task_key}")
    client_security = _embedded_json(
        transfer.get("client_security_evidence"),
        label="client security evidence",
        expected_type=dict,
    )
    server_security = _embedded_json(
        transfer.get("server_security_evidence"),
        label="server security evidence",
        expected_type=dict,
    )
    from sacf_rl.experiments.linux_netem_runner import _security_evidence_complete

    if not _security_evidence_complete(
        client_security, server_security, transport=str(transport)
    ):
        raise StorageSidecarError(f"attempt security evidence is incomplete: {task_key}")
    _embedded_json(
        transfer.get("guard_registry_events"),
        label="transfer guard registry events",
        expected_type=list,
    )
    observed_plain_bytes = 0
    observed_block_ids: set[int] = set()
    fallback_count = 0
    security_counts = {
        "authentication_failures": 0,
        "hash_failures": 0,
        "illegal_actions": 0,
        "security_violations": 0,
    }
    observed_base_hashes: set[str] = set()
    observed_effective_hashes: set[str] = set()
    observed_overlap_segments: set[int] = set()
    action_trace: list[dict[str, object]] = []
    executed_actions: list[int] = []
    inference_values: list[float] = []
    host_cpu_values: list[float] = []
    process_rss_values: list[float] = []
    block_wire_bytes = 0
    previous_block_end_ns: int | None = None
    transfer_start_ns = int(timing["client_transfer_start_monotonic_ns"])
    transfer_end_ns = int(timing["client_transfer_end_monotonic_ns"])
    transfer_start_wall_ns = int(timing["client_transfer_start_wall_time_ns"])
    from sacf_rl.control_plane.actions import ActionCodec

    codec = ActionCodec()
    for expected_block_id, raw_block in enumerate(blocks):
        if not isinstance(raw_block, dict):
            raise StorageSidecarError(f"attempt block is malformed: {task_key}")
        _require_exact_keys(
            raw_block, set(BLOCK_EXACT_FIELDS), label=f"attempt block {task_key}"
        )
        for field in direct_fields:
            if raw_block.get(field) != task[field]:
                raise StorageSidecarError(
                    f"attempt block dry-task field differs ({field}): {task_key}"
                )
        if raw_block.get("method_order") != expected_method_order:
            raise StorageSidecarError(
                f"attempt block method order differs: {task_key}"
            )
        block_id = _strict_int(raw_block.get("block_id"), label="attempt block id")
        plain_bytes = _strict_int(
            raw_block.get("plain_bytes"), label="attempt block plain bytes", minimum=1
        )
        receipt_plain_bytes = _strict_int(
            raw_block.get("receipt_plain_bytes"),
            label="attempt receipt plain bytes",
            minimum=1,
        )
        if (
            block_id != expected_block_id
            or block_id in observed_block_ids
            or raw_block.get("task_key") != task_key
            or raw_block.get("transfer_id") != expected_transfer_id
            or type(raw_block.get("attempt_number")) is not int
            or raw_block.get("attempt_number") != 0
            or raw_block.get("receipt_file_id") != expected_transfer_id
            or raw_block.get("receipt_block_id") != block_id
            or raw_block.get("receipt_accepted") is not True
            or receipt_plain_bytes != plain_bytes
            or not _is_sha256(raw_block.get("receipt_block_sha256"))
            or raw_block.get("receipt_reason") != ""
            or raw_block.get("receipt_version") != 2
            or raw_block.get("receipt_config_version") != block_id + 1
            or raw_block.get("granularity")
            != "receiver_confirmed_superblock_closed_loop"
            or raw_block.get("condition_hash_domain")
            != "sacf-real-protocol-condition-v1"
            or raw_block.get("netem_schedule_hash_domain")
            != "sacf-linux-netem-schedule-v1"
            or raw_block.get("backend") != transfer.get("backend")
            or raw_block.get("environment_binding_hash")
            != transfer.get("environment_binding_hash")
            or raw_block.get("execution_scope") != transfer.get("execution_scope")
            or raw_block.get("platform_class") != transfer.get("platform_class")
            or raw_block.get("platform_class_required")
            != transfer.get("platform_class_required")
            or raw_block.get("result_class") != transfer.get("result_class")
            or raw_block.get("network_execution") != transfer.get("network_execution")
            or raw_block.get("measurement_class") != transfer.get("measurement_class")
            or raw_block.get("reward_schema_hash") != transfer.get("reward_schema_hash")
            or raw_block.get("candidate_id") != transfer.get("candidate_id")
            or raw_block.get("ablation_spec_hash") != transfer.get("ablation_spec_hash")
            or raw_block.get("ablation_variant") != transfer.get("ablation_variant")
            or raw_block.get("ablation_reference") != transfer.get("ablation_reference")
            or raw_block.get("netem_schedule_hash") != schedule_hash
            or raw_block.get("scenario_path") != "scenario.json"
            or raw_block.get("source_cache_path") != source_path
            or raw_block.get("seed") != task.get("comparison_seed")
        ):
            raise StorageSidecarError(f"attempt block binding differs: {task_key}")
        for field in (
            "action_mask_hash", "action_schema_hash", "base_action_mask_hash",
            "condition_hash", "config_hash", "effective_action_mask_hash",
            "environment_binding_hash", "model_binding_hash", "netem_schedule_hash",
            "next_observation_hash", "observation_hash", "project_config_hash",
            "receipt_block_sha256", "reward_schema_hash", "security_policy_hash",
            "state_schema_hash", "state_stats_hash", "task_key",
        ):
            if not _is_sha256(raw_block.get(field)):
                raise StorageSidecarError(f"attempt block {field} is invalid: {task_key}")
        for field in ("ablation_spec_hash", "candidate_evaluation_authorization_hash"):
            _optional_sha256(raw_block.get(field), label=f"attempt block {field}")
        for field in (
            "authentication_failures", "baseline_action_id", "block_end_monotonic_ns",
            "block_end_wall_time_ns", "block_start_monotonic_ns",
            "block_start_wall_time_ns", "bytes_in_flight", "compression_id",
            "cwnd_bytes", "executed_action_id", "fragment_size", "global_index",
            "hash_failures", "illegal_actions", "legal_action_count",
            "proposed_action_id", "receipt_config_version", "receipt_processing_ns",
            "receipt_version", "repetition", "reward_action_id", "security_violations",
            "seed", "wire_bytes",
        ):
            _strict_int(raw_block.get(field), label=f"attempt block {field}")
        for field in ("compressed_bytes", "pto_count", "retransmissions", "timeout_count"):
            if raw_block.get(field) is not None:
                _strict_int(raw_block.get(field), label=f"attempt block {field}")
        for field in (
            "bandwidth_setting_mbps", "block_start_elapsed_s", "delay_setting_ms",
            "duplicate_setting", "duration_s", "elapsed_s", "goodput_bps",
            "host_cpu_percent", "inference_ms", "jitter_setting_ms", "loss_setting",
            "min_rtt_ms", "policy_inference_ms", "process_rss_mib",
            "receiver_confirmed_block_duration_s", "receiver_processing_s",
            "reorder_setting", "rttvar_ms", "srtt_ms",
        ):
            _strict_finite_number(raw_block.get(field), label=f"attempt block {field}")
        for field in (
            "baseline_reference_bps", "compression_ms", "crypto_ms",
            "delivery_rate_bps", "loss_rate", "ood_score",
        ):
            _strict_finite_number(
                raw_block.get(field), label=f"attempt block {field}", allow_none=True
            )
        reward = _strict_finite_number(
            raw_block.get("reward"), label="attempt block reward", minimum=None
        )
        assert reward is not None
        start_ns = int(raw_block["block_start_monotonic_ns"])
        end_ns = int(raw_block["block_end_monotonic_ns"])
        start_wall = int(raw_block["block_start_wall_time_ns"])
        end_wall = int(raw_block["block_end_wall_time_ns"])
        duration = float(raw_block["duration_s"])
        expected_block_start_elapsed = (
            start_ns - transfer_start_ns
        ) / 1_000_000_000
        expected_block_elapsed = (end_ns - transfer_start_ns) / 1_000_000_000
        if (
            end_ns <= start_ns
            or start_ns < transfer_start_ns
            or end_ns > transfer_end_ns
            or (previous_block_end_ns is not None and start_ns < previous_block_end_ns)
            or end_wall <= start_wall
            or start_wall < wall_lower_ns
            or end_wall > wall_upper_ns
            or end_ns - start_ns != end_wall - start_wall
            or start_wall
            != transfer_start_wall_ns + start_ns - transfer_start_ns
            or end_wall
            != transfer_start_wall_ns + end_ns - transfer_start_ns
            or not math.isclose(duration, (end_ns - start_ns) / 1_000_000_000, abs_tol=1e-9)
            or not math.isclose(
                float(raw_block["block_start_elapsed_s"]),
                expected_block_start_elapsed,
                abs_tol=1e-12,
            )
            or not math.isclose(
                float(raw_block["elapsed_s"]),
                expected_block_elapsed,
                abs_tol=1e-12,
            )
            or not math.isclose(
                float(raw_block["receiver_confirmed_block_duration_s"]),
                duration,
                abs_tol=1e-9,
            )
            or not math.isclose(
                float(raw_block["receiver_processing_s"]),
                int(raw_block["receipt_processing_ns"]) / 1_000_000_000,
                abs_tol=1e-12,
            )
            or raw_block.get("policy_inference_ms") != raw_block.get("inference_ms")
            or raw_block.get("reward_action_id") != raw_block.get("executed_action_id")
        ):
            raise StorageSidecarError(f"attempt block timing/processing differs: {task_key}")
        previous_block_end_ns = end_ns
        observed_overlap_segments.update(
            _validate_netem_block_evidence(
                raw_block,
                applied_segments=indices["applied"],
                schedule_events=schedule_events,
                task_key=task_key,
            )
        )
        action_mask = _embedded_json(
            raw_block.get("action_mask"), label="attempt action mask", expected_type=list
        )
        next_action_mask = _embedded_json(
            raw_block.get("next_action_mask"),
            label="attempt next action mask",
            expected_type=list,
        )
        assert isinstance(action_mask, list) and isinstance(next_action_mask, list)
        executed_action = int(raw_block["executed_action_id"])
        try:
            decoded_action = codec.decode(executed_action)
        except ValueError as exc:
            raise StorageSidecarError(
                f"attempt executed action is outside the canonical schema: {task_key}"
            ) from exc
        if (
            not action_mask
            or len(action_mask) != len(next_action_mask)
            or len(action_mask) != len(codec)
            or not all(type(item) is bool for item in [*action_mask, *next_action_mask])
            or not 0 <= executed_action < len(action_mask)
            or action_mask[executed_action] is not True
            or codec.schema_hash != raw_block.get("action_schema_hash")
            or decoded_action.compression_id != raw_block.get("compression_id")
            or decoded_action.fragment_size != raw_block.get("fragment_size")
            or decoded_action.crypto_profile.value != raw_block.get("crypto_profile")
            or sum(action_mask) != raw_block.get("legal_action_count")
            or hashlib.sha256(bytes(int(item) for item in action_mask)).hexdigest()
            != raw_block.get("action_mask_hash")
            or raw_block.get("action_mask_hash")
            != raw_block.get("effective_action_mask_hash")
        ):
            raise StorageSidecarError(f"attempt action mask evidence differs: {task_key}")
        fallback_reasons = _embedded_json(
            raw_block.get("fallback_reasons"),
            label="attempt fallback reasons",
            expected_type=list,
        )
        assert isinstance(fallback_reasons, list)
        if not all(isinstance(item, str) and item for item in fallback_reasons):
            raise StorageSidecarError(f"attempt fallback reasons are invalid: {task_key}")
        if raw_block.get("fallback_used") is not bool(fallback_reasons):
            raise StorageSidecarError(f"attempt fallback flag/reasons differ: {task_key}")
        exclusions = _embedded_json(
            raw_block.get("learning_state_exclusions"),
            label="learning-state exclusions",
            expected_type=list,
        )
        if exclusions != ["app_feedback_delay_ms", "cpu_percent", "memory_mib"] or any(
            raw_block.get(field) is not None
            for field in (
                "learning_state_app_feedback_delay_ms", "learning_state_cpu_percent",
                "learning_state_memory_mib",
            )
        ):
            raise StorageSidecarError(f"learning-state audit exclusion differs: {task_key}")
        reward_components = _embedded_json(
            raw_block.get("reward_components"),
            label="reward components",
            expected_type=dict,
        )
        assert isinstance(reward_components, dict)
        component_reward = _strict_finite_number(
            reward_components.get("receiver_confirmed_duration"),
            label="reward component receiver_confirmed_duration",
            minimum=None,
        )
        if (
            set(reward_components) != {"receiver_confirmed_duration"}
            or component_reward is None
            or not math.isclose(component_reward, reward, abs_tol=1e-9)
            or not math.isclose(
                reward,
                -float(raw_block["receiver_confirmed_block_duration_s"]),
                abs_tol=1e-9,
            )
        ):
            raise StorageSidecarError(f"reward components differ: {task_key}")
        _embedded_json(
            raw_block.get("transport_metrics"),
            label="transport metrics",
            expected_type=dict,
        )
        observed_block_ids.add(block_id)
        observed_plain_bytes += plain_bytes
        fallback_count += int(raw_block["fallback_used"] is True)
        for field in security_counts:
            security_counts[field] += int(raw_block[field])
        observed_base_hashes.add(str(raw_block["base_action_mask_hash"]))
        observed_effective_hashes.add(str(raw_block["effective_action_mask_hash"]))
        executed_actions.append(executed_action)
        inference_values.append(float(raw_block["inference_ms"]))
        host_cpu_values.append(float(raw_block["host_cpu_percent"]))
        process_rss_values.append(float(raw_block["process_rss_mib"]))
        block_wire_bytes += int(raw_block["wire_bytes"])
        action_trace.append(
            {
                "block_id": block_id,
                "base_action_mask_hash": raw_block["base_action_mask_hash"],
                "effective_action_mask_hash": raw_block["effective_action_mask_hash"],
            }
        )
    if block_count < 1 or observed_plain_bytes != expected_bytes:
        raise StorageSidecarError(
            f"attempt block byte/count closure differs: {task_key}"
        )
    from sacf_rl.experiments.linux_netem_runner import _percentile

    expected_p50 = _percentile(inference_values, 50)
    expected_p95 = _percentile(inference_values, 95)
    if (
        fallback_count != transfer.get("fallback_count")
        or any(transfer.get(field) != total for field, total in security_counts.items())
        or transfer.get("switch_count")
        != sum(
            left != right
            for left, right in zip(executed_actions, executed_actions[1:])
        )
        or transfer.get("policy_inference_p50_ms") != expected_p50
        or transfer.get("policy_inference_p95_ms") != expected_p95
        or transfer.get("host_cpu_percent_peak") != max(host_cpu_values)
        or transfer.get("process_rss_mib_peak") != max(process_rss_values)
        or int(transfer["wire_bytes"]) < block_wire_bytes
        or sorted(observed_base_hashes) != base_hashes
        or sorted(observed_effective_hashes) != effective_hashes
        or sorted(observed_overlap_segments) != indices["observed"]
        or hashlib.sha256(
            json.dumps(action_trace, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        != transfer.get("action_mask_trace_hash")
    ):
        raise StorageSidecarError(f"attempt transfer/block aggregate differs: {task_key}")
    _validate_client_projection(
        snapshot,
        task_key=task_key,
        transfer=transfer,
        blocks=blocks,
        schedule_events=schedule_events,
    )
    _validate_source_receipt_hashes(
        snapshot, source=source, blocks=blocks, task_key=task_key
    )


def _csv_serialized_row(fields: Sequence[str], row: Mapping[str, object]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow([row.get(field) for field in fields])
    return stream.getvalue().encode("utf-8")


class _SnapshotByteComparator:
    def __init__(
        self, snapshot: Mapping[str, object], relative: str, *, label: str
    ) -> None:
        self.snapshot = snapshot
        self.relative = relative
        self.label = label
        self.entry = _snapshot_entry(snapshot, relative, label=label)
        self._context: object | None = None
        self._descriptor: int | None = None
        self._digest = hashlib.sha256()
        self._byte_count = 0
        self._finished = False

    def __enter__(self) -> _SnapshotByteComparator:
        context = _open_snapshot_regular(
            self.snapshot, self.relative, label=self.label
        )
        descriptor, _entry = context.__enter__()
        self._context = context
        self._descriptor = descriptor
        return self

    def consume(self, expected: bytes) -> None:
        if self._descriptor is None or self._finished:
            raise StorageSidecarError(f"{self.label} comparator state is invalid")
        offset = 0
        while offset < len(expected):
            actual = os.read(
                self._descriptor,
                min(STREAM_CHUNK_BYTES, len(expected) - offset),
            )
            if not actual or actual != expected[offset : offset + len(actual)]:
                raise StorageSidecarError(
                    f"{self.relative} differs from the exact attempt-record CSV projection"
                )
            offset += len(actual)
            self._byte_count += len(actual)
            self._digest.update(actual)

    def finish(self) -> None:
        if self._descriptor is None or self._finished:
            raise StorageSidecarError(f"{self.label} comparator state is invalid")
        if os.read(self._descriptor, 1):
            raise StorageSidecarError(
                f"{self.relative} differs from the exact attempt-record CSV "
                "projection: extra serialized bytes"
            )
        self._finished = True
        if (
            self._byte_count != self.entry.get("bytes")
            or self._digest.hexdigest() != self.entry.get("sha256")
        ):
            raise StorageSidecarError(
                f"{self.relative} stream differs from its tree snapshot record"
            )

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        context = self._context
        self._context = None
        self._descriptor = None
        if context is not None:
            context.__exit__(exc_type, exc, traceback)  # type: ignore[attr-defined]


def _validated_root_environment_binding(
    snapshot: Mapping[str, object], manifest: Mapping[str, object]
) -> tuple[str, dict[str, object]]:
    environment = _snapshot_json_object(
        snapshot, "environment.json", label="run environment"
    )
    claimed = environment.get("environment_binding_hash")
    if (
        not _is_sha256(claimed)
        or claimed != environment_binding(environment)
        or manifest.get("environment_binding_hash") != claimed
    ):
        raise StorageSidecarError("run environment binding differs")
    return str(claimed), environment


def _validate_root_manifest_metadata(
    snapshot: Mapping[str, object],
    manifest: Mapping[str, object],
    *,
    plan: Mapping[str, object],
    environment: Mapping[str, object],
    expected_tasks: Mapping[str, Mapping[str, object]],
    diagnostic_allow_legacy_environment_v1: bool = False,
) -> None:
    """Bind the journal's production summary to independently verified artifacts."""

    if type(diagnostic_allow_legacy_environment_v1) is not bool:
        raise StorageSidecarError("legacy environment diagnostic opt-in is malformed")
    legacy_environment_v1_diagnostic = (
        diagnostic_allow_legacy_environment_v1
        and ROOT_MANIFEST_ENVIRONMENT_FIELDS.isdisjoint(environment)
        and ROOT_MANIFEST_ENVIRONMENT_FIELDS.isdisjoint(manifest)
    )
    expected_manifest_fields = set(ROOT_MANIFEST_EXACT_FIELDS)
    if legacy_environment_v1_diagnostic:
        # This branch exists only so already-completed pre-schema-v2 evidence can
        # still receive a read-only diagnostic closure check.  Formal sidecar
        # generation and verification never enable it and therefore require v2.
        expected_manifest_fields.difference_update(ROOT_MANIFEST_ENVIRONMENT_FIELDS)
    _require_exact_keys(
        manifest, expected_manifest_fields, label="run manifest"
    )
    if type(manifest.get("schema_version")) is not int or manifest.get(
        "schema_version"
    ) != 1:
        raise StorageSidecarError("run manifest schema version differs")
    if not legacy_environment_v1_diagnostic and (
        type(environment.get("environment_schema_version")) is not int
        or environment.get("environment_schema_version") != 2
        or environment.get("environment_binding_domain")
        != WSL_ENVIRONMENT_BINDING_DOMAIN
        or type(manifest.get("environment_schema_version")) is not int
        or manifest.get("environment_schema_version") != 2
        or manifest.get("environment_binding_domain")
        != WSL_ENVIRONMENT_BINDING_DOMAIN
        or manifest.get("environment_schema_version")
        != environment.get("environment_schema_version")
        or manifest.get("environment_binding_domain")
        != environment.get("environment_binding_domain")
    ):
        raise StorageSidecarError(
            "run manifest/environment schema-v2 binding differs"
        )
    created = _parse_utc(manifest.get("created_utc"), label="run manifest created_utc")
    updated = _parse_utc(manifest.get("updated_utc"), label="run manifest updated_utc")
    if updated < created:
        raise StorageSidecarError("run manifest update precedes creation")

    raw_plan_tasks = plan.get("tasks")
    raw_analysis = plan.get("analysis_only")
    if not isinstance(raw_plan_tasks, list) or not isinstance(raw_analysis, list):
        raise StorageSidecarError("actual plan task/analysis collections are malformed")
    planned_transfers = _strict_int(
        plan.get("deployable_transfer_count"),
        label="actual plan deployable transfer count",
    )
    planned_analysis = _strict_int(
        plan.get("analysis_only_count"), label="actual plan analysis-only count"
    )
    if planned_transfers != len(raw_plan_tasks) or planned_analysis != len(raw_analysis):
        raise StorageSidecarError("actual plan summary counts differ from its rows")

    plan_hash = plan.get("plan_hash")
    project_hash = plan.get("project_config_hash")
    security_hash = plan.get("security_policy_hash")
    if not all(_is_sha256(value) for value in (plan_hash, project_hash, security_hash)):
        raise StorageSidecarError("actual plan production hashes are malformed")
    timeout = _strict_finite_number(
        plan.get("timeout_s"), label="actual plan timeout", minimum=0.000001
    )
    assert timeout is not None
    for task_key, task in expected_tasks.items():
        if (
            task.get("project_config_hash") != project_hash
            or task.get("security_policy_hash") != security_hash
            or _strict_finite_number(
                task.get("timeout_s"),
                label=f"selected task timeout {task_key}",
                minimum=0.000001,
            )
            != timeout
        ):
            raise StorageSidecarError(
                f"selected task production metadata differs from plan: {task_key}"
            )

    selection_scope = _snapshot_json_object(
        snapshot, "selection_scope.json", label="run selection scope"
    )
    _require_exact_keys(
        selection_scope,
        {
            "schema_version",
            "plan_hash",
            "selected_task_count",
            "selected_analysis_only_count",
            "selected_task_keys",
            "selected_analysis_ids",
            "timeout_s",
            "updated_utc",
        },
        label="run selection scope",
    )
    selected_task_keys = sorted(expected_tasks)
    selected_analysis_ids = selection_scope.get("selected_analysis_ids")
    if (
        type(selection_scope.get("schema_version")) is not int
        or selection_scope.get("schema_version") != 1
        or selection_scope.get("plan_hash") != plan_hash
        or _strict_int(
            selection_scope.get("selected_task_count"),
            label="run selection scope task count",
        )
        != len(selected_task_keys)
        or selection_scope.get("selected_task_keys") != selected_task_keys
        or _strict_finite_number(
            selection_scope.get("timeout_s"),
            label="run selection scope timeout",
            minimum=0.000001,
        )
        != timeout
    ):
        raise StorageSidecarError("run selection scope differs from selected plan tasks")
    _parse_utc(
        selection_scope.get("updated_utc"), label="run selection scope updated_utc"
    )
    if (
        not isinstance(selected_analysis_ids, list)
        or selected_analysis_ids != sorted(set(selected_analysis_ids))
        or not all(_is_sha256(value) for value in selected_analysis_ids)
    ):
        raise StorageSidecarError("run selection scope analysis identities are malformed")
    selected_scenarios = {
        str(task.get("scenario_id")) for task in expected_tasks.values()
    }
    expected_analysis_ids: list[str] = []
    all_analysis_ids: set[str] = set()
    for row in raw_analysis:
        if (
            not isinstance(row, dict)
            or not _is_sha256(row.get("analysis_id"))
            or not isinstance(row.get("scenario_id"), str)
            or not row.get("scenario_id")
        ):
            raise StorageSidecarError("actual plan analysis-only row is malformed")
        analysis_id = str(row["analysis_id"])
        if analysis_id in all_analysis_ids:
            raise StorageSidecarError("actual plan analysis-only identities are duplicate")
        all_analysis_ids.add(analysis_id)
        if str(row["scenario_id"]) in selected_scenarios:
            expected_analysis_ids.append(analysis_id)
    expected_analysis_ids.sort()
    selected_analysis_count = _strict_int(
        selection_scope.get("selected_analysis_only_count"),
        label="run selection scope analysis count",
    )
    if (
        selected_analysis_ids != expected_analysis_ids
        or selected_analysis_count != len(expected_analysis_ids)
    ):
        raise StorageSidecarError("run selection scope analysis closure differs")

    resolved = _snapshot_json_object(
        snapshot, "resolved_config.json", label="run resolved config"
    )
    if (
        type(resolved.get("schema_version")) is not int
        or resolved.get("schema_version") != 1
        or resolved.get("apply_requested") is not True
        or resolved.get("execution_scope") != "linux_three_namespace_netem"
        or resolved.get("plan_hash") != plan_hash
        or resolved.get("project_config_hash") != project_hash
        or resolved.get("security_policy_hash") != security_hash
        or _strict_finite_number(
            resolved.get("timeout_s"),
            label="run resolved config timeout",
            minimum=0.000001,
        )
        != timeout
    ):
        raise StorageSidecarError("run resolved config production binding differs")

    platform_class = environment.get("platform_class")
    if platform_class not in {"WSL2", "native_linux"}:
        raise StorageSidecarError("run environment platform class is unsupported")
    result_class = (
        "wsl2_netns_netem_real_protocol"
        if platform_class == "WSL2"
        else "native_linux_netns_netem_real_protocol"
    )
    exact_metadata = {
        "execution_scope": "linux_three_namespace_netem",
        "network_execution": "linux_netns_veth_tc_netem",
        "measurement_class": "controlled_emulation",
        "platform_class_required": "WSL2_or_native_linux",
    }
    for field, expected in exact_metadata.items():
        if plan.get(field) != expected or manifest.get(field) != expected:
            raise StorageSidecarError(f"run manifest/plan {field} differs")
    if (
        manifest.get("platform_class") != platform_class
        or manifest.get("result_class") != result_class
        or manifest.get("environment_binding_hash")
        != environment.get("environment_binding_hash")
        or manifest.get("plan_hash") != plan_hash
        or manifest.get("project_config_hash") != project_hash
        or manifest.get("security_policy_hash") != security_hash
        or _strict_finite_number(
            manifest.get("timeout_s"),
            label="run manifest timeout",
            minimum=0.000001,
        )
        != timeout
        or manifest.get("planning_only") is not False
    ):
        raise StorageSidecarError("run manifest production binding differs")

    selected_count = len(expected_tasks)
    expected_counts = {
        "attempt_count": selected_count,
        "failed_attempt_count": 0,
        "effective_task_count": selected_count,
        "effective_transfer_count": selected_count,
        "completed_transfer_count": selected_count,
        "skipped_task_count": 0,
        "planned_deployable_transfers": planned_transfers,
        "planned_analysis_only": planned_analysis,
        "selected_deployable_transfers": selected_count,
        "selected_analysis_only": selected_analysis_count,
    }
    for field, expected in expected_counts.items():
        if _strict_int(
            manifest.get(field), label=f"run manifest {field.replace('_', ' ')}"
        ) != expected:
            raise StorageSidecarError(f"run manifest {field} differs")

    if not expected_tasks:
        raise StorageSidecarError("run manifest has no selected production tasks")
    latest_task_key = max(
        expected_tasks,
        key=lambda key: _strict_int(
            expected_tasks[key].get("global_index"),
            label=f"selected task global index {key}",
        ),
    )
    raw_attempts = manifest.get("attempts")
    latest_rows = raw_attempts.get(latest_task_key) if isinstance(raw_attempts, dict) else None
    if (
        not isinstance(latest_rows, list)
        or len(latest_rows) != 1
        or not isinstance(latest_rows[0], dict)
        or manifest.get("latest_attempt") != latest_rows[0]
    ):
        raise StorageSidecarError("run manifest latest attempt differs")


def _validated_netem_attestation_context(
    snapshot: Mapping[str, object],
    *,
    environment: Mapping[str, object],
) -> tuple[dict[str, str], object, str]:
    topology = _snapshot_json_object(
        snapshot, "namespace_topology.json", label="namespace topology"
    )
    data_path = topology.get("data_path")
    if (
        not isinstance(data_path, list)
        or len(data_path) != 3
        or len(set(data_path)) != 3
        or not all(isinstance(item, str) and item for item in data_path)
        or topology.get("uses_loopback_data_path") is not False
        or topology.get("uses_wsl_eth0_data_path") is not False
    ):
        raise StorageSidecarError("namespace topology data path is malformed")
    namespaces = dict(zip(("client", "router", "server"), data_path, strict=True))
    offloads = topology.get("offloads")
    initial = _snapshot_json_object(
        snapshot, "netem_initial_validation.json", label="initial netem validation"
    )
    from sacf_rl.online.evaluation_builder import (
        _verify_condition_attestation,
        _verify_offloads,
    )

    try:
        _verify_offloads(
            offloads,
            namespaces=namespaces,
            artifact="namespace topology",
        )
        _base_seed, _directional_seeds, tc_hash = _verify_condition_attestation(
            initial,
            environment=environment,
            namespaces=namespaces,
            expected_offloads=offloads,
            expected_tc_hash=None,
            artifact="initial netem validation",
        )
    except ValueError as exc:
        raise StorageSidecarError("root netem condition attestation differs") from exc
    if initial.get("offloads") != offloads:
        raise StorageSidecarError("initial/topology offload evidence differs")
    return namespaces, offloads, tc_hash


def _csv_attempt_summaries(
    snapshot: Mapping[str, object],
    *,
    expected_tasks: Mapping[str, Mapping[str, object]],
    attempts: Mapping[str, Mapping[str, object]],
    sources: Mapping[str, Mapping[str, object]],
    environment_binding_hash: str,
    environment: Mapping[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    ordered_keys = sorted(
        expected_tasks,
        key=lambda key: int(expected_tasks[key]["global_index"]),
    )
    root = snapshot.get("root")
    if not isinstance(root, Path):
        raise StorageSidecarError("run tree snapshot root is malformed")
    namespaces, expected_offloads, expected_tc_hash = (
        _validated_netem_attestation_context(snapshot, environment=environment)
    )
    transfer_fields = sorted(TRANSFER_EXACT_FIELDS)
    block_fields = sorted(BLOCK_EXACT_FIELDS)
    attempt_fields = sorted({*TRANSFER_EXACT_FIELDS, "attempt_record_hash"})
    transfer_count = 0
    block_count = 0
    with _SnapshotByteComparator(
        snapshot, "per_transfer.csv", label="per-transfer CSV"
    ) as transfer_csv, _SnapshotByteComparator(
        snapshot, "per_block.csv", label="per-block CSV"
    ) as block_csv, _SnapshotByteComparator(
        snapshot, "attempts.csv", label="attempts CSV"
    ) as attempts_csv:
        transfer_csv.consume(
            b"\xef\xbb\xbf"
            + _csv_serialized_row(
                transfer_fields, {field: field for field in transfer_fields}
            )
        )
        block_csv.consume(
            b"\xef\xbb\xbf"
            + _csv_serialized_row(
                block_fields, {field: field for field in block_fields}
            )
        )
        attempts_csv.consume(
            b"\xef\xbb\xbf"
            + _csv_serialized_row(
                attempt_fields, {field: field for field in attempt_fields}
            )
        )
        for task_key in ordered_keys:
            task = expected_tasks[task_key]
            attempt_reference = attempts.get(task_key)
            scenario_id = task.get("scenario_id")
            source = sources.get(str(scenario_id))
            if not isinstance(attempt_reference, dict) or not isinstance(source, dict):
                raise StorageSidecarError("attempt/source projection set is incomplete")
            relative = attempt_reference.get("relative")
            record_hash = attempt_reference.get("record_hash")
            if not isinstance(relative, str) or not _is_sha256(record_hash):
                raise StorageSidecarError("attempt projection reference is malformed")
            attempt = _verify_attempt_record(
                snapshot,
                relative,
                task_key=task_key,
                expected_task=task,
                expected_record_hash=str(record_hash),
            )
            source_path = (root / str(source["path"])).as_posix()
            _validate_attempt_projection(
                task_key=task_key,
                task=task,
                attempt=attempt,
                source=source,
                source_path=source_path,
                snapshot=snapshot,
                expected_environment_binding_hash=environment_binding_hash,
                environment=environment,
                namespaces=namespaces,
                expected_offloads=expected_offloads,
                expected_tc_hash=expected_tc_hash,
            )
            transfer = attempt["transfer"]
            attempt_blocks = attempt["blocks"]
            assert isinstance(transfer, dict) and isinstance(attempt_blocks, list)
            transfer_csv.consume(_csv_serialized_row(transfer_fields, transfer))
            attempt_row = dict(transfer)
            attempt_row["attempt_record_hash"] = attempt["record_hash"]
            attempts_csv.consume(_csv_serialized_row(attempt_fields, attempt_row))
            transfer_count += 1
            for block in attempt_blocks:
                assert isinstance(block, dict)
                block_csv.consume(_csv_serialized_row(block_fields, block))
                block_count += 1
            del attempt
        transfer_csv.finish()
        block_csv.finish()
        attempts_csv.finish()
    transfer_summary = {
        "file": _snapshot_file_record(snapshot, "per_transfer.csv", absolute=True),
        "row_count": transfer_count,
    }
    transfer_summary.update({
        "ok_count": transfer_count,
        "failed_count": 0,
        "completed_count": transfer_count,
        "task_keys": sorted(expected_tasks),
    })
    block_summary = {
        "file": _snapshot_file_record(snapshot, "per_block.csv", absolute=True),
        "row_count": block_count,
    }
    return transfer_summary, block_summary


def _cleanup_summary(snapshot: Mapping[str, object]) -> dict[str, object]:
    value = _snapshot_json_object(snapshot, "netem_cleanup.json", label="netem cleanup")
    _require_exact_keys(
        value,
        {
            "attempts",
            "owned_namespaces",
            "owned_veths",
            "remaining_owned_namespaces",
            "remaining_root_veths",
            "verified",
        },
        label="netem cleanup",
    )
    attempts = value.get("attempts")
    namespaces = value.get("owned_namespaces")
    veths = value.get("owned_veths")
    remaining_namespaces = value.get("remaining_owned_namespaces")
    remaining_veths = value.get("remaining_root_veths")
    if (
        value.get("verified") is not True
        or not isinstance(attempts, list)
        or not isinstance(namespaces, list)
        or not isinstance(veths, list)
        or not namespaces
        or not veths
        or len(namespaces) != len(set(namespaces))
        or len(veths) != len(set(veths))
        or not all(isinstance(item, str) and item for item in [*namespaces, *veths])
        or remaining_namespaces != []
        or remaining_veths != []
    ):
        raise StorageSidecarError("netem cleanup residue semantics are invalid")
    owned = {"namespace": set(namespaces), "root_veth": set(veths)}
    observed: set[tuple[str, str]] = set()
    for row in attempts:
        if not isinstance(row, dict):
            raise StorageSidecarError("netem cleanup attempt is malformed")
        _require_exact_keys(
            row, {"kind", "name", "returncode", "stderr"}, label="netem cleanup attempt"
        )
        kind = row.get("kind")
        name = row.get("name")
        if (
            kind not in owned
            or not isinstance(name, str)
            or name not in owned[str(kind)]
            or (str(kind), name) in observed
            or type(row.get("returncode")) is not int
            or not isinstance(row.get("stderr"), str)
        ):
            raise StorageSidecarError("netem cleanup attempt binding is invalid")
        observed.add((str(kind), name))
    if observed != {
        *(('namespace', name) for name in namespaces),
        *(('root_veth', name) for name in veths),
    }:
        raise StorageSidecarError("netem cleanup attempt coverage is incomplete")
    return {
        "file": _snapshot_file_record(snapshot, "netem_cleanup.json", absolute=True),
        "verified": True,
        "remaining_owned_namespace_count": 0,
        "remaining_root_veth_count": 0,
    }


def _empty_json_collection(
    snapshot: Mapping[str, object], relative: str, *, label: str
) -> dict[str, object]:
    raw = _snapshot_read_bytes(
        snapshot,
        relative,
        label=label,
        maximum_bytes=MAX_RUN_JSON_FILE_BYTES,
    )
    value = _strict_json_bytes(raw, label=label)
    if not isinstance(value, list):
        raise StorageSidecarError(f"{label} must be a JSON list")
    return {
        "file": _snapshot_file_record(snapshot, relative, absolute=True),
        "count": len(value),
    }


def _collect_run_artifacts(
    root: Path,
    *,
    expected_plan_hash: str,
    expected_selected: int,
    expected_qlogs: int,
    expected_task_keys: Sequence[str],
    expected_qlog_task_keys: Sequence[str],
    diagnostic_allow_legacy_environment_v1: bool = False,
) -> dict[str, object]:
    """Verify a completed run tree with formal schema-v2 environment binding.

    ``diagnostic_allow_legacy_environment_v1`` is a read-only compatibility
    boundary for already-completed pre-schema-v2 evidence.  Production
    postflight generation and sidecar verification deliberately use the default
    and cannot upgrade legacy evidence to formal schema-v2 eligibility.
    """

    task_keys = list(expected_task_keys)
    qlog_task_keys = list(expected_qlog_task_keys)
    if (
        len(task_keys) != expected_selected
        or len(task_keys) != len(set(task_keys))
        or task_keys != sorted(task_keys)
        or not all(_is_sha256(key) for key in task_keys)
        or len(qlog_task_keys) != expected_qlogs
        or len(qlog_task_keys) != len(set(qlog_task_keys))
        or qlog_task_keys != sorted(qlog_task_keys)
        or not all(_is_sha256(key) for key in qlog_task_keys)
        or not set(qlog_task_keys) <= set(task_keys)
    ):
        raise StorageSidecarError("expected selected task/qlog key sets are malformed")
    expected_task_set = set(task_keys)
    expected_qlog_task_set = set(qlog_task_keys)
    snapshot = _snapshot_run_tree(root)
    resolved = snapshot["root"]
    assert isinstance(resolved, Path)
    manifest = _snapshot_json_object(snapshot, "manifest.json", label="run manifest")
    if manifest.get("schema_version") != 1 or manifest.get("plan_hash") != expected_plan_hash:
        raise StorageSidecarError("run manifest schema/plan binding differs")
    plan = _validate_plan_value(
        _snapshot_json_object(
            snapshot, "full_matrix_plan.json", label="actual full matrix plan"
        ),
        label="actual full matrix plan",
    )
    if plan.get("plan_hash") != expected_plan_hash:
        raise StorageSidecarError("actual full matrix plan differs from preflight")
    raw_plan_tasks = plan.get("tasks")
    if not isinstance(raw_plan_tasks, list):
        raise StorageSidecarError("actual full matrix plan tasks are malformed")
    plan_tasks: dict[str, Mapping[str, object]] = {}
    for task in raw_plan_tasks:
        if not isinstance(task, dict) or not _is_sha256(task.get("task_key")):
            raise StorageSidecarError("actual full matrix plan task is malformed")
        task_key = str(task["task_key"])
        if task_key in plan_tasks:
            raise StorageSidecarError("actual full matrix plan task keys are duplicate")
        plan_tasks[task_key] = task
    if not expected_task_set <= set(plan_tasks):
        raise StorageSidecarError("dry selected task key is absent from actual plan")
    expected_tasks = {key: plan_tasks[key] for key in task_keys}
    environment_binding_hash, environment = _validated_root_environment_binding(
        snapshot, manifest
    )
    _validate_root_manifest_metadata(
        snapshot,
        manifest,
        plan=plan,
        environment=environment,
        expected_tasks=expected_tasks,
        diagnostic_allow_legacy_environment_v1=(
            diagnostic_allow_legacy_environment_v1
        ),
    )
    entries, attempt_records, source_records = _manifest_entries(
        snapshot, manifest, expected_tasks=expected_tasks
    )
    qlogs = [entry for entry in entries if str(entry["path"]).endswith("/client.qlog.json")]
    sources = [entry for entry in entries if str(entry["path"]).startswith("sources/")]
    actual_qlog_task_keys: set[str] = set()
    for entry in qlogs:
        match = _QLOG_PATH.fullmatch(str(entry["path"]))
        if match is None or match.group(1) in actual_qlog_task_keys:
            raise StorageSidecarError("qlog path/ownership is not exact")
        actual_qlog_task_keys.add(match.group(1))
    if actual_qlog_task_keys != expected_qlog_task_set:
        raise StorageSidecarError("actual qlog owners differ from selected QUIC tasks")
    if not sources:
        raise StorageSidecarError("run contains no registered generated sources")
    transfers, block_summary = _csv_attempt_summaries(
        snapshot,
        expected_tasks=expected_tasks,
        attempts=attempt_records,
        sources=source_records,
        environment_binding_hash=environment_binding_hash,
        environment=environment,
    )
    if (
        transfers["row_count"] != expected_selected
        or transfers["ok_count"] != expected_selected
        or transfers["completed_count"] != expected_selected
        or transfers["failed_count"] != 0
    ):
        raise StorageSidecarError("per-transfer completion coverage is not exact")
    skipped = _empty_json_collection(snapshot, "skipped.json", label="skipped.json")
    failures = _empty_json_collection(snapshot, "failures.json", label="failures.json")
    if skipped["count"] != 0 or failures["count"] != 0:
        raise StorageSidecarError("run contains skipped or failed tasks")
    attempt_entries = [
        entry for entry in entries if _ATTEMPT_PATH.fullmatch(str(entry["path"]))
    ]
    attempt_keys: set[str] = set()
    for entry in attempt_entries:
        match = _ATTEMPT_PATH.fullmatch(str(entry["path"]))
        assert match is not None
        task_key, number = match.groups()
        if number != "0000" or task_key in attempt_keys:
            raise StorageSidecarError("run contains retry or duplicate attempt records")
        attempt_keys.add(task_key)
    if attempt_keys != expected_task_set:
        raise StorageSidecarError("attempt keys differ from selected task keys")
    tree_set = _artifact_set(entries)
    cleanup = _cleanup_summary(snapshot)
    result = {
        "root_manifest": {
            "file": _snapshot_file_record(snapshot, "manifest.json", absolute=True),
            "schema_version": 1,
            "plan_hash": expected_plan_hash,
            "registered_file_count": len(entries),
            "registered_total_bytes": sum(int(entry["bytes"]) for entry in entries),
            "tree_hash_domain": TREE_HASH_DOMAIN,
            "tree_hash": domain_hash(TREE_HASH_DOMAIN, entries),
        },
        "full_matrix_plan": {
            "file": _snapshot_file_record(
                snapshot, "full_matrix_plan.json", absolute=True
            ),
            "internal_plan_hash": str(plan["plan_hash"]),
        },
        "qlogs": _artifact_set(qlogs),
        "sources": _artifact_set(sources),
        "per_transfer": transfers,
        "per_block": block_summary,
        "skipped": skipped,
        "failures": failures,
        "cleanup": cleanup,
        "payload_material_cleanup": {
            "contract_id": PAYLOAD_MATERIAL_CONTRACT_ID,
            "verified": True,
            "verified_attempt_count": len(attempt_keys),
            "remaining_destination_payload_material_count": 0,
            "covert_channel_free_claimed": False,
        },
        "attempt_count": len(attempt_keys),
        "tree_artifact_set": tree_set,
    }
    final_snapshot = _snapshot_run_tree(resolved)
    if _tree_snapshot_signature(snapshot) != _tree_snapshot_signature(final_snapshot):
        raise StorageSidecarError("run tree changed between semantic and final snapshots")
    return result


def _storage_identity_equal(before: Mapping[str, object], after: Mapping[str, object]) -> bool:
    try:
        before_windows = before["windows_host"]  # type: ignore[index]
        after_windows = after["windows_host"]  # type: ignore[index]
        before_win = before["windows_host"]["backing"]  # type: ignore[index]
        after_win = after["windows_host"]["backing"]  # type: ignore[index]
        before_drive = before["windows_host"]["drive"]  # type: ignore[index]
        after_drive = after["windows_host"]["drive"]  # type: ignore[index]
        before_wsl = before["wsl_backing"]  # type: ignore[index]
        after_wsl = after["wsl_backing"]  # type: ignore[index]
        before_btrfs = before["btrfs"]  # type: ignore[index]
        after_btrfs = after["btrfs"]  # type: ignore[index]
        before_mount = before["mount"]  # type: ignore[index]
        after_mount = after["mount"]  # type: ignore[index]
        before_loop = before["loop"]  # type: ignore[index]
        after_loop = after["loop"]  # type: ignore[index]
    except (KeyError, TypeError):
        return False
    return (
        all(
            before_windows.get(name) == after_windows.get(name)  # type: ignore[union-attr]
            for name in ("powershell_version", "powershell_edition")
        )
        and all(
            before_win.get(name) == after_win.get(name)  # type: ignore[union-attr]
            for name in (
                "requested_path",
                "final_path",
                "volume_root",
                "volume_serial_hex",
                "file_id_hex",
                "attributes_uint32",
                "sparse",
                "reparse_point",
                "logical_bytes",
                "creation_time_utc",
            )
        )
        and all(
            before_drive.get(name) == after_drive.get(name)  # type: ignore[union-attr]
            for name in ("root", "filesystem", "cluster_bytes", "total_bytes")
        )
        and before_wsl == after_wsl
        and all(
            before_loop.get(name) == after_loop.get(name)  # type: ignore[union-attr]
            for name in (
                "path",
                "major_minor",
                "back_file_reported",
                "sysfs_backing_file",
                "offset_bytes",
                "sizelimit_bytes",
                "size_bytes",
                "logical_sector_bytes",
                "read_only",
                "autoclear",
            )
        )
        and all(
            before_btrfs.get(name) == after_btrfs.get(name)  # type: ignore[union-attr]
            for name in ("uuid", "label", "device_uuid", "device", "total_bytes")
        )
        and before_mount == after_mount
        and before.get("discard") == after.get("discard")
    )


def _probe_tool_records(snapshot: Mapping[str, object]) -> dict[str, object]:
    raw = snapshot.get("raw_linux_probes")
    if not isinstance(raw, dict):
        raise StorageSidecarError("storage snapshot raw probe set is malformed")
    result: dict[str, object] = {}
    for name, record in raw.items():
        if not isinstance(record, dict) or not isinstance(record.get("executable"), dict):
            raise StorageSidecarError(f"storage probe executable record is malformed: {name}")
        result[name] = record["executable"]
    return result


def _capture_execution_tools(preflight: Mapping[str, object]) -> dict[str, object]:
    invocation = preflight.get("invocation")
    repository = preflight.get("repository")
    if not isinstance(invocation, dict) or not isinstance(repository, dict):
        raise StorageSidecarError("preflight execution tool bindings are malformed")
    runner = invocation.get("runner_executable")
    tc = invocation.get("tc_binary")
    git = repository.get("git_executable")
    source_set = repository.get("source_set")
    if not all(isinstance(item, dict) for item in (runner, tc, git, source_set)):
        raise StorageSidecarError("preflight execution tool records are malformed")
    return {
        "runner_executable": _file_record(
            Path(str(runner["absolute_path"])), label="runner executable after"
        ),
        "tc_binary": _file_record(
            Path(str(tc["absolute_path"])), label="tc binary after"
        ),
        "git_executable": _file_record(
            Path(str(git["absolute_path"])), label="Git executable after"
        ),
        "sidecar_source_set": _source_set(Path(str(repository["root"]))),
    }


class _CgroupV2Scope:
    """One fd-anchored cgroup-v2 leaf containing the runner and all descendants."""

    def __init__(self) -> None:
        if sys.platform != "linux":
            raise StorageSidecarError("formal execution requires Linux cgroup v2")
        try:
            membership = Path("/proc/self/cgroup").read_text(
                encoding="ascii", errors="strict"
            )
        except OSError as exc:
            raise StorageSidecarError("cannot read the wrapper cgroup membership") from exc
        rows = [line.split(":", 2) for line in membership.splitlines() if line]
        unified = [parts[2] for parts in rows if len(parts) == 3 and parts[:2] == ["0", ""]]
        if len(unified) != 1 or not unified[0].startswith("/"):
            raise StorageSidecarError("wrapper is not in one cgroup-v2 hierarchy")
        relative_parent = unified[0].lstrip("/")
        parent = (Path("/sys/fs/cgroup") / relative_parent).resolve(strict=True)
        cgroup_root = Path("/sys/fs/cgroup").resolve(strict=True)
        if not parent.is_relative_to(cgroup_root):
            raise StorageSidecarError("wrapper cgroup escapes the cgroup-v2 mount")
        parent_flags = (
            os.O_RDONLY
            | getattr(os, "O_DIRECTORY", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        self.parent_path = parent
        self.name = f"sacf-sidecar-{os.getpid()}-{time.monotonic_ns()}"
        self.hierarchy_path = (
            f"/{relative_parent}/{self.name}" if relative_parent else f"/{self.name}"
        )
        self.path = parent / self.name
        self.parent_fd = os.open(parent, parent_flags)
        self.directory_fd = -1
        self.join_fd = -1
        self.identity: tuple[int, int, int] | None = None
        self.events_after_launch: dict[str, int] | None = None
        self.events_before_removal: dict[str, int] | None = None
        self.parent_controllers: list[str] = []
        self.leaf_controllers: list[str] = []
        self.created = False
        self.removed = False
        try:
            os.mkdir(self.name, mode=0o700, dir_fd=self.parent_fd)
            self.created = True
            self.directory_fd = os.open(self.name, parent_flags, dir_fd=self.parent_fd)
            details = os.fstat(self.directory_fd)
            if not stat.S_ISDIR(details.st_mode):
                raise StorageSidecarError("created cgroup leaf is not a directory")
            self.identity = (
                int(details.st_dev),
                int(details.st_ino),
                int(stat.S_IFMT(details.st_mode)),
            )
            self.parent_controllers = self._controllers(parent=True)
            self.leaf_controllers = self._controllers(parent=False)
            self.join_fd = os.open(
                "cgroup.procs",
                os.O_WRONLY | getattr(os, "O_CLOEXEC", 0),
                dir_fd=self.directory_fd,
            )
            if self.processes():
                raise StorageSidecarError("new cgroup leaf is unexpectedly populated")
            self.events()
        except BaseException:
            self.abort_empty()
            raise

    def _read_pseudofile(self, name: str) -> bytes:
        descriptor = os.open(
            name,
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0),
            dir_fd=self.directory_fd,
        )
        try:
            chunks: list[bytes] = []
            while True:
                chunk = os.read(descriptor, 65536)
                if not chunk:
                    break
                chunks.append(chunk)
            return b"".join(chunks)
        finally:
            os.close(descriptor)

    def _controllers(self, *, parent: bool) -> list[str]:
        directory_fd = self.parent_fd if parent else self.directory_fd
        descriptor = os.open(
            "cgroup.controllers",
            os.O_RDONLY | getattr(os, "O_CLOEXEC", 0),
            dir_fd=directory_fd,
        )
        try:
            raw = os.read(descriptor, 65536)
            if os.read(descriptor, 1):
                raise StorageSidecarError("cgroup.controllers exceeds the fixed bound")
        finally:
            os.close(descriptor)
        try:
            values = raw.decode("ascii", errors="strict").split()
        except UnicodeDecodeError as exc:
            raise StorageSidecarError("cgroup.controllers is not ASCII") from exc
        if len(values) != len(set(values)) or any(
            re.fullmatch(r"[a-z0-9_]+", value) is None for value in values
        ):
            raise StorageSidecarError("cgroup.controllers is malformed")
        return sorted(values)

    def events(self) -> dict[str, int]:
        try:
            text = self._read_pseudofile("cgroup.events").decode("ascii", errors="strict")
        except (OSError, UnicodeDecodeError) as exc:
            raise StorageSidecarError("cannot read dedicated cgroup.events") from exc
        result: dict[str, int] = {}
        for line in text.splitlines():
            parts = line.split()
            if len(parts) != 2 or parts[0] in result or not parts[1].isdigit():
                raise StorageSidecarError("dedicated cgroup.events is malformed")
            result[parts[0]] = int(parts[1])
        if result.get("populated") not in {0, 1}:
            raise StorageSidecarError("dedicated cgroup.events omits populated")
        return result

    def processes(self) -> list[int]:
        try:
            text = self._read_pseudofile("cgroup.procs").decode("ascii", errors="strict")
        except (OSError, UnicodeDecodeError) as exc:
            raise StorageSidecarError("cannot read dedicated cgroup.procs") from exc
        values: list[int] = []
        for line in text.splitlines():
            if not line.isdigit() or int(line) <= 0:
                raise StorageSidecarError("dedicated cgroup.procs is malformed")
            values.append(int(line))
        if len(values) != len(set(values)):
            raise StorageSidecarError("dedicated cgroup.procs contains duplicate PIDs")
        return sorted(values)

    def child_preexec(self) -> None:
        if os.write(self.join_fd, b"0\n") != 2:
            raise OSError("short write while joining the dedicated cgroup")

    def close_join_fd(self) -> None:
        if self.join_fd >= 0:
            os.close(self.join_fd)
            self.join_fd = -1

    def mark_launched(self, runner_pid: int) -> None:
        self.close_join_fd()
        self.events_after_launch = self.events()
        processes = self.processes()
        try:
            raw_membership = Path(f"/proc/{runner_pid}/cgroup").read_text(
                encoding="ascii", errors="strict"
            )
        except FileNotFoundError:
            if runner_pid in processes:
                raise StorageSidecarError(
                    "runner cgroup.procs membership outlived /proc identity"
                )
            return
        except (OSError, UnicodeDecodeError) as exc:
            raise StorageSidecarError("cannot cross-check runner /proc cgroup") from exc
        rows = [line.split(":", 2) for line in raw_membership.splitlines() if line]
        unified = [parts[2] for parts in rows if len(parts) == 3 and parts[:2] == ["0", ""]]
        if (
            len(unified) != 1
            or unified[0] != self.hierarchy_path
            or runner_pid not in processes
        ):
            raise StorageSidecarError("live runner did not enter the exact cgroup leaf")

    def wait_empty(self, timeout_seconds: float) -> bool:
        deadline = time.monotonic() + timeout_seconds
        while True:
            if self.events().get("populated") == 0 and not self.processes():
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)

    def terminate_all(self) -> tuple[int | None, bool]:
        sent_term = False
        for pid in self.processes():
            try:
                os.kill(pid, signal.SIGTERM)
                sent_term = True
            except ProcessLookupError:
                pass
        if self.wait_empty(5.0):
            return (int(signal.SIGTERM) if sent_term else None, False)
        kill_fd = os.open(
            "cgroup.kill",
            os.O_WRONLY | getattr(os, "O_CLOEXEC", 0),
            dir_fd=self.directory_fd,
        )
        try:
            if os.write(kill_fd, b"1\n") != 2:
                raise StorageSidecarError("short write to dedicated cgroup.kill")
        finally:
            os.close(kill_fd)
        if not self.wait_empty(5.0):
            raise StorageSidecarError("dedicated cgroup remained populated after cgroup.kill")
        return int(signal.SIGKILL), True

    def finish(self) -> dict[str, object]:
        self.close_join_fd()
        if not self.wait_empty(0.0):
            raise StorageSidecarError("dedicated cgroup is populated before postflight")
        self.events_before_removal = self.events()
        if self.events_before_removal.get("populated") != 0 or self.processes():
            raise StorageSidecarError("dedicated cgroup is not empty before removal")
        final_details = os.fstat(self.directory_fd)
        final_identity = (
            int(final_details.st_dev),
            int(final_details.st_ino),
            int(stat.S_IFMT(final_details.st_mode)),
        )
        if self.identity is None or final_identity != self.identity:
            raise StorageSidecarError("dedicated cgroup directory identity changed")
        os.rmdir(self.name, dir_fd=self.parent_fd)
        self.removed = True
        try:
            os.stat(self.name, dir_fd=self.parent_fd, follow_symlinks=False)
        except FileNotFoundError:
            pass
        else:
            raise StorageSidecarError("dedicated cgroup path remains after removal")
        record = {
            "version": 2,
            "path": self.path.as_posix(),
            "parent_path": self.parent_path.as_posix(),
            "st_dev": self.identity[0],
            "st_ino": self.identity[1],
            "events_after_launch": dict(self.events_after_launch or {"populated": 0}),
            "events_before_removal": dict(self.events_before_removal),
            "parent_controllers": list(self.parent_controllers),
            "leaf_controllers": list(self.leaf_controllers),
            "populated_before_postflight": False,
            "removed_before_postflight": True,
        }
        os.close(self.directory_fd)
        self.directory_fd = -1
        os.close(self.parent_fd)
        self.parent_fd = -1
        return record

    def abort_empty(self) -> None:
        failure: BaseException | None = None
        try:
            self.close_join_fd()
            if self.directory_fd >= 0:
                if not self.wait_empty(0.0):
                    self.terminate_all()
                if not self.wait_empty(0.0):
                    raise StorageSidecarError(
                        "dedicated cgroup could not be proven empty during abort"
                    )
            if self.created and self.parent_fd >= 0:
                os.rmdir(self.name, dir_fd=self.parent_fd)
                self.removed = True
                try:
                    os.stat(self.name, dir_fd=self.parent_fd, follow_symlinks=False)
                except FileNotFoundError:
                    pass
                else:
                    raise StorageSidecarError(
                        "dedicated cgroup remains after abort removal"
                    )
        except BaseException as exc:
            failure = exc
        finally:
            if self.directory_fd >= 0:
                try:
                    os.close(self.directory_fd)
                except OSError as exc:
                    failure = failure or exc
                self.directory_fd = -1
            if self.parent_fd >= 0:
                try:
                    os.close(self.parent_fd)
                except OSError as exc:
                    failure = failure or exc
                self.parent_fd = -1
        if failure is not None:
            raise StorageSidecarError(
                "dedicated cgroup abort could not prove quiescence and removal"
            ) from failure


def _create_cgroup_scope() -> _CgroupV2Scope:
    return _CgroupV2Scope()


def _run_monitored(
    argv: Sequence[str],
    *,
    cwd: Path,
    backing_wsl: Path,
    floor_bytes: int,
    interval_seconds: float,
    expected_executable: Mapping[str, object] | None = None,
    expected_environment: Mapping[str, object] | None = None,
    sealing_handoff: Callable[[int, int | None, dict[str, object]], None]
    | None = None,
) -> tuple[int, int | None, dict[str, object]]:
    if (
        not math.isfinite(interval_seconds)
        or interval_seconds <= 0
        or interval_seconds > DEFAULT_MONITOR_INTERVAL_SECONDS
    ):
        raise StorageSidecarError("monitor interval must be finite and in (0, 30] seconds")
    if not argv:
        raise StorageSidecarError("runner argv is empty")
    (
        _lexical,
        resolved,
        descriptor,
        executable_record,
        executable_identity,
    ) = _open_bound_executable(str(argv[0]), label="runner executable")
    process: subprocess.Popen[bytes] | None = None
    scope: _CgroupV2Scope | None = None
    try:
        if expected_executable is not None and executable_record != dict(
            expected_executable
        ):
            raise StorageSidecarError("runner executable changed after preflight")
        runner_environment = (
            _runner_environment(require_tc=False)
            if expected_environment is None
            else _validate_runner_environment_record(
                expected_environment, require_tc=True, require_live=True
            )
        )
        scope = _create_cgroup_scope()
        runner_started = time.monotonic_ns()
        process = subprocess.Popen(
            list(argv),
            cwd=cwd,
            env=runner_environment,
            executable=f"/proc/self/fd/{descriptor}",
            pass_fds=(descriptor, scope.join_fd),
            preexec_fn=scope.child_preexec,
            shell=False,
            start_new_session=True,
        )
        scope.mark_launched(process.pid)
    except BaseException as exc:
        cleanup_error: BaseException | None = None
        if scope is not None:
            try:
                scope.abort_empty()
            except BaseException as abort_exc:
                cleanup_error = abort_exc
        try:
            _finish_bound_executable(
                resolved=resolved,
                descriptor=descriptor,
                record=executable_record,
                identity=executable_identity,
                label="runner executable",
            )
        except BaseException as executable_exc:
            cleanup_error = cleanup_error or executable_exc
        if process is not None or cleanup_error is not None:
            raise _ContainmentUnproven(
                "runner launch/containment evidence failed before monitoring"
            ) from (cleanup_error or exc)
        raise
    try:
        _finish_bound_executable(
            resolved=resolved,
            descriptor=descriptor,
            record=executable_record,
            identity=executable_identity,
            label="runner executable",
        )
    except BaseException as exc:
        assert scope is not None
        try:
            scope.terminate_all()
            process.wait(timeout=5)
            scope.abort_empty()
        except BaseException as cleanup_exc:
            raise _ContainmentUnproven(
                "runner executable binding failed and containment cleanup is unproven"
            ) from cleanup_exc
        raise _ContainmentUnproven(
            "runner executable binding failed after launch; no controlled monitor exists"
        ) from exc
    assert scope is not None
    samples: list[dict[str, int]] = []
    breached = False
    termination_signal: int | None = None
    termination_reason: str | None = None
    residue_detected = False
    kill_escalated = False
    pending: BaseException | None = None

    def sample() -> int:
        available = int(shutil.disk_usage(backing_wsl).free)
        sampled_ns = time.monotonic_ns()
        if samples:
            sampled_ns = max(sampled_ns, int(samples[-1]["monotonic_ns"]) + 1)
        samples.append(
            {"monotonic_ns": sampled_ns, "available_free_bytes": available}
        )
        return available

    try:
        while True:
            if sample() < floor_bytes:
                breached = True
                termination_reason = "host_free_floor_breach"
                termination_signal, kill_escalated = scope.terminate_all()
                break
            leader_status = process.poll()
            if leader_status is not None:
                if not scope.wait_empty(0.0):
                    residue_detected = True
                    termination_reason = "descendant_residue_after_leader_exit"
                    termination_signal, kill_escalated = scope.terminate_all()
                break
            try:
                process.wait(timeout=interval_seconds)
            except subprocess.TimeoutExpired:
                pass
    except BaseException as exc:
        pending = exc
        termination_reason = (
            "external_signal"
            if isinstance(exc, _ExternalTermination)
            else "wrapper_exception"
        )
        try:
            termination_signal, kill_escalated = scope.terminate_all()
        except BaseException as termination_exc:
            try:
                scope.abort_empty()
            except BaseException as abort_exc:
                raise _ContainmentUnproven(
                    "runner containment remained unproven after monitor interruption"
                ) from abort_exc
            raise _ContainmentUnproven(
                "runner containment cleanup lacked a controlled monitor record"
            ) from termination_exc

    # Once the sampling loop ends, handled asynchronous termination must not
    # interrupt leader reaping, cgroup quiescence/removal, the final sample, or
    # delivery of the complete monitor to execute().  A signal that races this
    # transition is first classified and contained, then the transition is
    # retried with the signal set blocked.
    blocked_signals = {
        int(getattr(signal, name))
        for name in ("SIGTERM", "SIGHUP", "SIGINT", "SIGQUIT")
        if hasattr(signal, name)
    }
    previous_mask: set[signal.Signals] | None = None
    if os.name != "nt":
        while previous_mask is None:
            try:
                previous_mask = signal.pthread_sigmask(
                    signal.SIG_BLOCK, blocked_signals
                )
            except _ExternalTermination as exc:
                pending = exc
                termination_reason = "external_signal"
                try:
                    termination_signal, kill_escalated = scope.terminate_all()
                except BaseException as termination_exc:
                    try:
                        scope.abort_empty()
                    except BaseException as abort_exc:
                        raise _ContainmentUnproven(
                            "runner containment remained unproven during sealing handoff"
                        ) from abort_exc
                    raise _ContainmentUnproven(
                        "runner containment cleanup failed during sealing handoff"
                    ) from termination_exc

    cgroup_record: dict[str, object] | None = None
    monitor: dict[str, object] | None = None
    returncode = -1
    post_error: BaseException | None = None
    try:
        if process.poll() is None:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                termination_signal, kill_escalated = scope.terminate_all()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired as wait_exc:
                    raise StorageSidecarError(
                        "runner leader remained live after cgroup cleanup"
                    ) from wait_exc
        if not scope.wait_empty(0.0):
            residue_detected = True
            termination_reason = (
                termination_reason or "descendant_residue_before_postflight"
            )
            termination_signal, kill_escalated = scope.terminate_all()
        cgroup_record = scope.finish()
        if sample() < floor_bytes:
            breached = True
        runner_finished = max(
            time.monotonic_ns(), int(samples[-1]["monotonic_ns"])
        )
        returncode = int(process.returncode if process.returncode is not None else -1)
        cgroup_record.update(
            {
                "runner_pid": int(process.pid),
                "residue_detected": residue_detected,
                "termination_reason": termination_reason,
                "kill_escalated": kill_escalated,
                "requested_signal": (
                    pending.signum
                    if isinstance(pending, _ExternalTermination)
                    else None
                ),
            }
        )
        monitor = {
            "source": "WSL shutil.disk_usage backing volume",
            "interval_seconds": float(interval_seconds),
            "runner_started_monotonic_ns": runner_started,
            "runner_finished_monotonic_ns": runner_finished,
            "sample_count": len(samples),
            "minimum_available_free_bytes": min(
                sample_row["available_free_bytes"] for sample_row in samples
            ),
            "threshold_bytes": floor_bytes,
            "breached": breached,
            "samples": samples,
            "cgroup_v2": cgroup_record,
            "limitations": list(MONITOR_LIMITATIONS),
        }
        if sealing_handoff is not None:
            sealing_handoff(returncode, termination_signal, monitor)
    except BaseException as exc:
        post_error = exc
        try:
            scope.abort_empty()
        except BaseException as abort_exc:
            post_error = _ContainmentUnproven(
                "dedicated cgroup could not be proven quiescent before postflight"
            )
            post_error.__cause__ = abort_exc

    delivered_signal: BaseException | None = None
    if previous_mask is not None:
        try:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        except BaseException as exc:
            delivered_signal = exc
    if post_error is not None:
        if isinstance(post_error, _ContainmentUnproven):
            raise post_error
        raise _ContainmentUnproven(
            "post-loop cgroup/monitor handoff lacked controlled evidence"
        ) from post_error
    assert cgroup_record is not None and monitor is not None
    if delivered_signal is not None:
        if isinstance(delivered_signal, _ExternalTermination):
            pending = delivered_signal
            termination_reason = "external_signal"
            cgroup_record["termination_reason"] = termination_reason
            cgroup_record["requested_signal"] = delivered_signal.signum
        else:
            raise _ContainmentUnproven(
                "post-loop signal-mask restoration failed"
            ) from delivered_signal
    try:
        if pending is not None:
            raise _MonitoredInterruption(
                pending,
                returncode=returncode,
                termination_signal=termination_signal,
                monitor=monitor,
            )
        return returncode, termination_signal, monitor
    except _ExternalTermination as exc:
        # A signal arriving after unmask but before the Python return bytecode
        # completes still receives the already-finished containment record.
        cgroup_record["termination_reason"] = "external_signal"
        cgroup_record["requested_signal"] = exc.signum
        raise _MonitoredInterruption(
            exc,
            returncode=returncode,
            termination_signal=termination_signal,
            monitor=monitor,
        ) from exc


def _build_postflight(
    args: argparse.Namespace,
    *,
    preflight: Mapping[str, object],
    preflight_path: Path,
    returncode: int,
    termination_signal: int | None,
    monitor: Mapping[str, object],
    runner_execution_error: str | None,
    post_containment_signal: Mapping[str, object] | None,
) -> dict[str, object]:
    run_binding = preflight["run_binding"]
    continuous = preflight["continuous_process"]
    before = preflight["storage"]
    assert isinstance(run_binding, dict) and isinstance(continuous, dict)
    assert isinstance(before, dict)
    _validate_payload_material_contract(
        preflight.get("payload_retention_contract"), label="preflight"
    )
    errors: list[str] = []
    if runner_execution_error is not None:
        errors.append(runner_execution_error)
    monitor_validation_error: str | None = None
    try:
        _validate_monitor_record(
            monitor,
            floor_bytes=int(args.host_free_floor_bytes),
            returncode=returncode,
            termination_signal=termination_signal,
            runner_execution_error=runner_execution_error,
        )
    except Exception as exc:
        monitor_validation_error = (
            f"host_free_monitor:{type(exc).__name__}:{exc}"
        )
        errors.append(monitor_validation_error)
    after: dict[str, object] | None = None
    artifacts: dict[str, object] | None = None
    wsl_environment_after: dict[str, object] | None = None
    execution_tools_after: dict[str, object] | None = None
    storage_after_error: str | None = None
    run_artifacts_error: str | None = None
    wsl_environment_after_error: str | None = None
    execution_tools_after_error: str | None = None
    try:
        after = _capture_storage_snapshot(args)
        _validate_snapshot_record(
            after,
            label="captured postflight",
            expected_repository=Path(args.repository),
            expected_mountpoint=Path(args.mountpoint),
            expected_backing_wsl=Path(args.backing_wsl),
            expected_backing_windows=str(args.backing_windows),
            expected_loop_device=Path(args.loop_device),
            expected_fs_uuid=str(args.expected_fs_uuid),
            expected_fs_label=str(args.expected_fs_label),
        )
    except Exception as exc:  # The failure is sealed; a PASS is impossible.
        storage_after_error = f"storage_after:{type(exc).__name__}:{exc}"
        errors.append(storage_after_error)
    try:
        artifacts = _collect_run_artifacts(
            Path(str(run_binding["run_root"])),
            expected_plan_hash=str(run_binding["expected_plan_hash"]),
            expected_selected=int(run_binding["selected_task_count"]),
            expected_qlogs=int(run_binding["expected_qlog_count"]),
            expected_task_keys=list(run_binding["selected_task_keys"]),
            expected_qlog_task_keys=list(run_binding["expected_qlog_task_keys"]),
        )
    except Exception as exc:  # The failure is sealed; a PASS is impossible.
        run_artifacts_error = f"run_artifacts:{type(exc).__name__}:{exc}"
        errors.append(run_artifacts_error)
    try:
        wsl_environment_after = _capture_wsl_environment()
    except Exception as exc:
        wsl_environment_after_error = f"wsl_environment_after:{type(exc).__name__}:{exc}"
        errors.append(wsl_environment_after_error)
    try:
        execution_tools_after = _capture_execution_tools(preflight)
    except Exception as exc:
        execution_tools_after_error = f"execution_tools_after:{type(exc).__name__}:{exc}"
        errors.append(execution_tools_after_error)

    same_process = (
        continuous.get("boot_id") == _boot_id() and continuous.get("pid") == os.getpid()
    )
    identity_same = after is not None and _storage_identity_equal(before, after)
    device_errors_zero = bool(
        after is not None
        and isinstance(after.get("device_errors"), dict)
        and all(after["device_errors"].get(name) == 0 for name in DEVICE_ERROR_NAMES)  # type: ignore[index]
    )
    host_floor_post = False
    if after is not None:
        try:
            host_floor_post = (
                int(after["windows_host"]["drive"]["available_free_bytes"])  # type: ignore[index]
                >= int(args.host_free_floor_bytes)
            )
        except (KeyError, TypeError, ValueError):
            host_floor_post = False
    checks = {
        "same_boot_and_wrapper_process": same_process,
        "runner_returncode_zero": returncode == 0,
        "runner_execution_error_absent": runner_execution_error is None,
        "post_containment_signal_absent": post_containment_signal is None,
        "host_free_monitor_semantics_valid": monitor_validation_error is None,
        "host_floor_never_breached": monitor.get("breached") is False
        and int(monitor.get("minimum_available_free_bytes", -1))
        >= int(args.host_free_floor_bytes),
        "runner_cgroup_empty_and_removed": bool(
            isinstance(monitor.get("cgroup_v2"), dict)
            and monitor["cgroup_v2"].get("populated_before_postflight") is False  # type: ignore[index]
            and monitor["cgroup_v2"].get("removed_before_postflight") is True  # type: ignore[index]
            and monitor["cgroup_v2"].get("residue_detected") is False  # type: ignore[index]
        ),
        "storage_after_captured": after is not None,
        "pre_post_storage_identity_same": identity_same,
        "probe_tools_stable": bool(
            after is not None
            and _probe_tool_records(before) == _probe_tool_records(after)
        ),
        "mount_options_stable": bool(
            identity_same
            and before.get("mount") == after.get("mount")  # type: ignore[union-attr]
        ),
        "btrfs_device_errors_zero": device_errors_zero,
        "host_floor_held_at_postflight": host_floor_post,
        "run_manifest_exact_closure": artifacts is not None,
        "actual_plan_matches_preflight": bool(
            artifacts is not None
            and artifacts["full_matrix_plan"]["internal_plan_hash"]  # type: ignore[index]
            == run_binding["expected_plan_hash"]
        ),
        "selected_task_coverage_complete": bool(
            artifacts is not None
            and artifacts["per_transfer"]["row_count"]  # type: ignore[index]
            == run_binding["selected_task_count"]
            and artifacts["attempt_count"] == run_binding["selected_task_count"]
        ),
        "all_transfers_ok_completed": bool(
            artifacts is not None
            and artifacts["per_transfer"]["failed_count"] == 0  # type: ignore[index]
            and artifacts["per_transfer"]["completed_count"]  # type: ignore[index]
            == run_binding["selected_task_count"]
        ),
        "no_failures_skips_or_retries": bool(
            artifacts is not None
            and artifacts["skipped"]["count"] == 0  # type: ignore[index]
            and artifacts["failures"]["count"] == 0  # type: ignore[index]
        ),
        "qlog_set_exact": bool(
            artifacts is not None
            and artifacts["qlogs"]["count"] == run_binding["expected_qlog_count"]  # type: ignore[index]
        ),
        "source_set_nonempty": bool(
            artifacts is not None and artifacts["sources"]["count"] > 0  # type: ignore[index]
        ),
        "received_payload_material_cleanup_verified": bool(
            artifacts is not None
            and artifacts["payload_material_cleanup"]["verified"] is True  # type: ignore[index]
            and artifacts["payload_material_cleanup"]["verified_attempt_count"]  # type: ignore[index]
            == run_binding["selected_task_count"]
            and artifacts["payload_material_cleanup"]["covert_channel_free_claimed"]  # type: ignore[index]
            is False
        ),
        "netem_cleanup_and_residue_verified": bool(
            artifacts is not None and artifacts["cleanup"]["verified"] is True  # type: ignore[index]
        ),
        "wsl_environment_stable": bool(
            wsl_environment_after is not None
            and wsl_environment_after.get("environment_binding_hash")
            == preflight["wsl_environment"]["environment_binding_hash"]  # type: ignore[index]
        ),
        "execution_tools_stable": bool(
            execution_tools_after is not None
            and execution_tools_after
            == {
                "runner_executable": preflight["invocation"]["runner_executable"],  # type: ignore[index]
                "tc_binary": preflight["invocation"]["tc_binary"],  # type: ignore[index]
                "git_executable": preflight["repository"]["git_executable"],  # type: ignore[index]
                "sidecar_source_set": preflight["repository"]["source_set"],  # type: ignore[index]
            }
        ),
    }
    gate = _gate(checks)
    if errors:
        gate["status"] = "FAIL"
        gate["reasons"] = sorted([*gate["reasons"], *errors])  # type: ignore[index]

    storage_delta: dict[str, int] | None = None
    if after is not None:
        storage_delta = {
            "windows_allocated_bytes": int(after["windows_host"]["backing"]["allocated_bytes"])  # type: ignore[index]
            - int(before["windows_host"]["backing"]["allocated_bytes"]),  # type: ignore[index]
            "windows_available_free_bytes": int(after["windows_host"]["drive"]["available_free_bytes"])  # type: ignore[index]
            - int(before["windows_host"]["drive"]["available_free_bytes"]),  # type: ignore[index]
            "btrfs_available_bytes": int(after["btrfs"]["statvfs_available_bytes"])  # type: ignore[index]
            - int(before["btrfs"]["statvfs_available_bytes"]),  # type: ignore[index]
            "run_tree_logical_bytes": 0
            if artifacts is None
            else int(artifacts["root_manifest"]["registered_total_bytes"]),  # type: ignore[index]
        }
    finished = time.monotonic_ns()
    postflight: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "record_type": "storage_postflight",
        "created_utc": _utc_now(),
        "hash_domain": POST_HASH_DOMAIN,
        "preflight": {
            "path": "preflight.json",
            "bytes": preflight_path.stat().st_size,
            "sha256": sha256_file(preflight_path),
            "preflight_hash": preflight["preflight_hash"],
        },
        "continuous_process": {
            "boot_id": continuous["boot_id"],
            "pid": continuous["pid"],
            "started_monotonic_ns": continuous["monotonic_ns"],
            "finished_monotonic_ns": finished,
            "elapsed_monotonic_ns": finished - int(continuous["monotonic_ns"]),
        },
        "runner_result": {
            "argv_hash": preflight["invocation"]["runner_argv_hash"],  # type: ignore[index]
            "returncode": int(returncode),
            "termination_signal": termination_signal,
            "status": "complete" if returncode == 0 else "failed",
        },
        "runner_execution_error": runner_execution_error,
        "post_containment_signal": (
            None if post_containment_signal is None else dict(post_containment_signal)
        ),
        "payload_retention_contract": _payload_material_contract(),
        "host_free_monitor": dict(monitor),
        "storage_after": after,
        "storage_after_error": storage_after_error,
        "storage_delta": storage_delta,
        "run_artifacts": artifacts,
        "run_artifacts_error": run_artifacts_error,
        "wsl_environment_after": wsl_environment_after,
        "wsl_environment_after_error": wsl_environment_after_error,
        "execution_tools_after": execution_tools_after,
        "execution_tools_after_error": execution_tools_after_error,
        "gate": gate,
    }
    _domain_seal(postflight, field="postflight_hash", domain=POST_HASH_DOMAIN)
    return postflight


def _verify_file_record(record: Mapping[str, object], *, label: str) -> Path:
    _require_exact_keys(record, {"absolute_path", "bytes", "sha256"}, label=label)
    path = record.get("absolute_path")
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise StorageSidecarError(f"{label} path is invalid")
    expected_bytes = _strict_int(record.get("bytes"), label=f"{label} bytes")
    if not _is_sha256(record.get("sha256")):
        raise StorageSidecarError(f"{label} hash is invalid")
    live = _file_record(Path(path), label=label)
    if (
        path != live["absolute_path"]
        or live["bytes"] != expected_bytes
        or live["sha256"] != record["sha256"]
    ):
        raise StorageSidecarError(f"{label} live binding changed")
    return Path(str(live["absolute_path"]))


def _validate_gate_record(value: object, *, label: str) -> None:
    if not isinstance(value, dict):
        raise StorageSidecarError(f"{label} gate is malformed")
    _require_exact_keys(value, {"status", "reasons", "checks"}, label=f"{label} gate")
    checks = value.get("checks")
    reasons = value.get("reasons")
    if (
        not isinstance(checks, dict)
        or not checks
        or any(type(item) is not bool for item in checks.values())
        or not isinstance(reasons, list)
        or not all(isinstance(item, str) and item for item in reasons)
        or reasons != sorted(set(reasons))
        or value.get("status") not in {"PASS", "FAIL"}
    ):
        raise StorageSidecarError(f"{label} gate values are malformed")
    failed_checks = sorted(name for name, passed in checks.items() if not passed)
    if value.get("status") == "PASS" and (failed_checks or reasons):
        raise StorageSidecarError(f"{label} PASS gate contains failures")
    if value.get("status") == "FAIL" and not reasons:
        raise StorageSidecarError(f"{label} FAIL gate has no reasons")
    if any(reason not in failed_checks for reason in reasons) and label == "preflight":
        raise StorageSidecarError("preflight gate contains a non-check reason")


def _validate_monitor_record(
    value: object,
    *,
    floor_bytes: int,
    returncode: int,
    termination_signal: int | None,
    runner_execution_error: str | None,
) -> None:
    if not isinstance(value, dict):
        raise StorageSidecarError("host free monitor is malformed")
    _require_exact_keys(
        value,
        {
            "source",
            "interval_seconds",
            "runner_started_monotonic_ns",
            "runner_finished_monotonic_ns",
            "sample_count",
            "minimum_available_free_bytes",
            "threshold_bytes",
            "breached",
            "samples",
            "cgroup_v2",
            "limitations",
        },
        label="host free monitor",
    )
    interval = value.get("interval_seconds")
    samples = value.get("samples")
    sample_count = _strict_int(value.get("sample_count"), label="monitor sample count")
    minimum = value.get("minimum_available_free_bytes")
    runner_started_raw = value.get("runner_started_monotonic_ns")
    runner_finished_raw = value.get("runner_finished_monotonic_ns")
    if (
        value.get("source") != "WSL shutil.disk_usage backing volume"
        or isinstance(interval, bool)
        or not isinstance(interval, (int, float))
        or not math.isfinite(float(interval))
        or not 0 < float(interval) <= DEFAULT_MONITOR_INTERVAL_SECONDS
        or value.get("threshold_bytes") != floor_bytes
        or type(value.get("breached")) is not bool
        or value.get("limitations") != list(MONITOR_LIMITATIONS)
        or not isinstance(samples, list)
        or sample_count != len(samples)
    ):
        raise StorageSidecarError("host free monitor policy is inconsistent")
    cgroup = value.get("cgroup_v2")
    if runner_execution_error is not None and sample_count == 0:
        if (
            not isinstance(runner_execution_error, str)
            or not runner_execution_error
            or sample_count != 0
            or minimum != -1
            or runner_started_raw != -1
            or runner_finished_raw != -1
            or value.get("breached") is not True
            or returncode != -1
            or termination_signal is not None
            or cgroup is not None
        ):
            raise StorageSidecarError("runner execution failure monitor is inconsistent")
        return
    if sample_count < 1:
        raise StorageSidecarError("successful process launch has no free-space samples")
    runner_started = _strict_int(
        runner_started_raw, label="runner start monotonic timestamp", minimum=1
    )
    runner_finished = _strict_int(
        runner_finished_raw,
        label="runner finish monotonic timestamp",
        minimum=runner_started,
    )
    previous_ns = -1
    observed_free: list[int] = []
    maximum_gap_ns = int(
        (float(interval) + MONITOR_SCHEDULING_SLACK_SECONDS) * 1_000_000_000
    )
    for sample in samples:
        if not isinstance(sample, dict):
            raise StorageSidecarError("host free monitor sample is malformed")
        _require_exact_keys(
            sample,
            {"monotonic_ns", "available_free_bytes"},
            label="host free monitor sample",
        )
        monotonic_ns = _strict_int(
            sample.get("monotonic_ns"), label="monitor monotonic timestamp", minimum=1
        )
        available = _strict_int(
            sample.get("available_free_bytes"), label="monitor available free bytes"
        )
        if monotonic_ns <= previous_ns or (
            previous_ns >= 0 and monotonic_ns - previous_ns > maximum_gap_ns
        ):
            raise StorageSidecarError("host free monitor timestamps are not increasing")
        previous_ns = monotonic_ns
        observed_free.append(available)
    breached = any(available < floor_bytes for available in observed_free)
    first_sample = int(samples[0]["monotonic_ns"])
    last_sample = int(samples[-1]["monotonic_ns"])
    if (
        first_sample < runner_started
        or runner_finished < last_sample
        or first_sample - runner_started > maximum_gap_ns
        or runner_finished - last_sample > maximum_gap_ns
    ):
        raise StorageSidecarError("host free monitor endpoint coverage has a gap")
    if minimum != min(observed_free) or value.get("breached") is not breached:
        raise StorageSidecarError("host free monitor summary differs from samples")
    if not isinstance(cgroup, dict):
        raise StorageSidecarError("launched runner has no cgroup-v2 containment record")
    _require_exact_keys(
        cgroup,
        {
            "version",
            "path",
            "parent_path",
            "st_dev",
            "st_ino",
            "events_after_launch",
            "events_before_removal",
            "parent_controllers",
            "leaf_controllers",
            "populated_before_postflight",
            "removed_before_postflight",
            "runner_pid",
            "residue_detected",
            "termination_reason",
            "kill_escalated",
            "requested_signal",
        },
        label="cgroup-v2 containment",
    )
    path_value = cgroup.get("path")
    parent_value = cgroup.get("parent_path")
    after_events = cgroup.get("events_after_launch")
    before_removal = cgroup.get("events_before_removal")
    reason = cgroup.get("termination_reason")
    requested_signal = cgroup.get("requested_signal")
    parent_controllers = cgroup.get("parent_controllers")
    leaf_controllers = cgroup.get("leaf_controllers")
    if (
        cgroup.get("version") != 2
        or not isinstance(path_value, str)
        or not PurePosixPath(path_value).is_absolute()
        or not isinstance(parent_value, str)
        or not PurePosixPath(parent_value).is_absolute()
        or PurePosixPath(path_value).parent != PurePosixPath(parent_value)
        or re.fullmatch(
            r"sacf-sidecar-[0-9]+-[0-9]+", PurePosixPath(path_value).name
        ) is None
        or _strict_int(cgroup.get("st_dev"), label="cgroup st_dev") < 0
        or _strict_int(cgroup.get("st_ino"), label="cgroup st_ino", minimum=1) < 1
        or _strict_int(cgroup.get("runner_pid"), label="cgroup runner pid", minimum=1) < 1
        or not isinstance(after_events, dict)
        or not isinstance(before_removal, dict)
        or after_events.get("populated") not in {0, 1}
        or before_removal.get("populated") != 0
        or any(type(item) is not int or item < 0 for item in after_events.values())
        or any(type(item) is not int or item < 0 for item in before_removal.values())
        or not isinstance(parent_controllers, list)
        or not isinstance(leaf_controllers, list)
        or not all(
            isinstance(item, str) and re.fullmatch(r"[a-z0-9_]+", item)
            for item in [*parent_controllers, *leaf_controllers]
        )
        or parent_controllers != sorted(set(parent_controllers))
        or leaf_controllers != sorted(set(leaf_controllers))
        or not set(leaf_controllers) <= set(parent_controllers)
        or cgroup.get("populated_before_postflight") is not False
        or cgroup.get("removed_before_postflight") is not True
        or type(cgroup.get("residue_detected")) is not bool
        or type(cgroup.get("kill_escalated")) is not bool
        or (
            requested_signal is not None
            and (
                type(requested_signal) is not int
                or requested_signal
                not in {
                    int(getattr(signal, "SIGTERM", 15)),
                    int(getattr(signal, "SIGHUP", 1)),
                    int(getattr(signal, "SIGINT", 2)),
                    int(getattr(signal, "SIGQUIT", 3)),
                }
            )
        )
        or reason not in {
            None,
            "host_free_floor_breach",
            "descendant_residue_after_leader_exit",
            "descendant_residue_before_postflight",
            "external_signal",
            "wrapper_exception",
        }
    ):
        raise StorageSidecarError("cgroup-v2 containment semantics are inconsistent")
    valid_signals = {
        int(getattr(signal, "SIGINT", 2)),
        int(getattr(signal, "SIGTERM", 15)),
        int(getattr(signal, "SIGHUP", 1)),
        int(getattr(signal, "SIGQUIT", 3)),
        int(getattr(signal, "SIGKILL", 9)),
    }
    if breached:
        if termination_signal is not None and termination_signal not in valid_signals:
            raise StorageSidecarError("floor breach lacks process-group termination")
    elif termination_signal is not None and reason not in {
        "descendant_residue_after_leader_exit",
        "descendant_residue_before_postflight",
        "external_signal",
        "wrapper_exception",
    }:
        raise StorageSidecarError(
            "non-breached monitor records an unexplained termination signal"
        )
    kill_signal = int(getattr(signal, "SIGKILL", 9))
    descendant_reasons = {
        "descendant_residue_after_leader_exit",
        "descendant_residue_before_postflight",
    }
    if (cgroup.get("kill_escalated") is True) != (termination_signal == kill_signal):
        raise StorageSidecarError("cgroup kill escalation/SIGKILL binding differs")
    if (cgroup.get("residue_detected") is True) != (reason in descendant_reasons):
        raise StorageSidecarError("cgroup residue reason is not bidirectionally bound")
    if reason is None and termination_signal is not None:
        raise StorageSidecarError("cgroup termination signal has no reason")
    if reason == "host_free_floor_breach" and not breached:
        raise StorageSidecarError("cgroup floor-breach reason lacks a breached sample")
    if reason == "external_signal":
        if (
            runner_execution_error is None
            or requested_signal is None
            or f"signal {requested_signal}" not in runner_execution_error
        ):
            raise StorageSidecarError(
                "external-signal containment/request binding differs"
            )
    elif requested_signal is not None:
        raise StorageSidecarError("non-external containment records a requested signal")
    if reason == "wrapper_exception" and runner_execution_error is None:
        raise StorageSidecarError("wrapper-exception containment lacks runner error")
    if reason is None and runner_execution_error is not None:
        raise StorageSidecarError("runner error lacks a containment termination reason")


def _validate_command_record(
    value: object,
    *,
    label: str,
    expected_argv: Sequence[str] | None = None,
    expected_cwd: Path | None = None,
    require_zero: bool = True,
) -> bytes:
    if not isinstance(value, dict):
        raise StorageSidecarError(f"{label} command record is malformed")
    _require_exact_keys(
        value,
        {
            "executable",
            "argv",
            "cwd",
            "environment",
            "returncode",
            "stdout_encoding",
            "stdout_raw_base64",
            "stdout_sha256",
            "stderr_raw_base64",
            "stderr_sha256",
        },
        label=f"{label} command record",
    )
    executable = value.get("executable")
    argv = value.get("argv")
    cwd = value.get("cwd")
    environment = value.get("environment")
    if (
        not isinstance(executable, dict)
        or not isinstance(argv, list)
        or not argv
        or not all(isinstance(item, str) and item for item in argv)
        or not isinstance(cwd, str)
        or not Path(cwd).is_absolute()
        or not isinstance(environment, dict)
        or not all(
            isinstance(key, str) and isinstance(item, str)
            for key, item in environment.items()
        )
        or isinstance(value.get("returncode"), bool)
        or not isinstance(value.get("returncode"), int)
        or value.get("stdout_encoding") != "raw_bytes_base64"
    ):
        raise StorageSidecarError(f"{label} command identity is malformed")
    _validate_probe_environment(environment, executable=Path(argv[0]))
    _verify_file_record(executable, label=f"{label} executable")
    if expected_argv is not None and argv != list(expected_argv):
        raise StorageSidecarError(f"{label} argv differs from fixed allowlist")
    if expected_cwd is not None and cwd != expected_cwd.resolve(strict=True).as_posix():
        raise StorageSidecarError(f"{label} cwd differs from repository")
    if require_zero and value.get("returncode") != 0:
        raise StorageSidecarError(f"{label} returned non-zero status")
    if expected_argv is not None:
        expected_executable = _file_record(
            Path(expected_argv[0]).resolve(strict=True),
            label=f"{label} fixed executable",
        )
        if executable != expected_executable:
            raise StorageSidecarError(f"{label} executable differs from argv[0]")
    decoded_streams: dict[str, bytes] = {}
    for stream in ("stdout", "stderr"):
        raw = value.get(f"{stream}_raw_base64")
        claimed = value.get(f"{stream}_sha256")
        if not isinstance(raw, str) or not _is_sha256(claimed):
            raise StorageSidecarError(f"{label} {stream} record is malformed")
        try:
            decoded = base64.b64decode(raw, validate=True)
        except ValueError as exc:
            raise StorageSidecarError(f"{label} {stream} is not canonical base64") from exc
        if (
            base64.b64encode(decoded).decode("ascii") != raw
            or hashlib.sha256(decoded).hexdigest() != claimed
        ):
            raise StorageSidecarError(f"{label} {stream} hash mismatch")
        decoded_streams[stream] = decoded
    return decoded_streams["stdout"]


def _decoded_probe_text(raw: bytes, *, label: str) -> str:
    try:
        return raw.decode("utf-8-sig", errors="strict").strip()
    except UnicodeDecodeError as exc:
        raise StorageSidecarError(f"{label} is not UTF-8") from exc


def _dump_super_identity(record: Mapping[str, object]) -> dict[str, object]:
    values: dict[str, str] = {}
    wanted = {
        "fsid",
        "label",
        "total_bytes",
        "dev_item.uuid",
        "dev_item.fsid",
        "dev_item.total_bytes",
    }
    field_pattern = re.compile(
        r"^(fsid|label|total_bytes|dev_item\.uuid|dev_item\.fsid|"
        r"dev_item\.total_bytes)\s+(\S+)(?:\s+.*)?$"
    )
    for line in _decode_utf8_stdout(record, label="btrfs dump-super").splitlines():
        match = field_pattern.fullmatch(line.strip())
        if match is None:
            continue
        key, field_value = match.groups()
        if key in values:
            raise StorageSidecarError(f"btrfs dump-super duplicates {key}")
        values[key] = field_value
    if set(values) != wanted:
        raise StorageSidecarError("btrfs dump-super omits identity fields")
    try:
        total = int(values["total_bytes"])
        device_total = int(values["dev_item.total_bytes"])
    except ValueError as exc:
        raise StorageSidecarError("btrfs dump-super sizes are malformed") from exc
    return {
        "uuid": values["fsid"],
        "label": values["label"],
        "total_bytes": total,
        "device_uuid": values["dev_item.uuid"],
        "device_fsid": values["dev_item.fsid"],
        "device_total_bytes": device_total,
    }


def _filesystem_usage_identity(record: Mapping[str, object]) -> dict[str, int]:
    text = _decode_utf8_stdout(record, label="btrfs filesystem usage")
    patterns = {
        "device_size": r"^\s*Device size:\s*(\d+)\s*$",
        "device_missing": r"^\s*Device missing:\s*(\d+)\s*$",
        "device_slack": r"^\s*Device slack:\s*(\d+)\s*$",
        "statfs_free": r"^\s*Free \(statfs, df\):\s*(\d+)\s*$",
    }
    result: dict[str, int] = {}
    for key, pattern in patterns.items():
        matches = re.findall(pattern, text, flags=re.MULTILINE)
        if len(matches) != 1:
            raise StorageSidecarError(f"btrfs filesystem usage omits/duplicates {key}")
        result[key] = int(matches[0])
    return result


def _replay_snapshot_probes(
    value: Mapping[str, object],
    *,
    expected_repository: Path,
    expected_mountpoint: Path,
    expected_backing_wsl: Path,
    expected_backing_windows: str,
    expected_loop_device: Path,
    expected_fs_uuid: str,
    expected_fs_label: str,
    label: str,
) -> None:
    repository = expected_repository.resolve(strict=True)
    mountpoint = expected_mountpoint.resolve(strict=True)
    backing = expected_backing_wsl.absolute()
    loop = expected_loop_device.absolute()
    raw = value.get("raw_linux_probes")
    windows = value.get("windows_host")
    mount = value.get("mount")
    loop_record = value.get("loop")
    btrfs = value.get("btrfs")
    discard = value.get("discard")
    errors = value.get("device_errors")
    if not all(
        isinstance(item, dict)
        for item in (raw, windows, mount, loop_record, btrfs, discard, errors)
    ):
        raise StorageSidecarError(f"{label} replay collections are malformed")
    assert isinstance(raw, dict) and isinstance(windows, dict)
    assert isinstance(mount, dict) and isinstance(loop_record, dict)
    assert isinstance(btrfs, dict) and isinstance(discard, dict) and isinstance(errors, dict)

    script = repository / "scripts" / "probe_windows_sparse_file.ps1"
    wslpath = str(FIXED_LINUX_TOOLS["wslpath"])
    script_raw = _validate_command_record(
        raw["wslpath_script"],
        label=f"{label} probe wslpath_script",
        expected_argv=[wslpath, "-w", str(script)],
        expected_cwd=repository,
    )
    backing_raw = _validate_command_record(
        raw["wslpath_backing"],
        label=f"{label} probe wslpath_backing",
        expected_argv=[wslpath, "-w", str(backing)],
        expected_cwd=repository,
    )
    script_windows = _decoded_probe_text(script_raw, label="script wslpath")
    observed_backing_windows = _decoded_probe_text(
        backing_raw, label="backing wslpath"
    )
    if (
        _windows_path_key(observed_backing_windows)
        != _windows_path_key(expected_backing_windows)
        or value["wsl_backing"]["wslpath_windows"] != observed_backing_windows  # type: ignore[index]
    ):
        raise StorageSidecarError(f"{label} WSL/Windows path replay differs")
    drive_match = re.match(r"^([A-Za-z]:\\)", expected_backing_windows)
    if drive_match is None:
        raise StorageSidecarError("expected Windows backing path has no drive root")
    powershell_argv = [
        str(POWERSHELL_PATH),
        "-NoLogo",
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        script_windows,
        "-BackingPath",
        expected_backing_windows,
        "-DriveRoot",
        drive_match.group(1),
    ]
    powershell_raw = _validate_command_record(
        raw["powershell"],
        label=f"{label} probe powershell",
        expected_argv=powershell_argv,
        expected_cwd=repository,
    )
    observed_windows = _strict_json_bytes(
        powershell_raw, label=f"{label} PowerShell JSON"
    )
    if observed_windows != windows:
        raise StorageSidecarError(f"{label} PowerShell JSON differs from structured snapshot")

    fixed_argv = {
        "findmnt": [
            str(FIXED_LINUX_TOOLS["findmnt"]),
            "--json",
            "--target",
            str(mountpoint),
            "--output",
            "TARGET,SOURCE,FSTYPE,OPTIONS,FSROOT,UUID,LABEL,MAJ:MIN",
        ],
        "losetup": [
            str(FIXED_LINUX_TOOLS["losetup"]),
            "--json",
            "--list",
            "--output",
            "NAME,BACK-FILE,MAJ:MIN,OFFSET,SIZELIMIT,RO,AUTOCLEAR",
            str(loop),
        ],
        "losetup_join": [
            str(FIXED_LINUX_TOOLS["losetup"]),
            "-j",
            str(backing),
        ],
        "lsblk_discard": [
            str(FIXED_LINUX_TOOLS["lsblk"]),
            "--json",
            "--bytes",
            "--discard",
            "--output",
            "NAME,PATH,MAJ:MIN,DISC-GRAN,DISC-MAX,DISC-ZERO",
            str(loop),
        ],
        "blkid": [str(FIXED_LINUX_TOOLS["blkid"]), "-o", "export", str(loop)],
        "btrfs_dump_super_backing": [
            str(FIXED_LINUX_TOOLS["btrfs"]),
            "inspect-internal",
            "dump-super",
            "-f",
            str(backing),
        ],
        "btrfs_dump_super_loop": [
            str(FIXED_LINUX_TOOLS["btrfs"]),
            "inspect-internal",
            "dump-super",
            "-f",
            str(loop),
        ],
        "btrfs_device_stats": [
            str(FIXED_LINUX_TOOLS["btrfs"]),
            "device",
            "stats",
            "--check",
            str(mountpoint),
        ],
        "btrfs_filesystem_usage": [
            str(FIXED_LINUX_TOOLS["btrfs"]),
            "filesystem",
            "usage",
            "--raw",
            str(mountpoint),
        ],
    }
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
    for name, path in sysfs_paths.items():
        fixed_argv[name] = [str(FIXED_LINUX_TOOLS["cat"]), str(path)]
    for name, argv in fixed_argv.items():
        _validate_command_record(
            raw[name],
            label=f"{label} probe {name}",
            expected_argv=argv,
            expected_cwd=repository,
        )

    mount_row = _mount_row(raw["findmnt"])
    replay_mount = {
        "target": str(mount_row["target"]),
        "source": str(mount_row["source"]),
        "fstype": str(mount_row["fstype"]),
        "fsroot": str(mount_row["fsroot"]),
        "uuid": str(mount_row["uuid"]),
        "label": str(mount_row["label"]),
        "major_minor": str(mount_row["maj:min"]),
        "options_exact": sorted(set(str(mount_row["options"]).split(","))),
        "required_options": sorted(REQUIRED_MOUNT_OPTIONS),
    }
    if replay_mount != mount:
        raise StorageSidecarError(f"{label} findmnt replay differs")
    loop_row = _loop_row(raw["losetup"])
    if (
        value["wsl_backing"].get("path") != str(backing)  # type: ignore[index]
        or loop_record.get("path") != str(loop)
        or loop_record.get("major_minor") != _loop_major_minor(loop)
        or loop_record.get("back_file_reported") != str(backing)
        or loop_record.get("sysfs_backing_file") != str(backing)
        or mount.get("target") != str(mountpoint)
        or mount.get("source") != str(loop)
        or mount.get("uuid") != expected_fs_uuid
        or mount.get("label") != expected_fs_label
        or loop_row.get("name") != loop_record.get("path")
        or str(loop_row.get("back-file")) != str(backing)
        or str(loop_row.get("maj:min")) != loop_record.get("major_minor")
        or str(loop_row.get("back-file")) != loop_record.get("back_file_reported")
        or int(loop_row.get("offset", -1)) != loop_record.get("offset_bytes")
        or int(loop_row.get("sizelimit", -1)) != loop_record.get("sizelimit_bytes")
        or bool(loop_row.get("ro")) != loop_record.get("read_only")
        or bool(loop_row.get("autoclear")) != loop_record.get("autoclear")
    ):
        raise StorageSidecarError(f"{label} losetup replay differs")
    recorded_wsl_backing = dict(value["wsl_backing"])  # type: ignore[arg-type,index]
    recorded_wsl_backing.pop("wslpath_windows", None)
    if recorded_wsl_backing != _wsl_backing_stat(backing):
        raise StorageSidecarError(f"{label} live WSL backing identity differs")
    joined_lines = [
        line.strip()
        for line in _decode_utf8_stdout(
            raw["losetup_join"], label="losetup backing replay"
        ).splitlines()
        if line.strip()
    ]
    joined_match = (
        None
        if len(joined_lines) != 1
        else re.fullmatch(
            re.escape(str(loop)) + r":\s+\[[^]]*\]:\d+\s+\((.+)\)",
            joined_lines[0],
        )
    )
    if joined_match is None or joined_match.group(1) != str(backing):
        raise StorageSidecarError(f"{label} losetup backing ownership differs")
    discard_row = _discard_row(raw["lsblk_discard"])
    if (
        discard_row.get("path") != str(loop)
        or str(discard_row.get("maj:min")) != loop_record.get("major_minor")
        or discard_row.get("name") != loop.name
        or discard_row.get("disc-zero") is not False
        or int(discard_row.get("disc-gran", -1)) != discard.get("granularity_bytes")
        or int(discard_row.get("disc-max", -1)) != discard.get("max_bytes")
    ):
        raise StorageSidecarError(f"{label} lsblk discard replay differs")
    blkid = _parse_blkid(raw["blkid"])
    if (
        blkid["DEVNAME"] != loop_record.get("path")
        or blkid["TYPE"] != "btrfs"
        or blkid["UUID"] != expected_fs_uuid
        or blkid["LABEL"] != expected_fs_label
        or blkid["UUID"] != btrfs.get("uuid")
        or blkid["LABEL"] != btrfs.get("label")
        or blkid["UUID_SUB"] != btrfs.get("device_uuid")
    ):
        raise StorageSidecarError(f"{label} blkid replay differs")
    backing_super = _dump_super_identity(raw["btrfs_dump_super_backing"])
    loop_super = _dump_super_identity(raw["btrfs_dump_super_loop"])
    expected_super = {
        "uuid": btrfs.get("uuid"),
        "label": btrfs.get("label"),
        "total_bytes": btrfs.get("total_bytes"),
        "device_uuid": btrfs.get("device_uuid"),
        "device_fsid": btrfs.get("uuid"),
        "device_total_bytes": btrfs.get("total_bytes"),
    }
    if backing_super != expected_super or loop_super != expected_super:
        raise StorageSidecarError(f"{label} Btrfs superblock replay differs")
    if _parse_device_errors(
        raw["btrfs_device_stats"], expected_device=str(loop)
    ) != errors:
        raise StorageSidecarError(f"{label} Btrfs device errors replay differs")
    usage = _filesystem_usage_identity(raw["btrfs_filesystem_usage"])
    if (
        usage["device_size"] != btrfs.get("total_bytes")
        or usage["device_missing"] != 0
        or usage["device_slack"] != 0
        or usage["statfs_free"] != btrfs.get("statvfs_available_bytes")
    ):
        raise StorageSidecarError(f"{label} Btrfs usage replay differs")
    sysfs_text = {
        name: _decode_utf8_stdout(raw[name], label=f"{label} {name}").strip()
        for name in sysfs_paths
    }
    try:
        sysfs_size = int(sysfs_text["sysfs_loop_size"]) * 512
        sysfs_sector = int(sysfs_text["sysfs_logical_sector"])
        sysfs_granularity = int(sysfs_text["sysfs_discard_granularity"])
        sysfs_max = int(sysfs_text["sysfs_discard_max"])
    except ValueError as exc:
        raise StorageSidecarError(f"{label} sysfs replay is malformed") from exc
    if (
        sysfs_size != loop_record.get("size_bytes")
        or sysfs_sector != loop_record.get("logical_sector_bytes")
        or sysfs_granularity != discard.get("granularity_bytes")
        or sysfs_max != discard.get("max_bytes")
        or sysfs_text["sysfs_backing_file"] != loop_record.get("sysfs_backing_file")
    ):
        raise StorageSidecarError(f"{label} sysfs replay differs")


def _validate_snapshot_record(
    value: object,
    *,
    label: str,
    expected_repository: Path | None = None,
    expected_mountpoint: Path | None = None,
    expected_backing_wsl: Path | None = None,
    expected_backing_windows: str | None = None,
    expected_loop_device: Path | None = None,
    expected_fs_uuid: str | None = None,
    expected_fs_label: str | None = None,
) -> None:
    if not isinstance(value, dict):
        raise StorageSidecarError(f"{label} storage snapshot is malformed")
    _require_exact_keys(
        value,
        {
            "hash_domain",
            "windows_host",
            "wsl_backing",
            "loop",
            "btrfs",
            "mount",
            "discard",
            "device_errors",
            "raw_linux_probes",
            "snapshot_hash",
        },
        label=f"{label} storage snapshot",
    )
    if value.get("hash_domain") != SNAPSHOT_HASH_DOMAIN:
        raise StorageSidecarError(f"{label} storage snapshot domain is invalid")
    _verify_domain_seal(
        value,
        field="snapshot_hash",
        domain=SNAPSHOT_HASH_DOMAIN,
        label=f"{label} storage snapshot",
    )
    windows = value.get("windows_host")
    wsl_backing = value.get("wsl_backing")
    raw_probes = value.get("raw_linux_probes")
    if not isinstance(windows, dict) or not isinstance(wsl_backing, dict):
        raise StorageSidecarError(f"{label} Windows/WSL backing records are malformed")
    windows_backing = windows.get("backing")
    if not isinstance(windows_backing, dict) or not isinstance(
        windows_backing.get("requested_path"), str
    ):
        raise StorageSidecarError(f"{label} Windows backing path is malformed")
    _validate_windows_probe_payload(
        windows, expected_path=str(windows_backing["requested_path"])
    )
    loop = value.get("loop")
    btrfs = value.get("btrfs")
    mount = value.get("mount")
    discard = value.get("discard")
    errors = value.get("device_errors")
    if not all(isinstance(item, dict) for item in (loop, btrfs, mount, discard, errors)):
        raise StorageSidecarError(f"{label} storage identity collections are malformed")
    assert isinstance(loop, dict) and isinstance(btrfs, dict)
    assert isinstance(mount, dict) and isinstance(discard, dict) and isinstance(errors, dict)
    _require_exact_keys(
        wsl_backing,
        {
            "path",
            "wslpath_windows",
            "regular",
            "symlink",
            "st_dev",
            "st_ino",
            "st_size",
            "st_blksize",
        },
        label=f"{label} WSL backing",
    )
    _require_exact_keys(
        loop,
        {
            "path",
            "major_minor",
            "back_file_reported",
            "sysfs_backing_file",
            "offset_bytes",
            "sizelimit_bytes",
            "size_bytes",
            "logical_sector_bytes",
            "read_only",
            "autoclear",
        },
        label=f"{label} loop",
    )
    _require_exact_keys(
        btrfs,
        {
            "uuid",
            "label",
            "device_uuid",
            "device",
            "total_bytes",
            "statvfs_available_bytes",
        },
        label=f"{label} Btrfs",
    )
    _require_exact_keys(
        mount,
        {
            "target",
            "source",
            "fstype",
            "fsroot",
            "uuid",
            "label",
            "major_minor",
            "options_exact",
            "required_options",
        },
        label=f"{label} mount",
    )
    _require_exact_keys(
        discard,
        {"granularity_bytes", "max_bytes", "supported", "reclamation_assumed"},
        label=f"{label} discard",
    )
    _require_exact_keys(errors, set(DEVICE_ERROR_NAMES), label=f"{label} device errors")
    logical_bytes = _strict_int(
        windows_backing.get("logical_bytes"), label=f"{label} Windows logical bytes", minimum=1
    )
    for name, minimum in (
        ("st_dev", 0),
        ("st_ino", 1),
        ("st_blksize", 1),
    ):
        _strict_int(
            wsl_backing.get(name),
            label=f"{label} WSL backing {name}",
            minimum=minimum,
        )
    loop_offset = _strict_int(
        loop.get("offset_bytes"), label=f"{label} loop offset bytes"
    )
    loop_sizelimit = _strict_int(
        loop.get("sizelimit_bytes"), label=f"{label} loop sizelimit bytes"
    )
    _strict_int(
        loop.get("logical_sector_bytes"),
        label=f"{label} loop logical sector bytes",
        minimum=1,
    )
    _strict_int(
        btrfs.get("statvfs_available_bytes"),
        label=f"{label} Btrfs available bytes",
    )
    discard_granularity = _strict_int(
        discard.get("granularity_bytes"),
        label=f"{label} discard granularity bytes",
    )
    discard_maximum = _strict_int(
        discard.get("max_bytes"), label=f"{label} discard maximum bytes"
    )
    if (
        wsl_backing.get("regular") is not True
        or wsl_backing.get("symlink") is not False
        or _windows_path_key(str(wsl_backing.get("wslpath_windows", "")))
        != _windows_path_key(str(windows_backing.get("final_path", "")))
        or _strict_int(wsl_backing.get("st_size"), label=f"{label} WSL size", minimum=1)
        != logical_bytes
        or _strict_int(loop.get("size_bytes"), label=f"{label} loop size", minimum=1)
        != logical_bytes
        or _strict_int(btrfs.get("total_bytes"), label=f"{label} Btrfs size", minimum=1)
        != logical_bytes
        or loop_offset != 0
        or loop_sizelimit != 0
        or loop.get("read_only") is not False
        or loop.get("autoclear") is not False
        or btrfs.get("device") != loop.get("path")
        or mount.get("source") != loop.get("path")
        or mount.get("fstype") != "btrfs"
        or mount.get("fsroot") != "/"
        or mount.get("uuid") != btrfs.get("uuid")
        or mount.get("label") != btrfs.get("label")
        or not isinstance(loop.get("major_minor"), str)
        or re.fullmatch(r"\d+:\d+", str(loop.get("major_minor"))) is None
        or not isinstance(mount.get("major_minor"), str)
        or re.fullmatch(r"\d+:\d+", str(mount.get("major_minor"))) is None
        or _UUID.fullmatch(str(btrfs.get("uuid", ""))) is None
        or _UUID.fullmatch(str(btrfs.get("device_uuid", ""))) is None
        or not isinstance(btrfs.get("label"), str)
        or not btrfs.get("label")
        or mount.get("required_options") != sorted(REQUIRED_MOUNT_OPTIONS)
        or not isinstance(mount.get("options_exact"), list)
        or not _mount_options_match(mount.get("options_exact"))
        or discard_granularity != 0
        or discard_maximum != 0
        or discard.get("supported") is not False
        or discard.get("reclamation_assumed") is not False
        or any(_strict_int(errors.get(name), label=f"{label} {name}") != 0 for name in DEVICE_ERROR_NAMES)
    ):
        raise StorageSidecarError(f"{label} storage cross-binding is invalid")
    if not isinstance(raw_probes, dict):
        raise StorageSidecarError(f"{label} raw probe collection is malformed")
    expected_probe_names = {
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
    }
    _require_exact_keys(raw_probes, expected_probe_names, label=f"{label} raw probes")
    for name, record in raw_probes.items():
        _validate_command_record(record, label=f"{label} probe {name}")
    replay_values = (
        expected_repository,
        expected_mountpoint,
        expected_backing_wsl,
        expected_backing_windows,
        expected_loop_device,
        expected_fs_uuid,
        expected_fs_label,
    )
    if any(item is not None for item in replay_values):
        if any(item is None for item in replay_values):
            raise StorageSidecarError(f"{label} replay expectations are incomplete")
        _replay_snapshot_probes(
            value,
            expected_repository=expected_repository,  # type: ignore[arg-type]
            expected_mountpoint=expected_mountpoint,  # type: ignore[arg-type]
            expected_backing_wsl=expected_backing_wsl,  # type: ignore[arg-type]
            expected_backing_windows=str(expected_backing_windows),
            expected_loop_device=expected_loop_device,  # type: ignore[arg-type]
            expected_fs_uuid=str(expected_fs_uuid),
            expected_fs_label=str(expected_fs_label),
            label=label,
        )


def _validate_dry_run_binding(
    run_binding: Mapping[str, object],
    capacity_policy: Mapping[str, object],
    *,
    invocation: Mapping[str, object],
    repository: Path,
) -> tuple[
    list[str],
    list[str],
    int,
    int,
    dict[str, object],
    dict[str, object],
]:
    expected_plan_hash = run_binding.get("expected_plan_hash")
    expected_commit = run_binding.get("expected_commit")
    if not _is_sha256(expected_plan_hash):
        raise StorageSidecarError("preflight expected plan hash is malformed")
    if not isinstance(expected_commit, str) or _GIT_COMMIT.fullmatch(expected_commit) is None:
        raise StorageSidecarError("preflight expected commit is malformed")
    selected_count = _strict_int(
        run_binding.get("selected_task_count"), label="selected task count", minimum=1
    )
    selected_analysis_count = _strict_int(
        run_binding.get("selected_analysis_only_count"),
        label="selected analysis-only count",
    )
    expected_qlog_count = _strict_int(
        run_binding.get("expected_qlog_count"), label="expected qlog count"
    )
    planned_required = _strict_int(
        run_binding.get("planned_required_free_bytes"),
        label="run binding planned required free bytes",
        minimum=1,
    )
    if planned_required != capacity_policy.get("dry_planned_required_free_bytes"):
        raise StorageSidecarError("run binding and capacity dry requirements differ")
    raw_task_keys = run_binding.get("selected_task_keys")
    raw_qlog_task_keys = run_binding.get("expected_qlog_task_keys")
    if not isinstance(raw_task_keys, list) or not isinstance(raw_qlog_task_keys, list):
        raise StorageSidecarError("preflight selected task key sets are malformed")
    task_keys = list(raw_task_keys)
    qlog_task_keys = list(raw_qlog_task_keys)
    if (
        len(task_keys) != selected_count
        or not all(_is_sha256(key) for key in task_keys)
        or task_keys != sorted(set(task_keys))
        or len(qlog_task_keys) != expected_qlog_count
        or not all(_is_sha256(key) for key in qlog_task_keys)
        or qlog_task_keys != sorted(set(qlog_task_keys))
        or not set(qlog_task_keys) <= set(task_keys)
    ):
        raise StorageSidecarError("preflight selected task key sets are inconsistent")

    dry_root_value = run_binding.get("dry_root")
    if not isinstance(dry_root_value, str) or not Path(dry_root_value).is_absolute():
        raise StorageSidecarError("preflight dry root is malformed")
    dry_root = Path(dry_root_value).resolve(strict=True)
    bound_names = {
        "dry_full_matrix_plan": "full_matrix_plan.json",
        "dry_storage_plan": "storage_plan.json",
        "dry_selection": "selection.json",
        "dry_selection_scope": "selection_scope.json",
    }
    paths: dict[str, Path] = {}
    for field, filename in bound_names.items():
        record = run_binding.get(field)
        if not isinstance(record, dict):
            raise StorageSidecarError(f"preflight {field} binding is malformed")
        path = _verify_file_record(record, label=f"preflight {field}")
        if path != dry_root / filename:
            raise StorageSidecarError(f"preflight {field} path differs from dry root")
        paths[field] = path

    plan = _validate_plan(paths["dry_full_matrix_plan"])
    storage_plan = _json_object(paths["dry_storage_plan"])
    selection = _json_object(paths["dry_selection"])
    selection_scope = _json_object(paths["dry_selection_scope"])
    selected_tasks = _selected_tasks(plan, selection_scope)
    analysis_ids = _validate_selection_and_scope(
        plan=plan,
        selection=selection,
        selection_scope=selection_scope,
        selected_tasks=selected_tasks,
    )
    validated_storage_plan = _validate_dry_storage_plan(
        storage_plan,
        selected_tasks=selected_tasks,
        invocation=invocation,
        repository=repository,
        plan=plan,
    )
    recomputed_capacity = _capacity_policy(
        planned_required=validated_storage_plan["required_free_bytes"],
        host_required=capacity_policy.get("host_required_free_bytes"),
        floor=capacity_policy.get("host_free_floor_bytes"),
        minimum_host_required=_minimum_no_discard_host_required(
            validated_storage_plan
        ),
    )
    if dict(capacity_policy) != recomputed_capacity:
        raise StorageSidecarError("preflight capacity policy is internally inconsistent")
    recomputed_task_keys = sorted(str(task["task_key"]) for task in selected_tasks)
    recomputed_qlog_task_keys = sorted(
        str(task["task_key"])
        for task in selected_tasks
        if task.get("transport") == "quic"
    )
    if (
        plan.get("plan_hash") != expected_plan_hash
        or plan.get("git_commit") != expected_commit
        or _strict_int(
            selection.get("selected_task_count"),
            label="dry selection selected task count",
            minimum=1,
        )
        != selected_count
        or _strict_int(
            selection.get("selected_analysis_only_count"),
            label="dry selection analysis-only count",
        )
        != selected_analysis_count
        or len(analysis_ids) != selected_analysis_count
        or validated_storage_plan.get("required_free_bytes") != planned_required
        or recomputed_task_keys != task_keys
        or recomputed_qlog_task_keys != qlog_task_keys
    ):
        raise StorageSidecarError("preflight key sets differ from the bound dry selection")
    return (
        task_keys,
        qlog_task_keys,
        selected_count,
        expected_qlog_count,
        plan,
        selection,
    )


def verify_sidecar(
    sidecar_root: Path,
    *,
    expected_commit: str,
    expected_plan_hash: str,
    expected_run_id: str,
    expected_repository: Path,
    expected_run_root: Path,
    expected_dry_root: Path,
    expected_mountpoint: Path,
    expected_backing_wsl: Path,
    expected_backing_windows: str,
    expected_loop_device: Path,
    expected_fs_uuid: str,
    expected_fs_label: str,
    require_pass: bool = True,
) -> dict[str, object]:
    lexical_root = sidecar_root.absolute()
    try:
        root_lstat = lexical_root.lstat()
    except OSError as exc:
        raise StorageSidecarError("sidecar root is unavailable") from exc
    root = lexical_root.resolve(strict=True)
    if (
        stat.S_ISLNK(root_lstat.st_mode)
        or not stat.S_ISDIR(root_lstat.st_mode)
        or root != lexical_root
    ):
        raise StorageSidecarError("sidecar root must be an exact non-symlink directory")
    actual_names = {path.name for path in root.iterdir()}
    if actual_names != {"preflight.json", "postflight.json"}:
        raise StorageSidecarError("sidecar directory closure is not exact")
    preflight_path = root / "preflight.json"
    postflight_path = root / "postflight.json"
    preflight = _json_object(preflight_path)
    postflight = _json_object(postflight_path)
    _require_exact_keys(
        preflight,
        {
            "schema_version",
            "record_type",
            "created_utc",
            "hash_domain",
            "continuous_process",
            "wsl_environment",
            "repository",
            "invocation",
            "run_binding",
            "payload_retention_contract",
            "capacity_policy",
            "storage",
            "gate",
            "preflight_hash",
        },
        label="preflight",
    )
    _require_exact_keys(
        postflight,
        {
            "schema_version",
            "record_type",
            "created_utc",
            "hash_domain",
            "preflight",
            "continuous_process",
            "runner_result",
            "runner_execution_error",
            "post_containment_signal",
            "payload_retention_contract",
            "host_free_monitor",
            "storage_after",
            "storage_after_error",
            "storage_delta",
            "run_artifacts",
            "run_artifacts_error",
            "wsl_environment_after",
            "wsl_environment_after_error",
            "execution_tools_after",
            "execution_tools_after_error",
            "gate",
            "postflight_hash",
        },
        label="postflight",
    )
    _verify_domain_seal(
        preflight, field="preflight_hash", domain=PRE_HASH_DOMAIN, label="preflight"
    )
    _verify_domain_seal(
        postflight, field="postflight_hash", domain=POST_HASH_DOMAIN, label="postflight"
    )
    pre_ref = postflight.get("preflight")
    if not isinstance(pre_ref, dict):
        raise StorageSidecarError("postflight preflight reference is malformed")
    _require_exact_keys(
        pre_ref,
        {"path", "bytes", "sha256", "preflight_hash"},
        label="postflight preflight reference",
    )
    preflight_file = _file_record(preflight_path, label="published preflight")
    if (
        pre_ref.get("path") != "preflight.json"
        or pre_ref.get("bytes") != preflight_file["bytes"]
        or pre_ref.get("sha256") != preflight_file["sha256"]
        or pre_ref.get("preflight_hash") != preflight.get("preflight_hash")
    ):
        raise StorageSidecarError("postflight does not bind the exact preflight bytes")
    for payload, record_type, domain in (
        (preflight, "storage_preflight", PRE_HASH_DOMAIN),
        (postflight, "storage_postflight", POST_HASH_DOMAIN),
    ):
        if (
            type(payload.get("schema_version")) is not int
            or payload.get("schema_version") != SCHEMA_VERSION
            or payload.get("record_type") != record_type
            or payload.get("hash_domain") != domain
        ):
            raise StorageSidecarError(f"{record_type} schema/domain identity is invalid")
        gate = payload.get("gate")
        _validate_gate_record(
            gate,
            label="preflight" if record_type == "storage_preflight" else "postflight",
        )
        assert isinstance(gate, dict)
    _validate_payload_material_contract(
        preflight.get("payload_retention_contract"), label="preflight"
    )
    _validate_payload_material_contract(
        postflight.get("payload_retention_contract"), label="postflight"
    )
    if (
        preflight.get("payload_retention_contract")
        != postflight.get("payload_retention_contract")
    ):
        raise StorageSidecarError("pre/post payload-material contract differs")
    pre_created = _parse_utc(preflight.get("created_utc"), label="preflight created_utc")
    post_created = _parse_utc(postflight.get("created_utc"), label="postflight created_utc")
    if post_created < pre_created:
        raise StorageSidecarError("postflight timestamp precedes preflight")

    if _GIT_COMMIT.fullmatch(expected_commit) is None or not _is_sha256(expected_plan_hash):
        raise StorageSidecarError("external expected commit/plan anchors are malformed")
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", expected_run_id) is None:
        raise StorageSidecarError("external expected run ID is malformed")
    repository_path = expected_repository.resolve(strict=True)
    run_root_path = expected_run_root.absolute()
    dry_root_path = expected_dry_root.resolve(strict=True)
    mountpoint_path = expected_mountpoint.resolve(strict=True)
    backing_path = expected_backing_wsl.absolute()
    loop_path = expected_loop_device.absolute()
    if (
        not run_root_path.resolve(strict=True).is_relative_to(mountpoint_path)
        or root.is_relative_to(mountpoint_path)
        or root.is_relative_to(repository_path)
        or root.is_relative_to(run_root_path)
        or root.is_relative_to(dry_root_path)
    ):
        raise StorageSidecarError("external expected paths violate containment policy")

    repository = preflight.get("repository")
    if not isinstance(repository, dict):
        raise StorageSidecarError("preflight repository binding is malformed/dirty")
    _require_exact_keys(
        repository,
        {"root", "commit", "branch", "dirty", "porcelain", "git_executable", "source_set"},
        label="preflight repository",
    )
    if (
        repository.get("root") != repository_path.as_posix()
        or repository.get("commit") != expected_commit
        or repository.get("dirty") is not False
        or repository.get("porcelain") != []
        or not isinstance(repository.get("branch"), str)
    ):
        raise StorageSidecarError("preflight repository differs from external anchor")
    git_record = repository.get("git_executable")
    if not isinstance(git_record, dict) or git_record != _file_record(
        FIXED_LINUX_TOOLS["git"], label="fixed Git executable"
    ):
        raise StorageSidecarError("preflight fixed Git executable binding differs")
    source_set = repository.get("source_set")
    if not isinstance(source_set, dict) or source_set.get("hash_domain") != SOURCE_SET_HASH_DOMAIN:
        raise StorageSidecarError("sidecar source-set binding is malformed")
    source_files = source_set.get("files")
    if not isinstance(source_files, dict) or set(source_files) != set(SOURCE_RELATIVE_PATHS):
        raise StorageSidecarError("sidecar source-set coverage is not exact")
    if source_set.get("hash") != domain_hash(SOURCE_SET_HASH_DOMAIN, source_files):
        raise StorageSidecarError("sidecar source-set hash is invalid")
    for relative, record in source_files.items():
        if not isinstance(record, dict):
            raise StorageSidecarError(f"source record is malformed: {relative}")
        path = _verify_file_record(record, label=f"sidecar source {relative}")
        if path != (repository_path / relative).resolve(strict=True):
            raise StorageSidecarError(f"sidecar source path/key cross-binding differs: {relative}")
    if repository != _repository_record(repository_path):
        raise StorageSidecarError("live Git repository is not the exact clean preflight state")

    run_binding = preflight.get("run_binding")
    if not isinstance(run_binding, dict):
        raise StorageSidecarError("preflight run binding is malformed")
    _require_exact_keys(
        run_binding,
        {
            "run_id",
            "run_root",
            "sidecar_root",
            "dry_root",
            "expected_plan_hash",
            "expected_commit",
            "dry_full_matrix_plan",
            "dry_storage_plan",
            "dry_selection",
            "dry_selection_scope",
            "selected_task_count",
            "selected_analysis_only_count",
            "selected_task_keys",
            "expected_qlog_count",
            "expected_qlog_task_keys",
            "planned_required_free_bytes",
        },
        label="preflight run binding",
    )
    if (
        run_binding.get("run_id") != expected_run_id
        or run_binding.get("run_root") != run_root_path.as_posix()
        or run_binding.get("sidecar_root") != root.as_posix()
        or run_binding.get("dry_root") != dry_root_path.as_posix()
        or run_binding.get("expected_plan_hash") != expected_plan_hash
        or run_binding.get("expected_commit") != expected_commit
    ):
        raise StorageSidecarError("preflight run binding differs from external anchors")
    capacity_policy = preflight.get("capacity_policy")
    if not isinstance(capacity_policy, dict):
        raise StorageSidecarError("preflight capacity policy is malformed")
    _require_exact_keys(
        capacity_policy,
        {
            "dry_planned_required_free_bytes",
            "host_required_free_bytes",
            "host_free_floor_bytes",
            "host_required_preflight_free_bytes",
            "basis",
            "compression_credit_bytes",
            "reclamation_credit_bytes",
            "discard_credit_bytes",
        },
        label="preflight capacity policy",
    )
    invocation_record = preflight.get("invocation")
    if not isinstance(invocation_record, dict):
        raise StorageSidecarError("preflight invocation is malformed")
    (
        task_keys,
        qlog_task_keys,
        selected_count,
        expected_qlog_count,
        plan,
        selection,
    ) = _validate_dry_run_binding(
        run_binding,
        capacity_policy,
        invocation=invocation_record,
        repository=repository_path,
    )
    if plan.get("git_commit") != expected_commit or plan.get("plan_hash") != expected_plan_hash:
        raise StorageSidecarError("bound dry plan differs from external commit/plan anchors")

    environment = _validate_wsl_environment(
        preflight.get("wsl_environment"), require_live_executable=True
    )
    invocation_hash = _validate_invocation_record(
        invocation_record,
        repository=repository_path,
        run_root=run_root_path,
        plan=plan,
        selection=selection,
    )

    pre_continuous = preflight.get("continuous_process")
    post_continuous = postflight.get("continuous_process")
    if not isinstance(pre_continuous, dict) or not isinstance(post_continuous, dict):
        raise StorageSidecarError("continuous process records are malformed")
    _require_exact_keys(
        pre_continuous, {"boot_id", "pid", "monotonic_ns"}, label="preflight process"
    )
    _require_exact_keys(
        post_continuous,
        {
            "boot_id",
            "pid",
            "started_monotonic_ns",
            "finished_monotonic_ns",
            "elapsed_monotonic_ns",
        },
        label="postflight process",
    )
    boot_id = pre_continuous.get("boot_id")
    pid = _strict_int(pre_continuous.get("pid"), label="wrapper PID", minimum=1)
    started = _strict_int(
        pre_continuous.get("monotonic_ns"), label="wrapper start monotonic", minimum=1
    )
    finished = _strict_int(
        post_continuous.get("finished_monotonic_ns"),
        label="wrapper finish monotonic",
        minimum=started,
    )
    if (
        not isinstance(boot_id, str)
        or re.fullmatch(
            r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
            boot_id,
        )
        is None
        or post_continuous.get("boot_id") != boot_id
        or post_continuous.get("pid") != pid
        or post_continuous.get("started_monotonic_ns") != started
        or post_continuous.get("elapsed_monotonic_ns") != finished - started
    ):
        raise StorageSidecarError("continuous process cross-binding is inconsistent")

    snapshot_arguments = {
        "expected_repository": repository_path,
        "expected_mountpoint": mountpoint_path,
        "expected_backing_wsl": backing_path,
        "expected_backing_windows": expected_backing_windows,
        "expected_loop_device": loop_path,
        "expected_fs_uuid": expected_fs_uuid,
        "expected_fs_label": expected_fs_label,
    }
    before = preflight.get("storage")
    after = postflight.get("storage_after")
    _validate_snapshot_record(before, label="preflight", **snapshot_arguments)
    _validate_snapshot_record(after, label="postflight", **snapshot_arguments)
    assert isinstance(before, dict) and isinstance(after, dict)
    if not _storage_identity_equal(before, after):
        raise StorageSidecarError("pre/post storage identity differs")
    if _probe_tool_records(before) != _probe_tool_records(after):
        raise StorageSidecarError("fixed probe tool bytes changed across execution")
    live_snapshot = _capture_storage_snapshot(
        argparse.Namespace(
            repository=repository_path,
            mountpoint=mountpoint_path,
            backing_wsl=backing_path,
            backing_windows=expected_backing_windows,
            loop_device=loop_path,
            expected_fs_uuid=expected_fs_uuid,
            expected_fs_label=expected_fs_label,
        )
    )
    _validate_snapshot_record(
        live_snapshot, label="live verification", **snapshot_arguments
    )
    if (
        not _storage_identity_equal(before, live_snapshot)
        or not _storage_identity_equal(after, live_snapshot)
        or _probe_tool_records(before) != _probe_tool_records(live_snapshot)
    ):
        raise StorageSidecarError("live storage identity/tools differ from sidecar")

    host_free = int(before["windows_host"]["drive"]["available_free_bytes"])  # type: ignore[index]
    btrfs_free = int(before["btrfs"]["statvfs_available_bytes"])  # type: ignore[index]
    pre_checks = {
        "repository_clean": True,
        "commit_matches_plan": repository["commit"] == plan.get("git_commit"),
        "source_set_bound": True,
        "dry_plan_domain_hash_valid": plan.get("plan_hash") == expected_plan_hash,
        "runner_argv_valid": _is_sha256(invocation_hash),
        "fresh_apply_invocation": True,
        "sidecar_external": True,
        "backing_sparse_nonreparse": before["windows_host"]["backing"]["sparse"] is True  # type: ignore[index]
        and before["windows_host"]["backing"]["reparse_point"] is False,  # type: ignore[index]
        "mount_rw_options_match": _mount_options_match(before["mount"]["options_exact"]),  # type: ignore[index]
        "btrfs_device_errors_zero": all(
            before["device_errors"][name] == 0 for name in DEVICE_ERROR_NAMES  # type: ignore[index]
        ),
        "no_discard_observed": before["discard"]  # type: ignore[index]
        == {
            "granularity_bytes": 0,
            "max_bytes": 0,
            "supported": False,
            "reclamation_assumed": False,
        },
        "host_capacity_no_discard_budget": host_free
        >= int(capacity_policy["host_required_preflight_free_bytes"]),
        "btrfs_capacity_dry_budget": btrfs_free
        >= int(capacity_policy["dry_planned_required_free_bytes"]),
        "payload_retention_contract_scoped": (
            preflight["payload_retention_contract"] == _payload_material_contract()
            and preflight["payload_retention_contract"]["covert_channel_free_claimed"]  # type: ignore[index]
            is False
        ),
        "no_compression_reclamation_credit": all(
            capacity_policy[name] == 0
            for name in (
                "compression_credit_bytes",
                "reclamation_credit_bytes",
                "discard_credit_bytes",
            )
        ),
    }
    if preflight.get("gate") != _gate(pre_checks):
        raise StorageSidecarError("preflight gate differs from recomputed semantics")

    runner_result = postflight.get("runner_result")
    if not isinstance(runner_result, dict):
        raise StorageSidecarError("runner result is malformed")
    _require_exact_keys(
        runner_result,
        {"argv_hash", "returncode", "termination_signal", "status"},
        label="runner result",
    )
    returncode = runner_result.get("returncode")
    termination_signal = runner_result.get("termination_signal")
    if (
        type(returncode) is not int
        or runner_result.get("argv_hash") != invocation_hash
        or (
            termination_signal is not None
            and (type(termination_signal) is not int or termination_signal <= 0)
        )
        or runner_result.get("status")
        != ("complete" if returncode == 0 else "failed")
    ):
        raise StorageSidecarError("runner result semantics are inconsistent")
    runner_error = postflight.get("runner_execution_error")
    post_containment_signal = postflight.get("post_containment_signal")
    if post_containment_signal is not None:
        if not isinstance(post_containment_signal, dict):
            raise StorageSidecarError("post-containment signal is malformed")
        _require_exact_keys(
            post_containment_signal,
            {"phase", "signal"},
            label="post-containment signal",
        )
        allowed_signals = {
            int(getattr(signal, name))
            for name in ("SIGTERM", "SIGHUP", "SIGINT", "SIGQUIT")
            if hasattr(signal, name)
        }
        if (
            post_containment_signal.get("phase") != "post_containment_sealing"
            or type(post_containment_signal.get("signal")) is not int
            or post_containment_signal.get("signal") not in allowed_signals
        ):
            raise StorageSidecarError("post-containment signal semantics are invalid")
    _validate_monitor_record(
        postflight.get("host_free_monitor"),
        floor_bytes=int(capacity_policy["host_free_floor_bytes"]),
        returncode=returncode,
        termination_signal=termination_signal,
        runner_execution_error=runner_error,  # type: ignore[arg-type]
    )
    monitor_samples = postflight["host_free_monitor"]["samples"]  # type: ignore[index]
    monitor_started = postflight["host_free_monitor"][  # type: ignore[index]
        "runner_started_monotonic_ns"
    ]
    monitor_finished = postflight["host_free_monitor"][  # type: ignore[index]
        "runner_finished_monotonic_ns"
    ]
    if runner_error is None and any(
        int(sample["monotonic_ns"]) < started
        or int(sample["monotonic_ns"]) > finished
        for sample in monitor_samples  # type: ignore[union-attr]
    ):
        raise StorageSidecarError("host free monitor samples fall outside process lifetime")
    if runner_error is None and not (
        started <= monitor_started <= monitor_finished <= finished
    ):
        raise StorageSidecarError("runner monitor lifetime falls outside wrapper lifetime")
    error_fields = (
        "runner_execution_error",
        "storage_after_error",
        "run_artifacts_error",
        "wsl_environment_after_error",
        "execution_tools_after_error",
    )
    for field in error_fields:
        error = postflight.get(field)
        if error is not None and (not isinstance(error, str) or not error):
            raise StorageSidecarError(f"postflight {field} is malformed")
    if require_pass and any(postflight.get(field) is not None for field in error_fields):
        raise StorageSidecarError("PASS verification rejects any postflight error value")

    artifacts = _collect_run_artifacts(
        run_root_path,
        expected_plan_hash=expected_plan_hash,
        expected_selected=selected_count,
        expected_qlogs=expected_qlog_count,
        expected_task_keys=task_keys,
        expected_qlog_task_keys=qlog_task_keys,
    )
    if artifacts != postflight.get("run_artifacts"):
        raise StorageSidecarError("live run closure differs from postflight")
    expected_delta = {
        "windows_allocated_bytes": int(after["windows_host"]["backing"]["allocated_bytes"])  # type: ignore[index]
        - int(before["windows_host"]["backing"]["allocated_bytes"]),  # type: ignore[index]
        "windows_available_free_bytes": int(after["windows_host"]["drive"]["available_free_bytes"])  # type: ignore[index]
        - int(before["windows_host"]["drive"]["available_free_bytes"]),  # type: ignore[index]
        "btrfs_available_bytes": int(after["btrfs"]["statvfs_available_bytes"])  # type: ignore[index]
        - int(before["btrfs"]["statvfs_available_bytes"]),  # type: ignore[index]
        "run_tree_logical_bytes": int(artifacts["root_manifest"]["registered_total_bytes"]),  # type: ignore[index]
    }
    if postflight.get("storage_delta") != expected_delta:
        raise StorageSidecarError("postflight storage delta differs from snapshots/artifacts")
    after_environment = _validate_wsl_environment(
        postflight.get("wsl_environment_after"), require_live_executable=True
    )
    if after_environment.get("environment_binding_hash") != environment.get(
        "environment_binding_hash"
    ):
        raise StorageSidecarError("pre/post WSL environment binding differs")
    live_environment = _capture_wsl_environment()
    if live_environment.get("environment_binding_hash") != environment.get(
        "environment_binding_hash"
    ):
        raise StorageSidecarError("live WSL environment differs from sidecar binding")
    expected_tools_after = {
        "runner_executable": preflight["invocation"]["runner_executable"],  # type: ignore[index]
        "tc_binary": preflight["invocation"]["tc_binary"],  # type: ignore[index]
        "git_executable": repository["git_executable"],
        "sidecar_source_set": repository["source_set"],
    }
    if (
        postflight.get("execution_tools_after") != expected_tools_after
        or _capture_execution_tools(preflight) != expected_tools_after
    ):
        raise StorageSidecarError("pre/post/live execution tool bytes differ")
    monitor = postflight["host_free_monitor"]
    post_checks = {
        "same_boot_and_wrapper_process": True,
        "runner_returncode_zero": returncode == 0,
        "runner_execution_error_absent": runner_error is None,
        "post_containment_signal_absent": post_containment_signal is None,
        "host_free_monitor_semantics_valid": True,
        "host_floor_never_breached": monitor["breached"] is False  # type: ignore[index]
        and int(monitor["minimum_available_free_bytes"])  # type: ignore[index]
        >= int(capacity_policy["host_free_floor_bytes"]),
        "runner_cgroup_empty_and_removed": monitor["cgroup_v2"][  # type: ignore[index]
            "populated_before_postflight"
        ] is False
        and monitor["cgroup_v2"]["removed_before_postflight"] is True  # type: ignore[index]
        and monitor["cgroup_v2"]["residue_detected"] is False,  # type: ignore[index]
        "storage_after_captured": True,
        "pre_post_storage_identity_same": True,
        "probe_tools_stable": True,
        "mount_options_stable": before["mount"] == after["mount"],
        "btrfs_device_errors_zero": all(
            after["device_errors"][name] == 0 for name in DEVICE_ERROR_NAMES  # type: ignore[index]
        ),
        "host_floor_held_at_postflight": int(
            after["windows_host"]["drive"]["available_free_bytes"]  # type: ignore[index]
        )
        >= int(capacity_policy["host_free_floor_bytes"]),
        "run_manifest_exact_closure": True,
        "actual_plan_matches_preflight": artifacts["full_matrix_plan"][  # type: ignore[index]
            "internal_plan_hash"
        ]
        == expected_plan_hash,
        "selected_task_coverage_complete": artifacts["per_transfer"]["row_count"]  # type: ignore[index]
        == selected_count
        and artifacts["attempt_count"] == selected_count,
        "all_transfers_ok_completed": artifacts["per_transfer"]["failed_count"] == 0  # type: ignore[index]
        and artifacts["per_transfer"]["completed_count"] == selected_count,  # type: ignore[index]
        "no_failures_skips_or_retries": artifacts["skipped"]["count"] == 0  # type: ignore[index]
        and artifacts["failures"]["count"] == 0,  # type: ignore[index]
        "qlog_set_exact": artifacts["qlogs"]["count"] == expected_qlog_count,  # type: ignore[index]
        "source_set_nonempty": artifacts["sources"]["count"] > 0,  # type: ignore[index]
        "received_payload_material_cleanup_verified": artifacts[
            "payload_material_cleanup"
        ]["verified"] is True  # type: ignore[index]
        and artifacts["payload_material_cleanup"]["verified_attempt_count"]  # type: ignore[index]
        == selected_count
        and artifacts["payload_material_cleanup"]["covert_channel_free_claimed"]  # type: ignore[index]
        is False,
        "netem_cleanup_and_residue_verified": artifacts["cleanup"]["verified"] is True,  # type: ignore[index]
        "wsl_environment_stable": True,
        "execution_tools_stable": True,
    }
    computed_post_gate = _gate(post_checks)
    post_errors = sorted(
        str(postflight[field])
        for field in error_fields
        if postflight.get(field) is not None
    )
    if post_errors:
        computed_post_gate["status"] = "FAIL"
        computed_post_gate["reasons"] = sorted(
            [*computed_post_gate["reasons"], *post_errors]  # type: ignore[index]
        )
    if postflight.get("gate") != computed_post_gate:
        raise StorageSidecarError("postflight gate differs from recomputed semantics")
    if require_pass and (
        preflight["gate"]["status"] != "PASS"  # type: ignore[index]
        or postflight["gate"]["status"] != "PASS"  # type: ignore[index]
    ):
        raise StorageSidecarError("formal sidecar gates are not PASS")
    return {"status": "PASS", "postflight_hash": postflight["postflight_hash"]}


def execute(args: argparse.Namespace) -> int:
    runner_argv = list(args.runner_argv)
    if runner_argv and runner_argv[0] == "--":
        runner_argv = runner_argv[1:]
    preflight = _build_preflight(args, runner_argv)
    sidecar_root = Path(args.sidecar_root).absolute()
    sidecar_root.mkdir(parents=True, exist_ok=False)
    preflight_path = sidecar_root / "preflight.json"
    _publish_json_exclusive(preflight_path, preflight)
    _verify_domain_seal(
        _json_object(preflight_path),
        field="preflight_hash",
        domain=PRE_HASH_DOMAIN,
        label="published preflight",
    )
    if preflight["gate"]["status"] != "PASS":  # type: ignore[index]
        raise StorageSidecarError(
            f"storage preflight rejected execution: {preflight['gate']['reasons']}"  # type: ignore[index]
        )
    returncode = -1
    termination_signal: int | None = None
    monitor: dict[str, object] = {
        "source": "WSL shutil.disk_usage backing volume",
        "interval_seconds": float(args.monitor_interval_seconds),
        "runner_started_monotonic_ns": -1,
        "runner_finished_monotonic_ns": -1,
        "sample_count": 0,
        "minimum_available_free_bytes": -1,
        "threshold_bytes": int(args.host_free_floor_bytes),
        "breached": True,
        "samples": [],
        "cgroup_v2": None,
        "limitations": list(MONITOR_LIMITATIONS),
    }
    runner_pending: BaseException | None = None
    post_containment_signal: dict[str, object] | None = None
    exit_signal: int | None = None
    signal_state: dict[str, object] = {
        "first": None,
        "sealing": False,
        "committed": False,
    }
    previous_handlers: dict[int, object] = {}

    def accept_contained_monitor(
        contained_returncode: int,
        contained_signal: int | None,
        contained_monitor: dict[str, object],
    ) -> None:
        nonlocal returncode, termination_signal, monitor
        returncode = contained_returncode
        termination_signal = contained_signal
        monitor = contained_monitor
        signal_state["sealing"] = True

    def handle_external_signal(signum: int, _frame: object) -> None:
        if signal_state["first"] is not None:
            return
        signal_state["first"] = int(signum)
        if signal_state["committed"] is True:
            return
        raise _ExternalTermination(int(signal_state["first"]))

    handled_signals = [
        int(getattr(signal, name))
        for name in ("SIGTERM", "SIGHUP", "SIGINT", "SIGQUIT")
        if hasattr(signal, name)
    ]
    for signum in handled_signals:
        previous_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, handle_external_signal)
    try:
        try:
            _prelaunch_storage_recheck(args, preflight)
            returncode, termination_signal, monitor = _run_monitored(
                runner_argv,
                cwd=Path(args.repository).resolve(strict=True),
                backing_wsl=Path(args.backing_wsl).absolute(),
                floor_bytes=int(args.host_free_floor_bytes),
                interval_seconds=float(args.monitor_interval_seconds),
                expected_executable=preflight["invocation"]["runner_executable"],  # type: ignore[index]
                expected_environment=preflight["invocation"]["runner_environment"],  # type: ignore[index]
                sealing_handoff=accept_contained_monitor,
            )
        except _MonitoredInterruption as exc:
            returncode = exc.returncode
            termination_signal = exc.termination_signal
            monitor = dict(exc.monitor)
            runner_pending = exc.cause
        except _ContainmentUnproven:
            raise
        except BaseException as exc:
            if isinstance(exc, _ExternalTermination) and signal_state["sealing"] is True:
                exit_signal = exc.signum
                post_containment_signal = {
                    "phase": "post_containment_sealing",
                    "signal": exc.signum,
                }
            else:
                runner_pending = exc
        postflight_path = sidecar_root / "postflight.json"
        while True:
            try:
                signal_state["sealing"] = True
                runner_execution_error = (
                    None
                    if runner_pending is None
                    else f"runner_execution:{type(runner_pending).__name__}:{runner_pending}"
                )
                postflight = _build_postflight(
                    args,
                    preflight=preflight,
                    preflight_path=preflight_path,
                    returncode=returncode,
                    termination_signal=termination_signal,
                    monitor=monitor,
                    runner_execution_error=runner_execution_error,
                    post_containment_signal=post_containment_signal,
                )
                _publish_json_exclusive(
                    postflight_path,
                    postflight,
                    on_durable=lambda: signal_state.__setitem__("committed", True),
                )
                signal_state["committed"] = True
                break
            except _DurablePublicationInterrupted as exc:
                # The publisher reached its explicit two-directory-fsync
                # success boundary before unmasking and delivering the signal.
                exit_signal = exc.signum
                signal_state["committed"] = True
                postflight = _json_object(postflight_path)
                break
            except _ExternalTermination as exc:
                exit_signal = exc.signum
                post_containment_signal = {
                    "phase": "post_containment_sealing",
                    "signal": exc.signum,
                }
                continue
    finally:
        for signum, previous in previous_handlers.items():
            signal.signal(signum, previous)
    if isinstance(runner_pending, _ExternalTermination):
        raise SystemExit(128 + runner_pending.signum)
    if exit_signal is not None:
        raise SystemExit(128 + exit_signal)
    if signal_state["first"] is not None:
        # A first signal after the atomic publication commit cannot alter the
        # already-committed evidence, but it must still control wrapper exit.
        raise SystemExit(128 + int(signal_state["first"]))
    if runner_pending is not None:
        raise runner_pending
    if postflight["gate"]["status"] != "PASS":  # type: ignore[index]
        raise StorageSidecarError(
            f"storage postflight rejected run: {postflight['gate']['reasons']}"  # type: ignore[index]
        )
    verify_sidecar(
        sidecar_root,
        expected_commit=str(args.expected_commit),
        expected_plan_hash=str(args.expected_plan_hash),
        expected_run_id=str(args.run_id),
        expected_repository=Path(args.repository),
        expected_run_root=Path(args.run_root),
        expected_dry_root=Path(args.dry_root),
        expected_mountpoint=Path(args.mountpoint),
        expected_backing_wsl=Path(args.backing_wsl),
        expected_backing_windows=str(args.backing_windows),
        expected_loop_device=Path(args.loop_device),
        expected_fs_uuid=str(args.expected_fs_uuid),
        expected_fs_label=str(args.expected_fs_label),
    )
    print(json.dumps({"status": "PASS", "postflight_hash": postflight["postflight_hash"]}, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Retention boundary: raw qlog/diagnostic logs are retained and verified; "
            "received_payload_retained=false proves destination payload-material "
            "cleanup, not covert-channel freedom of retained diagnostics."
        ),
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    execute_parser = subparsers.add_parser("execute")
    execute_parser.add_argument("--repository", type=Path, required=True)
    execute_parser.add_argument("--run-id", required=True)
    execute_parser.add_argument("--run-root", type=Path, required=True)
    execute_parser.add_argument("--sidecar-root", type=Path, required=True)
    execute_parser.add_argument("--dry-root", type=Path, required=True)
    execute_parser.add_argument("--mountpoint", type=Path, required=True)
    execute_parser.add_argument("--backing-wsl", type=Path, required=True)
    execute_parser.add_argument("--backing-windows", required=True)
    execute_parser.add_argument("--loop-device", type=Path, required=True)
    execute_parser.add_argument("--expected-fs-uuid", required=True)
    execute_parser.add_argument("--expected-fs-label", required=True)
    execute_parser.add_argument("--expected-commit", required=True)
    execute_parser.add_argument("--expected-plan-hash", required=True)
    execute_parser.add_argument("--host-required-free-bytes", type=int, required=True)
    execute_parser.add_argument(
        "--capacity-basis", choices=[EXPECTED_CAPACITY_BASIS], default=EXPECTED_CAPACITY_BASIS
    )
    execute_parser.add_argument(
        "--host-free-floor-bytes", type=int, default=DEFAULT_HOST_FREE_FLOOR_BYTES
    )
    execute_parser.add_argument(
        "--monitor-interval-seconds",
        type=float,
        default=DEFAULT_MONITOR_INTERVAL_SECONDS,
    )
    execute_parser.add_argument("runner_argv", nargs=argparse.REMAINDER)

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--sidecar-root", type=Path, required=True)
    verify_parser.add_argument("--expected-commit", required=True)
    verify_parser.add_argument("--expected-plan-hash", required=True)
    verify_parser.add_argument("--expected-run-id", required=True)
    verify_parser.add_argument("--expected-repository", type=Path, required=True)
    verify_parser.add_argument("--expected-run-root", type=Path, required=True)
    verify_parser.add_argument("--expected-dry-root", type=Path, required=True)
    verify_parser.add_argument("--expected-mountpoint", type=Path, required=True)
    verify_parser.add_argument("--expected-backing-wsl", type=Path, required=True)
    verify_parser.add_argument("--expected-backing-windows", required=True)
    verify_parser.add_argument("--expected-loop-device", type=Path, required=True)
    verify_parser.add_argument("--expected-fs-uuid", required=True)
    verify_parser.add_argument("--expected-fs-label", required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "verify":
        print(
            json.dumps(
                verify_sidecar(
                    args.sidecar_root,
                    expected_commit=args.expected_commit,
                    expected_plan_hash=args.expected_plan_hash,
                    expected_run_id=args.expected_run_id,
                    expected_repository=args.expected_repository,
                    expected_run_root=args.expected_run_root,
                    expected_dry_root=args.expected_dry_root,
                    expected_mountpoint=args.expected_mountpoint,
                    expected_backing_wsl=args.expected_backing_wsl,
                    expected_backing_windows=args.expected_backing_windows,
                    expected_loop_device=args.expected_loop_device,
                    expected_fs_uuid=args.expected_fs_uuid,
                    expected_fs_label=args.expected_fs_label,
                ),
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    return execute(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except StorageSidecarError as exc:
        print(f"storage-sidecar: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc
