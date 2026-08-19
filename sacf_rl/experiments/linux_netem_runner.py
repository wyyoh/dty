"""Linux three-namespace runner for dynamic TLS/QUIC policy experiments."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Sequence

from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.optional_dependencies import require_optional
from sacf_rl.data_plane.key_provider import experiment_key_provider
from sacf_rl.experiments.certificates import generate_localhost_certificate
from sacf_rl.experiments.experiment_config import CONTENT_PARAMETERS, load_experiment_config
from sacf_rl.experiments.netem import LinuxNetemTopology
from sacf_rl.rl.network import NetworkProfile, load_network_profiles


NETEM_SCHEDULE_HASH_DOMAIN = "sacf-linux-netem-schedule-v1"
CONDITION_HASH_DOMAIN = "sacf-real-protocol-condition-v1"
_SCENARIO_REFERENCE_FIELDS = (
    "scenario_id",
    "condition_hash",
    "condition_hash_domain",
    "netem_schedule_hash",
    "netem_schedule_hash_domain",
    "domain_label",
    "comparison_seed",
)


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _generate_content(path: Path, size_bytes: int, kind: str, seed: int) -> str:
    rng = random.Random(seed)
    pattern = f"SACF-LINUX-NETEM:{kind}:{seed}\n".encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    remaining = size_bytes
    with path.open("wb") as stream:
        while remaining:
            length = min(1024 * 1024, remaining)
            if kind == "compressible":
                data = (pattern * (length // len(pattern) + 1))[:length]
            elif kind == "incompressible":
                data = rng.randbytes(length)
            else:
                split = length // 2
                data = (pattern * (split // len(pattern) + 1))[:split] + rng.randbytes(length - split)
            stream.write(data)
            remaining -= length
    return sha256_file(path)


def _paired_condition_seed(
    base_seed: int,
    *,
    profile_name: str,
    transport: str,
    file_size_mib: int,
    data_type: str,
    repetition: int,
) -> int:
    """Use one deterministic content/netem seed for every compared method."""

    canonical = json.dumps(
        {
            "profile": profile_name,
            "transport": transport,
            "file_size_mib": file_size_mib,
            "data_type": data_type,
            "repetition": repetition,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    offset = int.from_bytes(hashlib.sha256(canonical).digest()[:4], "big")
    return (base_seed + offset) % 2_147_483_647 or 1


def _domain_hash(domain: str, payload: object) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(domain.encode("ascii") + b"\x00" + canonical).hexdigest()


def _segment_netem_seed(comparison_seed: int, segment_index: int) -> int:
    if not 1 <= comparison_seed <= 2_147_483_647:
        raise ValueError("comparison_seed must be in 1..2147483647")
    if segment_index < 0:
        raise ValueError("segment_index must be non-negative")
    return ((comparison_seed + segment_index) % 2_147_483_647) + 1


def _netem_schedule_evidence(
    profile: NetworkProfile,
    *,
    comparison_seed: int,
) -> dict[str, object]:
    """Canonical intended schedule, including the exact per-segment tc seeds."""

    descriptor: dict[str, object] = {
        "profile": profile.name,
        "comparison_seed": comparison_seed,
        "segments": [
            {
                "segment": index,
                "start_s": segment.start_s,
                "end_s": segment.end_s,
                "netem_seed": _segment_netem_seed(comparison_seed, index),
                "conditions": {
                    "bandwidth_mbps": segment.conditions.bandwidth_mbps,
                    "delay_ms": segment.conditions.delay_ms,
                    "loss_rate": segment.conditions.loss_rate,
                    "jitter_ms": segment.conditions.jitter_ms,
                    "reorder_rate": segment.conditions.reorder_rate,
                    "duplicate_rate": segment.conditions.duplicate_rate,
                },
            }
            for index, segment in enumerate(profile.segments)
        ],
    }
    return {
        "hash_domain": NETEM_SCHEDULE_HASH_DOMAIN,
        "hash": _domain_hash(NETEM_SCHEDULE_HASH_DOMAIN, descriptor),
        "descriptor": descriptor,
    }


def _scenario_evidence(
    *,
    profile: NetworkProfile,
    file_size_mib: int,
    data_type: str,
    transport: str,
    repetition: int,
    comparison_seed: int,
    domain_label: str,
    superblock_size: int,
) -> dict[str, object]:
    """Build a method-independent identity for one paired real-protocol condition."""

    if file_size_mib <= 0 or repetition < 0 or superblock_size <= 0:
        raise ValueError("scenario sizes and repetition are outside their valid ranges")
    if data_type not in CONTENT_PARAMETERS:
        raise ValueError(f"unknown scenario data_type: {data_type}")
    if transport not in {"tls", "quic"}:
        raise ValueError(f"unknown scenario transport: {transport}")
    if not domain_label:
        raise ValueError("scenario domain_label must be non-empty")
    schedule = _netem_schedule_evidence(profile, comparison_seed=comparison_seed)
    condition: dict[str, object] = {
        "execution_scope": "linux_three_namespace_netem",
        "domain_label": domain_label,
        "network_profile": profile.name,
        "file_size_mib": file_size_mib,
        "file_size_bytes": file_size_mib * 1024 * 1024,
        "data_type": data_type,
        "compressibility": CONTENT_PARAMETERS[data_type][0],
        "entropy_bits": CONTENT_PARAMETERS[data_type][1],
        "transport": transport,
        "repetition": repetition,
        "comparison_seed": comparison_seed,
        "superblock_size": superblock_size,
        "netem_schedule_hash": schedule["hash"],
        "netem_schedule_hash_domain": schedule["hash_domain"],
    }
    condition_hash = _domain_hash(CONDITION_HASH_DOMAIN, condition)
    return {
        "scenario_id": f"linux-netem-{condition_hash}",
        "condition_hash": condition_hash,
        "condition_hash_domain": CONDITION_HASH_DOMAIN,
        "netem_schedule_hash": schedule["hash"],
        "netem_schedule_hash_domain": schedule["hash_domain"],
        "domain_label": domain_label,
        "comparison_seed": comparison_seed,
        "condition": condition,
        "netem_schedule": schedule["descriptor"],
    }


def _scenario_reference(evidence: dict[str, object]) -> dict[str, object]:
    reference = {field: evidence[field] for field in _SCENARIO_REFERENCE_FIELDS}
    if not isinstance(reference["scenario_id"], str) or not reference["scenario_id"]:
        raise ValueError("scenario evidence omitted scenario_id")
    return reference


def _append_scenario_args(command: list[str], evidence: dict[str, object]) -> None:
    reference = _scenario_reference(evidence)
    for field in _SCENARIO_REFERENCE_FIELDS:
        command.extend([f"--{field.replace('_', '-')}", str(reference[field])])


def _write_json_atomic(path: Path, payload: object) -> None:
    """Publish a coordination/result JSON only after it is complete."""

    temporary = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _create_key_memfd(payload: bytes, run_id: str) -> int:
    """Keep the shared transfer key in an anonymous inherited Linux file."""

    if not hasattr(os, "memfd_create") or not hasattr(os, "pwrite"):
        raise RuntimeError("Linux netem execution requires memfd_create and pwrite")
    descriptor = os.memfd_create(f"sacf-{run_id}", flags=0)
    try:
        if os.pwrite(descriptor, payload, 0) != len(payload):
            raise OSError("short write while creating anonymous transfer key")
        os.fchmod(descriptor, 0o600)
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _wait_for_server_ready(path: Path, process: subprocess.Popen[str], timeout_s: float) -> dict[str, object]:
    deadline = time.monotonic() + timeout_s
    while not path.is_file():
        return_code = process.poll()
        if return_code is not None:
            raise RuntimeError(f"server exited before listening (exit code {return_code})")
        if time.monotonic() >= deadline:
            raise TimeoutError("server did not reach its listening barrier")
        time.sleep(0.01)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("invalid server-ready barrier")
    return payload


class _ProfileScheduler:
    def __init__(
        self,
        topology: LinuxNetemTopology,
        profile: NetworkProfile,
        *,
        ready_file: Path | None = None,
        start_file: Path | None = None,
        transfer_ready_file: Path | None = None,
        transfer_start_file: Path | None = None,
        random_seed: int | None = None,
        ready_timeout_s: float = 300.0,
    ) -> None:
        self.topology = topology
        self.profile = profile
        self.ready_file = ready_file
        self.start_file = start_file
        self.transfer_ready_file = transfer_ready_file
        self.transfer_start_file = transfer_start_file
        self.random_seed = random_seed
        if (transfer_ready_file is None) != (transfer_start_file is None):
            raise ValueError("transfer ready/start barriers must be supplied together")
        self.ready_timeout_s = ready_timeout_s
        self.stop_event = threading.Event()
        self.events: list[dict[str, object]] = []
        self.error: BaseException | None = None
        self.thread = threading.Thread(target=self._run, name="sacf-netem-profile", daemon=True)

    def _run(self) -> None:
        try:
            if self.ready_file is not None:
                deadline = time.monotonic() + self.ready_timeout_s
                while not self.ready_file.is_file():
                    if self.stop_event.wait(0.01):
                        return
                    if time.monotonic() >= deadline:
                        raise TimeoutError("remote client did not reach the transfer-start barrier")
            first = self.profile.segments[0]
            first_seed = (
                None
                if self.random_seed is None
                else _segment_netem_seed(self.random_seed, 0)
            )
            if first_seed is None:
                self.topology.apply_conditions(first.conditions)
            else:
                self.topology.apply_conditions(first.conditions, random_seed=first_seed)
            conditioned_monotonic_ns = time.perf_counter_ns()
            conditioned_wall_time_ns = time.time_ns()
            if self.start_file is not None:
                _write_json_atomic(
                    self.start_file,
                    {
                        "profile_conditioned_monotonic_ns": conditioned_monotonic_ns,
                        "profile_conditioned_wall_time_ns": conditioned_wall_time_ns,
                    },
                )
            if self.transfer_ready_file is not None:
                deadline = time.monotonic() + self.ready_timeout_s
                while not self.transfer_ready_file.is_file():
                    if self.stop_event.wait(0.01):
                        return
                    if time.monotonic() >= deadline:
                        raise TimeoutError("remote client did not reach the file-transfer barrier")
                if first_seed is None:
                    self.topology.apply_conditions(first.conditions)
                else:
                    self.topology.apply_conditions(first.conditions, random_seed=first_seed)
            started_ns = time.perf_counter_ns()
            started_wall_ns = time.time_ns()
            self.events.append({
                "segment": 0,
                "scheduled_start_s": first.start_s,
                "applied_elapsed_s": 0.0,
                "applied_monotonic_ns": started_ns,
                "applied_wall_time_ns": started_wall_ns,
                "conditions": {
                    "bandwidth_mbps": first.conditions.bandwidth_mbps,
                    "delay_ms": first.conditions.delay_ms,
                    "loss_rate": first.conditions.loss_rate,
                    "jitter_ms": first.conditions.jitter_ms,
                    "reorder_rate": first.conditions.reorder_rate,
                    "duplicate_rate": first.conditions.duplicate_rate,
                },
                "netem_seed": first_seed,
            })
            if self.transfer_start_file is not None:
                _write_json_atomic(
                    self.transfer_start_file,
                    {
                        "profile_start_monotonic_ns": started_ns,
                        "profile_start_wall_time_ns": started_wall_ns,
                    },
                )
            elif self.start_file is not None:
                _write_json_atomic(
                    self.start_file,
                    {
                        "profile_conditioned_monotonic_ns": conditioned_monotonic_ns,
                        "profile_conditioned_wall_time_ns": conditioned_wall_time_ns,
                        "profile_start_monotonic_ns": started_ns,
                        "profile_start_wall_time_ns": started_wall_ns,
                    },
                )
            for index, segment in enumerate(self.profile.segments[1:], start=1):
                elapsed = (time.perf_counter_ns() - started_ns) / 1_000_000_000
                if self.stop_event.wait(max(segment.start_s - elapsed, 0.0)):
                    return
                segment_seed = (
                    None
                    if self.random_seed is None
                    else _segment_netem_seed(self.random_seed, index)
                )
                if segment_seed is None:
                    self.topology.apply_conditions(segment.conditions)
                else:
                    self.topology.apply_conditions(segment.conditions, random_seed=segment_seed)
                applied_monotonic_ns = time.perf_counter_ns()
                applied_wall_time_ns = time.time_ns()
                self.events.append({
                    "segment": index,
                    "scheduled_start_s": segment.start_s,
                    "applied_elapsed_s": (applied_monotonic_ns - started_ns) / 1_000_000_000,
                    "applied_monotonic_ns": applied_monotonic_ns,
                    "applied_wall_time_ns": applied_wall_time_ns,
                    "conditions": {
                        "bandwidth_mbps": segment.conditions.bandwidth_mbps,
                        "delay_ms": segment.conditions.delay_ms,
                        "loss_rate": segment.conditions.loss_rate,
                        "jitter_ms": segment.conditions.jitter_ms,
                        "reorder_rate": segment.conditions.reorder_rate,
                        "duplicate_rate": segment.conditions.duplicate_rate,
                    },
                    "netem_seed": segment_seed,
                })
        except BaseException as exc:
            self.error = exc
            for path in (self.start_file, self.transfer_start_file):
                if path is not None:
                    _write_json_atomic(path, {"error": f"{type(exc).__name__}: {exc}"})
            self.stop_event.set()

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.thread.join(timeout=5)
        if self.thread.is_alive():
            raise TimeoutError("netem profile scheduler did not stop")
        if self.error is not None:
            raise RuntimeError("netem profile scheduler failed") from self.error


def _registry_candidate_for_method(
    args: argparse.Namespace,
    method: str,
) -> tuple[Path, str] | None:
    registry_root = getattr(args, "candidate_registry_root", None)
    candidate_id = getattr(args, "candidate_id", None)
    if (registry_root is None) != (candidate_id is None):
        raise ValueError(
            "--candidate-registry-root and --candidate-id must be supplied together"
        )
    if registry_root is None or method not in {"OfflineQ", "Shadow", "Guarded"}:
        return None
    return Path(registry_root).resolve(), str(candidate_id)


def _append_model_args(
    command: list[str],
    args: argparse.Namespace,
    *,
    method: str,
) -> None:
    if args.ppo_model_dir is not None:
        command.extend(["--ppo-model-dir", str(args.ppo_model_dir.resolve())])
    if args.bc_model_path is not None:
        command.extend(["--bc-model-path", str(args.bc_model_path.resolve())])
    registry_candidate = _registry_candidate_for_method(args, method)
    if registry_candidate is not None:
        registry_root, candidate_id = registry_candidate
        command.extend([
            "--candidate-registry-root", str(registry_root),
            "--candidate-id", candidate_id,
        ])
    if args.ood_detector_path is not None:
        command.extend(["--ood-detector-path", str(args.ood_detector_path.resolve())])
    if (
        method == "Guarded"
        and getattr(args, "auto_rollback_active_candidate", False)
    ):
        if registry_candidate is None:
            raise ValueError("automatic rollback requires an active candidate registry")
        command.append("--auto-rollback-active-candidate")


def _guarded_detector_available(
    args: argparse.Namespace,
    registry_root: Path | None,
) -> bool:
    """A CQL registry candidate carries its own hash-bound OOD detector."""

    return bool(
        registry_root is not None
        or args.ood_detector_path is not None
        or (
            args.ppo_model_dir is not None
            and (args.ppo_model_dir / "ood_detector.json").is_file()
        )
    )


def _schedule_overlap(
    schedule: list[dict[str, object]],
    block_start_ns: int,
    block_end_ns: int,
) -> tuple[int | str, dict[str, float], list[dict[str, object]]]:
    """Return exact per-segment overlap and time-weighted conditions."""

    if block_end_ns <= block_start_ns:
        raise ValueError("block monotonic interval must be positive")
    events = sorted(
        schedule,
        key=lambda event: int(event.get("applied_monotonic_ns", -1)),
    )
    if not events or not all(isinstance(event.get("applied_monotonic_ns"), int) for event in events):
        raise RuntimeError("netem schedule lacks applied monotonic timestamps")
    overlaps: list[dict[str, object]] = []
    weighted_totals: dict[str, float] = {}
    covered_ns = 0
    for index, event in enumerate(events):
        event_start = int(event["applied_monotonic_ns"])
        event_end = (
            int(events[index + 1]["applied_monotonic_ns"])
            if index + 1 < len(events)
            else block_end_ns
        )
        overlap_start = max(block_start_ns, event_start)
        overlap_end = min(block_end_ns, event_end)
        overlap_ns = max(overlap_end - overlap_start, 0)
        if not overlap_ns:
            continue
        conditions = event.get("conditions")
        if not isinstance(conditions, dict):
            raise RuntimeError("netem schedule event lacks conditions")
        covered_ns += overlap_ns
        for name, value in conditions.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise RuntimeError("netem condition is not numeric")
            weighted_totals[str(name)] = weighted_totals.get(str(name), 0.0) + float(value) * overlap_ns
        overlaps.append({
            "segment": event["segment"],
            "overlap_ns": overlap_ns,
            "overlap_s": overlap_ns / 1_000_000_000,
            "fraction": overlap_ns / (block_end_ns - block_start_ns),
            "conditions": conditions,
        })
    expected_ns = block_end_ns - block_start_ns
    if covered_ns != expected_ns:
        raise RuntimeError("netem schedule does not cover the complete block interval")
    weighted = {name: total / covered_ns for name, total in weighted_totals.items()}
    segment: int | str = int(overlaps[0]["segment"]) if len(overlaps) == 1 else "mixed"
    return segment, weighted, overlaps


def _flatten_blocks(
    payload: dict[str, Any],
    metadata: dict[str, object],
    schedule: list[dict[str, object]],
) -> list[dict[str, object]]:
    records = payload.get("block_records", [])
    decisions = payload.get("decisions", [])
    transitions = payload.get("transitions", [])
    snapshots = payload.get("outcome_snapshots", [])
    if not (len(records) == len(decisions) == len(transitions) == len(snapshots)):
        raise RuntimeError("remote client returned incomplete block evidence")
    rows: list[dict[str, object]] = []
    timing = payload.get("timing", {})
    transfer_start_ns = timing.get("client_transfer_start_monotonic_ns") if isinstance(timing, dict) else None
    if not isinstance(transfer_start_ns, int):
        raise RuntimeError("remote client omitted the transfer monotonic origin")
    for record, decision, transition, snapshot in zip(records, decisions, transitions, snapshots, strict=True):
        block_start_ns = record.get("started_monotonic_ns")
        block_end_ns = record.get("completed_monotonic_ns")
        if not isinstance(block_start_ns, int) or not isinstance(block_end_ns, int):
            raise RuntimeError("remote block omitted exact monotonic boundaries")
        if block_start_ns < transfer_start_ns or block_end_ns <= block_start_ns:
            raise RuntimeError("remote block monotonic boundaries are inconsistent")
        exact_duration = (block_end_ns - block_start_ns) / 1_000_000_000
        if abs(float(record["duration_s"]) - exact_duration) > 1e-9:
            raise RuntimeError("remote block duration differs from its monotonic boundaries")
        block_start_elapsed = (block_start_ns - transfer_start_ns) / 1_000_000_000
        elapsed = (block_end_ns - transfer_start_ns) / 1_000_000_000
        active_segment, weighted_conditions, overlaps = _schedule_overlap(
            schedule,
            block_start_ns,
            block_end_ns,
        )
        config = record["config"]
        receipt = record["receipt"]
        rows.append({
            **metadata,
            "block_id": record["block_id"],
            "proposed_action_id": decision["proposed_action_id"],
            "baseline_action_id": decision["baseline_action_id"],
            "executed_action_id": decision["executed_action_id"],
            "inference_ms": decision["inference_ms"],
            "fallback_used": decision["fallback_used"],
            "fallback_reasons": json.dumps(decision["fallback_reasons"], separators=(",", ":")),
            "compression_id": config["compression_id"],
            "fragment_size": config["fragment_size"],
            "crypto_profile": config["crypto_profile"],
            "duration_s": record["duration_s"],
            "block_start_elapsed_s": block_start_elapsed,
            "elapsed_s": elapsed,
            "block_start_monotonic_ns": block_start_ns,
            "block_end_monotonic_ns": block_end_ns,
            "netem_segment": active_segment,
            "netem_conditions": json.dumps(weighted_conditions, sort_keys=True, separators=(",", ":")),
            "netem_segment_overlap": json.dumps(overlaps, sort_keys=True, separators=(",", ":")),
            "wire_bytes": record["bytes_framed"],
            "plain_bytes": receipt["plain_bytes"],
            "receipt_accepted": receipt["accepted"],
            "receipt_version": receipt["version"],
            "receipt_file_id": receipt["file_id"],
            "receipt_block_id": receipt["block_id"],
            "receipt_config_version": receipt["config_version"],
            "receipt_block_sha256": receipt["block_sha256"],
            "receipt_reason": receipt["reason"],
            "receipt_plain_bytes": receipt["plain_bytes"],
            "receipt_processing_ns": receipt["processing_ns"],
            "receiver_processing_s": int(receipt["processing_ns"]) / 1_000_000_000,
            "reward": transition["reward"],
            "reward_action_id": transition["reward_action_id"],
            "goodput_bps": snapshot.get("goodput_bps"),
            "srtt_ms": snapshot.get("srtt_ms"),
            "loss_rate": snapshot.get("loss_rate"),
            "retransmissions": snapshot.get("retransmissions"),
            "timeout_count": snapshot.get("timeout_count"),
            "pto_count": snapshot.get("pto_count"),
            "cwnd_bytes": snapshot.get("cwnd_bytes"),
            "transport_metrics": json.dumps(record["transport_metrics"], sort_keys=True, separators=(",", ":")),
            "granularity": "receiver_confirmed_superblock_closed_loop",
        })
    return rows


def _run(args: argparse.Namespace, certificate_directory: Path) -> dict[str, object]:
    config = load_experiment_config(args.config)
    real = config.real_protocols
    if not real.enabled:
        raise ValueError("experiment config has real_protocols.enabled=false")
    if args.apply and "quic" in real.transports:
        require_optional("aioquic", feature="QUIC netem experiments", extra="quic")
    learned_methods = {"BC", "OfflinePPO", "OfflineQ", "Shadow", "Guarded"}
    if args.apply and learned_methods.intersection(real.methods):
        require_optional("torch", feature="learned-policy netem experiments", extra="rl")
    if args.apply and args.ppo_model_dir is not None and {
        "OfflinePPO", "Shadow", "Guarded"
    }.intersection(real.methods):
        require_optional("sb3_contrib", feature="PPO netem experiments", extra="rl")
    registry_root = getattr(args, "candidate_registry_root", None)
    candidate_id = getattr(args, "candidate_id", None)
    if (registry_root is None) != (candidate_id is None):
        raise ValueError(
            "--candidate-registry-root and --candidate-id must be supplied together"
        )
    legacy_cql_path = getattr(args, "cql_model_dir", None)
    legacy_cql_hash = getattr(args, "expected_candidate_model_hash", None)
    if registry_root is None and (legacy_cql_path is not None or legacy_cql_hash is not None):
        raise ValueError(
            "direct CQL path/hash execution is disabled; use an active candidate registry"
        )
    cql_required = "OfflineQ" in real.methods or (
        bool({"Shadow", "Guarded"}.intersection(real.methods))
        and args.ppo_model_dir is None
    )
    if args.apply and cql_required and registry_root is None:
        raise ValueError(
            "applied real-protocol methods require --candidate-registry-root and --candidate-id"
        )
    if getattr(args, "auto_rollback_active_candidate", False) and registry_root is None:
        raise ValueError("automatic rollback requires an active candidate registry")
    package_root = Path(__file__).resolve().parents[1]
    profiles = load_network_profiles(package_root / "configs" / "network_profiles.yaml")
    selected_profiles = args.profiles or list(config.network_profiles)
    missing = set(selected_profiles) - profiles.keys()
    if missing:
        raise ValueError(f"unknown netem profiles: {sorted(missing)}")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    plan_topology = LinuxNetemTopology(args.topology_prefix, apply=False)
    plan = plan_topology.printable_plan(profiles[selected_profiles[0]].segments[0].conditions)
    (output / "netem_plan.txt").write_text(plan + "\n", encoding="utf-8")
    resolved = config.to_dict()
    resolved["linux_netem_profiles"] = selected_profiles
    resolved["execution_scope"] = "linux_three_namespace_netem"
    resolved["apply_requested"] = args.apply
    (output / "resolved_config.json").write_text(json.dumps(resolved, indent=2, sort_keys=True), encoding="utf-8")
    if not args.apply:
        return {
            "status": "dry_run",
            "output": str(output),
            "plan": str(output / "netem_plan.txt"),
            "performance_results_created": False,
        }

    topology = LinuxNetemTopology(args.topology_prefix, apply=True)
    if not topology.capability.supported:
        raise RuntimeError(f"Linux netem execution unavailable: {topology.capability.reason}")
    certificates = generate_localhost_certificate(certificate_directory)
    transfers: list[dict[str, object]] = []
    blocks: list[dict[str, object]] = []
    skipped: list[dict[str, object]] = []
    scenario_index: dict[str, dict[str, object]] = {}
    python = str(Path(sys.executable).resolve())
    endpoint = [python, "-m", "sacf_rl.experiments.remote_endpoint"]
    run_index = 0
    with topology:
        topology.apply_conditions(profiles[selected_profiles[0]].segments[0].conditions)
        validation = topology.validation()
        (output / "netem_ping_validation.txt").write_text(validation["ping"], encoding="utf-8")
        (output / "netem_qdisc_validation.txt").write_text(validation["qdisc"], encoding="utf-8")
        for profile_name in selected_profiles:
            profile = profiles[profile_name]
            for method in real.methods:
                if method == "OfflinePPO" and args.ppo_model_dir is None:
                    skipped.append({"profile": profile_name, "method": method, "reason": "missing PPO model"})
                    continue
                if method == "OfflineQ" and registry_root is None:
                    skipped.append({
                        "profile": profile_name,
                        "method": method,
                        "reason": "missing active candidate registry",
                    })
                    continue
                if method in {"Shadow", "Guarded"} and args.ppo_model_dir is None and registry_root is None:
                    skipped.append({
                        "profile": profile_name,
                        "method": method,
                        "reason": "missing PPO or CQL candidate",
                    })
                    continue
                if method == "BC" and args.bc_model_path is None:
                    skipped.append({"profile": profile_name, "method": method, "reason": "missing BC model"})
                    continue
                if method == "Guarded" and not _guarded_detector_available(args, registry_root):
                    skipped.append({"profile": profile_name, "method": method, "reason": "missing OOD detector"})
                    continue
                for transport in real.transports:
                    for file_size_mib in real.file_sizes_mib:
                        for data_type in real.data_types:
                            for repetition in range(config.repetitions):
                                seed = _paired_condition_seed(
                                    config.seed,
                                    profile_name=profile_name,
                                    transport=transport,
                                    file_size_mib=file_size_mib,
                                    data_type=data_type,
                                    repetition=repetition,
                                )
                                scenario = _scenario_evidence(
                                    profile=profile,
                                    file_size_mib=file_size_mib,
                                    data_type=data_type,
                                    transport=transport,
                                    repetition=repetition,
                                    comparison_seed=seed,
                                    domain_label=config.domain_label,
                                    superblock_size=config.superblock_size,
                                )
                                scenario_reference = _scenario_reference(scenario)
                                scenario_id = str(scenario_reference["scenario_id"])
                                previous_scenario = scenario_index.setdefault(scenario_id, scenario)
                                if previous_scenario != scenario:
                                    raise RuntimeError("scenario ID collision across different conditions")
                                run_id = f"n{run_index:07d}-{transport}-{method.lower()}"
                                run_index += 1
                                run_dir = output / "runs" / run_id
                                run_dir.mkdir(parents=True)
                                source = run_dir / "source.bin"
                                destination = run_dir / "received.bin"
                                source_hash = _generate_content(
                                    source,
                                    file_size_mib * 1024 * 1024,
                                    data_type,
                                    seed,
                                )
                                key_material = experiment_key_provider(config.key_mode, seed=seed).provide(
                                    transfer_id=run_id
                                )
                                server_result = run_dir / "server.json"
                                client_result = run_dir / "client.json"
                                server_ready_file = run_dir / ".server-ready"
                                ready_file = run_dir / ".client-ready"
                                start_file = run_dir / ".profile-conditioned"
                                transfer_ready_file = run_dir / ".transfer-ready"
                                transfer_start_file = run_dir / ".profile-start"
                                scenario_path = run_dir / "scenario.json"
                                _write_json_atomic(scenario_path, scenario)
                                server_command = [
                                    *endpoint,
                                    f"{transport}-server",
                                    "--bind", topology.server_ip,
                                    "--destination", str(destination),
                                    "--certificate", str(certificates.certificate),
                                    "--private-key", str(certificates.private_key),
                                    "--result-json", str(server_result),
                                    "--server-ready-file", str(server_ready_file),
                                    "--timeout-s", str(args.timeout_s),
                                    "--execution-scope", "linux_three_namespace_netem",
                                ]
                                client_command = [
                                    *endpoint,
                                    f"{transport}-client",
                                    "--host", topology.server_ip,
                                    "--source", str(source),
                                    "--certificate", str(certificates.certificate),
                                    "--result-json", str(client_result),
                                    "--trajectory-jsonl", str(run_dir / "transitions.jsonl"),
                                    "--method", method,
                                    "--run-id", run_id,
                                    "--seed", str(seed),
                                    "--superblock-size", str(config.superblock_size),
                                    "--compressibility", str(CONTENT_PARAMETERS[data_type][0]),
                                    "--entropy-bits", str(CONTENT_PARAMETERS[data_type][1]),
                                    "--timeout-s", str(args.timeout_s),
                                    "--execution-scope", "linux_three_namespace_netem",
                                    "--network-profile", profile_name,
                                    "--ready-file", str(ready_file),
                                    "--start-file", str(start_file),
                                    "--transfer-ready-file", str(transfer_ready_file),
                                    "--transfer-start-file", str(transfer_start_file),
                                ]
                                _append_scenario_args(server_command, scenario)
                                _append_scenario_args(client_command, scenario)
                                if args.project_config is not None:
                                    project_config = str(args.project_config.resolve())
                                    server_command.extend(["--config", project_config])
                                    client_command.extend(["--config", project_config])
                                if transport == "quic":
                                    client_command.extend(["--qlog", str(run_dir / "client.qlog.json")])
                                _append_model_args(client_command, args, method=method)
                                scheduler = _ProfileScheduler(
                                    topology,
                                    profile,
                                    ready_file=ready_file,
                                    start_file=start_file,
                                    transfer_ready_file=transfer_ready_file,
                                    transfer_start_file=transfer_start_file,
                                    random_seed=seed,
                                    ready_timeout_s=args.timeout_s,
                                )
                                server: subprocess.Popen[str] | None = None
                                client: subprocess.Popen[str] | None = None
                                server_log = None
                                client_log = None
                                key_descriptor: int | None = None
                                error: str | None = None
                                try:
                                    key_descriptor = _create_key_memfd(key_material.key, run_id)
                                    server_launch = [*server_command, "--key-fd", str(key_descriptor)]
                                    client_launch = [*client_command, "--key-fd", str(key_descriptor)]
                                    server_log = (run_dir / "server.log").open("w", encoding="utf-8")
                                    client_log = (run_dir / "client.stdout.log").open("w", encoding="utf-8")
                                    server = subprocess.Popen(
                                        topology.namespace_command(topology.server, server_launch),
                                        stdout=server_log,
                                        stderr=subprocess.STDOUT,
                                        text=True,
                                        start_new_session=True,
                                        pass_fds=(key_descriptor,),
                                    )
                                    _wait_for_server_ready(server_ready_file, server, args.timeout_s)
                                    scheduler.start()
                                    client = subprocess.Popen(
                                        topology.namespace_command(topology.client, client_launch),
                                        stdout=client_log,
                                        stderr=subprocess.STDOUT,
                                        text=True,
                                        start_new_session=True,
                                        pass_fds=(key_descriptor,),
                                    )
                                    os.close(key_descriptor)
                                    key_descriptor = None
                                    deadline = time.monotonic() + args.timeout_s
                                    while client.poll() is None:
                                        if scheduler.error is not None:
                                            error = (
                                                "netem scheduler failed: "
                                                f"{type(scheduler.error).__name__}: {scheduler.error}"
                                            )
                                            client.terminate()
                                            break
                                        if time.monotonic() >= deadline:
                                            error = "client timed out"
                                            client.terminate()
                                            break
                                        time.sleep(0.05)
                                    try:
                                        client.wait(timeout=3)
                                    except subprocess.TimeoutExpired:
                                        client.kill()
                                        client.wait(timeout=3)
                                    if client.returncode != 0 and error is None:
                                        error = f"client exit code {client.returncode}"
                                    try:
                                        server.wait(timeout=10)
                                    except subprocess.TimeoutExpired:
                                        error = error or "server did not terminate"
                                    if server.returncode not in (None, 0) and error is None:
                                        error = f"server exit code {server.returncode}"
                                    if not server_result.is_file() and error is None:
                                        error = "missing server result"
                                except (OSError, subprocess.SubprocessError) as exc:
                                    error = f"{type(exc).__name__}: {exc}"
                                finally:
                                    try:
                                        scheduler.stop()
                                    except (RuntimeError, TimeoutError) as exc:
                                        error = error or f"{type(exc).__name__}: {exc}"
                                    if client is not None and client.poll() is None:
                                        client.terminate()
                                        try:
                                            client.wait(timeout=3)
                                        except subprocess.TimeoutExpired:
                                            client.kill()
                                    if server is not None and server.poll() is None:
                                        server.terminate()
                                        try:
                                            server.wait(timeout=3)
                                        except subprocess.TimeoutExpired:
                                            server.kill()
                                    if client_log is not None:
                                        client_log.close()
                                    if server_log is not None:
                                        server_log.close()
                                    if key_descriptor is not None:
                                        os.close(key_descriptor)
                                    server_ready_file.unlink(missing_ok=True)
                                    ready_file.unlink(missing_ok=True)
                                    start_file.unlink(missing_ok=True)
                                    transfer_ready_file.unlink(missing_ok=True)
                                    transfer_start_file.unlink(missing_ok=True)
                                _write_json_atomic(
                                    run_dir / "netem_schedule.json",
                                    scheduler.events,
                                )
                                metadata = {
                                    "transfer_id": run_id,
                                    **scenario_reference,
                                    "scenario_path": f"runs/{run_id}/scenario.json",
                                    "method": method,
                                    "transport": transport,
                                    "backend": f"{transport}_linux_netem",
                                    "network_profile": profile_name,
                                    "domain_label": config.domain_label,
                                    "file_size_mib": file_size_mib,
                                    "data_type": data_type,
                                    "seed": seed,
                                    "comparison_seed": seed,
                                    "repetition": repetition,
                                    "execution_scope": "linux_three_namespace_netem",
                                    "candidate_id": (
                                        candidate_id
                                        if _registry_candidate_for_method(args, method) is not None
                                        else None
                                    ),
                                }
                                if error is not None or not client_result.is_file() or not server_result.is_file():
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": error or "missing client/server result",
                                    })
                                    continue
                                try:
                                    payload = json.loads(client_result.read_text(encoding="utf-8"))
                                    server_payload = json.loads(server_result.read_text(encoding="utf-8"))
                                except (json.JSONDecodeError, OSError) as exc:
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": f"invalid endpoint result: {type(exc).__name__}: {exc}",
                                    })
                                    continue
                                if (
                                    payload.get("scenario") != scenario_reference
                                    or server_payload.get("scenario") != scenario_reference
                                ):
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "client/server scenario evidence differs from the planned condition",
                                    })
                                    continue
                                client_transfer_result = payload.get("result")
                                server_transfer_result = server_payload.get("result")
                                client_security = payload.get("security_evidence")
                                server_security = server_payload.get("security_evidence")
                                if (
                                    payload.get("status") != "ok"
                                    or server_payload.get("status") != "ok"
                                    or not isinstance(client_transfer_result, dict)
                                    or not isinstance(server_transfer_result, dict)
                                    or not client_transfer_result.get("completed")
                                    or not server_transfer_result.get("completed")
                                    or not isinstance(client_security, dict)
                                    or not isinstance(server_security, dict)
                                    or client_security.get("test_only")
                                    or server_security.get("test_only")
                                    or not client_security.get("peer_identity_verified")
                                    or not client_security.get("forward_secrecy_verified")
                                    or not server_security.get("forward_secrecy_verified")
                                ):
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "endpoint completion or verified security evidence is invalid",
                                    })
                                    continue
                                if (
                                    payload.get("execution_scope") != "linux_three_namespace_netem"
                                    or payload.get("network_profile") != profile_name
                                    or payload.get("candidate_id") != metadata["candidate_id"]
                                ):
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "remote scope, profile, or candidate identity mismatch",
                                    })
                                    continue
                                timing = payload.get("timing")
                                timing_fields = (
                                    "profile_conditioned_monotonic_ns",
                                    "client_handshake_start_monotonic_ns",
                                    "client_handshake_end_monotonic_ns",
                                    "profile_start_monotonic_ns",
                                    "client_transfer_start_monotonic_ns",
                                )
                                if (
                                    not isinstance(timing, dict)
                                    or not all(isinstance(timing.get(field), int) for field in timing_fields)
                                    or list(map(lambda field: int(timing[field]), timing_fields))
                                    != sorted(int(timing[field]) for field in timing_fields)
                                ):
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "profile/handshake/transfer barrier ordering is invalid",
                                    })
                                    continue
                                pre_telemetry = payload.get("pre_telemetry")
                                if not isinstance(pre_telemetry, dict):
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "missing pre-transfer telemetry",
                                    })
                                    continue
                                (run_dir / "pre_telemetry.json").write_text(
                                    json.dumps(pre_telemetry, indent=2, sort_keys=True),
                                    encoding="utf-8",
                                )
                                destination_hash = sha256_file(destination) if destination.is_file() else ""
                                endpoint_hashes = {
                                    str(client_transfer_result.get("source_sha256", "")),
                                    str(client_transfer_result.get("destination_sha256", "")),
                                    str(server_transfer_result.get("source_sha256", "")),
                                    str(server_transfer_result.get("destination_sha256", "")),
                                    source_hash,
                                    destination_hash,
                                }
                                if len(endpoint_hashes) != 1 or "" in endpoint_hashes:
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "source, destination, client and server hashes differ",
                                    })
                                    continue
                                if transport == "quic" and not (run_dir / "client.qlog.json").is_file():
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "missing QUIC qlog",
                                    })
                                    continue
                                block_records = payload.get("block_records", [])
                                decisions = payload.get("decisions", [])
                                transitions = payload.get("transitions", [])
                                expected_blocks = int(payload.get("blocks", -1))
                                if not (
                                    len(block_records)
                                    == len(decisions)
                                    == len(transitions)
                                    == expected_blocks
                                    == int(server_transfer_result.get("blocks_completed", -2))
                                    and all(
                                        isinstance(transition, dict)
                                        and transition.get("scenario_id") == scenario_id
                                        for transition in transitions
                                    )
                                ):
                                    transfers.append({
                                        **metadata,
                                        "status": "failed",
                                        "error": "endpoint block/decision/transition evidence is incomplete",
                                    })
                                    continue
                                transfer = {
                                    **metadata,
                                    "status": "ok",
                                    "completed": True,
                                    "elapsed_s": payload.get("elapsed_s"),
                                    "handshake_s": payload.get("handshake_s"),
                                    "blocks": payload.get("blocks"),
                                    "dynamic_policy_decisions": len(payload.get("decisions", [])),
                                    "receiver_confirmed_blocks": len(payload.get("block_records", [])),
                                    "source_sha256": source_hash,
                                    "destination_sha256": destination_hash,
                                    "hash_match": True,
                                    "key_mode": key_material.provenance.mode,
                                    "predictable_test_key": key_material.provenance.predictable,
                                    "security_claim_eligible": key_material.provenance.security_claim_eligible,
                                    "netem_segments_applied": len(scheduler.events),
                                    "policy_version": payload.get("policy_version"),
                                    "candidate_model_hash": payload.get("candidate_model_hash"),
                                    "reward_schema_hash": payload.get("reward_schema_hash"),
                                    "guard_registry_events": json.dumps(
                                        payload.get("guard_registry_events", []),
                                        sort_keys=True,
                                        separators=(",", ":"),
                                    ),
                                    "timing": json.dumps(timing, sort_keys=True, separators=(",", ":")),
                                    "client_security_evidence": json.dumps(client_security, sort_keys=True, separators=(",", ":")),
                                    "server_security_evidence": json.dumps(server_security, sort_keys=True, separators=(",", ":")),
                                    "pre_telemetry_path": "pre_telemetry.json",
                                }
                                transfers.append(transfer)
                                blocks.extend(_flatten_blocks(payload, metadata, scheduler.events))
    _write_csv(output / "per_transfer.csv", transfers)
    _write_csv(output / "per_block.csv", blocks)
    (output / "skipped.json").write_text(json.dumps(skipped, indent=2, sort_keys=True), encoding="utf-8")
    forbidden_credentials = [
        path for path in output.rglob("*")
        if path.is_file() and path.name in {".transfer-key", "localhost-key.pem"}
    ]
    if forbidden_credentials:
        raise RuntimeError("credential material remained in the experiment artifact tree")
    manifest: dict[str, object] = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "execution_scope": "linux_three_namespace_netem",
        "condition_hash_domain": CONDITION_HASH_DOMAIN,
        "netem_schedule_hash_domain": NETEM_SCHEDULE_HASH_DOMAIN,
        "scenario_count": len(scenario_index),
        "scenarios": {
            scenario_id: {
                **_scenario_reference(evidence),
                "condition": evidence["condition"],
                "netem_schedule": evidence["netem_schedule"],
            }
            for scenario_id, evidence in sorted(scenario_index.items())
        },
        "files": {},
    }
    for path in sorted(output.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest["files"][path.relative_to(output).as_posix()] = {  # type: ignore[index]
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
    _write_json_atomic(output / "manifest.json", manifest)
    return {
        "status": "complete",
        "output": str(output),
        "transfers": len(transfers),
        "successful": sum(row.get("status") == "ok" for row in transfers),
        "block_rows": len(blocks),
        "scenarios": len(scenario_index),
        "skipped": len(skipped),
        "performance_results_created": True,
    }


def run(args: argparse.Namespace) -> dict[str, object]:
    """Execute with certificate material scoped to this call."""

    with tempfile.TemporaryDirectory(prefix="sacf-netem-cert-") as certificate_directory:
        return _run(args, Path(certificate_directory))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m sacf_rl.experiments.linux_netem_runner")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--project-config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="create namespaces and execute the matrix")
    parser.add_argument("--topology-prefix", default="sacf")
    parser.add_argument("--profiles", nargs="*")
    parser.add_argument("--ppo-model-dir", type=Path)
    parser.add_argument("--bc-model-path", type=Path)
    parser.add_argument("--candidate-registry-root", type=Path)
    parser.add_argument("--candidate-id")
    parser.add_argument("--ood-detector-path", type=Path)
    parser.add_argument(
        "--auto-rollback-active-candidate",
        action="store_true",
        help="allow Guarded risk triggers to CAS-rollback the selected active candidate",
    )
    parser.add_argument("--timeout-s", type=float, default=300.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    payload = run(build_parser().parse_args(argv))
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
