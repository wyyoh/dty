#!/usr/bin/env python3
"""Validate every configured weak-network profile on the owned Linux topology.

This command is deliberately separate from performance measurement.  It
reuses :class:`LinuxNetemTopology`, applies every segment with a deterministic
seed, records the exact qdisc attestation and an active ping probe, and proves
that all owned namespaces and veth devices were removed afterwards.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import re
import subprocess
import time
from typing import Iterable

import yaml

from sacf_rl.experiments.matrix_artifacts import (
    atomic_write_json,
    atomic_write_text,
    utc_now,
)
from sacf_rl.experiments.netem import LinuxNetemTopology
from sacf_rl.rl.network import NetworkProfile, load_network_profiles


REQUIRED_PROFILES = (
    "stable_good",
    "stable_weak",
    "bandwidth_drop",
    "rtt_spike",
    "burst_loss",
    "recovery",
    "mixed_mobile",
)


def _segment_seed(base_seed: int, profile: str, segment: int) -> int:
    digest = hashlib.sha256(
        f"sacf-netem-profile-validation-v1:{base_seed}:{profile}:{segment}".encode()
    ).digest()
    return int.from_bytes(digest[:8], "big") % 2_147_483_647 + 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _ping_summary(raw: str) -> dict[str, object]:
    loss = re.search(r"(\d+(?:\.\d+)?)% packet loss", raw)
    rtt = re.search(
        r"(?:rtt|round-trip) min/avg/max/(?:mdev|stddev) = "
        r"([\d.]+)/([\d.]+)/([\d.]+)/([\d.]+) ms",
        raw,
    )
    return {
        "packet_loss_percent": None if loss is None else float(loss.group(1)),
        "rtt_min_ms": None if rtt is None else float(rtt.group(1)),
        "rtt_avg_ms": None if rtt is None else float(rtt.group(2)),
        "rtt_max_ms": None if rtt is None else float(rtt.group(3)),
        "rtt_variation_ms": None if rtt is None else float(rtt.group(4)),
    }


def _qdisc_snapshot(topology: LinuxNetemTopology) -> str:
    outputs: list[str] = []
    for interface in (f"{topology.prefix}rc", f"{topology.prefix}rs"):
        result = topology.execute(
            topology.router,
            (topology.tc_binary, "-s", "qdisc", "show", "dev", interface),
            check=False,
            timeout=30,
        )
        outputs.append(
            f"$ {topology.tc_binary} -s qdisc show dev {interface}\n"
            f"returncode={result.returncode}\n{result.stdout}{result.stderr}"
        )
    return "\n".join(outputs)


def _profile_document(profile: NetworkProfile) -> dict[str, object]:
    return {
        "schema_version": 1,
        "profile": profile.name,
        "segments": [
            {
                "index": index,
                "start_s": segment.start_s,
                "end_s": segment.end_s,
                "duration_s": segment.end_s - segment.start_s,
                **asdict(segment.conditions),
            }
            for index, segment in enumerate(profile.segments)
        ],
    }


def _validate_profile(
    profile: NetworkProfile,
    *,
    output: Path,
    base_seed: int,
    hold_full_duration: bool,
    probe_count: int,
    prefix: str,
) -> dict[str, object]:
    profile_output = output / profile.name
    profile_output.mkdir(parents=True, exist_ok=False)
    atomic_write_text(
        profile_output / "requested_profile.yaml",
        yaml.safe_dump(_profile_document(profile), sort_keys=False),
    )

    topology = LinuxNetemTopology(prefix=prefix, apply=True)
    segment_records: list[dict[str, object]] = []
    qdisc_during: list[str] = []
    cleanup: dict[str, object] = {}
    error: str | None = None
    started = time.monotonic()
    try:
        topology.__enter__()
        atomic_write_text(profile_output / "qdisc_before.txt", _qdisc_snapshot(topology))
        for index, segment in enumerate(profile.segments):
            seed = _segment_seed(base_seed, profile.name, index)
            applied_at = time.monotonic()
            topology.apply_conditions(segment.conditions, random_seed=seed)
            attestation = topology.condition_attestation()
            ping = topology.execute(
                topology.client,
                (
                    "ping",
                    "-c",
                    str(probe_count),
                    "-i",
                    "0.1",
                    topology.server_ip,
                ),
                check=False,
                timeout=max(30.0, probe_count * 2.0),
            )
            ping_raw = ping.stdout + ping.stderr
            if ping.returncode != 0:
                raise RuntimeError(
                    f"profile {profile.name} segment {index} ping probe failed: {ping_raw.strip()}"
                )
            commands = [
                list(command)
                for command in topology.condition_commands(
                    segment.conditions,
                    random_seed=seed,
                )
            ]
            record = {
                "profile": profile.name,
                "segment": index,
                "started_utc": utc_now(),
                "elapsed_s": applied_at - started,
                "configured_start_s": segment.start_s,
                "configured_end_s": segment.end_s,
                "configured_duration_s": segment.end_s - segment.start_s,
                "netem_seed": seed,
                "conditions": asdict(segment.conditions),
                "commands": commands,
                "condition_attestation": attestation,
                "ping_returncode": ping.returncode,
                "ping": ping_raw,
                "ping_summary": _ping_summary(ping_raw),
            }
            segment_records.append(record)
            qdisc_during.append(
                f"profile={profile.name} segment={index} seed={seed}\n"
                f"{attestation['qdisc']}"
            )
            atomic_write_json(profile_output / f"segment-{index:02d}.json", record)
            if hold_full_duration:
                target = applied_at + (segment.end_s - segment.start_s)
                remaining = target - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
    except Exception as exc:  # preserve a complete validation envelope before returning failure
        error = f"{type(exc).__name__}: {exc}"
    finally:
        topology.cleanup()
        cleanup = topology.cleanup_evidence

    if not (profile_output / "qdisc_before.txt").is_file():
        atomic_write_text(profile_output / "qdisc_before.txt", "unavailable: setup failed\n")
    atomic_write_text(profile_output / "qdisc_during.txt", "\n\n".join(qdisc_during))
    after = subprocess.run(
        ["ip", "netns", "list"],
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    atomic_write_text(
        profile_output / "qdisc_after.txt",
        "topology namespaces are deleted; root namespace inventory follows\n"
        + after.stdout
        + after.stderr,
    )
    atomic_write_text(
        profile_output / "probe.jsonl",
        "".join(
            json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
            for record in segment_records
        ),
    )
    atomic_write_text(
        profile_output / "cleanup.txt",
        json.dumps(cleanup, indent=2, sort_keys=True) + "\n",
    )
    if cleanup.get("verified") is not True and error is None:
        error = f"profile {profile.name} topology cleanup was not verified"
    if len(segment_records) != len(profile.segments) and error is None:
        error = f"profile {profile.name} did not validate every segment"

    files = {
        path.relative_to(profile_output).as_posix(): {
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
        for path in sorted(profile_output.iterdir())
        if path.is_file() and path.name != "manifest.json"
    }
    result = {
        "schema_version": 1,
        "profile": profile.name,
        "status": "PASS" if error is None else "FAIL",
        "error": error,
        "segments_expected": len(profile.segments),
        "segments_validated": len(segment_records),
        "hold_full_duration": hold_full_duration,
        "elapsed_s": time.monotonic() - started,
        "cleanup_verified": cleanup.get("verified") is True,
        "files": files,
    }
    atomic_write_json(profile_output / "manifest.json", result)
    return result


def _parse_profiles(values: Iterable[str] | None) -> tuple[str, ...]:
    selected = REQUIRED_PROFILES if values is None else tuple(values)
    if len(selected) != len(set(selected)):
        raise ValueError("profile selection contains duplicates")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate real seeded tc/netem profiles without measuring transfer performance"
    )
    parser.add_argument(
        "--profiles-config",
        type=Path,
        default=Path("sacf_rl/configs/network_profiles.yaml"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profiles", nargs="+")
    parser.add_argument("--seed", type=int, default=20260729)
    parser.add_argument("--probe-count", type=int, default=20)
    parser.add_argument(
        "--hold-full-duration",
        action="store_true",
        help="honour each configured segment duration before advancing",
    )
    args = parser.parse_args()
    if args.seed < 0 or not 1 <= args.probe_count <= 1000:
        parser.error("seed must be non-negative and probe-count must be in 1..1000")
    if platform.system() != "Linux" or "microsoft" not in platform.release().lower():
        parser.error("this validator must run inside WSL2 Linux")

    profiles = load_network_profiles(args.profiles_config)
    selected = _parse_profiles(args.profiles)
    missing = set(selected) - profiles.keys()
    if missing:
        parser.error(f"unknown profiles: {sorted(missing)}")
    args.output.mkdir(parents=True, exist_ok=False)
    summary: list[dict[str, object]] = []
    for index, name in enumerate(selected):
        summary.append(
            _validate_profile(
                profiles[name],
                output=args.output,
                base_seed=args.seed,
                hold_full_duration=bool(args.hold_full_duration),
                probe_count=args.probe_count,
                prefix=f"nv{index:02d}",
            )
        )
    atomic_write_json(
        args.output / "summary.json",
        {
            "schema_version": 1,
            "created_utc": utc_now(),
            "measurement_class": "capability_validation_only",
            "performance_results_created": False,
            "platform_class": "WSL2",
            "network_execution": "linux_netns_veth_tc_netem",
            "seed": args.seed,
            "profiles": summary,
        },
    )
    print(json.dumps({"output": str(args.output.resolve()), "profiles": summary}, indent=2))
    return 0 if all(record["status"] == "PASS" for record in summary) else 1


if __name__ == "__main__":
    raise SystemExit(main())
