#!/usr/bin/env python3
"""Build one validated offline-RL dataset from immutable matrix attempts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Iterable, Mapping

from sacf_rl.common.hashing import sha256_file
from sacf_rl.experiments.matrix_plan import domain_hash
from sacf_rl.online.buffer import RLTransition


def _json(path: Path) -> dict[str, object]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise RuntimeError(f"JSON root is not an object: {path}")
    return raw


def _valid_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _verify_file(root: Path, relative: str, entry: Mapping[str, object]) -> Path:
    path = (root / relative).resolve()
    try:
        path.relative_to(root.resolve())
    except ValueError as exc:
        raise RuntimeError(f"manifest path escapes the run root: {relative}") from exc
    if not path.is_file():
        raise RuntimeError(f"manifest file is missing: {relative}")
    expected = entry.get("sha256")
    if not _valid_sha256(expected) or sha256_file(path) != expected:
        raise RuntimeError(f"manifest hash mismatch: {relative}")
    if entry.get("bytes") != path.stat().st_size:
        raise RuntimeError(f"manifest size mismatch: {relative}")
    return path


def _effective_attempt(entries: object) -> dict[str, object] | None:
    if not isinstance(entries, list):
        raise RuntimeError("run manifest attempt history is not a list")
    candidates = [dict(entry) for entry in entries if isinstance(entry, dict)]
    completed = [
        entry
        for entry in candidates
        if entry.get("status") == "ok" and entry.get("completed") is True
    ]
    return min(completed, key=lambda row: int(row["attempt_number"])) if completed else None


def _atomic_lines(path: Path, lines: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            for line in lines:
                stream.write(line)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def export_dataset(
    run_root: Path,
    output: Path,
    *,
    methods: set[str] | None = None,
) -> dict[str, object]:
    root = run_root.resolve()
    manifest_path = root / "manifest.json"
    manifest = _json(manifest_path)
    if manifest.get("execution_scope") != "linux_three_namespace_netem":
        raise RuntimeError("training transitions must come from the real three-namespace runner")
    if manifest.get("network_execution") != "linux_netns_veth_tc_netem":
        raise RuntimeError("run manifest network execution is not controlled netem")
    attempts = manifest.get("attempts")
    if not isinstance(attempts, dict) or not attempts:
        raise RuntimeError("run manifest lacks published immutable attempt history")

    serialized: list[tuple[int, int, str]] = []
    selected_attempts: list[dict[str, object]] = []
    identities: set[tuple[str, int]] = set()
    schema_bindings: set[tuple[str, str, str, str]] = set()
    selected_methods: set[str] = set()
    selected_profiles: set[str] = set()
    for task_key, entries in attempts.items():
        attempt_index = _effective_attempt(entries)
        if attempt_index is None:
            continue
        attempt_path = (root / str(attempt_index["attempt_path"])).resolve()
        try:
            attempt_path.relative_to(root)
        except ValueError as exc:
            raise RuntimeError("attempt path escapes the run root") from exc
        attempt_manifest_path = (root / str(attempt_index["attempt_manifest_path"])).resolve()
        try:
            attempt_manifest_path.relative_to(root)
        except ValueError as exc:
            raise RuntimeError("attempt manifest path escapes the run root") from exc
        if (
            not attempt_manifest_path.is_file()
            or sha256_file(attempt_manifest_path) != attempt_index.get("attempt_manifest_sha256")
        ):
            raise RuntimeError(f"attempt manifest hash mismatch: {attempt_manifest_path}")
        attempt_manifest = _json(attempt_manifest_path)
        files = attempt_manifest.get("files")
        if not isinstance(files, dict) or not isinstance(files.get("attempt.json"), dict):
            raise RuntimeError(f"attempt manifest has no bound attempt.json: {attempt_manifest_path}")
        bound_attempt_path = _verify_file(
            attempt_manifest_path.parent,
            "attempt.json",
            dict(files["attempt.json"]),
        )
        if bound_attempt_path != attempt_path:
            raise RuntimeError("run and attempt manifests refer to different attempt records")
        attempt = _json(attempt_path)
        claimed_record_hash = attempt.get("record_hash")
        attempt_payload = dict(attempt)
        attempt_payload.pop("record_hash", None)
        if (
            claimed_record_hash != attempt_index.get("record_hash")
            or claimed_record_hash != domain_hash("sacf-linux-netem-attempt-v1", attempt_payload)
        ):
            raise RuntimeError(f"attempt record hash mismatch: {attempt_path}")
        task = attempt.get("task")
        transfer = attempt.get("transfer")
        if not isinstance(task, dict) or not isinstance(transfer, dict):
            raise RuntimeError(f"attempt lacks task/transfer objects: {attempt_path}")
        if str(task.get("task_key")) != task_key:
            raise RuntimeError(f"attempt task key mismatch: {attempt_path}")
        if task.get("domain_label") != "in_domain":
            raise RuntimeError("offline training export refuses non-training domain attempts")
        method = str(task.get("method"))
        if methods is not None and method not in methods:
            continue
        source_hash = transfer.get("source_sha256")
        destination_hash = transfer.get("destination_sha256")
        if (
            transfer.get("status") != "ok"
            or transfer.get("completed") is not True
            or transfer.get("hash_match") is not True
            or not _valid_sha256(source_hash)
            or destination_hash != source_hash
            or transfer.get("execution_scope") != "linux_three_namespace_netem"
            or transfer.get("network_execution") != "linux_netns_veth_tc_netem"
            or transfer.get("measurement_class") != "controlled_emulation"
            or transfer.get("result_class")
            not in {
                "wsl2_netns_netem_real_protocol",
                "native_linux_netns_netem_real_protocol",
            }
            or transfer.get("key_mode") != "secure_random"
            or transfer.get("predictable_test_key") is not False
            or transfer.get("security_claim_eligible") is not True
            or transfer.get("security_evidence_complete") is not True
            or transfer.get("security_violations") != 0
            or transfer.get("illegal_actions") != 0
            or transfer.get("hash_failures") != 0
            or transfer.get("authentication_failures") != 0
        ):
            raise RuntimeError(f"selected training attempt is not a clean completed transfer: {attempt_path}")

        attempt_dir = attempt_path.parent
        if not isinstance(files, dict) or not isinstance(files.get("transitions.jsonl"), dict):
            raise RuntimeError(f"attempt has no bound transitions.jsonl: {attempt_manifest_path}")
        transitions_path = _verify_file(
            attempt_dir,
            "transitions.jsonl",
            dict(files["transitions.jsonl"]),
        )
        transition_count = 0
        for line_number, line in enumerate(
            transitions_path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            try:
                raw = json.loads(line)
                if not isinstance(raw, dict):
                    raise ValueError("transition is not an object")
                transition = RLTransition.from_dict(raw)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"invalid transition {transitions_path}:{line_number}"
                ) from exc
            if (
                transition.scenario_id != str(task.get("scenario_id"))
                or transition.network_profile != str(task.get("network_profile"))
                or transition.seed != int(task.get("comparison_seed"))
            ):
                raise RuntimeError(f"transition/task identity mismatch: {transitions_path}:{line_number}")
            identity = (transition.episode_id, transition.transition_id)
            if identity in identities:
                raise RuntimeError(f"duplicate transition identity: {identity}")
            identities.add(identity)
            schema_bindings.add(
                (
                    transition.action_schema_hash,
                    transition.state_schema_hash,
                    transition.state_stats_hash,
                    transition.reward_schema_hash,
                )
            )
            canonical = json.dumps(
                transition.to_dict(), sort_keys=True, separators=(",", ":")
            ) + "\n"
            serialized.append(
                (int(task.get("global_index")), transition.transition_id, canonical)
            )
            transition_count += 1
        if transition_count == 0:
            raise RuntimeError(f"selected attempt contains no transitions: {transitions_path}")
        selected_methods.add(method)
        selected_profiles.add(str(task.get("network_profile")))
        selected_attempts.append(
            {
                "task_key": task_key,
                "attempt_number": int(attempt_index["attempt_number"]),
                "attempt_manifest_sha256": attempt_index["attempt_manifest_sha256"],
                "method": method,
                "network_profile": task.get("network_profile"),
                "transition_count": transition_count,
            }
        )

    if len(serialized) < 2:
        raise RuntimeError("offline training export requires at least two validated transitions")
    if len(schema_bindings) != 1:
        raise RuntimeError("selected transitions do not share one frozen schema/statistics binding")
    serialized.sort(key=lambda row: (row[0], row[1]))
    _atomic_lines(output, (row[2] for row in serialized))
    dataset_hash = sha256_file(output)
    run_manifest_hash = sha256_file(manifest_path)
    binding = next(iter(schema_bindings))
    result: dict[str, object] = {
        "schema_version": 1,
        "source_run_root": str(root),
        "source_run_manifest_sha256": run_manifest_hash,
        "output": str(output.resolve()),
        "dataset_sha256": dataset_hash,
        "record_count": len(serialized),
        "attempt_count": len(selected_attempts),
        "methods": sorted(selected_methods),
        "network_profiles": sorted(selected_profiles),
        "action_schema_hash": binding[0],
        "state_schema_hash": binding[1],
        "state_stats_hash": binding[2],
        "reward_schema_hash": binding[3],
        "attempts": selected_attempts,
    }
    result["manifest_hash"] = domain_hash("sacf-offline-transition-export-v1", result)
    manifest_output = output.with_suffix(output.suffix + ".manifest.json")
    _atomic_lines(
        manifest_output,
        (json.dumps(result, indent=2, sort_keys=True) + "\n",),
    )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Export schema-consistent reward-bearing transitions from effective real attempts"
    )
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+")
    args = parser.parse_args()
    result = export_dataset(
        args.run_root,
        args.output,
        methods=None if args.methods is None else set(args.methods),
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
