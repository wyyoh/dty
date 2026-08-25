"""Canonical formal-lineage fixtures for registry boundary tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

from sacf_rl.common.hashing import sha256_file
from sacf_rl.experiments.matrix_artifacts import atomic_write_json
from sacf_rl.experiments.matrix_plan import domain_hash
from sacf_rl.online.buffer import RLTransition
from sacf_rl.online.trajectory_lineage import (
    FORMAL_EXPORT_HASH_DOMAIN,
    FORMAL_EXPORT_MODE,
    FORMAL_EXPORT_SCHEMA_VERSION,
    FORMAL_METHODS,
    FORMAL_TASK_SET_HASH_DOMAIN,
    SCHEMA_BINDING_FIELDS,
    SOURCE_ARTIFACTS,
    formal_export_manifest_hash,
    trajectory_dataset_hash,
    validate_formal_export_manifest,
    validate_formal_export_source,
)


def formal_manifest_for_records(records: Sequence[RLTransition]) -> dict[str, object]:
    """Build a structurally complete manifest around in-memory test records."""

    dimensions = [
        (method, transport)
        for method in FORMAL_METHODS
        for transport in ("quic", "tls")
    ]
    if len(records) < len(dimensions):
        raise ValueError("formal lineage fixture needs at least six records")
    task_keys = [
        domain_hash(
            "test-formal-task-v1",
            {"method": method, "transport": transport},
        )
        for method, transport in dimensions
    ]
    counts = [len(records) // len(dimensions)] * len(dimensions)
    for index in range(len(records) % len(dimensions)):
        counts[index] += 1
    attempts = []
    for index, ((method, transport), task_key, count) in enumerate(
        zip(dimensions, task_keys, counts, strict=True)
    ):
        attempts.append({
            "task_key": task_key,
            "global_index": index,
            "attempt_number": 0,
            "attempt_manifest_sha256": domain_hash(
                "test-attempt-manifest-v1",
                {"method": method, "transport": transport},
            ),
            "transitions_sha256": domain_hash(
                "test-transition-file-v1",
                {"method": method, "transport": transport},
            ),
            "method": method,
            "transport": transport,
            "network_profile": "bandwidth_drop",
            "file_size_mib": 48,
            "data_type": "incompressible",
            "repetition": 0,
            "comparison_seed": 20260729 + index,
            "episode_id": f"fixture-{method}-{transport}",
            "transition_count": count,
            "netem_segment_indices_expected": [0, 1],
            "netem_segment_indices_applied": [0, 1],
            "netem_segment_indices_observed": [0, 1],
            "profile_exposure_complete": True,
        })
    first = records[0]
    bindings = {name: getattr(first, name) for name in SCHEMA_BINDING_FIELDS}
    expected_keys = sorted(task_keys)
    manifest: dict[str, object] = {
        "schema_version": FORMAL_EXPORT_SCHEMA_VERSION,
        "export_mode": FORMAL_EXPORT_MODE,
        "formal_export": True,
        "manifest_hash_domain": FORMAL_EXPORT_HASH_DOMAIN,
        "source_run_root": "/test/formal-source",
        "source_run_manifest_sha256": "1" * 64,
        "source_artifacts": {
            name: {"bytes": 1, "sha256": domain_hash("test-source-v1", name)}
            for name in SOURCE_ARTIFACTS
        },
        "plan_hash": "2" * 64,
        "config_hash": "3" * 64,
        "dataset_sha256": trajectory_dataset_hash(records),
        "record_count": len(records),
        "attempt_count": len(attempts),
        "expected_task_count": len(expected_keys),
        "expected_task_keys": expected_keys,
        "expected_task_keys_hash": domain_hash(FORMAL_TASK_SET_HASH_DOMAIN, expected_keys),
        "methods": list(FORMAL_METHODS),
        "network_profiles": ["bandwidth_drop"],
        "transports": ["quic", "tls"],
        "file_sizes_mib": [48],
        "data_types": ["incompressible"],
        "repetitions": [0],
        "bindings": bindings,
        "dynamic_exposure_contract": None,
        "dynamic_exposure_contract_hash": None,
        "dynamic_exposure_task_count": 0,
        "attempts": attempts,
        "skipped_count": 0,
    }
    manifest["manifest_hash"] = formal_export_manifest_hash(manifest)
    return validate_formal_export_manifest(manifest, records=records)


def registered_formal_manifest_for_records(
    records: Sequence[RLTransition],
    source_root: Path,
) -> dict[str, object]:
    """Materialize the complete source tree required by the formal boundary."""

    manifest = formal_manifest_for_records(records)
    root = source_root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    histories: dict[str, list[dict[str, object]]] = {}
    offset = 0
    attempts = manifest["attempts"]
    if not isinstance(attempts, list):
        raise ValueError("formal fixture attempts are malformed")
    for attempt in attempts:
        if not isinstance(attempt, dict):
            raise ValueError("formal fixture attempt is malformed")
        count = int(attempt["transition_count"])
        attempt_records = records[offset : offset + count]
        offset += count
        attempt_dir = root / "attempts" / str(attempt["task_key"]) / "attempt-0000"
        attempt_dir.mkdir(parents=True)
        transitions_path = attempt_dir / "transitions.jsonl"
        transitions_path.write_text(
            "".join(
                json.dumps(
                    record.to_dict(),
                    ensure_ascii=False,
                    allow_nan=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
                for record in attempt_records
            ),
            encoding="utf-8",
        )
        attempt["transitions_sha256"] = sha256_file(transitions_path)
        attempt_manifest_path = attempt_dir / "attempt_manifest.json"
        atomic_write_json(
            attempt_manifest_path,
            {
                "schema_version": 1,
                "files": {
                    "transitions.jsonl": {
                        "bytes": transitions_path.stat().st_size,
                        "sha256": attempt["transitions_sha256"],
                    }
                },
            },
        )
        attempt["attempt_manifest_sha256"] = sha256_file(attempt_manifest_path)
        histories[str(attempt["task_key"])] = [
            {
                "task_key": attempt["task_key"],
                "attempt_number": attempt["attempt_number"],
                "status": "ok",
                "completed": True,
                "attempt_manifest_path": attempt_manifest_path.relative_to(root).as_posix(),
                "attempt_manifest_sha256": attempt["attempt_manifest_sha256"],
            }
        ]
    if offset != len(records):
        raise ValueError("formal fixture transition partition is inconsistent")

    source_payloads: dict[str, object] = {
        "full_matrix_plan.json": {
            "plan_hash": manifest["plan_hash"],
            "task_keys": manifest["expected_task_keys"],
        },
        "selection_scope.json": {
            "selected_task_count": manifest["expected_task_count"],
            "selected_task_keys": manifest["expected_task_keys"],
        },
        "resolved_config.json": {
            "config_hash": manifest["config_hash"],
            "execution_scope": "linux_three_namespace_netem",
        },
        "skipped.json": [],
    }
    source_artifacts: dict[str, dict[str, object]] = {}
    for name, payload in source_payloads.items():
        path = root / name
        atomic_write_json(path, payload)
        source_artifacts[name] = {
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
    atomic_write_json(
        root / "manifest.json",
        {
            "schema_version": 1,
            "files": source_artifacts,
            "attempts": histories,
        },
    )
    manifest["source_run_root"] = str(root)
    manifest["source_run_manifest_sha256"] = sha256_file(root / "manifest.json")
    manifest["source_artifacts"] = source_artifacts
    manifest["manifest_hash"] = formal_export_manifest_hash(manifest)
    validated = validate_formal_export_manifest(manifest, records=records)
    validate_formal_export_source(validated)
    return validated
