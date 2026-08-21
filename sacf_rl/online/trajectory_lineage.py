"""Canonical lineage validation for formal offline-RL trajectory exports."""

from __future__ import annotations

import hashlib
from itertools import product
import json
from pathlib import Path
from typing import Mapping, Sequence

from sacf_rl.common.hashing import sha256_file
from sacf_rl.experiments.matrix_plan import domain_hash
from sacf_rl.online.buffer import RLTransition
from sacf_rl.online.evidence import is_sha256, strict_json_object


FORMAL_EXPORT_SCHEMA_VERSION = 2
FORMAL_EXPORT_MODE = "formal_complete_matrix"
FORMAL_EXPORT_HASH_DOMAIN = "sacf-offline-transition-export-v2"
FORMAL_TASK_SET_HASH_DOMAIN = "sacf-offline-transition-task-set-v1"
FORMAL_DYNAMIC_CONTRACT_HASH_DOMAIN = "sacf-offline-dynamic-exposure-contract-v1"
FORMAL_TRAJECTORY_MANIFEST_FILENAME = "trajectory_manifest.json"
FORMAL_METHODS = ("BC", "OfflinePPO", "Shadow")
SCHEMA_BINDING_FIELDS = (
    "action_schema_hash",
    "state_schema_hash",
    "state_stats_hash",
    "reward_schema_hash",
)
SOURCE_ARTIFACTS = (
    "full_matrix_plan.json",
    "selection_scope.json",
    "resolved_config.json",
    "skipped.json",
)


def trajectory_dataset_hash(records: Sequence[RLTransition]) -> str:
    """Hash transitions with the exact canonical JSONL encoding used by export."""

    digest = hashlib.sha256()
    for record in records:
        digest.update(
            json.dumps(
                record.to_dict(),
                ensure_ascii=False,
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


def formal_export_manifest_hash(manifest: Mapping[str, object]) -> str:
    payload = dict(manifest)
    payload.pop("manifest_hash", None)
    return domain_hash(FORMAL_EXPORT_HASH_DOMAIN, payload)


def normalize_dynamic_exposure_contract(raw: object) -> dict[str, object] | None:
    """Normalize the optional resolved-config contract without accepting aliases."""

    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError("dynamic exposure contract must be a mapping")
    required = {
        "profiles",
        "transports",
        "file_sizes_mib",
        "data_types",
        "methods",
        "require_profile_exposure_complete",
        "require_exact_segment_sets",
    }
    if set(raw) != required:
        raise ValueError("dynamic exposure contract fields are not canonical")

    def labels(name: str) -> list[str]:
        value = raw[name]
        if not isinstance(value, list) or not value or any(
            not isinstance(item, str) or not item.strip() for item in value
        ):
            raise ValueError(f"dynamic exposure contract {name} must be non-empty strings")
        normalized = sorted(item.strip() for item in value)
        if len(normalized) != len(set(normalized)):
            raise ValueError(f"dynamic exposure contract {name} contains duplicates")
        return normalized

    sizes_raw = raw["file_sizes_mib"]
    if not isinstance(sizes_raw, list) or not sizes_raw or any(
        type(item) is not int or item <= 0 for item in sizes_raw
    ):
        raise ValueError("dynamic exposure contract file_sizes_mib must be positive integers")
    sizes = sorted(sizes_raw)
    if len(sizes) != len(set(sizes)):
        raise ValueError("dynamic exposure contract file_sizes_mib contains duplicates")
    complete = raw["require_profile_exposure_complete"]
    exact = raw["require_exact_segment_sets"]
    if type(complete) is not bool or type(exact) is not bool:
        raise ValueError("dynamic exposure contract requirements must be booleans")
    contract: dict[str, object] = {
        "profiles": labels("profiles"),
        "transports": labels("transports"),
        "file_sizes_mib": sizes,
        "data_types": labels("data_types"),
        "methods": labels("methods"),
        "require_profile_exposure_complete": complete,
        "require_exact_segment_sets": exact,
    }
    if set(contract["methods"]) != set(FORMAL_METHODS):  # type: ignore[arg-type]
        raise ValueError("dynamic exposure contract methods must be BC, OfflinePPO, and Shadow")
    if not set(contract["transports"]).issubset({"tls", "quic"}):  # type: ignore[arg-type]
        raise ValueError("dynamic exposure contract transports must be tls or quic")
    return contract


def _validate_source_artifacts(value: object) -> None:
    if not isinstance(value, Mapping) or set(value) != set(SOURCE_ARTIFACTS):
        raise ValueError("formal trajectory manifest source artifacts are incomplete")
    for name in SOURCE_ARTIFACTS:
        entry = value[name]
        if (
            not isinstance(entry, Mapping)
            or set(entry) != {"bytes", "sha256"}
            or type(entry["bytes"]) is not int
            or entry["bytes"] < 0
            or not is_sha256(entry["sha256"])
        ):
            raise ValueError(f"formal source artifact binding is invalid: {name}")


def validate_formal_export_manifest(
    manifest: Mapping[str, object],
    *,
    dataset_path: str | Path | None = None,
    records: Sequence[RLTransition] | None = None,
) -> dict[str, object]:
    """Validate one canonical complete-matrix export and optional dataset bytes."""

    required = {
        "schema_version",
        "export_mode",
        "formal_export",
        "manifest_hash_domain",
        "source_run_root",
        "source_run_manifest_sha256",
        "source_artifacts",
        "plan_hash",
        "config_hash",
        "dataset_sha256",
        "record_count",
        "attempt_count",
        "expected_task_count",
        "expected_task_keys",
        "expected_task_keys_hash",
        "methods",
        "network_profiles",
        "transports",
        "file_sizes_mib",
        "data_types",
        "repetitions",
        "bindings",
        "dynamic_exposure_contract",
        "dynamic_exposure_contract_hash",
        "dynamic_exposure_task_count",
        "attempts",
        "skipped_count",
        "manifest_hash",
    }
    if set(manifest) != required:
        raise ValueError("formal trajectory manifest fields are not canonical")
    if (
        manifest.get("schema_version") != FORMAL_EXPORT_SCHEMA_VERSION
        or manifest.get("export_mode") != FORMAL_EXPORT_MODE
        or manifest.get("formal_export") is not True
        or manifest.get("manifest_hash_domain") != FORMAL_EXPORT_HASH_DOMAIN
        or manifest.get("manifest_hash") != formal_export_manifest_hash(manifest)
    ):
        raise ValueError("formal trajectory manifest identity or hash is invalid")
    for name in (
        "source_run_manifest_sha256",
        "plan_hash",
        "config_hash",
        "dataset_sha256",
        "expected_task_keys_hash",
        "manifest_hash",
    ):
        if not is_sha256(manifest.get(name)):
            raise ValueError(f"formal trajectory manifest {name} is invalid")
    if not isinstance(manifest.get("source_run_root"), str) or not manifest["source_run_root"]:
        raise ValueError("formal trajectory manifest source_run_root is invalid")
    _validate_source_artifacts(manifest.get("source_artifacts"))
    if manifest.get("skipped_count") != 0:
        raise ValueError("formal trajectory export cannot contain skipped tasks")

    methods = manifest.get("methods")
    if methods != list(FORMAL_METHODS):
        raise ValueError("formal trajectory export methods must be BC, OfflinePPO, and Shadow")
    expected_keys = manifest.get("expected_task_keys")
    attempts = manifest.get("attempts")
    counts = (
        manifest.get("record_count"),
        manifest.get("attempt_count"),
        manifest.get("expected_task_count"),
        manifest.get("dynamic_exposure_task_count"),
    )
    if any(type(value) is not int or value < 0 for value in counts):
        raise ValueError("formal trajectory manifest counts are invalid")
    if (
        not isinstance(expected_keys, list)
        or not expected_keys
        or any(not is_sha256(value) for value in expected_keys)
        or expected_keys != sorted(expected_keys)
        or len(expected_keys) != len(set(expected_keys))
        or manifest.get("expected_task_keys_hash")
        != domain_hash(FORMAL_TASK_SET_HASH_DOMAIN, expected_keys)
        or manifest.get("expected_task_count") != len(expected_keys)
    ):
        raise ValueError("formal trajectory manifest expected task set is invalid")
    if not isinstance(attempts, list) or manifest.get("attempt_count") != len(attempts):
        raise ValueError("formal trajectory manifest attempt list is invalid")
    if manifest.get("attempt_count") != manifest.get("expected_task_count"):
        raise ValueError("formal trajectory export does not cover every expected task")

    binding = manifest.get("bindings")
    if not isinstance(binding, Mapping) or set(binding) != set(SCHEMA_BINDING_FIELDS):
        raise ValueError("formal trajectory manifest schema bindings are invalid")
    if any(not is_sha256(binding[name]) for name in SCHEMA_BINDING_FIELDS):
        raise ValueError("formal trajectory manifest schema binding hash is invalid")

    transition_total = 0
    attempt_keys: list[str] = []
    attempt_methods: set[str] = set()
    for attempt in attempts:
        required_attempt = {
            "task_key",
            "global_index",
            "attempt_number",
            "attempt_manifest_sha256",
            "transitions_sha256",
            "method",
            "transport",
            "network_profile",
            "file_size_mib",
            "data_type",
            "repetition",
            "comparison_seed",
            "episode_id",
            "transition_count",
            "netem_segment_indices_expected",
            "netem_segment_indices_applied",
            "netem_segment_indices_observed",
            "profile_exposure_complete",
        }
        if not isinstance(attempt, Mapping) or set(attempt) != required_attempt:
            raise ValueError("formal trajectory attempt entry is not canonical")
        if any(
            not is_sha256(attempt.get(name))
            for name in ("task_key", "attempt_manifest_sha256", "transitions_sha256")
        ):
            raise ValueError("formal trajectory attempt hash is invalid")
        if any(
            type(attempt.get(name)) is not int or int(attempt[name]) < 0
            for name in (
                "global_index",
                "attempt_number",
                "repetition",
                "comparison_seed",
                "transition_count",
            )
        ):
            raise ValueError("formal trajectory attempt counter is invalid")
        if attempt["transition_count"] < 1:
            raise ValueError("formal trajectory attempt contains no transitions")
        for name in (
            "method",
            "transport",
            "network_profile",
            "data_type",
            "episode_id",
        ):
            if not isinstance(attempt.get(name), str) or not attempt[name]:
                raise ValueError("formal trajectory attempt label is invalid")
        if type(attempt.get("file_size_mib")) is not int or attempt["file_size_mib"] <= 0:
            raise ValueError("formal trajectory attempt file size is invalid")
        for name in (
            "netem_segment_indices_expected",
            "netem_segment_indices_applied",
            "netem_segment_indices_observed",
        ):
            value = attempt.get(name)
            if not isinstance(value, list) or any(type(item) is not int or item < 0 for item in value):
                raise ValueError("formal trajectory attempt segment set is invalid")
        if type(attempt.get("profile_exposure_complete")) is not bool:
            raise ValueError("formal trajectory attempt exposure flag is invalid")
        transition_total += int(attempt["transition_count"])
        attempt_keys.append(str(attempt["task_key"]))
        attempt_methods.add(str(attempt["method"]))
    if sorted(attempt_keys) != expected_keys or len(set(attempt_keys)) != len(attempt_keys):
        raise ValueError("formal trajectory attempts differ from the expected task set")
    if attempt_methods != set(FORMAL_METHODS):
        raise ValueError("formal trajectory attempts omit a required behavior method")
    if transition_total != manifest.get("record_count") or transition_total < 2:
        raise ValueError("formal trajectory transition count is inconsistent")

    for name in (
        "network_profiles",
        "transports",
        "file_sizes_mib",
        "data_types",
        "repetitions",
    ):
        value = manifest.get(name)
        if (
            not isinstance(value, list)
            or not value
            or value != sorted(value)
            or len(value) != len(set(value))
        ):
            raise ValueError(f"formal trajectory manifest {name} is invalid")
    if any(
        not isinstance(value, str) or not value
        for name in ("network_profiles", "transports", "data_types")
        for value in manifest[name]  # type: ignore[index]
    ):
        raise ValueError("formal trajectory manifest dimensions contain invalid labels")
    if set(manifest["transports"]) != {"tls", "quic"}:  # type: ignore[arg-type]
        raise ValueError("formal complete matrix must cover both TLS and QUIC")
    if any(type(value) is not int or value <= 0 for value in manifest["file_sizes_mib"]):  # type: ignore[union-attr]
        raise ValueError("formal trajectory file sizes are invalid")
    if any(type(value) is not int or value < 0 for value in manifest["repetitions"]):  # type: ignore[union-attr]
        raise ValueError("formal trajectory repetitions are invalid")
    expected_combinations = set(product(
        manifest["network_profiles"],
        manifest["transports"],
        manifest["file_sizes_mib"],
        manifest["data_types"],
        manifest["repetitions"],
        manifest["methods"],
    ))
    actual_combinations = {
        (
            attempt["network_profile"],
            attempt["transport"],
            attempt["file_size_mib"],
            attempt["data_type"],
            attempt["repetition"],
            attempt["method"],
        )
        for attempt in attempts
    }
    if (
        expected_combinations != actual_combinations
        or len(actual_combinations) != len(attempts)
        or {attempt["global_index"] for attempt in attempts} != set(range(len(attempts)))
    ):
        raise ValueError("formal trajectory attempts are not an exact complete Cartesian matrix")

    contract = normalize_dynamic_exposure_contract(manifest.get("dynamic_exposure_contract"))
    contract_hash = manifest.get("dynamic_exposure_contract_hash")
    if contract is None:
        if contract_hash is not None or manifest.get("dynamic_exposure_task_count") != 0:
            raise ValueError("formal dynamic exposure null binding is inconsistent")
    elif (
        contract != manifest.get("dynamic_exposure_contract")
        or contract_hash != domain_hash(FORMAL_DYNAMIC_CONTRACT_HASH_DOMAIN, contract)
        or not is_sha256(contract_hash)
    ):
        raise ValueError("formal dynamic exposure contract binding is invalid")
    else:
        for manifest_name, contract_name in (
            ("network_profiles", "profiles"),
            ("transports", "transports"),
            ("file_sizes_mib", "file_sizes_mib"),
            ("data_types", "data_types"),
            ("methods", "methods"),
        ):
            if not set(contract[contract_name]).issubset(manifest[manifest_name]):  # type: ignore[arg-type]
                raise ValueError("formal dynamic exposure falls outside the matrix dimensions")
        expected_dynamic_count = (
            len(contract["profiles"])  # type: ignore[arg-type]
            * len(contract["transports"])  # type: ignore[arg-type]
            * len(contract["file_sizes_mib"])  # type: ignore[arg-type]
            * len(contract["data_types"])  # type: ignore[arg-type]
            * len(contract["methods"])  # type: ignore[arg-type]
            * len(manifest["repetitions"])  # type: ignore[arg-type]
        )
        if manifest.get("dynamic_exposure_task_count") != expected_dynamic_count:
            raise ValueError("formal dynamic exposure task coverage is incomplete")
        observed_dynamic_count = 0
        for attempt in attempts:
            if not isinstance(attempt, Mapping):
                raise ValueError("formal dynamic exposure attempt is malformed")
            matches_contract = bool(
                attempt.get("network_profile") in contract["profiles"]
                and attempt.get("transport") in contract["transports"]
                and attempt.get("file_size_mib") in contract["file_sizes_mib"]
                and attempt.get("data_type") in contract["data_types"]
                and attempt.get("method") in contract["methods"]
            )
            if not matches_contract:
                continue
            observed_dynamic_count += 1
            expected = attempt["netem_segment_indices_expected"]
            applied = attempt["netem_segment_indices_applied"]
            observed = attempt["netem_segment_indices_observed"]
            if contract["require_exact_segment_sets"] is True and not (
                expected == applied == observed and bool(expected)
            ):
                raise ValueError("formal attempt lacks exact dynamic segment exposure")
            if (
                contract["require_profile_exposure_complete"] is True
                and attempt.get("profile_exposure_complete") is not True
            ):
                raise ValueError("formal attempt profile exposure is incomplete")
        if observed_dynamic_count != expected_dynamic_count:
            raise ValueError("formal dynamic exposure attempt set is incomplete")

    normalized = dict(manifest)
    if dataset_path is not None:
        path = Path(dataset_path)
        if not path.is_file() or sha256_file(path) != manifest["dataset_sha256"]:
            raise ValueError("trajectory dataset does not match its formal manifest")
    if records is not None:
        if (
            len(records) != manifest["record_count"]
            or trajectory_dataset_hash(records) != manifest["dataset_sha256"]
        ):
            raise ValueError("loaded transitions do not match their formal manifest")
        record_bindings = {
            name: {getattr(record, name) for record in records}
            for name in SCHEMA_BINDING_FIELDS
        }
        if any(values != {binding[name]} for name, values in record_bindings.items()):
            raise ValueError("loaded transitions differ from formal schema bindings")
    return normalized


def load_formal_export_manifest(
    path: str | Path,
    *,
    dataset_path: str | Path | None = None,
    records: Sequence[RLTransition] | None = None,
    require_source: bool = False,
) -> dict[str, object]:
    source = Path(path)
    if source.is_symlink() or not source.is_file():
        raise ValueError("formal trajectory manifest is missing or unsafe")
    raw = strict_json_object(source.read_bytes(), artifact="formal trajectory manifest")
    manifest = validate_formal_export_manifest(
        raw,
        dataset_path=dataset_path,
        records=records,
    )
    if require_source:
        validate_formal_export_source(manifest)
    return manifest


def validate_formal_export_source(manifest: Mapping[str, object]) -> None:
    """Revalidate source-run bytes immediately before formal candidate training."""

    validated = validate_formal_export_manifest(manifest)
    root = Path(str(validated["source_run_root"])).resolve()
    run_manifest_path = root / "manifest.json"
    if (
        not run_manifest_path.is_file()
        or run_manifest_path.is_symlink()
        or sha256_file(run_manifest_path) != validated["source_run_manifest_sha256"]
    ):
        raise ValueError("formal trajectory source run manifest changed after export")
    run_manifest = strict_json_object(
        run_manifest_path.read_bytes(), artifact="formal source run manifest"
    )
    registered_files = run_manifest.get("files")
    source_artifacts = validated["source_artifacts"]
    if not isinstance(registered_files, Mapping) or not isinstance(source_artifacts, Mapping):
        raise ValueError("formal trajectory source run file index is malformed")
    for relative in SOURCE_ARTIFACTS:
        entry = source_artifacts[relative]
        if registered_files.get(relative) != entry:
            raise ValueError("formal trajectory source artifact registration changed")
        artifact = (root / relative).resolve()
        if (
            not artifact.is_relative_to(root)
            or not artifact.is_file()
            or artifact.is_symlink()
            or not isinstance(entry, Mapping)
            or artifact.stat().st_size != entry["bytes"]
            or sha256_file(artifact) != entry["sha256"]
        ):
            raise ValueError(f"formal trajectory source artifact changed: {relative}")
    attempts_index = run_manifest.get("attempts")
    if not isinstance(attempts_index, Mapping) or set(attempts_index) != set(
        validated["expected_task_keys"]  # type: ignore[arg-type]
    ):
        raise ValueError("formal trajectory source attempt coverage changed")
    for attempt in validated["attempts"]:  # type: ignore[union-attr]
        if not isinstance(attempt, Mapping):
            raise ValueError("formal trajectory source attempt entry is malformed")
        history = attempts_index.get(attempt["task_key"])
        if not isinstance(history, list):
            raise ValueError("formal trajectory source attempt history is missing")
        matches = [
            entry
            for entry in history
            if isinstance(entry, Mapping)
            and entry.get("attempt_number") == attempt["attempt_number"]
            and entry.get("status") == "ok"
            and entry.get("completed") is True
        ]
        if len(matches) != 1:
            raise ValueError("formal trajectory source effective attempt changed")
        index = matches[0]
        if index.get("attempt_manifest_sha256") != attempt["attempt_manifest_sha256"]:
            raise ValueError("formal trajectory source attempt binding changed")
        relative_manifest = index.get("attempt_manifest_path")
        if not isinstance(relative_manifest, str):
            raise ValueError("formal trajectory source attempt path is malformed")
        attempt_manifest_path = (root / relative_manifest).resolve()
        if (
            not attempt_manifest_path.is_relative_to(root)
            or not attempt_manifest_path.is_file()
            or attempt_manifest_path.is_symlink()
            or sha256_file(attempt_manifest_path) != attempt["attempt_manifest_sha256"]
        ):
            raise ValueError("formal trajectory source attempt manifest changed")
        attempt_manifest = strict_json_object(
            attempt_manifest_path.read_bytes(), artifact="formal source attempt manifest"
        )
        files = attempt_manifest.get("files")
        transition_entry = (
            files.get("transitions.jsonl") if isinstance(files, Mapping) else None
        )
        transition_path = attempt_manifest_path.parent / "transitions.jsonl"
        if (
            not isinstance(transition_entry, Mapping)
            or transition_entry.get("sha256") != attempt["transitions_sha256"]
            or not transition_path.is_file()
            or transition_path.is_symlink()
            or transition_path.stat().st_size != transition_entry.get("bytes")
            or sha256_file(transition_path) != attempt["transitions_sha256"]
        ):
            raise ValueError("formal trajectory source transition file changed")
