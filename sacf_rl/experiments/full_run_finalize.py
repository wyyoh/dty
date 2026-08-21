"""Mechanical, claim-conservative finalization of a completed Linux matrix."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Iterable, Mapping

import yaml

from sacf_rl.common.config import validate_project_config
from sacf_rl.common.hashing import sha256_file
from sacf_rl.experiments.matrix_artifacts import (
    RunLock,
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
)
from sacf_rl.experiments.matrix_plan import (
    PLAN_HASH_DOMAIN,
    canonical_json_bytes,
    domain_hash,
)


FINALIZATION_SCHEMA_VERSION = 1
PROFILE_HASH_DOMAIN = "sacf-netem-profile-definition-v1"
SECURITY_POLICY_HASH_DOMAIN = "sacf-security-policy-v1"
PROJECT_CONFIG_HASH_DOMAIN = "sacf-project-config-snapshot-v1"
EVENT_HASH_DOMAIN = "sacf-full-run-event-index-v1"
FINALIZATION_HASH_DOMAIN = "sacf-full-run-finalization-v1"
ATTEMPT_SET_HASH_DOMAIN = "sacf-full-run-attempt-set-v1"
_APPLIED_RESULT_CLASSES = {
    "WSL2": "wsl2_netns_netem_real_protocol",
    "native_linux": "native_linux_netns_netem_real_protocol",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json_object(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid JSON evidence: {path}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"JSON evidence root must be an object: {path}")
    return value


def _csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return [dict(row) for row in csv.DictReader(stream)]


def _parse_object(value: object) -> dict[str, object]:
    if isinstance(value, dict):
        return dict(value)
    if not isinstance(value, str) or not value:
        return {}
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        return {}
    return dict(parsed) if isinstance(parsed, dict) else {}


def _iso_from_ns(value: object) -> str | None:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        return None
    try:
        return datetime.fromtimestamp(value / 1_000_000_000, tz=timezone.utc).isoformat()
    except (OSError, OverflowError, ValueError):
        return None


def _attempt_directory(output: Path, record: Mapping[str, object]) -> Path:
    task = dict(record["task"])  # type: ignore[arg-type]
    task_key = str(task["task_key"])
    if (
        len(task_key) != 64
        or task_key != task_key.lower()
        or any(character not in "0123456789abcdef" for character in task_key)
    ):
        raise RuntimeError("attempt task_key is not a lowercase SHA-256 digest")
    attempt_number = int(record["attempt_number"])
    if attempt_number < 0:
        raise RuntimeError("attempt number must be non-negative")
    return (
        output
        / "attempts"
        / task_key
        / f"attempt-{attempt_number:04d}"
    )


def _verify_attempt_manifest(directory: Path) -> dict[str, dict[str, object]]:
    manifest_path = directory / "attempt_manifest.json"
    manifest = _json_object(manifest_path)
    if manifest.get("schema_version") != 1:
        raise RuntimeError(f"unsupported attempt manifest schema: {manifest_path}")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise RuntimeError(f"attempt manifest has no file mapping: {manifest_path}")
    verified: dict[str, dict[str, object]] = {}
    for relative, raw in files.items():
        if not isinstance(relative, str) or not isinstance(raw, dict):
            raise RuntimeError(f"malformed attempt manifest entry: {manifest_path}")
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory.resolve()) or not path.is_file():
            raise RuntimeError(f"attempt artifact is missing or unsafe: {relative}")
        if raw.get("bytes") != path.stat().st_size or raw.get("sha256") != sha256_file(path):
            raise RuntimeError(f"attempt artifact hash mismatch: {path}")
        verified[relative] = dict(raw)
    if "attempt.json" not in verified:
        raise RuntimeError(f"attempt manifest does not register attempt.json: {manifest_path}")
    return verified


def _load_attempts(output: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for path in output.glob("attempts/*/attempt-*/attempt.json"):
        record = _json_object(path)
        if record.get("schema_version") != 1:
            raise RuntimeError(f"unsupported attempt schema: {path}")
        claimed = record.get("record_hash")
        unsigned = dict(record)
        unsigned.pop("record_hash", None)
        if claimed != domain_hash("sacf-linux-netem-attempt-v1", unsigned):
            raise RuntimeError(f"attempt record hash mismatch: {path}")
        if path.parent.resolve() != _attempt_directory(output, record).resolve():
            raise RuntimeError(f"attempt identity does not match its directory: {path}")
        _verify_attempt_manifest(path.parent)
        records.append(record)
    return sorted(
        records,
        key=lambda row: (
            int(dict(row["task"])["global_index"]),  # type: ignore[arg-type]
            int(row["attempt_number"]),
        ),
    )


def _effective_attempts(
    records: Iterable[dict[str, object]],
) -> dict[str, dict[str, object]]:
    grouped: dict[str, list[dict[str, object]]] = {}
    for record in records:
        key = str(dict(record["task"])["task_key"])  # type: ignore[arg-type]
        grouped.setdefault(key, []).append(record)
    output: dict[str, dict[str, object]] = {}
    for key, values in grouped.items():
        successful = [
            value
            for value in values
            if dict(value["transfer"]).get("status") == "ok"  # type: ignore[arg-type]
            and dict(value["transfer"]).get("completed") is True  # type: ignore[arg-type]
        ]
        output[key] = successful[0] if successful else values[-1]
    return output


def _scenario_for(output: Path, record: Mapping[str, object]) -> dict[str, object]:
    return _registered_attempt_json(output, record, "scenario.json")


def _client_for(output: Path, record: Mapping[str, object]) -> dict[str, object]:
    return _registered_attempt_json(output, record, "client.json")


def _registered_attempt_json(
    output: Path,
    record: Mapping[str, object],
    relative: str,
) -> dict[str, object]:
    """Read optional attempt JSON only when the immutable manifest binds it."""

    directory = _attempt_directory(output, record)
    path = directory / relative
    registered = _verify_attempt_manifest(directory)
    if not path.is_file():
        if relative in registered:
            raise RuntimeError(f"registered attempt artifact is missing: {path}")
        return {}
    if relative not in registered:
        raise RuntimeError(f"unregistered attempt artifact must not be consumed: {path}")
    return _json_object(path)


def _profile_binding(scenario: Mapping[str, object]) -> tuple[str | None, str | None]:
    schedule = scenario.get("netem_schedule")
    if not isinstance(schedule, dict):
        return None, None
    profile = schedule.get("profile")
    segments = schedule.get("segments")
    if not isinstance(profile, str) or not isinstance(segments, list):
        return None, None
    normalized_segments: list[dict[str, object]] = []
    for raw in segments:
        if not isinstance(raw, dict):
            return None, None
        segment = dict(raw)
        segment.pop("netem_seed", None)
        normalized_segments.append(segment)
    payload = {"profile": profile, "segments": normalized_segments}
    return domain_hash(PROFILE_HASH_DOMAIN, payload), PROFILE_HASH_DOMAIN


def _security_policy_binding(
    output: Path,
    manifest: Mapping[str, object],
) -> tuple[str | None, str | None]:
    snapshot_path = output / "project_config_snapshot.json"
    if snapshot_path.is_file():
        _registered_root_file(
            output,
            manifest,
            snapshot_path.relative_to(output).as_posix(),
        )
        snapshot = _json_object(snapshot_path)
        normalized = snapshot.get("project_config")
        if snapshot.get("schema_version") != 1 or not isinstance(normalized, dict):
            raise RuntimeError("invalid project_config_snapshot.json schema")
        canonical = json.loads(
            canonical_json_bytes(validate_project_config(normalized).to_dict()).decode(
                "utf-8"
            )
        )
        if canonical != normalized:
            raise RuntimeError("project config snapshot is not canonically normalized")
        expected_project_hash = domain_hash(PROJECT_CONFIG_HASH_DOMAIN, normalized)
        if (
            snapshot.get("project_config_hash_domain") != PROJECT_CONFIG_HASH_DOMAIN
            or snapshot.get("project_config_hash") != expected_project_hash
            or snapshot.get("secret_material_included") is not False
        ):
            raise RuntimeError("project config snapshot binding is invalid")
        security_policy = normalized.get("security_policy")
        if not isinstance(security_policy, dict):
            raise RuntimeError("project config snapshot omits security_policy")
        expected_policy_hash = domain_hash(
            SECURITY_POLICY_HASH_DOMAIN,
            security_policy,
        )
        if (
            snapshot.get("security_policy_hash_domain")
            != SECURITY_POLICY_HASH_DOMAIN
            or snapshot.get("security_policy_hash") != expected_policy_hash
        ):
            raise RuntimeError("project config security policy binding is invalid")
        return expected_policy_hash, snapshot_path.relative_to(output).as_posix()

    candidates = (
        output / "project_config_snapshot.yaml",
        output / "resolved_project_config.json",
        output / "resolved_project_config.yaml",
        output / "resolved_config.json",
        output / "resolved_config.yaml",
    )
    registered = manifest.get("files")
    if not isinstance(registered, dict):
        raise RuntimeError("run manifest has no file mapping")
    for path in candidates:
        relative = path.relative_to(output).as_posix()
        if relative not in registered or not path.is_file():
            continue
        try:
            if path.suffix == ".json":
                raw = json.loads(path.read_text(encoding="utf-8"))
            else:
                raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, yaml.YAMLError):
            continue
        if not isinstance(raw, dict) or not isinstance(raw.get("security_policy"), dict):
            continue
        return (
            domain_hash(SECURITY_POLICY_HASH_DOMAIN, raw["security_policy"]),
            path.relative_to(output).as_posix(),
        )
    return None, None


def _record_bindings(
    output: Path,
    record: Mapping[str, object],
    *,
    security_policy_hash: str | None,
    security_policy_source: str | None,
) -> dict[str, object]:
    scenario = _scenario_for(output, record)
    client = _client_for(output, record)
    transfer = dict(record["transfer"])  # type: ignore[arg-type]
    timing = client.get("timing")
    if not isinstance(timing, dict):
        timing = _parse_object(transfer.get("timing"))
    final_metrics = client.get("final_transport_metrics")
    if not isinstance(final_metrics, dict):
        final_metrics = {}
    profile_hash, profile_domain = _profile_binding(scenario)
    condition = scenario.get("condition")
    superblock_size = (
        condition.get("superblock_size") if isinstance(condition, dict) else None
    )
    if (
        not isinstance(superblock_size, int)
        or isinstance(superblock_size, bool)
        or superblock_size <= 0
    ):
        superblock_size = None
    end_wall_ns = timing.get("client_transfer_end_wall_time_ns")
    if not isinstance(end_wall_ns, int):
        block_ends = [
            block.get("block_end_wall_time_ns")
            for block in record.get("blocks", [])  # type: ignore[union-attr]
            if isinstance(block, dict)
            and isinstance(block.get("block_end_wall_time_ns"), int)
        ]
        end_wall_ns = max(block_ends) if block_ends else None
    cpu_time = client.get("client_process_cpu_time_s")
    cpu_time_source: str | None = "attempt client.json/process_time_during_transfer"
    if (
        not isinstance(cpu_time, (int, float))
        or isinstance(cpu_time, bool)
        or not math.isfinite(float(cpu_time))
        or cpu_time < 0
    ):
        cpu_time = transfer.get("client_process_cpu_time_s")
        cpu_time_source = "attempt.json/transfer"
    if (
        not isinstance(cpu_time, (int, float))
        or isinstance(cpu_time, bool)
        or not math.isfinite(float(cpu_time))
        or cpu_time < 0
    ):
        cpu_time = None
        cpu_time_source = None
    retransmitted = final_metrics.get("bytes_retrans")
    retransmitted_source: str | None = (
        "attempt client.json/final_transport_metrics/bytes_retrans"
    )
    if (
        not isinstance(retransmitted, int)
        or isinstance(retransmitted, bool)
        or retransmitted < 0
    ):
        retransmitted = transfer.get("retransmitted_bytes")
        retransmitted_source = "attempt.json/transfer/retransmitted_bytes"
    if (
        not isinstance(retransmitted, int)
        or isinstance(retransmitted, bool)
        or retransmitted < 0
    ):
        retransmitted = None
        retransmitted_source = None
    return {
        "attempt_created_utc": record.get("created_utc"),
        "handshake_start_utc": _iso_from_ns(timing.get("client_handshake_start_wall_time_ns")),
        "handshake_end_utc": _iso_from_ns(timing.get("client_handshake_end_wall_time_ns")),
        "transfer_start_utc": _iso_from_ns(timing.get("client_transfer_start_wall_time_ns")),
        "transfer_end_utc": _iso_from_ns(end_wall_ns),
        "profile_hash": profile_hash,
        "profile_hash_domain": profile_domain,
        "profile_hash_source": (
            None if profile_hash is None else "attempt scenario.json/netem_schedule without seeds"
        ),
        "superblock_size": superblock_size,
        "superblock_size_source": (
            None if superblock_size is None else "attempt scenario.json/condition"
        ),
        "security_policy_hash": security_policy_hash,
        "security_policy_hash_domain": (
            None if security_policy_hash is None else SECURITY_POLICY_HASH_DOMAIN
        ),
        "security_policy_hash_source": security_policy_source,
        "client_process_cpu_time_s": cpu_time,
        "client_process_cpu_time_source": cpu_time_source,
        "retransmitted_bytes": retransmitted,
        "retransmitted_bytes_source": retransmitted_source,
    }


def _block_bindings(
    block: Mapping[str, object],
    transfer_bindings: Mapping[str, object],
) -> dict[str, object]:
    metrics = _parse_object(block.get("transport_metrics"))
    retransmitted = metrics.get("bytes_retrans")
    if (
        not isinstance(retransmitted, int)
        or isinstance(retransmitted, bool)
        or retransmitted < 0
    ):
        retransmitted = None
    return {
        "block_start_utc": _iso_from_ns(block.get("block_start_wall_time_ns")),
        "block_end_utc": _iso_from_ns(block.get("block_end_wall_time_ns")),
        "profile_hash": transfer_bindings.get("profile_hash"),
        "profile_hash_domain": transfer_bindings.get("profile_hash_domain"),
        "profile_hash_source": transfer_bindings.get("profile_hash_source"),
        "superblock_size": transfer_bindings.get("superblock_size"),
        "superblock_size_source": transfer_bindings.get("superblock_size_source"),
        "security_policy_hash": transfer_bindings.get("security_policy_hash"),
        "security_policy_hash_domain": transfer_bindings.get(
            "security_policy_hash_domain"
        ),
        "security_policy_hash_source": transfer_bindings.get(
            "security_policy_hash_source"
        ),
        "client_process_cpu_time_s": None,
        "cumulative_retransmitted_bytes": retransmitted,
        "cumulative_retransmitted_bytes_source": (
            None
            if retransmitted is None
            else "attempt.json/blocks/transport_metrics/bytes_retrans"
        ),
    }


def _event(payload: dict[str, object]) -> dict[str, object]:
    value = dict(payload)
    value["event_hash"] = domain_hash(EVENT_HASH_DOMAIN, value)
    return value


def _build_event_index(
    output: Path,
    records: list[dict[str, object]],
    bindings: Mapping[tuple[str, int], Mapping[str, object]],
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    for record in records:
        task = dict(record["task"])  # type: ignore[arg-type]
        transfer = dict(record["transfer"])  # type: ignore[arg-type]
        task_key = str(task["task_key"])
        attempt_number = int(record["attempt_number"])
        attempt_bindings = bindings[(task_key, attempt_number)]
        directory = _attempt_directory(output, record)
        manifest_path = directory / "attempt_manifest.json"
        relative_record = (directory / "attempt.json").relative_to(output).as_posix()
        events.append(_event({
            "schema_version": 1,
            "event_type": "attempt_committed",
            "event_utc": record.get("created_utc"),
            "task_key": task_key,
            "global_index": task.get("global_index"),
            "attempt_number": record.get("attempt_number"),
            "status": transfer.get("status"),
            "completed": transfer.get("completed"),
            "record_hash": record.get("record_hash"),
            "attempt_record_path": relative_record,
            "attempt_manifest_path": manifest_path.relative_to(output).as_posix(),
            "attempt_manifest_sha256": sha256_file(manifest_path),
            **dict(attempt_bindings),
        }))
        for block in record.get("blocks", []):  # type: ignore[union-attr]
            if not isinstance(block, dict):
                continue
            events.append(_event({
                "schema_version": 1,
                "event_type": "receiver_confirmed_block",
                "event_utc": _iso_from_ns(block.get("block_end_wall_time_ns")),
                "task_key": task_key,
                "attempt_number": record.get("attempt_number"),
                "transfer_id": transfer.get("transfer_id"),
                "block_id": block.get("block_id"),
                "receipt_accepted": block.get("receipt_accepted"),
                "attempt_record_path": relative_record,
                **_block_bindings(block, attempt_bindings),
            }))
    return events


def _filter_expression(values: Mapping[str, object]) -> str:
    return " AND ".join(
        f"{key}={json.dumps(value, ensure_ascii=False)}"
        for key, value in values.items()
    )


def _registered_root_file(
    output: Path,
    manifest: Mapping[str, object],
    relative: str,
) -> Path:
    files = manifest.get("files")
    if not isinstance(files, dict) or relative not in files:
        raise RuntimeError(f"finalization input is not registered in manifest.json: {relative}")
    path = (output / relative).resolve()
    if not path.is_relative_to(output) or not path.is_file():
        raise RuntimeError(f"registered finalization input is missing or unsafe: {relative}")
    return path


def _positive_csv_int(row: Mapping[str, object], field: str) -> int:
    raw = row.get(field)
    try:
        numeric = float(str(raw))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"claim source {field} must be a positive integer") from exc
    if not math.isfinite(numeric) or numeric <= 0 or not numeric.is_integer():
        raise RuntimeError(f"claim source {field} must be a positive integer")
    return int(numeric)


def _nonnegative_csv_int(row: Mapping[str, object], field: str) -> int:
    raw = row.get(field)
    try:
        numeric = float(str(raw))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"claim source {field} must be a non-negative integer") from exc
    if not math.isfinite(numeric) or numeric < 0 or not numeric.is_integer():
        raise RuntimeError(f"claim source {field} must be a non-negative integer")
    return int(numeric)


def _finite_csv_float(row: Mapping[str, object], field: str) -> float:
    raw = row.get(field)
    try:
        numeric = float(str(raw))
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"claim source {field} must be finite numeric evidence") from exc
    if not math.isfinite(numeric):
        raise RuntimeError(f"claim source {field} must be finite numeric evidence")
    return numeric


def _validate_claim_interval(
    row: Mapping[str, object],
    *,
    statistic: str,
    low: str,
    high: str,
) -> None:
    _finite_csv_float(row, statistic)
    lower = _finite_csv_float(row, low)
    upper = _finite_csv_float(row, high)
    if lower > upper:
        raise RuntimeError(f"claim source confidence interval is inverted for {statistic}")


def _claim_entries(
    output: Path,
    *,
    manifest: Mapping[str, object],
    expected_transfer_count: int,
) -> list[dict[str, object]]:
    entries: list[dict[str, object]] = []
    summary_path = _registered_root_file(output, manifest, "summary.csv")
    paired_path = _registered_root_file(output, manifest, "paired_comparisons.csv")
    summary_rows = _csv_rows(summary_path)
    paired_rows = _csv_rows(paired_path)
    attempted_total = 0
    seen_summary_filters: set[tuple[str, ...]] = set()
    for index, row in enumerate(summary_rows, start=1):
        filters = {
            key: row.get(key, "")
            for key in ("method", "transport", "network_profile", "file_size_mib", "data_type")
        }
        filter_key = tuple(str(filters[key]) for key in filters)
        if not all(filter_key) or filter_key in seen_summary_filters:
            raise RuntimeError("summary.csv contains an empty or duplicate claim filter")
        seen_summary_filters.add(filter_key)
        attempted = _nonnegative_csv_int(row, "attempted_runs")
        completed = _nonnegative_csv_int(row, "completed_runs")
        if completed > attempted:
            raise RuntimeError("summary.csv completed_runs exceeds attempted_runs")
        attempted_total += attempted
        if attempted == 0 or completed == 0:
            # Keep the failure/empty group in summary.csv, but do not turn it
            # into a paper-claim entry with a null sample or statistic.
            continue
        _positive_csv_int(row, "bootstrap_replicates")
        _validate_claim_interval(
            row,
            statistic="success_median_elapsed_s",
            low="success_median_bootstrap_ci_low_s",
            high="success_median_bootstrap_ci_high_s",
        )
        entries.append({
            "id": f"descriptive-{index:05d}",
            "claim_status": "descriptive_evidence_only",
            "source_csv": "summary.csv",
            "source_sha256": sha256_file(summary_path),
            "filter": filters,
            "filter_expression": _filter_expression(filters),
            "sample_count": {
                "attempted_runs": row.get("attempted_runs", ""),
                "completed_runs": row.get("completed_runs", ""),
                "dynamic_claim_eligible_runs": (
                    row.get("dynamic_claim_eligible_runs", "") or None
                ),
            },
            "statistic": {
                "name": "success_median_elapsed_s",
                "value": row.get("success_median_elapsed_s", "") or None,
                "population": "completed transfers only",
            },
            "confidence_interval": {
                "level": 0.95,
                "method": "percentile bootstrap of success-only median",
                "low": row.get("success_median_bootstrap_ci_low_s", "") or None,
                "high": row.get("success_median_bootstrap_ci_high_s", "") or None,
                "replicates": row.get("bootstrap_replicates", "") or None,
            },
            "automatic_superiority_claim": False,
            "caveat": (
                "Failures are excluded from the median and remain represented by "
                "completion_rate. Dynamic-profile adaptation claims additionally "
                "require dynamic_claim_eligible evidence."
            ),
        })
    if attempted_total != expected_transfer_count:
        raise RuntimeError(
            "summary.csv attempted_runs do not partition the immutable effective transfers"
        )
    seen_paired_filters: set[tuple[str, ...]] = set()
    for index, row in enumerate(paired_rows, start=1):
        filters = {
            key: row.get(key, "")
            for key in (
                "method",
                "baseline_method",
                "transport",
                "network_profile",
                "file_size_mib",
                "data_type",
            )
        }
        filter_key = tuple(str(filters[key]) for key in filters)
        if not all(filter_key) or filter_key in seen_paired_filters:
            raise RuntimeError("paired_comparisons.csv contains an empty or duplicate claim filter")
        seen_paired_filters.add(filter_key)
        both_completed = _nonnegative_csv_int(row, "both_completed_pairs")
        if both_completed == 0:
            continue
        _positive_csv_int(row, "bootstrap_replicates")
        _validate_claim_interval(
            row,
            statistic="paired_median_delta_s",
            low="paired_median_delta_bootstrap_ci_low_s",
            high="paired_median_delta_bootstrap_ci_high_s",
        )
        entries.append({
            "id": f"paired-{index:05d}",
            "claim_status": "paired_evidence_requires_author_interpretation",
            "source_csv": "paired_comparisons.csv",
            "source_sha256": sha256_file(paired_path),
            "filter": filters,
            "filter_expression": _filter_expression(filters),
            "sample_count": {"both_completed_pairs": row.get("both_completed_pairs", "")},
            "statistic": {
                "name": "paired_median_delta_s_candidate_minus_baseline",
                "value": row.get("paired_median_delta_s", "") or None,
            },
            "confidence_interval": {
                "level": 0.95,
                "method": "percentile bootstrap of paired median delta",
                "low": row.get("paired_median_delta_bootstrap_ci_low_s", "") or None,
                "high": row.get("paired_median_delta_bootstrap_ci_high_s", "") or None,
                "replicates": row.get("bootstrap_replicates", "") or None,
            },
            "automatic_superiority_claim": False,
            "caveat": (
                "No multiplicity correction or cross-protocol pooling is applied. "
                "Dynamic-profile rows require complete profile-exposure evidence."
            ),
        })
    return entries


def _claims_markdown(entries: Iterable[Mapping[str, object]]) -> str:
    lines = [
        "# Paper claim evidence index",
        "",
        "This file generates no automatic superiority claim. Each entry identifies "
        "its source, exact filter, N, statistic and confidence interval. TCP/TLS and "
        "QUIC remain separate filters.",
        "",
    ]
    for entry in entries:
        sample = json.dumps(entry["sample_count"], ensure_ascii=False, sort_keys=True)
        statistic = json.dumps(entry["statistic"], ensure_ascii=False, sort_keys=True)
        interval = json.dumps(entry["confidence_interval"], ensure_ascii=False, sort_keys=True)
        lines.extend([
            f"## {entry['id']}",
            "",
            f"- Status: `{entry['claim_status']}`",
            f"- Source CSV: `{entry['source_csv']}` (`{entry['source_sha256']}`)",
            f"- Filter: `{entry['filter_expression']}`",
            f"- N: `{sample}`",
            f"- Statistic: `{statistic}`",
            f"- CI: `{interval}`",
            f"- Caveat: {entry['caveat']}",
            "",
        ])
    return "\n".join(lines)


def _verify_root_manifest(output: Path, manifest: Mapping[str, object]) -> None:
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise RuntimeError("run manifest has no file mapping")
    for relative, raw in files.items():
        if not isinstance(relative, str) or not isinstance(raw, dict):
            raise RuntimeError("run manifest contains a malformed file entry")
        path = (output / relative).resolve()
        if not path.is_relative_to(output) or not path.is_file():
            raise RuntimeError(f"registered run artifact is missing or unsafe: {relative}")
        if raw.get("bytes") != path.stat().st_size or raw.get("sha256") != sha256_file(path):
            raise RuntimeError(f"registered run artifact hash mismatch: {relative}")


def _validate_applied_manifest_identity(manifest: Mapping[str, object]) -> None:
    """Reject planning artifacts and non-netem results before finalization."""

    if manifest.get("planning_only") is not False:
        raise RuntimeError(
            "formal paper finalization requires an applied run with planning_only=false"
        )
    platform_class = manifest.get("platform_class")
    expected_result_class = _APPLIED_RESULT_CLASSES.get(str(platform_class))
    if expected_result_class is None:
        raise RuntimeError(
            "formal paper finalization requires platform_class WSL2 or native_linux"
        )
    expected = {
        "execution_scope": "linux_three_namespace_netem",
        "network_execution": "linux_netns_veth_tc_netem",
        "measurement_class": "controlled_emulation",
        "result_class": expected_result_class,
    }
    mismatches = [
        field
        for field, value in expected.items()
        if manifest.get(field) != value
    ]
    if mismatches:
        raise RuntimeError(
            "formal paper finalization requires the exact applied netns/netem "
            f"execution identity; mismatched fields: {', '.join(mismatches)}"
        )


def _json_list(path: Path) -> list[object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"invalid JSON evidence: {path}") from exc
    if not isinstance(value, list):
        raise RuntimeError(f"JSON evidence root must be a list: {path}")
    return list(value)


def _validate_finalization_scope(
    output: Path,
    *,
    manifest: Mapping[str, object],
    plan: Mapping[str, object],
    records: Iterable[Mapping[str, object]],
) -> tuple[set[str], set[str]]:
    """Bind completion to the selected plan rows and explicit skip records."""

    tasks_raw = plan.get("tasks")
    if not isinstance(tasks_raw, list) or not tasks_raw or not all(
        isinstance(row, dict) for row in tasks_raw
    ):
        raise RuntimeError("full matrix plan has no deployable task rows")
    if plan.get("deployable_transfer_count") != len(tasks_raw):
        raise RuntimeError("full matrix plan deployable count differs from its task rows")
    plan_tasks: dict[str, dict[str, object]] = {}
    for raw in tasks_raw:
        task = dict(raw)
        task_key = str(task.get("task_key", ""))
        if (
            len(task_key) != 64
            or any(character not in "0123456789abcdef" for character in task_key)
            or task_key in plan_tasks
        ):
            raise RuntimeError("full matrix plan contains an invalid or duplicate task key")
        plan_tasks[task_key] = task

    scope_path = _registered_root_file(output, manifest, "selection_scope.json")
    scope = _json_object(scope_path)
    if scope.get("schema_version") != 1 or scope.get("plan_hash") != plan.get("plan_hash"):
        raise RuntimeError("selection scope is not bound to the frozen full matrix plan")
    selected_raw = scope.get("selected_task_keys")
    if not isinstance(selected_raw, list) or not all(isinstance(value, str) for value in selected_raw):
        raise RuntimeError("selection scope omits selected task keys")
    selected = set(selected_raw)
    if len(selected) != len(selected_raw) or scope.get("selected_task_count") != len(selected):
        raise RuntimeError("selection scope selected task count is invalid")
    if not selected or not selected <= set(plan_tasks):
        raise RuntimeError("selection scope contains no tasks or tasks outside the frozen plan")

    skipped_path = _registered_root_file(output, manifest, "skipped.json")
    skipped_rows = _json_list(skipped_path)
    skipped: set[str] = set()
    for raw in skipped_rows:
        if not isinstance(raw, dict):
            raise RuntimeError("skipped.json rows must be objects")
        task_key = str(raw.get("task_key", ""))
        if task_key in skipped or task_key not in selected:
            raise RuntimeError("skipped.json contains a duplicate or unselected task")
        planned = plan_tasks[task_key]
        if any(raw.get(field) != value for field, value in planned.items()):
            raise RuntimeError("skipped.json task evidence differs from the frozen plan")
        reason = raw.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise RuntimeError("skipped.json rows require an explicit non-empty reason")
        skipped.add(task_key)
    if skipped:
        raise RuntimeError(
            "formal paper finalization does not permit skipped selected tasks; "
            "exclude tasks through selection filters or execute them"
        )

    attempted: set[str] = set()
    for record in records:
        task = record.get("task")
        if not isinstance(task, dict):
            raise RuntimeError("attempt record omits its frozen task object")
        task_key = str(task.get("task_key", ""))
        if task_key not in selected or task != plan_tasks.get(task_key):
            raise RuntimeError("attempt task differs from the selected frozen plan")
        attempted.add(task_key)
    if attempted & skipped:
        raise RuntimeError("a selected task cannot be both attempted and explicitly skipped")
    if attempted | skipped != selected:
        raise RuntimeError("selected task set is incomplete in immutable attempts and skipped.json")

    if manifest.get("selected_deployable_transfers") != len(selected):
        raise RuntimeError("run manifest selected count differs from selection_scope.json")
    if manifest.get("skipped_task_count") != len(skipped):
        raise RuntimeError("run manifest skipped count differs from skipped.json")
    return selected, skipped


def finalize_full_run(output: str | Path) -> dict[str, object]:
    """Finalize a complete run using only already committed run evidence."""

    root = Path(output).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)
    if (root / "full_run_finalization.json").exists():
        raise FileExistsError("full run was already finalized")
    with RunLock(root):
        if (root / "full_run_finalization.json").exists():
            raise FileExistsError("full run was already finalized")
        manifest_path = root / "manifest.json"
        source_manifest_sha256 = sha256_file(manifest_path)
        manifest = _json_object(manifest_path)
        if manifest.get("schema_version") != 1:
            raise RuntimeError("unsupported run manifest schema")
        _verify_root_manifest(root, manifest)
        _validate_applied_manifest_identity(manifest)
        plan_path = _registered_root_file(root, manifest, "full_matrix_plan.json")
        plan = _json_object(plan_path)
        claimed_plan_hash = plan.get("plan_hash")
        unsigned_plan = dict(plan)
        unsigned_plan.pop("plan_hash", None)
        if claimed_plan_hash != domain_hash(PLAN_HASH_DOMAIN, unsigned_plan):
            raise RuntimeError("full matrix plan hash is invalid")
        if manifest.get("plan_hash") != plan.get("plan_hash"):
            raise RuntimeError("run manifest and full matrix plan hashes differ")
        records = _load_attempts(root)
        selected_keys, skipped_keys = _validate_finalization_scope(
            root,
            manifest=manifest,
            plan=plan,
            records=records,
        )
        effective = _effective_attempts(records)
        if set(effective) | skipped_keys != selected_keys:
            raise RuntimeError(
                "full run is incomplete: effective attempts plus explicit skips do "
                "not match selection"
            )
        succeeded_task_count = 0
        timed_out_task_count = 0
        failed_task_count = 0
        for record in effective.values():
            transfer = dict(record["transfer"])
            if transfer.get("status") == "ok" and transfer.get("completed") is True:
                succeeded_task_count += 1
            elif (
                transfer.get("status") == "timed_out"
                or transfer.get("timed_out") is True
            ):
                timed_out_task_count += 1
            else:
                failed_task_count += 1
        security_hash, security_source = _security_policy_binding(root, manifest)
        binding_by_task = {
            key: _record_bindings(
                root,
                record,
                security_policy_hash=security_hash,
                security_policy_source=security_source,
            )
            for key, record in effective.items()
        }
        transfer_rows = []
        block_rows = []
        for key, record in sorted(
            effective.items(),
            key=lambda item: int(dict(item[1]["task"])["global_index"]),  # type: ignore[arg-type]
        ):
            transfer_rows.append({
                **dict(record["transfer"]),  # type: ignore[arg-type]
                "attempt_number": record["attempt_number"],
                "attempt_record_hash": record["record_hash"],
                **binding_by_task[key],
            })
            for block in record.get("blocks", []):  # type: ignore[union-attr]
                if isinstance(block, dict):
                    block_rows.append({
                        **block,
                        "attempt_number": record["attempt_number"],
                        "attempt_record_hash": record["record_hash"],
                        **_block_bindings(block, binding_by_task[key]),
                    })
        events = _build_event_index(root, records, {
            (
                str(dict(record["task"])["task_key"]),  # type: ignore[arg-type]
                int(record["attempt_number"]),
            ): _record_bindings(
                root,
                record,
                security_policy_hash=security_hash,
                security_policy_source=security_source,
            )
            for record in records
        })
        events_path = root / "raw" / "events.jsonl"
        events_text = "".join(
            canonical_json_bytes(event).decode("utf-8") + "\n" for event in events
        )

        native_source = (
            Path(__file__).resolve().parents[1]
            / "configs"
            / "native_linux_replication.yaml"
        )
        if not native_source.is_file():
            raise FileNotFoundError(native_source)
        native_text = native_source.read_text(encoding="utf-8")
        native_target = root / "native_linux_replication.yaml"

        claims = _claim_entries(
            root,
            manifest=manifest,
            expected_transfer_count=len(effective),
        )
        claims_json = root / "paper_claims.json"
        claims_md = root / "paper_claims.md"
        claims_payload = {
            "schema_version": 1,
            "automatic_superiority_claims": False,
            "entries": claims,
        }
        claims_markdown = _claims_markdown(claims)

        # All parsing, hash validation, reconstruction, and source reads above
        # complete before replacing any derived root artifact.
        atomic_write_csv(
            root / "per_transfer.csv",
            transfer_rows,
            fieldnames=None if transfer_rows else (
                "task_key", "global_index", "transfer_id", "attempt_number",
                "attempt_record_hash", "method", "transport",
                "network_profile", "file_size_mib", "data_type", "repetition",
                "status", "completed", "timed_out", "elapsed_s", "error",
                "attempt_created_utc", "handshake_start_utc", "handshake_end_utc",
                "transfer_start_utc", "transfer_end_utc", "profile_hash",
                "superblock_size", "security_policy_hash",
                "client_process_cpu_time_s", "retransmitted_bytes",
            ),
        )
        atomic_write_csv(
            root / "per_block.csv",
            block_rows,
            fieldnames=None if block_rows else (
                "task_key", "transfer_id", "block_id", "attempt_number",
                "attempt_record_hash", "method", "transport",
                "network_profile", "netem_segment", "executed_action_id",
                "duration_s", "reward", "block_start_utc", "block_end_utc",
                "profile_hash", "superblock_size", "security_policy_hash",
                "profile_hash_source", "superblock_size_source",
                "security_policy_hash_domain", "security_policy_hash_source",
                "client_process_cpu_time_s", "cumulative_retransmitted_bytes",
                "cumulative_retransmitted_bytes_source",
            ),
        )
        atomic_write_text(events_path, events_text)
        atomic_write_text(native_target, native_text)
        atomic_write_json(claims_json, claims_payload)
        atomic_write_text(claims_md, claims_markdown)

        finalized_utc = _utc_now()
        outputs = (
            root / "per_transfer.csv",
            root / "per_block.csv",
            events_path,
            native_target,
            claims_json,
            claims_md,
        )
        finalization: dict[str, object] = {
            "schema_version": FINALIZATION_SCHEMA_VERSION,
            "finalization_status": "artifact_finalization_complete",
            "experiment_task_coverage_status": "all_selected_tasks_attempted",
            "finalized_utc": finalized_utc,
            "plan_hash": plan.get("plan_hash"),
            "full_matrix_plan_sha256": sha256_file(root / "full_matrix_plan.json"),
            "source_manifest_sha256_before_finalization": source_manifest_sha256,
            "attempt_set_hash": domain_hash(
                ATTEMPT_SET_HASH_DOMAIN,
                [record["record_hash"] for record in records],
            ),
            "effective_transfer_count": len(effective),
            "attempt_count": len(records),
            "selected_task_count": len(selected_keys),
            "attempted_task_count": len(effective),
            "succeeded_task_count": succeeded_task_count,
            "failed_task_count": failed_task_count,
            "timed_out_task_count": timed_out_task_count,
            "skipped_task_count": len(skipped_keys),
            "event_count": len(events),
            "claim_evidence_entry_count": len(claims),
            "security_policy_hash": security_hash,
            "security_policy_hash_source": security_source,
            "missing_security_policy_hash": security_hash is None,
            "missing_client_cpu_time_count": sum(
                row.get("client_process_cpu_time_s") is None for row in transfer_rows
            ),
            "missing_retransmitted_bytes_count": sum(
                row.get("retransmitted_bytes") is None for row in transfer_rows
            ),
            "missing_transfer_start_utc_count": sum(
                row.get("transfer_start_utc") is None for row in transfer_rows
            ),
            "missing_transfer_end_utc_count": sum(
                row.get("transfer_end_utc") is None for row in transfer_rows
            ),
            "missing_block_retransmitted_bytes_count": sum(
                row.get("cumulative_retransmitted_bytes") is None
                for row in block_rows
            ),
            "null_representation": {
                "json_and_jsonl": "JSON null",
                "csv": "empty field",
            },
            "files": {
                path.relative_to(root).as_posix(): {
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
                for path in outputs
            },
        }
        finalization["finalization_hash"] = domain_hash(
            FINALIZATION_HASH_DOMAIN,
            finalization,
        )
        finalization_path = root / "full_run_finalization.json"
        atomic_write_json(finalization_path, finalization)

        files = dict(manifest["files"])  # type: ignore[arg-type]
        for path in (*outputs, finalization_path):
            files[path.relative_to(root).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        manifest["files"] = files
        manifest["full_run_finalization"] = {
            "path": finalization_path.name,
            "sha256": sha256_file(finalization_path),
            "finalization_hash": finalization["finalization_hash"],
            "finalized_utc": finalized_utc,
        }
        manifest["updated_utc"] = finalized_utc
        atomic_write_json(manifest_path, manifest)
        return finalization


__all__ = ["finalize_full_run"]
