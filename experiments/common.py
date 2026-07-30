"""Shared experiment helpers."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.default_config import EXPERIMENT_CONFIG
from src.baselines import (
    run_fcst,
    run_fcst_best_static,
    run_only_compression,
    run_only_encryption,
    run_only_fragmentation,
    run_qst,
    run_tuned_qst,
    run_tuned_ttt,
    run_ttt,
)
from src.environment import NetworkEnvironment, create_environment_from_config
from src.optimizer import (
    DEFAULT_COMPRESSION_LEVELS,
    DEFAULT_ENCRYPTION_MODES,
    DEFAULT_FRAGMENT_SIZES_BYTES,
    ACFEOptimizer,
    ACFECandidateResult,
)
from src.utils import bytes_to_megabytes


DEFAULT_SCHEMES = (
    "ACFE",
    "FCST",
    "TTT",
    "QST",
)

ABLATION_SCHEMES = (
    "ACFE",
    "Only-Compression",
    "Only-Fragmentation",
    "Only-Encryption",
)

FAIRNESS_SCHEMES = (
    "ACFE",
    "FCST",
    "FCST-BestStatic",
    "TTT",
    "Tuned-TTT",
    "QST",
    "Tuned-QST",
)


def create_default_environment() -> NetworkEnvironment:
    """Create the environment configured for default experiments."""

    return create_environment_from_config(EXPERIMENT_CONFIG)


def create_optimizer() -> ACFEOptimizer:
    """Create the optimizer used by proposed and baseline methods."""

    return ACFEOptimizer()


def get_minimum_security_level() -> int:
    """Return the configured minimum security level."""

    return int(EXPERIMENT_CONFIG["security"]["minimum_security_level"])


def run_acfe(
    *,
    file_size_bytes: int,
    environment: NetworkEnvironment,
    optimizer: ACFEOptimizer,
    minimum_security_level: int,
) -> ACFECandidateResult:
    """Run the proposed ACFE search and return the best candidate."""

    return optimizer.optimize(
        file_size_bytes=file_size_bytes,
        environment=environment,
        security_req=minimum_security_level,
        compression_levels=DEFAULT_COMPRESSION_LEVELS,
        fragment_sizes_bytes=DEFAULT_FRAGMENT_SIZES_BYTES,
        encryption_modes=DEFAULT_ENCRYPTION_MODES,
    ).best_strategy


def _candidate_to_scheme_record(
    *,
    scheme_name: str,
    candidate: ACFECandidateResult,
) -> dict[str, object]:
    """Convert an ACFE optimizer candidate into the unified scheme format."""

    selected_strategy = {
        "compression_level": candidate.parameters.compression_level,
        "compression_ratio": candidate.compression.compression_ratio,
        "fragment_size": candidate.parameters.fragment_size_bytes,
        "fragment_count": candidate.fragmentation.fragment_count,
        "encryption_mode": candidate.parameters.encryption_mode,
        "security_level": candidate.encryption.security_level,
        "time_breakdown": candidate.time_breakdown,
    }
    return {
        "scheme_name": scheme_name,
        "total_time": candidate.total_time,
        "throughput": candidate.throughput,
        "retransmission_overhead": candidate.retransmission_overhead,
        "security_compliance": candidate.security_compliant,
        "selected_strategy": selected_strategy,
        "compression_level": candidate.parameters.compression_level,
        "compression_ratio": candidate.compression.compression_ratio,
        "fragment_size": candidate.parameters.fragment_size_bytes,
        "fragment_count": candidate.fragmentation.fragment_count,
        "encryption_mode": candidate.parameters.encryption_mode,
        "security_level": candidate.encryption.security_level,
        "T_comp": candidate.time_breakdown["T_comp"],
        "T_frag": candidate.time_breakdown["T_frag"],
        "T_enc": candidate.time_breakdown["T_enc"],
        "T_trans": candidate.time_breakdown["T_trans"],
        "T_retrans": candidate.time_breakdown["T_retrans"],
        "T_recv": candidate.time_breakdown["T_recv"],
    }


def _normalize_scheme_record(record: dict[str, object]) -> dict[str, object]:
    """Serialize nested strategy fields for stable CSV output."""

    normalized = dict(record)
    selected_strategy = normalized.get("selected_strategy")
    if not isinstance(selected_strategy, str):
        normalized["selected_strategy"] = json.dumps(
            selected_strategy,
            ensure_ascii=False,
            sort_keys=True,
        )
    return normalized


def _stable_seed(*values: object) -> int:
    """Create a deterministic seed from experiment values."""

    seed_text = "|".join(str(value) for value in values)
    return sum((index + 1) * ord(char) for index, char in enumerate(seed_text)) % (2**32)


def _sample_lost_fragments(rng: random.Random, fragment_count: int, loss_rate: float) -> int:
    """Sample lost fragments under an independent Bernoulli loss model."""

    if fragment_count > 1000:
        mean = fragment_count * loss_rate
        std = math.sqrt(fragment_count * loss_rate * (1.0 - loss_rate))
        return max(0, min(fragment_count, round(rng.gauss(mean, std))))
    return sum(1 for _ in range(fragment_count) if rng.random() < loss_rate)


def _add_monte_carlo_uncertainty(
    record: dict[str, object],
    *,
    file_size: int,
    loss_rate: float,
    repeats: int | None = None,
) -> dict[str, object]:
    """Add stochastic retransmission uncertainty statistics to one record."""

    repeats = repeats or int(EXPERIMENT_CONFIG["simulation"]["monte_carlo_repeats"])
    if repeats <= 1:
        record["total_time_mean"] = record["total_time"]
        record["total_time_std"] = 0.0
        record["total_time_ci95"] = 0.0
        record["retransmission_overhead_mean"] = record["retransmission_overhead"]
        record["effective_throughput"] = record["throughput"]
        record["effective_throughput_mean"] = record["throughput"]
        return record

    selected_strategy = record.get("selected_strategy")
    if isinstance(selected_strategy, str):
        strategy = json.loads(selected_strategy)
    else:
        strategy = selected_strategy or {}

    fragment_count = int(strategy.get("fragment_count", record.get("fragment_count", 1)))
    expected_retransmission = float(record.get("retransmission_overhead", 0.0))
    expected_losses = fragment_count * loss_rate
    if loss_rate <= 0 or fragment_count <= 0 or expected_losses <= 0:
        samples = [float(record["total_time"]) for _ in range(repeats)]
        retransmission_samples = [expected_retransmission for _ in range(repeats)]
    else:
        retransmission_time_per_loss = expected_retransmission / expected_losses
        base_time_without_retransmission = float(record["total_time"]) - expected_retransmission
        rng = random.Random(
            _stable_seed(
                record.get("scheme_name"),
                file_size,
                record.get("bandwidth_MBps"),
                record.get("rtt_ms"),
                loss_rate,
                record.get("security_req"),
            )
        )
        retransmission_samples = []
        samples = []
        for _ in range(repeats):
            lost_fragments = _sample_lost_fragments(rng, fragment_count, loss_rate)
            retransmission_time = lost_fragments * retransmission_time_per_loss
            retransmission_samples.append(retransmission_time)
            samples.append(base_time_without_retransmission + retransmission_time)

    total_time_mean = sum(samples) / repeats
    total_time_std = math.sqrt(
        sum((sample - total_time_mean) ** 2 for sample in samples) / (repeats - 1)
    )
    retransmission_mean = sum(retransmission_samples) / repeats
    ci95 = 1.96 * total_time_std / math.sqrt(repeats)
    effective_throughput_mean = (
        file_size * 8 / total_time_mean / 1_000_000 if total_time_mean > 0 else 0.0
    )

    record["total_time_mean"] = total_time_mean
    record["total_time_std"] = total_time_std
    record["total_time_ci95"] = ci95
    record["retransmission_overhead_mean"] = retransmission_mean
    record["effective_throughput"] = record["throughput"]
    record["effective_throughput_mean"] = effective_throughput_mean
    return record


def run_scheme(
    scheme_name: str,
    *,
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    optimizer: ACFEOptimizer | None = None,
) -> dict[str, object]:
    """Run one transmission scheme with a unified output schema.

    Args:
        scheme_name: Transmission scheme name. Main sweep experiments use
            ACFE, FCST, TTT, and QST; ablation schemes remain available for
            dedicated ablation experiments.
        file_size: File size in bytes.
        bandwidth: Network bandwidth in MB/s.
        rtt: Round-trip time in milliseconds.
        loss_rate: Packet loss probability.
        security_req: Required minimum security level.
        optimizer: Optional shared optimizer instance.

    Returns:
        A dictionary containing scheme_name, total_time, throughput,
        retransmission_overhead, security_compliance, and selected_strategy.
    """

    optimizer = optimizer or ACFEOptimizer()
    if scheme_name == "ACFE":
        environment = NetworkEnvironment(
            bandwidth_MBps=float(bandwidth),
            rtt_ms=float(rtt),
            loss_rate=float(loss_rate),
        )
        candidate = run_acfe(
            file_size_bytes=file_size,
            environment=environment,
            optimizer=optimizer,
            minimum_security_level=security_req,
        )
        return _normalize_scheme_record(
            _candidate_to_scheme_record(scheme_name="ACFE", candidate=candidate)
        )

    runners = {
        "FCST": run_fcst,
        "FCST-BestStatic": run_fcst_best_static,
        "TTT": run_ttt,
        "Tuned-TTT": run_tuned_ttt,
        "QST": run_qst,
        "Tuned-QST": run_tuned_qst,
        "Only-Compression": run_only_compression,
        "Only-Fragmentation": run_only_fragmentation,
        "Only-Encryption": run_only_encryption,
    }
    try:
        runner = runners[scheme_name]
    except KeyError as exc:
        supported = ", ".join(["ACFE", *runners.keys()])
        raise ValueError(f"Unsupported scheme_name: {scheme_name}. Supported: {supported}") from exc

    return _normalize_scheme_record(
        runner(
            file_size=file_size,
            bandwidth=bandwidth,
            rtt=rtt,
            loss_rate=loss_rate,
            security_req=security_req,
            optimizer=optimizer,
        )
    )


def run_scheme_set(
    *,
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    schemes: Iterable[str] = DEFAULT_SCHEMES,
    extra_fields: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    """Run multiple schemes under one experiment condition."""

    optimizer = ACFEOptimizer()
    records: list[dict[str, object]] = []
    for scheme_name in schemes:
        record = run_scheme(
            scheme_name,
            file_size=file_size,
            bandwidth=bandwidth,
            rtt=rtt,
            loss_rate=loss_rate,
            security_req=security_req,
            optimizer=optimizer,
        )
        record.update(
            {
                "file_size_bytes": file_size,
                "file_size_mb": bytes_to_megabytes(file_size),
                "bandwidth_MBps": bandwidth,
                "rtt_ms": rtt,
                "loss_rate": loss_rate,
                "security_req": security_req,
            }
        )
        if extra_fields:
            record.update(extra_fields)
        _add_monte_carlo_uncertainty(record, file_size=file_size, loss_rate=loss_rate)
        records.append(record)
    return records


def run_zero_payload_scheme_set(
    *,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    schemes: Iterable[str] = DEFAULT_SCHEMES,
    extra_fields: dict[str, object] | None = None,
) -> list[dict[str, object]]:
    """Create no-payload baseline records for the 0 MB file-size point.

    File size 0 is useful as an axis anchor in paper figures, but it is not a
    valid input for compression, encryption, or throughput models. These records
    therefore represent a no-transfer baseline with zero time and zero
    throughput, rather than an evaluated transmission strategy.
    """

    records: list[dict[str, object]] = []
    zero_strategy = {
        "compression_level": 0,
        "compression_ratio": 1.0,
        "fragment_size": 0,
        "fragment_count": 0,
        "encryption_mode": "none",
        "security_level": security_req,
        "time_breakdown": {
            "T_comp": 0.0,
            "T_frag": 0.0,
            "T_enc": 0.0,
            "T_trans": 0.0,
            "T_retrans": 0.0,
            "T_recv": 0.0,
            "T_total": 0.0,
        },
    }
    for scheme_name in schemes:
        record = {
            "scheme_name": scheme_name,
            "file_size_bytes": 0,
            "file_size_mb": 0.0,
            "bandwidth_MBps": bandwidth,
            "rtt_ms": rtt,
            "loss_rate": loss_rate,
            "security_req": security_req,
            "total_time": 0.0,
            "total_time_mean": 0.0,
            "total_time_std": 0.0,
            "total_time_ci95": 0.0,
            "throughput": 0.0,
            "effective_throughput": 0.0,
            "effective_throughput_mean": 0.0,
            "retransmission_overhead": 0.0,
            "retransmission_overhead_mean": 0.0,
            "security_compliance": True,
            "selected_strategy": zero_strategy,
            "compression_level": 0,
            "compression_ratio": 1.0,
            "fragment_size": 0,
            "fragment_count": 0,
            "encryption_mode": "none",
            "security_level": security_req,
            "T_comp": 0.0,
            "T_frag": 0.0,
            "T_enc": 0.0,
            "T_trans": 0.0,
            "T_retrans": 0.0,
            "T_recv": 0.0,
        }
        if extra_fields:
            record.update(extra_fields)
        records.append(_normalize_scheme_record(record))
    return records


def records_to_dataframe(records: list[dict[str, object]]):
    """Create a pandas DataFrame with stable leading columns."""

    import pandas

    dataframe = pandas.DataFrame(records)
    leading_columns = [
        "scheme_name",
        "file_size_bytes",
        "file_size_mb",
        "bandwidth_MBps",
        "rtt_ms",
        "loss_rate",
        "security_req",
        "total_time",
        "total_time_mean",
        "total_time_std",
        "total_time_ci95",
        "throughput",
        "effective_throughput",
        "effective_throughput_mean",
        "retransmission_overhead",
        "retransmission_overhead_mean",
        "security_compliance",
        "selected_strategy",
    ]
    existing_leading_columns = [column for column in leading_columns if column in dataframe.columns]
    other_columns = [column for column in dataframe.columns if column not in existing_leading_columns]
    return dataframe[existing_leading_columns + other_columns]


def add_file_size_fields(size_bytes: int) -> dict[str, float | int]:
    """Return common file-size fields for result records."""

    return {
        "file_size_bytes": size_bytes,
        "file_size_mb": bytes_to_megabytes(size_bytes),
    }


def filter_methods(records: Iterable[dict], method_names: Iterable[str]) -> list[dict]:
    """Keep only selected methods for clearer figures."""

    selected = set(method_names)
    return [record for record in records if record.get("scheme_name") in selected]
