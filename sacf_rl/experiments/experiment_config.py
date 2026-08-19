"""Strict experiment-matrix configuration and content-class definitions."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import re
from typing import Any

import yaml


METHODS = frozenset({
    "FCST", "TTT", "Sequential", "ACFE", "BDP", "BC", "OfflinePPO", "OfflineQ",
    "Shadow", "Guarded", "Oracle",
})
REAL_METHODS = METHODS - {"Oracle"}
DATA_TYPES = frozenset({"compressible", "mixed", "incompressible"})
TRANSPORTS = frozenset({"tls", "quic"})
KEY_MODES = frozenset({"deterministic_test_only", "secure_random"})
REAL_EXECUTION_SCOPES = frozenset({"localhost_validation", "linux_netem"})
DOMAIN_LABELS = frozenset({"in_domain", "held_out", "extrapolation", "mixed", "protocol_validation", "unspecified"})
_RUN_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


@dataclass(frozen=True, slots=True)
class RealProtocolMatrix:
    enabled: bool
    execution_scope: str
    methods: tuple[str, ...]
    transports: tuple[str, ...]
    file_sizes_mib: tuple[int, ...]
    data_types: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    schema_version: int
    run_id: str
    seed: int
    domain_label: str
    repetitions: int
    superblock_size: int
    file_sizes_mib: tuple[int, ...]
    data_types: tuple[str, ...]
    network_profiles: tuple[str, ...]
    methods: tuple[str, ...]
    surrogate: bool
    key_mode: str
    real_protocols: RealProtocolMatrix

    def to_dict(self) -> dict[str, object]:
        value = asdict(self)
        value["real_protocols"] = asdict(self.real_protocols)
        return value


def _tuple_strings(raw: Any, name: str, allowed: frozenset[str] | None = None) -> tuple[str, ...]:
    if not isinstance(raw, list) or not raw or not all(isinstance(value, str) and value for value in raw):
        raise ValueError(f"{name} must be a non-empty string list")
    values = tuple(raw)
    if len(set(values)) != len(values):
        raise ValueError(f"{name} contains duplicates")
    if allowed is not None and not set(values) <= allowed:
        raise ValueError(f"{name} contains unsupported values: {sorted(set(values) - allowed)}")
    return values


def _sizes(raw: Any, name: str) -> tuple[int, ...]:
    if not isinstance(raw, list) or not raw or not all(isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in raw):
        raise ValueError(f"{name} must be a non-empty positive integer list")
    return tuple(raw)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("unsupported experiment configuration schema")
    run_id = str(raw.get("run_id", "auto"))
    if run_id != "auto" and not _RUN_ID.fullmatch(run_id):
        raise ValueError("run_id contains unsafe characters")
    seed = raw.get("seed")
    repetitions = raw.get("repetitions")
    superblock_size = raw.get("superblock_size")
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if not isinstance(repetitions, int) or not 1 <= repetitions <= 1000:
        raise ValueError("repetitions must be in [1, 1000]")
    if superblock_size not in (1048576, 2097152, 4194304, 8388608):
        raise ValueError("superblock_size must be 1/2/4/8 MiB")
    real_raw = raw.get("real_protocols")
    if not isinstance(real_raw, dict):
        raise ValueError("real_protocols must be a mapping")
    real = RealProtocolMatrix(
        enabled=bool(real_raw.get("enabled", False)),
        execution_scope=str(real_raw.get("execution_scope", "localhost_validation")),
        methods=_tuple_strings(
            real_raw.get("methods", []),
            "real_protocols.methods",
            REAL_METHODS,
        ),
        transports=_tuple_strings(real_raw.get("transports", []), "real_protocols.transports", TRANSPORTS),
        file_sizes_mib=_sizes(real_raw.get("file_sizes_mib", []), "real_protocols.file_sizes_mib"),
        data_types=_tuple_strings(real_raw.get("data_types", []), "real_protocols.data_types", DATA_TYPES),
    )
    if real.execution_scope not in REAL_EXECUTION_SCOPES:
        raise ValueError(
            f"real_protocols.execution_scope must be one of {sorted(REAL_EXECUTION_SCOPES)}"
        )
    key_mode = raw.get("key_mode", "deterministic_test_only")
    if key_mode not in KEY_MODES:
        raise ValueError(f"key_mode must be one of {sorted(KEY_MODES)}")
    domain_label = str(raw.get("domain_label", "unspecified"))
    if domain_label not in DOMAIN_LABELS:
        raise ValueError(f"domain_label must be one of {sorted(DOMAIN_LABELS)}")
    return ExperimentConfig(
        schema_version=1,
        run_id=run_id,
        seed=seed,
        domain_label=domain_label,
        repetitions=repetitions,
        superblock_size=superblock_size,
        file_sizes_mib=_sizes(raw.get("file_sizes_mib"), "file_sizes_mib"),
        data_types=_tuple_strings(raw.get("data_types"), "data_types", DATA_TYPES),
        network_profiles=_tuple_strings(raw.get("network_profiles"), "network_profiles"),
        methods=_tuple_strings(raw.get("methods"), "methods", METHODS),
        surrogate=bool(raw.get("surrogate", True)),
        key_mode=key_mode,
        real_protocols=real,
    )


CONTENT_PARAMETERS: dict[str, tuple[float, float]] = {
    "compressible": (0.90, 2.0),
    "mixed": (0.55, 5.5),
    "incompressible": (0.02, 7.95),
}
