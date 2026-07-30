"""Validated project configuration loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml


ALLOWED_FRAGMENT_SIZES = (4096, 16384, 65536, 262144, 1048576, 4194304)
ALLOWED_SUPERBLOCK_SIZES = (1048576, 2097152, 4194304, 8388608)


@dataclass(frozen=True, slots=True)
class ProjectConfig:
    """Core cross-component settings used by data and control planes."""

    schema_version: int
    seed: int
    superblock_size: int
    fragment_sizes: tuple[int, ...]
    compression_levels: Mapping[int, int]
    crypto_profiles: tuple[str, ...]
    security_level: int
    minimum_tag_bits: int
    decision_cooldown_blocks: int
    max_memory_mib: int

    def to_dict(self) -> dict[str, Any]:
        """Return a stable serializable mapping."""

        return {
            "schema_version": self.schema_version,
            "seed": self.seed,
            "superblock_size": self.superblock_size,
            "fragment_sizes": list(self.fragment_sizes),
            "compression_levels": dict(self.compression_levels),
            "crypto_profiles": list(self.crypto_profiles),
            "security_level": self.security_level,
            "minimum_tag_bits": self.minimum_tag_bits,
            "decision_cooldown_blocks": self.decision_cooldown_blocks,
            "max_memory_mib": self.max_memory_mib,
        }


def _require_int(raw: Mapping[str, Any], key: str, minimum: int = 0) -> int:
    value = raw.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}")
    return value


def validate_project_config(raw: Mapping[str, Any]) -> ProjectConfig:
    """Validate external YAML before any transfer or training uses it."""

    schema_version = _require_int(raw, "schema_version", 1)
    seed = _require_int(raw, "seed", 0)
    superblock_size = _require_int(raw, "superblock_size", 1)
    if superblock_size not in ALLOWED_SUPERBLOCK_SIZES:
        raise ValueError(f"unsupported superblock_size: {superblock_size}")

    fragment_values = raw.get("fragment_sizes")
    if not isinstance(fragment_values, list) or not fragment_values:
        raise ValueError("fragment_sizes must be a non-empty list")
    fragment_sizes = tuple(int(value) for value in fragment_values)
    if len(set(fragment_sizes)) != len(fragment_sizes):
        raise ValueError("fragment_sizes contains duplicates")
    if any(value not in ALLOWED_FRAGMENT_SIZES for value in fragment_sizes):
        raise ValueError("fragment_sizes contains an unsupported size")

    compression_raw = raw.get("compression_levels")
    if not isinstance(compression_raw, Mapping):
        raise ValueError("compression_levels must map logical IDs to zstd levels")
    compression_levels = {int(key): int(value) for key, value in compression_raw.items()}
    if set(compression_levels) != {0, 1, 2, 3} or compression_levels[0] != 0:
        raise ValueError("compression_levels must define logical levels 0..3; level 0 is no compression")

    crypto_raw = raw.get("crypto_profiles")
    if not isinstance(crypto_raw, list) or not crypto_raw:
        raise ValueError("crypto_profiles must be a non-empty list")
    crypto_profiles = tuple(str(value).upper() for value in crypto_raw)

    return ProjectConfig(
        schema_version=schema_version,
        seed=seed,
        superblock_size=superblock_size,
        fragment_sizes=fragment_sizes,
        compression_levels=compression_levels,
        crypto_profiles=crypto_profiles,
        security_level=_require_int(raw, "security_level", 0),
        minimum_tag_bits=_require_int(raw, "minimum_tag_bits", 0),
        decision_cooldown_blocks=_require_int(raw, "decision_cooldown_blocks", 0),
        max_memory_mib=_require_int(raw, "max_memory_mib", 1),
    )


def default_config_path() -> Path:
    """Return the packaged default configuration path."""

    return Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


def load_project_config(path: str | Path | None = None) -> ProjectConfig:
    """Load and validate a YAML project configuration."""

    config_path = Path(path) if path is not None else default_config_path()
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, Mapping):
        raise ValueError(f"configuration root must be a mapping: {config_path}")
    return validate_project_config(raw)

