"""Validated project configuration loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import yaml

if TYPE_CHECKING:
    from sacf_rl.security import SecurityPolicy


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
    security_policy: SecurityPolicy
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
            "security_policy": self.security_policy.to_dict(),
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

    source_schema_version = _require_int(raw, "schema_version", 1)
    if source_schema_version not in (1, 2):
        raise ValueError("schema_version must be 1 or 2")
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

    from sacf_rl.data_plane.models import ApplicationCryptoProfile
    from sacf_rl.security import SecurityPolicy

    if source_schema_version == 1:
        crypto_raw = raw.get("crypto_profiles")
        if not isinstance(crypto_raw, list) or not crypto_raw or not all(isinstance(value, str) for value in crypto_raw):
            raise ValueError("crypto_profiles must be a non-empty string list")
        if len(crypto_raw) != len(set(value.upper() for value in crypto_raw)):
            raise ValueError("crypto_profiles contains duplicates")
        try:
            crypto_profiles = tuple(ApplicationCryptoProfile(value.upper()) for value in crypto_raw)
        except ValueError as exc:
            raise ValueError("crypto_profiles contains an unsupported profile") from exc
        security_policy = SecurityPolicy.from_legacy_level(
            _require_int(raw, "security_level", 0),
            _require_int(raw, "minimum_tag_bits", 0),
            crypto_profiles,
        )
    else:
        policy_raw = raw.get("security_policy")
        if not isinstance(policy_raw, Mapping):
            raise ValueError("schema-v2 configuration requires security_policy mapping")
        security_policy = SecurityPolicy.from_mapping(policy_raw)

    return ProjectConfig(
        schema_version=2,
        seed=seed,
        superblock_size=superblock_size,
        fragment_sizes=fragment_sizes,
        compression_levels=compression_levels,
        security_policy=security_policy,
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
