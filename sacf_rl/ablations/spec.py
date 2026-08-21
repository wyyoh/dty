"""Canonical definitions for the paper's nine ablations.

The specifications describe deployment-time transformations only.  They never
change the action/state schema, reward, or frozen model parameters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping

import yaml

from sacf_rl.control_plane.state import FEATURE_NAMES
from sacf_rl.common.config import ALLOWED_FRAGMENT_SIZES
from sacf_rl.data_plane.models import ApplicationCryptoProfile


SPEC_SCHEMA_VERSION = 1
CAMPAIGN_SCHEMA_VERSION = 1
SPEC_HASH_DOMAIN = "sacf-ablation-spec-v1"
REFERENCE_VARIANT = "Reference"
REFERENCE_POLICY = "Guarded-CQL"
ABLATION_VARIANTS = (
    "No-History",
    "No-Safety-Mask",
    "No-RiskGuard",
    "No-CQL",
    "Fixed-Fragment",
    "Fixed-Compression",
    "Fixed-Crypto",
    "No-content-feature",
    "No-protocol-telemetry",
)
DEPLOYABLE_VARIANTS = frozenset(set(ABLATION_VARIANTS) - {"No-Safety-Mask"})
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_CAMPAIGN_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


CONTENT_FEATURES = ("entropy_fraction", "compressibility")
PROTOCOL_TELEMETRY_FEATURES = (
    "log_goodput_bps",
    "log_send_rate_bps",
    "log_bandwidth_estimate_bps",
    "srtt_s",
    "min_rtt_s",
    "rttvar_s",
    "loss_rate",
    "reorder_rate",
    "duplicate_rate",
    "log_retransmissions",
    "log_timeout_count",
    "log_pto_count",
    "log_cwnd_bytes",
    "log_bytes_in_flight",
    "log_pacing_rate_bps",
    "log_delivery_rate_bps",
    "app_feedback_delay_s",
    "queue_delay_s",
)


def canonical_json_bytes(value: object) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _hash(value: object) -> str:
    return hashlib.sha256(
        SPEC_HASH_DOMAIN.encode("ascii") + b"\x00" + canonical_json_bytes(value)
    ).hexdigest()


@dataclass(frozen=True, slots=True)
class AblationSpec:
    """One immutable deployment or test-only intervention."""

    schema_version: int
    variant: str
    reference: str
    execution_class: str
    runtime_method: str
    model_source: str
    history_mode: str = "full"
    occluded_features: tuple[str, ...] = ()
    safety_mask_mode: str = "hard"
    risk_guard_mode: str = "enabled"
    fixed_fragment_size: int | None = None
    fixed_compression_id: int | None = None
    fixed_crypto_profile: str | None = None
    state_schema_mutated: bool = False
    action_schema_mutated: bool = False
    reward_mutated: bool = False
    retrain_model: bool = False

    def __post_init__(self) -> None:
        if self.schema_version != SPEC_SCHEMA_VERSION:
            raise ValueError("unsupported ablation specification schema")
        if self.variant not in {REFERENCE_VARIANT, *ABLATION_VARIANTS}:
            raise ValueError(f"unknown ablation variant: {self.variant}")
        if self.reference != REFERENCE_POLICY:
            raise ValueError("ablation reference must be Guarded-CQL")
        if self.execution_class not in {"linux_real_deployable", "surrogate_test_only"}:
            raise ValueError("invalid ablation execution class")
        if self.runtime_method not in {"Guarded", "OfflineQ"}:
            raise ValueError("invalid ablation runtime method")
        if self.model_source not in {"cql", "ppo"}:
            raise ValueError("invalid ablation model source")
        if self.history_mode not in {"full", "latest_only"}:
            raise ValueError("invalid history mode")
        if self.safety_mask_mode not in {"hard", "disabled_test_only"}:
            raise ValueError("invalid safety-mask mode")
        if self.risk_guard_mode not in {"enabled", "disabled"}:
            raise ValueError("invalid risk-guard mode")
        if any(name not in FEATURE_NAMES for name in self.occluded_features):
            raise ValueError("ablation occludes a feature outside the frozen state schema")
        if len(set(self.occluded_features)) != len(self.occluded_features):
            raise ValueError("ablation feature occlusions contain duplicates")
        if self.fixed_compression_id is not None and self.fixed_compression_id not in range(4):
            raise ValueError("fixed compression ID must remain inside the action schema")
        if self.fixed_fragment_size is not None and self.fixed_fragment_size not in ALLOWED_FRAGMENT_SIZES:
            raise ValueError("fixed fragment size must remain inside the action schema")
        if self.fixed_crypto_profile is not None:
            ApplicationCryptoProfile(self.fixed_crypto_profile)
        if any(
            (self.state_schema_mutated, self.action_schema_mutated, self.reward_mutated, self.retrain_model)
        ):
            raise ValueError("ablation must preserve schemas/reward and reuse frozen models")
        self._validate_semantics()

    def _validate_semantics(self) -> None:
        baseline: dict[str, object] = {
            "execution_class": "linux_real_deployable",
            "runtime_method": "Guarded",
            "model_source": "cql",
            "history_mode": "full",
            "occluded_features": (),
            "safety_mask_mode": "hard",
            "risk_guard_mode": "enabled",
            "fixed_fragment_size": None,
            "fixed_compression_id": None,
            "fixed_crypto_profile": None,
        }
        interventions: dict[str, dict[str, object]] = {
            REFERENCE_VARIANT: {},
            "No-History": {"history_mode": "latest_only"},
            "No-Safety-Mask": {
                "execution_class": "surrogate_test_only",
                "safety_mask_mode": "disabled_test_only",
            },
            "No-RiskGuard": {"runtime_method": "OfflineQ", "risk_guard_mode": "disabled"},
            "No-CQL": {"model_source": "ppo"},
            "Fixed-Fragment": {"fixed_fragment_size": self.fixed_fragment_size},
            "Fixed-Compression": {"fixed_compression_id": self.fixed_compression_id},
            "Fixed-Crypto": {"fixed_crypto_profile": self.fixed_crypto_profile},
            "No-content-feature": {"occluded_features": CONTENT_FEATURES},
            "No-protocol-telemetry": {"occluded_features": PROTOCOL_TELEMETRY_FEATURES},
        }
        expected = {**baseline, **interventions[self.variant]}
        for name, value in expected.items():
            if getattr(self, name) != value:
                raise ValueError(f"{self.variant} requires {name}={value!r}")
        if self.variant in DEPLOYABLE_VARIANTS | {REFERENCE_VARIANT}:
            if self.execution_class != "linux_real_deployable" or self.safety_mask_mode != "hard":
                raise ValueError(f"{self.variant} must retain the real hard-safety boundary")
        if self.variant == "Fixed-Fragment" and self.fixed_fragment_size is None:
            raise ValueError("Fixed-Fragment requires a fixed value")
        if self.variant == "Fixed-Compression" and self.fixed_compression_id is None:
            raise ValueError("Fixed-Compression requires a fixed value")
        if self.variant == "Fixed-Crypto" and self.fixed_crypto_profile is None:
            raise ValueError("Fixed-Crypto requires a fixed value")

    def unsigned_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["occluded_features"] = list(self.occluded_features)
        return payload

    @property
    def canonical_hash(self) -> str:
        return _hash(self.unsigned_dict())

    def to_dict(self) -> dict[str, object]:
        return {**self.unsigned_dict(), "canonical_hash": self.canonical_hash}

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> "AblationSpec":
        values = dict(raw)
        supplied_hash = values.pop("canonical_hash", None)
        values["occluded_features"] = tuple(values.get("occluded_features", ()))
        spec = cls(**values)  # type: ignore[arg-type]
        if supplied_hash is not None and supplied_hash != spec.canonical_hash:
            raise ValueError("ablation canonical hash differs from its contents")
        return spec


@dataclass(frozen=True, slots=True)
class AblationCampaignConfig:
    campaign_id: str
    base_experiment_config: Path
    variants: tuple[str, ...]
    fixed_fragment_size: int
    fixed_compression_id: int
    fixed_crypto_profile: str
    bootstrap_replicates: int


def load_ablation_campaign(path: str | Path) -> AblationCampaignConfig:
    source = Path(path).resolve()
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("schema_version") != CAMPAIGN_SCHEMA_VERSION:
        raise ValueError("unsupported ablation campaign schema")
    allowed = {
        "schema_version", "campaign_id", "base_experiment_config", "variants",
        "fixed_fragment_size", "fixed_compression_id", "fixed_crypto_profile",
        "bootstrap_replicates",
    }
    if set(raw) != allowed:
        raise ValueError(f"ablation campaign fields differ: {sorted(set(raw) ^ allowed)}")
    campaign_id = raw.get("campaign_id")
    variants = raw.get("variants")
    if not isinstance(campaign_id, str) or not _CAMPAIGN_ID.fullmatch(campaign_id):
        raise ValueError("invalid ablation campaign ID")
    if not isinstance(variants, list) or tuple(variants) != ABLATION_VARIANTS:
        raise ValueError("campaign must enumerate the nine canonical ablations exactly once")
    base = Path(str(raw["base_experiment_config"]))
    if not base.is_absolute():
        base = (source.parent / base).resolve()
    if not base.is_file():
        raise FileNotFoundError(base)
    fragment = raw["fixed_fragment_size"]
    compression = raw["fixed_compression_id"]
    crypto = str(raw["fixed_crypto_profile"])
    bootstrap = raw["bootstrap_replicates"]
    if not isinstance(fragment, int) or fragment not in ALLOWED_FRAGMENT_SIZES:
        raise ValueError("fixed_fragment_size must remain inside the action schema")
    if not isinstance(compression, int) or compression not in range(4):
        raise ValueError("fixed_compression_id must be in [0, 3]")
    ApplicationCryptoProfile(crypto)
    if not isinstance(bootstrap, int) or bootstrap < 100:
        raise ValueError("bootstrap_replicates must be at least 100")
    return AblationCampaignConfig(
        campaign_id=campaign_id,
        base_experiment_config=base,
        variants=tuple(variants),
        fixed_fragment_size=fragment,
        fixed_compression_id=compression,
        fixed_crypto_profile=crypto,
        bootstrap_replicates=bootstrap,
    )


def build_ablation_specs(config: AblationCampaignConfig) -> tuple[AblationSpec, ...]:
    common: dict[str, object] = {
        "schema_version": SPEC_SCHEMA_VERSION,
        "reference": REFERENCE_POLICY,
        "execution_class": "linux_real_deployable",
        "runtime_method": "Guarded",
        "model_source": "cql",
    }
    specs = [AblationSpec(variant=REFERENCE_VARIANT, **common)]
    specs.extend([
        AblationSpec(variant="No-History", history_mode="latest_only", **common),
        AblationSpec(
            schema_version=SPEC_SCHEMA_VERSION,
            variant="No-Safety-Mask",
            reference=REFERENCE_POLICY,
            execution_class="surrogate_test_only",
            runtime_method="Guarded",
            model_source="cql",
            safety_mask_mode="disabled_test_only",
        ),
        AblationSpec(
            variant="No-RiskGuard", runtime_method="OfflineQ", risk_guard_mode="disabled",
            **{key: value for key, value in common.items() if key != "runtime_method"},
        ),
        AblationSpec(
            variant="No-CQL", model_source="ppo",
            **{key: value for key, value in common.items() if key != "model_source"},
        ),
        AblationSpec(
            variant="Fixed-Fragment", fixed_fragment_size=config.fixed_fragment_size, **common
        ),
        AblationSpec(
            variant="Fixed-Compression", fixed_compression_id=config.fixed_compression_id, **common
        ),
        AblationSpec(
            variant="Fixed-Crypto", fixed_crypto_profile=config.fixed_crypto_profile, **common
        ),
        AblationSpec(variant="No-content-feature", occluded_features=CONTENT_FEATURES, **common),
        AblationSpec(
            variant="No-protocol-telemetry",
            occluded_features=PROTOCOL_TELEMETRY_FEATURES,
            **common,
        ),
    ])
    if tuple(spec.variant for spec in specs[1:]) != config.variants:
        raise RuntimeError("canonical ablation catalog order changed")
    hashes = [spec.canonical_hash for spec in specs]
    if len(set(hashes)) != len(hashes) or not all(_SHA256.fullmatch(value) for value in hashes):
        raise RuntimeError("ablation specifications do not have unique canonical hashes")
    return tuple(specs)


def write_spec(path: str | Path, spec: AblationSpec) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(spec.to_dict(), ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def load_spec(path: str | Path, *, require_real_deployable: bool = False) -> AblationSpec:
    raw: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("ablation specification must be a JSON object")
    spec = AblationSpec.from_dict(raw)
    if require_real_deployable and (
        spec.execution_class != "linux_real_deployable" or spec.safety_mask_mode != "hard"
    ):
        raise PermissionError(
            f"{spec.variant} is test-only and cannot enter a real protocol endpoint"
        )
    return spec
