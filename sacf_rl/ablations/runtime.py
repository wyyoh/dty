"""Safe deployment-time transforms for frozen-policy ablations."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Mapping

import numpy as np

from sacf_rl.ablations.spec import AblationSpec, load_spec
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import FEATURE_NAMES, StateBuilder
from sacf_rl.experiments.matrix_plan import domain_hash


DEPLOYABLE_ABLATION_ENV = "SACF_DEPLOYABLE_ABLATION_SPEC"
ABLATION_INVOCATION_HASH_DOMAIN = "sacf-deployable-ablation-invocation-v1"


def mask_hash(mask: np.ndarray) -> str:
    value = np.asarray(mask, dtype=np.bool_)
    if value.ndim != 1:
        raise ValueError("action mask must be one-dimensional")
    return hashlib.sha256(value.astype(np.uint8).tobytes()).hexdigest()


def ablation_invocation_hash(
    spec: AblationSpec,
    *,
    task_key: str,
    scenario_reference: Mapping[str, object],
) -> str:
    """Bind one canonical deployable spec to one frozen task and scenario."""

    if (
        len(task_key) != 64
        or any(character not in "0123456789abcdef" for character in task_key)
    ):
        raise ValueError("ablation task key must be a lowercase SHA-256 digest")
    if spec.execution_class != "linux_real_deployable" or spec.safety_mask_mode != "hard":
        raise PermissionError("only hard-safe deployable specs can receive a real invocation hash")
    required = (
        "scenario_id",
        "condition_hash",
        "condition_hash_domain",
        "netem_schedule_hash",
        "netem_schedule_hash_domain",
        "domain_label",
        "comparison_seed",
    )
    if set(scenario_reference) != set(required):
        raise ValueError("ablation scenario reference fields are incomplete")
    return domain_hash(
        ABLATION_INVOCATION_HASH_DOMAIN,
        {
            "task_key": task_key,
            "scenario": {name: scenario_reference[name] for name in required},
            "ablation": spec.to_dict(),
        },
    )


def validate_ablation_invocation_binding(
    spec: AblationSpec,
    *,
    task_key: str,
    scenario_reference: Mapping[str, object],
    supplied: Mapping[str, object],
) -> dict[str, object]:
    """Validate endpoint arguments and return publishable task-bound evidence."""

    expected_fields = {
        "ablation_spec_hash",
        "ablation_variant",
        "ablation_reference",
        "ablation_invocation_hash",
    }
    if set(supplied) != expected_fields or any(supplied[name] is None for name in expected_fields):
        raise PermissionError("deployable ablation requires a complete task-bound CLI binding")
    metadata = {
        "ablation_spec_hash": spec.canonical_hash,
        "ablation_variant": spec.variant,
        "ablation_reference": spec.reference,
    }
    if any(supplied[name] != value for name, value in metadata.items()):
        raise PermissionError("ablation CLI metadata differs from the authorized spec")
    expected_hash = ablation_invocation_hash(
        spec,
        task_key=task_key,
        scenario_reference=scenario_reference,
    )
    if supplied["ablation_invocation_hash"] != expected_hash:
        raise PermissionError("ablation invocation hash differs from task/scenario evidence")
    return {
        **metadata,
        "ablation_invocation_hash_domain": ABLATION_INVOCATION_HASH_DOMAIN,
        "ablation_invocation_hash": expected_hash,
        "task_key": task_key,
        "scenario_id": scenario_reference["scenario_id"],
        "condition_hash": scenario_reference["condition_hash"],
    }


@dataclass(frozen=True, slots=True)
class DeployableAblationRuntime:
    """Occlude frozen-policy inputs and clamp, never expand, hard-safe actions."""

    spec: AblationSpec
    state_builder: StateBuilder
    codec: ActionCodec

    def __post_init__(self) -> None:
        if self.spec.execution_class != "linux_real_deployable":
            raise PermissionError("test-only ablations cannot construct a deployable runtime")
        if self.spec.safety_mask_mode != "hard":
            raise PermissionError("real ablations must preserve hard safety masking")

    @property
    def metadata(self) -> dict[str, object]:
        return {
            "ablation_spec_hash": self.spec.canonical_hash,
            "ablation_variant": self.spec.variant,
            "ablation_reference": self.spec.reference,
        }

    def validate_invocation(
        self,
        *,
        runtime_method: str,
        cql_loaded: bool,
        ppo_loaded: bool,
        execution_scope: str,
    ) -> None:
        if execution_scope != "linux_three_namespace_netem":
            raise PermissionError(
                "deployable ablations require the Linux three-namespace netem scope"
            )
        if runtime_method != self.spec.runtime_method:
            raise ValueError(
                f"{self.spec.variant} requires runtime method {self.spec.runtime_method}, "
                f"received {runtime_method}"
            )
        if self.spec.model_source == "cql" and not cql_loaded:
            raise ValueError(f"{self.spec.variant} requires the frozen CQL candidate")
        if self.spec.model_source == "ppo" and (not ppo_loaded or cql_loaded):
            raise ValueError("No-CQL requires frozen PPO and prohibits a loaded CQL candidate")

    def transform_observation(self, observation: np.ndarray) -> np.ndarray:
        source = np.asarray(observation)
        if source.shape != (self.state_builder.observation_size,) or source.dtype != np.float32:
            raise ValueError("ablation observation differs from the frozen state schema")
        transformed = source.copy()
        feature_count = len(FEATURE_NAMES)
        row_width = feature_count * 2
        matrix = transformed.reshape(self.state_builder.history_length, row_width)
        if self.spec.history_mode == "latest_only" and self.state_builder.history_length > 1:
            matrix[:-1, :feature_count] = 0.0
            matrix[:-1, feature_count:] = 1.0
        for name in self.spec.occluded_features:
            index = FEATURE_NAMES.index(name)
            matrix[:, index] = 0.0
            matrix[:, feature_count + index] = 1.0
        if transformed.shape != source.shape or transformed.dtype != source.dtype:
            raise RuntimeError("input occlusion changed the frozen observation schema")
        if not np.all(np.isfinite(transformed)):
            raise RuntimeError("input occlusion emitted non-finite state")
        return transformed

    def transform_action_mask(self, base_mask: np.ndarray) -> np.ndarray:
        base = np.asarray(base_mask, dtype=np.bool_)
        if base.shape != (len(self.codec),) or not np.any(base):
            raise ValueError("base hard-safety mask is invalid")
        effective = base.copy()
        for action in self.codec.list_actions():
            retain = True
            if self.spec.fixed_fragment_size is not None:
                retain &= action.fragment_size == self.spec.fixed_fragment_size
            if self.spec.fixed_compression_id is not None:
                retain &= action.compression_id == self.spec.fixed_compression_id
            if self.spec.fixed_crypto_profile is not None:
                retain &= action.crypto_profile.value == self.spec.fixed_crypto_profile
            if not retain:
                effective[action.action_id] = False
        if np.any(effective & ~base):
            raise RuntimeError("deployment action clamp expanded the hard safety mask")
        if not np.any(effective):
            raise RuntimeError(
                f"{self.spec.variant} deployment clamp has no hard-safe action for this boundary"
            )
        return effective


def runtime_from_environment(
    state_builder: StateBuilder,
    codec: ActionCodec,
    *,
    environment: Mapping[str, str] | None = None,
) -> DeployableAblationRuntime | None:
    """Load only real-safe specs from the private endpoint environment hook."""

    environ = os.environ if environment is None else environment
    raw = environ.get(DEPLOYABLE_ABLATION_ENV)
    if raw is None:
        return None
    path = Path(raw).resolve()
    spec = load_spec(path, require_real_deployable=True)
    return DeployableAblationRuntime(spec, state_builder, codec)
