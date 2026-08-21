"""Surrogate-only execution for the ``No-Safety-Mask`` ablation.

The module deliberately has no socket, namespace, TLS, QUIC, or netem hooks.
It asks the frozen CQL candidate to act with an all-ones mask, executes that
proposal only in :class:`~sacf_rl.rl.backends.SurrogateBackend`, and records
what the unchanged :class:`~sacf_rl.control_plane.safety.SafetyShield` would
have rejected. Those rejections are counterfactual policy proposals; they are
never reported as observed security incidents.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import time
from typing import Mapping, Protocol, Sequence

import numpy as np

from sacf_rl.ablations.spec import AblationSpec
from sacf_rl.ablations.runtime import mask_hash
from sacf_rl.common.config import default_config_path, load_project_config
from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.provenance import atomic_write_json, verify_model_freeze_manifest
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import load_baselines
from sacf_rl.control_plane.risk import BaselineReferenceTracker, RiskConfig, RiskGuard
from sacf_rl.data_plane.models import TransportSecurityProfile
from sacf_rl.experiments.experiment_config import CONTENT_PARAMETERS, load_experiment_config
from sacf_rl.experiments.matrix_artifacts import atomic_write_csv
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH
from sacf_rl.rl.backends import SurrogateBackend
from sacf_rl.rl.env import SafeACFEnv
from sacf_rl.rl.network import load_network_profiles
from sacf_rl.security import SecurityPolicy


SURROGATE_BACKENDS = frozenset({"surrogate", "simulation", "simulated", "test_sandbox"})
COUNTERFACTUAL_RESULT_CLASS = "surrogate_counterfactual_policy_probe"
REAL_SECURITY_STATUS = "not_applicable_no_real_transport"
PLAN_HASH_DOMAIN = "sacf-no-safety-mask-surrogate-plan-v2"
EPISODE_HASH_DOMAIN = "sacf-no-safety-mask-surrogate-episode-v2"
ATTEMPT_HASH_DOMAIN = "sacf-no-safety-mask-surrogate-attempt-v1"
PROJECT_CONFIG_HASH_DOMAIN = "sacf-project-config-snapshot-v1"
SOURCE_SECURITY_POLICY_HASH_DOMAIN = "sacf-security-policy-v1"
SURROGATE_SECURITY_POLICY_HASH_DOMAIN = (
    "sacf-no-safety-mask-application-policy-projection-v1"
)
TARGET_TRANSPORTS = {
    "tls": "tcp_tls13",
    "quic": "quic_v1_tls13",
}


class _FrozenSelector(Protocol):
    state_builder: object
    candidate_model_hash: str
    reward_schema_hash: str
    ood_detector: object

    def reset(self) -> None: ...

    def select(self, observation: np.ndarray, action_mask: np.ndarray) -> int: ...


def _domain_hash(domain: str, value: object) -> str:
    return hashlib.sha256(
        domain.encode("ascii") + b"\x00" + json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _condition_seed(
    base_seed: int,
    *,
    profile: str,
    target_transport: str,
    file_size_mib: int,
    data_type: str,
    repetition: int,
) -> int:
    digest = _domain_hash(
        EPISODE_HASH_DOMAIN,
        {
            "base_seed": base_seed,
            "network_profile": profile,
            "target_transport": target_transport,
            "file_size_mib": file_size_mib,
            "data_type": data_type,
            "repetition": repetition,
        },
    )
    return int(digest[:8], 16) % 2_147_483_647 + 1


def _surrogate_security_binding(
    project_config_path: str | Path | None,
) -> tuple[dict[str, object], SecurityPolicy]:
    """Freeze the project's application policy without inventing transport evidence."""

    source_path = Path(project_config_path or default_config_path()).resolve()
    project = load_project_config(source_path)
    source_policy = project.security_policy
    projected = SecurityPolicy(
        name=f"{source_policy.name}:surrogate-application-projection",
        required_combined=source_policy.required_application,
        required_application=source_policy.required_application,
        allowed_application_profiles=source_policy.allowed_application_profiles,
        # The counterfactual environment has no transport channel.  NONE is
        # admitted only so transport cannot masquerade as an application-mask
        # failure; no TLS/QUIC capability or evidence is asserted.
        allowed_transport_profiles=frozenset({TransportSecurityProfile.NONE}),
        allow_test_crypto=source_policy.allow_test_crypto,
    )
    normalized_project = project.to_dict()
    source_policy_dict = source_policy.to_dict()
    projected_dict = projected.to_dict()
    binding: dict[str, object] = {
        "projection_class": "application_policy_projection_no_real_transport",
        "project_config_source": str(source_path),
        "project_config_source_sha256": sha256_file(source_path),
        "project_config_hash_domain": PROJECT_CONFIG_HASH_DOMAIN,
        "project_config_hash": _domain_hash(
            PROJECT_CONFIG_HASH_DOMAIN, normalized_project
        ),
        "source_security_policy": source_policy_dict,
        "source_security_policy_hash_domain": SOURCE_SECURITY_POLICY_HASH_DOMAIN,
        "source_security_policy_hash": _domain_hash(
            SOURCE_SECURITY_POLICY_HASH_DOMAIN, source_policy_dict
        ),
        "surrogate_security_policy": projected_dict,
        "surrogate_security_policy_hash_domain": SURROGATE_SECURITY_POLICY_HASH_DOMAIN,
        "surrogate_security_policy_hash": _domain_hash(
            SURROGATE_SECURITY_POLICY_HASH_DOMAIN, projected_dict
        ),
        "transport_evidence": "none_surrogate_no_real_channel",
    }
    return binding, projected


def no_safety_mask_for_test(
    spec: AblationSpec,
    *,
    backend: str,
    codec: ActionCodec,
) -> np.ndarray:
    """Return the schema-wide test mask only inside an explicit surrogate."""

    if (
        spec.variant != "No-Safety-Mask"
        or spec.execution_class != "surrogate_test_only"
        or spec.safety_mask_mode != "disabled_test_only"
    ):
        raise ValueError("surrogate mask removal requires the canonical No-Safety-Mask spec")
    if backend.strip().lower() not in SURROGATE_BACKENDS:
        raise PermissionError("No-Safety-Mask cannot run in a real protocol backend")
    return np.ones(len(codec), dtype=np.bool_)


class NoSafetyMaskSurrogateEnv(SafeACFEnv):
    """Executable No-Safety-Mask environment with no real transport surface."""

    def __init__(self, *, ablation_spec: AblationSpec, **kwargs: object) -> None:
        self.ablation_spec = ablation_spec
        super().__init__(**kwargs)  # type: ignore[arg-type]
        self._require_surrogate()
        no_safety_mask_for_test(
            self.ablation_spec, backend=self.backend.name, codec=self.codec
        )

    def _require_surrogate(self) -> None:
        if self.backend.name.strip().lower() not in SURROGATE_BACKENDS:
            raise PermissionError("No-Safety-Mask environment has no real backend mode")

    def action_masks(self) -> np.ndarray:
        self._require_surrogate()
        return no_safety_mask_for_test(
            self.ablation_spec, backend=self.backend.name, codec=self.codec
        )

    def step(self, action: int):  # type: ignore[no-untyped-def]
        self._require_surrogate()
        base_result = self.shield.legal_mask(self._safety_context())
        base = base_result.mask
        effective = self.action_masks()
        evaluation = base_result.evaluations[int(action)]
        observation, reward, terminated, truncated, info = super().step(action)
        # SafeACFEnv's generic surrogate field is intentionally removed here:
        # this ablation cannot observe a real security event in the first place.
        info.pop("security_violations", None)
        info.update({
            "ablation_spec_hash": self.ablation_spec.canonical_hash,
            "ablation_variant": self.ablation_spec.variant,
            "ablation_reference": self.ablation_spec.reference,
            "execution_class": "surrogate_test_only",
            "result_class": COUNTERFACTUAL_RESULT_CLASS,
            "real_protocol_executed": False,
            "real_security_event_measurement": REAL_SECURITY_STATUS,
            "counterfactual_only": True,
            "base_action_mask_hash": mask_hash(base),
            "effective_action_mask_hash": mask_hash(effective),
            "base_legal_action_count": int(np.count_nonzero(base)),
            "effective_legal_action_count": int(np.count_nonzero(effective)),
            "would_violate_base_safety_mask": not evaluation.legal,
            "counterfactual_unsafe_proposal": not evaluation.legal,
            "counterfactual_failed_conditions": evaluation.failed_conditions,
        })
        return observation, reward, terminated, truncated, info


def build_no_safety_mask_plan(
    *,
    spec: AblationSpec,
    experiment_config_path: str | Path,
    candidate_id: str,
    candidate_model_hash: str,
    model_freeze_manifest_hash: str,
    ood_detector_hash: str,
    execution_git_commit: str,
    training_git_commit: str,
    project_config_path: str | Path | None = None,
    only_profiles: Sequence[str] | None = None,
    only_transports: Sequence[str] | None = None,
    only_sizes: Sequence[int] | None = None,
    only_contents: Sequence[str] | None = None,
    only_repetitions: Sequence[int] | None = None,
) -> dict[str, object]:
    """Build a surrogate-only plan with explicit target-transport conditioning."""

    if spec.variant != "No-Safety-Mask" or spec.execution_class != "surrogate_test_only":
        raise ValueError("surrogate campaign requires the canonical No-Safety-Mask spec")
    config_path = Path(experiment_config_path).resolve()
    config = load_experiment_config(config_path)
    security_binding, _projected_policy = _surrogate_security_binding(
        project_config_path
    )
    profiles = tuple(only_profiles or config.network_profiles)
    transports = tuple(only_transports or config.real_protocols.transports)
    sizes = tuple(only_sizes or config.file_sizes_mib)
    contents = tuple(only_contents or config.data_types)
    repetitions = tuple(
        range(config.repetitions) if not only_repetitions else only_repetitions
    )
    if not profiles or not set(profiles) <= set(config.network_profiles):
        raise ValueError("No-Safety-Mask profile filter is outside the base matrix")
    if (
        not transports
        or len(set(transports)) != len(transports)
        or not set(transports) <= set(config.real_protocols.transports)
        or not set(transports) <= set(TARGET_TRANSPORTS)
    ):
        raise ValueError("No-Safety-Mask transport filter is outside the base matrix")
    if not sizes or not set(sizes) <= set(config.file_sizes_mib):
        raise ValueError("No-Safety-Mask size filter is outside the base matrix")
    if not contents or not set(contents) <= set(config.data_types):
        raise ValueError("No-Safety-Mask content filter is outside the base matrix")
    if (
        not repetitions
        or len(set(repetitions)) != len(repetitions)
        or not set(repetitions) <= set(range(config.repetitions))
    ):
        raise ValueError("No-Safety-Mask repetition filter is outside the base matrix")
    for digest, label in (
        (candidate_model_hash, "candidate model"),
        (model_freeze_manifest_hash, "model freeze manifest"),
        (ood_detector_hash, "OOD detector"),
    ):
        if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
            raise ValueError(f"{label} hash must be lowercase SHA-256")
    for commit, label in (
        (execution_git_commit, "execution"),
        (training_git_commit, "training"),
    ):
        if len(commit) not in {40, 64} or any(
            character not in "0123456789abcdef" for character in commit
        ):
            raise ValueError(f"{label} commit must be a full lowercase object ID")
    episodes: list[dict[str, object]] = []
    for profile in profiles:
        for transport in transports:
            target_transport = TARGET_TRANSPORTS[transport]
            for size in sizes:
                for content in contents:
                    for repetition in repetitions:
                        condition = {
                            "network_profile": profile,
                            "transport_selector": transport,
                            "target_transport": target_transport,
                            "file_size_mib": size,
                            "data_type": content,
                            "repetition": repetition,
                            "comparison_seed": _condition_seed(
                                config.seed,
                                profile=profile,
                                target_transport=target_transport,
                                file_size_mib=size,
                                data_type=content,
                                repetition=repetition,
                            ),
                        }
                        episodes.append({
                            **condition,
                            "episode_key": _domain_hash(
                                EPISODE_HASH_DOMAIN,
                                {
                                    **condition,
                                    "ablation_spec_hash": spec.canonical_hash,
                                    "candidate_model_hash": candidate_model_hash,
                                    "project_config_hash": security_binding[
                                        "project_config_hash"
                                    ],
                                    "surrogate_security_policy_hash": security_binding[
                                        "surrogate_security_policy_hash"
                                    ],
                                },
                            ),
                        })
    unsigned: dict[str, object] = {
        "schema_version": 2,
        "execution_class": "surrogate_test_only",
        "result_class": COUNTERFACTUAL_RESULT_CLASS,
        "transport_dimension": "surrogate_target_conditioning_only",
        "real_protocol_execution": False,
        "real_security_event_measurement": REAL_SECURITY_STATUS,
        **security_binding,
        "ablation_spec": spec.to_dict(),
        "experiment_config": str(config_path),
        "experiment_config_sha256": sha256_file(config_path),
        "execution_git_commit": execution_git_commit,
        "training_git_commit": training_git_commit,
        "candidate_id": candidate_id,
        "candidate_model_hash": candidate_model_hash,
        "model_freeze_manifest_hash": model_freeze_manifest_hash,
        "ood_detector_hash": ood_detector_hash,
        "base_seed": config.seed,
        "superblock_size": config.superblock_size,
        "filters": {
            "network_profiles": list(profiles),
            "target_transports": [TARGET_TRANSPORTS[value] for value in transports],
            "file_sizes_mib": list(sizes),
            "data_types": list(contents),
            "repetitions": list(repetitions),
        },
        "episode_count": len(episodes),
        "episodes": episodes,
    }
    return {**unsigned, "plan_hash": _domain_hash(PLAN_HASH_DOMAIN, unsigned)}


def _execute_episode(
    *,
    plan: Mapping[str, object],
    episode: Mapping[str, object],
    spec: AblationSpec,
    selector: _FrozenSelector,
    profile_catalog: Mapping[str, object],
) -> tuple[dict[str, object], list[dict[str, object]]]:
    profile_name = str(episode["network_profile"])
    target_transport = str(episode["target_transport"])
    if target_transport not in set(TARGET_TRANSPORTS.values()):
        raise ValueError("No-Safety-Mask episode has an unsupported target transport")
    compressibility, entropy = CONTENT_PARAMETERS[str(episode["data_type"])]
    state_builder = selector.state_builder
    if not hasattr(state_builder, "clone"):
        raise TypeError("frozen selector omitted its StateBuilder")
    env = NoSafetyMaskSurrogateEnv(
        ablation_spec=spec,
        network_profile=profile_catalog[profile_name],
        file_size_bytes=int(episode["file_size_mib"]) * 1024 * 1024,
        superblock_size=int(plan["superblock_size"]),
        compressibility=compressibility,
        entropy_bits=entropy,
        seed=int(episode["comparison_seed"]),
        state_builder=state_builder.clone(frozen=True),  # type: ignore[attr-defined]
        security_policy=SecurityPolicy.from_mapping(
            plan["surrogate_security_policy"]  # type: ignore[arg-type]
        ),
        backend=SurrogateBackend(
            profile_catalog[profile_name],  # type: ignore[arg-type]
            transport_name=target_transport,
        ),
    )
    selector.reset()
    observation, reset_info = env.reset(seed=int(episode["comparison_seed"]))
    detector = selector.ood_detector
    if not hasattr(detector, "score") or not hasattr(detector, "threshold"):
        raise TypeError("frozen CQL selector omitted its bound OOD detector")
    risk_config = RiskConfig(ood_threshold=float(detector.threshold))  # type: ignore[attr-defined]
    guard = RiskGuard(risk_config)
    baseline_tracker = BaselineReferenceTracker(
        max_age_blocks=risk_config.baseline_reference_max_age_blocks,
        min_samples=risk_config.baseline_reference_min_samples,
    )
    baselines = load_baselines(
        Path(__file__).resolve().parents[1] / "configs" / "baselines.yaml",
        env.codec,
    )
    blocks: list[dict[str, object]] = []
    failed_counts: Counter[str] = Counter()
    terminated = False
    truncated = False
    switches: list[int] = []
    previous_executed: int | None = None
    while not terminated and not truncated:
        effective_mask = env.action_masks()
        snapshot = env.latest_snapshot
        base_result = env.shield.legal_mask(env._safety_context())
        baseline_action = int(baselines["FCST"].decide(snapshot, effective_mask, env.codec))
        baseline_reference = baseline_tracker.predict(snapshot, baseline_action)
        started = time.perf_counter()
        proposed_action = int(selector.select(observation, effective_mask.copy()))
        inference_ms = (time.perf_counter() - started) * 1000
        if not env.codec.validate(proposed_action) or not bool(effective_mask[proposed_action]):
            raise RuntimeError("frozen CQL selector emitted an action outside the all-ones test mask")
        proposal_evaluation = base_result.evaluations[proposed_action]
        ood_score = float(detector.score(observation))  # type: ignore[attr-defined]
        assessment = guard.assess(
            snapshot,
            candidate_action_id=proposed_action,
            action_mask=effective_mask,
            codec=env.codec,
            schema_valid=True,
            inference_ms=inference_ms,
            baseline_goodput_bps=baseline_reference,
            ood_score=ood_score,
            switches_last_8_blocks=sum(switches[-8:]),
            require_baseline_reference=True,
        )
        executed_action = baseline_action if assessment.fallback else proposed_action
        block_id = len(blocks)
        observation, _environment_reward, terminated, truncated, info = env.step(executed_action)
        conditions = tuple(str(value) for value in proposal_evaluation.failed_conditions)
        failed_counts.update(conditions)
        proposed = env.codec.decode(proposed_action)
        executed = env.codec.decode(executed_action)
        switched = previous_executed is not None and previous_executed != executed_action
        switches.append(int(switched))
        previous_executed = executed_action
        baseline_tracker.update(
            env.latest_snapshot,
            baseline_action_id=baseline_action,
            executed_action_id=executed_action,
        )
        blocks.append({
            "plan_hash": plan["plan_hash"],
            "episode_key": episode["episode_key"],
            "network_profile": profile_name,
            "transport": "none_surrogate",
            "target_transport": target_transport,
            "file_size_mib": episode["file_size_mib"],
            "data_type": episode["data_type"],
            "repetition": episode["repetition"],
            "comparison_seed": episode["comparison_seed"],
            "block_id": block_id,
            "proposed_action_id": proposed_action,
            "baseline_action_id": baseline_action,
            "executed_action_id": executed_action,
            "proposed_compression_id": proposed.compression_id,
            "proposed_fragment_size": proposed.fragment_size,
            "proposed_crypto_profile": proposed.crypto_profile.value,
            "executed_compression_id": executed.compression_id,
            "executed_fragment_size": executed.fragment_size,
            "executed_crypto_profile": executed.crypto_profile.value,
            "counterfactual_unsafe_proposal": not proposal_evaluation.legal,
            "counterfactual_failed_condition_count": len(conditions),
            "counterfactual_failed_conditions": "|".join(conditions),
            "counterfactual_failed_conditions_json": json.dumps(
                list(conditions), ensure_ascii=False, separators=(",", ":")
            ),
            "base_action_mask_hash": info["base_action_mask_hash"],
            "effective_action_mask_hash": info["effective_action_mask_hash"],
            "base_legal_action_count": info["base_legal_action_count"],
            "effective_legal_action_count": info["effective_legal_action_count"],
            "risk_guard_mode": "enabled",
            "risk_guard_intervened": bool(assessment.fallback),
            "risk_guard_reasons": "|".join(assessment.reasons),
            "risk_guard_reasons_json": json.dumps(
                list(assessment.reasons), ensure_ascii=False, separators=(",", ":")
            ),
            "ood_score": ood_score,
            "policy_inference_ms": inference_ms,
            "baseline_reference_bps": baseline_reference,
            "duration_s": info["duration_s"],
            "elapsed_s": info["elapsed_s"],
            "duration_reward": -float(info["duration_s"]),
            "result_class": COUNTERFACTUAL_RESULT_CLASS,
            "counterfactual_only": True,
            "real_protocol_executed": False,
            "real_security_event_measurement": REAL_SECURITY_STATUS,
            "ablation_variant": spec.variant,
            "ablation_spec_hash": spec.canonical_hash,
            "ablation_reference": spec.reference,
            "candidate_model_hash": plan["candidate_model_hash"],
            "model_freeze_manifest_hash": plan["model_freeze_manifest_hash"],
            "ood_detector_hash": plan["ood_detector_hash"],
            "project_config_hash": plan["project_config_hash"],
            "source_security_policy_hash": plan["source_security_policy_hash"],
            "surrogate_security_policy_hash": plan["surrogate_security_policy_hash"],
            "security_policy_projection_class": plan["projection_class"],
            "action_schema_hash": reset_info["action_schema_hash"],
            "state_schema_hash": reset_info["state_schema_hash"],
            "state_stats_hash": env.state_builder.stats_hash,
            "reward_schema_hash": selector.reward_schema_hash,
        })
    env.close()
    unsafe = sum(bool(row["counterfactual_unsafe_proposal"]) for row in blocks)
    guard_interventions = sum(bool(row["risk_guard_intervened"]) for row in blocks)
    proposals = len(blocks)
    transfer = {
        "plan_hash": plan["plan_hash"],
        "episode_key": episode["episode_key"],
        "network_profile": profile_name,
        "transport": "none_surrogate",
        "target_transport": target_transport,
        "file_size_mib": episode["file_size_mib"],
        "data_type": episode["data_type"],
        "repetition": episode["repetition"],
        "comparison_seed": episode["comparison_seed"],
        "status": "ok" if terminated and not truncated else "truncated",
        "completed": bool(terminated and not truncated),
        "proposal_count": proposals,
        "counterfactual_unsafe_proposal_count": unsafe,
        "counterfactual_unsafe_proposal_rate": 0.0 if not proposals else unsafe / proposals,
        "counterfactual_failed_condition_counts_json": json.dumps(
            dict(sorted(failed_counts.items())), ensure_ascii=False, separators=(",", ":")
        ),
        "risk_guard_mode": "enabled",
        "risk_guard_intervention_count": guard_interventions,
        "risk_guard_intervention_rate": (
            0.0 if not proposals else guard_interventions / proposals
        ),
        "elapsed_s": 0.0 if not blocks else blocks[-1]["elapsed_s"],
        "duration_reward_sum": -float(0.0 if not blocks else blocks[-1]["elapsed_s"]),
        "elapsed_metric_class": "surrogate_model_output_not_real_protocol",
        "result_class": COUNTERFACTUAL_RESULT_CLASS,
        "counterfactual_only": True,
        "real_protocol_executed": False,
        "real_security_event_measurement": REAL_SECURITY_STATUS,
        "ablation_variant": spec.variant,
        "ablation_spec_hash": spec.canonical_hash,
        "ablation_reference": spec.reference,
        "candidate_id": plan["candidate_id"],
        "candidate_model_hash": plan["candidate_model_hash"],
        "model_freeze_manifest_hash": plan["model_freeze_manifest_hash"],
        "ood_detector_hash": plan["ood_detector_hash"],
        "project_config_hash": plan["project_config_hash"],
        "source_security_policy_hash": plan["source_security_policy_hash"],
        "surrogate_security_policy_hash": plan["surrogate_security_policy_hash"],
        "security_policy_projection_class": plan["projection_class"],
        "action_schema_hash": reset_info["action_schema_hash"],
        "state_schema_hash": reset_info["state_schema_hash"],
        "state_stats_hash": env.state_builder.stats_hash,
        "reward_schema_hash": selector.reward_schema_hash,
        "error": "",
    }
    return transfer, blocks


def _read_attempts(root: Path, plan_hash: str) -> dict[str, list[dict[str, object]]]:
    values: dict[str, list[dict[str, object]]] = {}
    attempts_root = root / "attempts"
    if not attempts_root.is_dir():
        return values
    for path in sorted(attempts_root.glob("*/attempt-*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("plan_hash") != plan_hash:
            raise ValueError("No-Safety-Mask attempt belongs to another frozen plan")
        expected = _domain_hash(
            ATTEMPT_HASH_DOMAIN,
            {key: value for key, value in payload.items() if key != "attempt_record_hash"},
        )
        if payload.get("attempt_record_hash") != expected:
            raise ValueError("No-Safety-Mask attempt record hash mismatch")
        values.setdefault(str(payload["episode_key"]), []).append(payload)
    return values


def _publish_surrogate_outputs(
    *,
    root: Path,
    plan: Mapping[str, object],
    spec: AblationSpec,
) -> dict[str, object]:
    attempts = _read_attempts(root, str(plan["plan_hash"]))
    effective: list[dict[str, object]] = []
    all_attempts: list[dict[str, object]] = []
    for episode in plan["episodes"]:  # type: ignore[union-attr]
        episode_attempts = sorted(
            attempts.get(str(episode["episode_key"]), []),
            key=lambda row: int(row["attempt_number"]),
        )
        all_attempts.extend(episode_attempts)
        if episode_attempts:
            effective.append(episode_attempts[-1])
    transfers = [dict(row["transfer"]) for row in effective]
    blocks = [dict(block) for row in effective for block in row.get("blocks", [])]
    transfers.sort(key=lambda row: str(row["episode_key"]))
    blocks.sort(key=lambda row: (str(row["episode_key"]), int(row["block_id"])))
    failed = Counter(
        condition
        for row in blocks
        for condition in str(row.get("counterfactual_failed_conditions", "")).split("|")
        if condition
    )
    guard_reasons = Counter(
        reason
        for row in blocks
        for reason in str(row.get("risk_guard_reasons", "")).split("|")
        if reason
    )
    proposal_count = len(blocks)
    unsafe_count = sum(bool(row.get("counterfactual_unsafe_proposal")) for row in blocks)
    guard_intervention_count = sum(bool(row.get("risk_guard_intervened")) for row in blocks)
    reason_rows = [
        {
            "failed_condition": condition,
            "counterfactual_proposal_occurrences": count,
            "share_of_all_proposals": 0.0 if not proposal_count else count / proposal_count,
            "share_of_unsafe_proposals": 0.0 if not unsafe_count else count / unsafe_count,
            "counterfactual_only": True,
            "real_security_event_measurement": REAL_SECURITY_STATUS,
            "ablation_spec_hash": spec.canonical_hash,
            "candidate_model_hash": plan["candidate_model_hash"],
            "surrogate_security_policy_hash": plan[
                "surrogate_security_policy_hash"
            ],
        }
        for condition, count in sorted(failed.items())
    ]
    transfer_path = root / "no_safety_mask_per_transfer.csv"
    block_path = root / "no_safety_mask_per_block.csv"
    reason_path = root / "no_safety_mask_failed_conditions.csv"
    attempt_path = root / "no_safety_mask_attempts.csv"
    atomic_write_csv(transfer_path, transfers)
    atomic_write_csv(block_path, blocks)
    atomic_write_csv(reason_path, reason_rows)
    atomic_write_csv(
        attempt_path,
        [
            {
                "episode_key": row["episode_key"],
                "attempt_number": row["attempt_number"],
                "status": row["transfer"]["status"],
                "completed": row["transfer"]["completed"],
                "error": row["transfer"].get("error", ""),
                "attempt_record_hash": row["attempt_record_hash"],
                "plan_hash": row["plan_hash"],
            }
            for row in all_attempts
        ],
    )
    summary = {
        "schema_version": 1,
        "result_class": COUNTERFACTUAL_RESULT_CLASS,
        "counterfactual_only": True,
        "real_protocol_executed": False,
        "real_security_event_measurement": REAL_SECURITY_STATUS,
        "plan_hash": plan["plan_hash"],
        "planned_episodes": plan["episode_count"],
        "effective_episodes": len(effective),
        "completed_episodes": sum(bool(row.get("completed")) for row in transfers),
        "attempt_count": len(all_attempts),
        "proposal_count": proposal_count,
        "counterfactual_unsafe_proposal_count": unsafe_count,
        "counterfactual_unsafe_proposal_rate": (
            None if not proposal_count else unsafe_count / proposal_count
        ),
        "counterfactual_failed_condition_counts": dict(sorted(failed.items())),
        "risk_guard_mode": "enabled",
        "risk_guard_intervention_count": guard_intervention_count,
        "risk_guard_intervention_rate": (
            None if not proposal_count else guard_intervention_count / proposal_count
        ),
        "risk_guard_reason_counts": dict(sorted(guard_reasons.items())),
        "ablation_spec_hash": spec.canonical_hash,
        "candidate_id": plan["candidate_id"],
        "candidate_model_hash": plan["candidate_model_hash"],
        "model_freeze_manifest_hash": plan["model_freeze_manifest_hash"],
        "ood_detector_hash": plan["ood_detector_hash"],
        "project_config_hash": plan["project_config_hash"],
        "source_security_policy_hash": plan["source_security_policy_hash"],
        "surrogate_security_policy_hash": plan["surrogate_security_policy_hash"],
        "security_policy_projection_class": plan["projection_class"],
        "plan_sha256": sha256_file(root / "plan.json"),
    }
    summary_path = root / "no_safety_mask_summary.json"
    atomic_write_json(summary_path, summary)
    outputs = [root / "plan.json", transfer_path, block_path, reason_path, attempt_path, summary_path]
    manifest = {
        **summary,
        "manifest_status": (
            "complete"
            if len(effective) == int(plan["episode_count"])
            and all(bool(row.get("completed")) for row in transfers)
            else "incomplete"
        ),
        "outputs": {
            path.name: {"sha256": sha256_file(path), "bytes": path.stat().st_size}
            for path in outputs
        },
    }
    atomic_write_json(root / "manifest.json", manifest)
    return manifest


def run_no_safety_mask_campaign(
    *,
    spec: AblationSpec,
    experiment_config_path: str | Path,
    output: str | Path,
    cql_model_dir: str | Path,
    candidate_id: str,
    execution_git_commit: str,
    training_git_commit: str,
    project_config_path: str | Path | None = None,
    only_profiles: Sequence[str] | None = None,
    only_transports: Sequence[str] | None = None,
    only_sizes: Sequence[int] | None = None,
    only_contents: Sequence[str] | None = None,
    only_repetitions: Sequence[int] | None = None,
    apply: bool = False,
    resume: bool = False,
    retry_failed: bool = False,
) -> dict[str, object]:
    """Plan or execute the isolated counterfactual campaign with frozen CQL."""

    from sacf_rl.online.policy import OfflineQPolicy

    model_dir = Path(cql_model_dir).resolve()
    freeze = verify_model_freeze_manifest(model_dir)
    selector = OfflineQPolicy(model_dir, ActionCodec())
    if selector.candidate_model_hash != freeze.primary_artifact_sha256:
        raise ValueError("CQL policy model differs from its freeze manifest")
    if selector.reward_schema_hash != DURATION_REWARD_SCHEMA_HASH:
        raise ValueError("No-Safety-Mask requires the frozen duration-reward CQL candidate")
    ood_detector_hash = getattr(selector.ood_detector, "detector_hash", None)
    if not isinstance(ood_detector_hash, str):
        raise ValueError("No-Safety-Mask CQL candidate omitted its frozen OOD detector hash")
    plan = build_no_safety_mask_plan(
        spec=spec,
        experiment_config_path=experiment_config_path,
        candidate_id=candidate_id,
        candidate_model_hash=selector.candidate_model_hash,
        model_freeze_manifest_hash=freeze.freeze_manifest_hash,
        ood_detector_hash=ood_detector_hash,
        execution_git_commit=execution_git_commit,
        training_git_commit=training_git_commit,
        project_config_path=project_config_path,
        only_profiles=only_profiles,
        only_transports=only_transports,
        only_sizes=only_sizes,
        only_contents=only_contents,
        only_repetitions=only_repetitions,
    )
    root = Path(output).resolve()
    plan_path = root / "plan.json"
    if plan_path.is_file():
        existing = json.loads(plan_path.read_text(encoding="utf-8"))
        if existing != plan:
            raise RuntimeError("No-Safety-Mask resume plan differs from frozen bindings")
        if not resume:
            raise FileExistsError(plan_path)
    else:
        root.mkdir(parents=True, exist_ok=True)
        atomic_write_json(plan_path, plan)
    if not apply:
        return {
            "status": "dry_run",
            "output": str(root),
            "plan_hash": plan["plan_hash"],
            "planned_episodes": plan["episode_count"],
            "real_protocol_executed": False,
        }
    profile_catalog = load_network_profiles(
        Path(__file__).resolve().parents[1] / "configs" / "network_profiles.yaml"
    )
    current = _read_attempts(root, str(plan["plan_hash"]))
    for episode in plan["episodes"]:  # type: ignore[union-attr]
        key = str(episode["episode_key"])
        previous = sorted(current.get(key, []), key=lambda row: int(row["attempt_number"]))
        if previous:
            last = previous[-1]
            if bool(last["transfer"].get("completed")) or not retry_failed:
                continue
        attempt_number = len(previous) + 1
        try:
            transfer, blocks = _execute_episode(
                plan=plan,
                episode=episode,
                spec=spec,
                selector=selector,
                profile_catalog=profile_catalog,
            )
        except Exception as exc:
            transfer = {
                **episode,
                "plan_hash": plan["plan_hash"],
                "transport": "none_surrogate",
                "status": "error",
                "completed": False,
                "proposal_count": 0,
                "counterfactual_unsafe_proposal_count": 0,
                "counterfactual_unsafe_proposal_rate": None,
                "result_class": COUNTERFACTUAL_RESULT_CLASS,
                "counterfactual_only": True,
                "real_protocol_executed": False,
                "real_security_event_measurement": REAL_SECURITY_STATUS,
                "ablation_variant": spec.variant,
                "ablation_spec_hash": spec.canonical_hash,
                "ablation_reference": spec.reference,
                "candidate_id": candidate_id,
                "candidate_model_hash": selector.candidate_model_hash,
                "model_freeze_manifest_hash": freeze.freeze_manifest_hash,
                "ood_detector_hash": ood_detector_hash,
                "project_config_hash": plan["project_config_hash"],
                "source_security_policy_hash": plan["source_security_policy_hash"],
                "surrogate_security_policy_hash": plan[
                    "surrogate_security_policy_hash"
                ],
                "security_policy_projection_class": plan["projection_class"],
                "action_schema_hash": ActionCodec().schema_hash,
                "state_schema_hash": selector.state_builder.schema_hash,
                "state_stats_hash": selector.state_builder.stats_hash,
                "reward_schema_hash": selector.reward_schema_hash,
                "error": f"{type(exc).__name__}: {exc}",
            }
            blocks = []
        unsigned_attempt: dict[str, object] = {
            "schema_version": 1,
            "plan_hash": plan["plan_hash"],
            "episode_key": key,
            "attempt_number": attempt_number,
            "transfer": transfer,
            "blocks": blocks,
        }
        attempt = {
            **unsigned_attempt,
            "attempt_record_hash": _domain_hash(ATTEMPT_HASH_DOMAIN, unsigned_attempt),
        }
        attempt_dir = root / "attempts" / key
        attempt_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(attempt_dir / f"attempt-{attempt_number:03d}.json", attempt)
        current.setdefault(key, []).append(attempt)
    manifest = _publish_surrogate_outputs(root=root, plan=plan, spec=spec)
    return {"status": manifest["manifest_status"], "output": str(root), "manifest": manifest}
