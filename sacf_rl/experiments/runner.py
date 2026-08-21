"""Unified, source-backed SACF-RL experiment runner."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import statistics

import numpy as np
import psutil
import yaml

from sacf_rl.common.capabilities import detect_capabilities
from sacf_rl.common.config import load_project_config
from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.jsonlog import JsonEventLogger
from sacf_rl.common.optional_dependencies import optional_version
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import load_baselines
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.data_plane.key_provider import experiment_key_provider
from sacf_rl.data_plane.models import TransportSecurityProfile
from sacf_rl.experiments.experiment_config import CONTENT_PARAMETERS, ExperimentConfig, load_experiment_config
from sacf_rl.experiments.experiment_methods import ExperimentMethodSelector, MethodUnavailable
from sacf_rl.experiments.experiment_output import summarize_transfers, write_csv, write_report
from sacf_rl.experiments.real_policy import RealPolicySessionBuilder
from sacf_rl.experiments.tls_transfer import run_tls_loopback_transfer
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH, TrajectoryBuffer
from sacf_rl.online.policy import OfflineQPolicy
from sacf_rl.rl.backends import SurrogateBackend
from sacf_rl.rl.behavior_cloning import (
    MaskedBehaviorCloningNetwork,
    load_behavior_cloning,
    load_behavior_cloning_state_builder,
)
from sacf_rl.rl.env import SafeACFEnv
from sacf_rl.rl.network import load_network_profiles
from sacf_rl.rl.training import load_maskable_ppo
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence


SURROGATE_TRANSPORT_CAPABILITIES = {
    "tls": "tcp_tls13",
    "quic": "quic_v1_tls13",
}


@dataclass(frozen=True, slots=True)
class ExperimentRunResult:
    run_id: str
    run_dir: str
    transfers: int
    block_rows: int
    skipped: int
    security_violations: int
    illegal_actions: int
    report_path: str


def _auto_run_id(config: ExperimentConfig) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    digest = hashlib.sha256(json.dumps(config.to_dict(), sort_keys=True).encode("utf-8")).hexdigest()[:8]
    return f"{timestamp}-{digest}"


def _paired_condition_seed(base_seed: int, **condition: object) -> int:
    canonical = json.dumps(condition, sort_keys=True, separators=(",", ":")).encode("utf-8")
    offset = int.from_bytes(hashlib.sha256(canonical).digest()[:4], "big")
    return (base_seed + offset) % 2_147_483_647 or 1


def _percentile(values: list[float], percentile: float) -> float:
    return float(np.percentile(values, percentile)) if values else 0.0


def _generate_content(path: Path, size_bytes: int, data_type: str, seed: int) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    pattern = f"SACF-RL:{data_type}:{seed}\n".encode("ascii")
    remaining = size_bytes
    with path.open("wb") as stream:
        while remaining:
            length = min(1024 * 1024, remaining)
            if data_type == "compressible":
                data = (pattern * (length // len(pattern) + 1))[:length]
            elif data_type == "incompressible":
                data = rng.randbytes(length)
            else:
                repeat_length = length // 2
                data = (pattern * (repeat_length // len(pattern) + 1))[:repeat_length] + rng.randbytes(length - repeat_length)
            stream.write(data)
            remaining -= length
    return sha256_file(path)


class ExperimentRunner:
    """Execute supported combinations and preserve every claim's source row."""

    def __init__(
        self,
        config_path: str | Path,
        *,
        artifact_root: str | Path = "artifacts/experiments",
        ppo_model_dir: str | Path | None = None,
        bc_model_path: str | Path | None = None,
        cql_model_dir: str | Path | None = None,
        expected_cql_model_hash: str | None = None,
        candidate_registry_root: str | Path | None = None,
        candidate_id: str | None = None,
        ood_detector_path: str | Path | None = None,
        project_config_path: str | Path | None = None,
    ) -> None:
        self.config_path = Path(config_path)
        self.config = load_experiment_config(self.config_path)
        self.project = load_project_config(project_config_path)
        self.artifact_root = Path(artifact_root)
        self.ppo_model_dir = None if ppo_model_dir is None else Path(ppo_model_dir)
        self.bc_model_path = None if bc_model_path is None else Path(bc_model_path)
        self.cql_model_dir = None if cql_model_dir is None else Path(cql_model_dir)
        self.expected_cql_model_hash = expected_cql_model_hash
        self.candidate_registry_root = (
            None if candidate_registry_root is None else Path(candidate_registry_root)
        )
        self.candidate_id = candidate_id
        if self.cql_model_dir is not None and self.candidate_registry_root is not None:
            raise ValueError("use either a test-only CQL directory or an active candidate registry")
        protected_real_methods = {"OfflineQ", "Shadow", "Guarded"} & set(self.config.real_protocols.methods)
        if (
            self.config.real_protocols.enabled
            and protected_real_methods
            and self.cql_model_dir is not None
        ):
            raise ValueError("real CQL execution accepts only an active candidate registry")
        if ood_detector_path is None:
            candidate_root = None if self.candidate_registry_root is not None else (self.cql_model_dir or self.ppo_model_dir)
            candidate = None if candidate_root is None else candidate_root / "ood_detector.json"
            self.ood_detector_path = candidate if candidate is not None and candidate.is_file() else None
        else:
            self.ood_detector_path = Path(ood_detector_path)
        package_root = Path(__file__).resolve().parents[1]
        self.network_profiles = load_network_profiles(package_root / "configs" / "network_profiles.yaml")
        self.baseline_config_path = package_root / "configs" / "baselines.yaml"
        missing_profiles = set(self.config.network_profiles) - self.network_profiles.keys()
        if missing_profiles:
            raise ValueError(f"unknown network profiles: {sorted(missing_profiles)}")

    def _surrogate_security_policy(self) -> SecurityPolicy:
        """Project the configured application requirements onto the surrogate.

        The surrogate has no authenticated transport channel.  It can enforce
        the configured application capability requirements and allowlist, while
        peer authentication and forward secrecy remain claims reserved for the
        measured TLS/QUIC paths.
        """

        application = self.project.security_policy.required_application
        return SecurityPolicy(
            name=f"{self.project.security_policy.name}:surrogate-application-only",
            required_combined=application,
            required_application=application,
            allowed_application_profiles=self.project.security_policy.allowed_application_profiles,
            allowed_transport_profiles=frozenset({TransportSecurityProfile.NONE}),
            allow_test_crypto=self.project.security_policy.allow_test_crypto,
        )

    def _environment(self) -> dict[str, object]:
        return {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpu_count": psutil.cpu_count(logical=True),
            "physical_cpu_count": psutil.cpu_count(logical=False),
            "memory_total_mib": round(psutil.virtual_memory().total / (1024 * 1024), 3),
            "capabilities": detect_capabilities().to_dict(),
            "packages": {
                name: optional_version(name)
                for name in (
                    "numpy", "torch", "gymnasium", "stable-baselines3", "sb3-contrib",
                    "zstandard", "cryptography", "gmssl", "aioquic",
                )
            },
        }

    def _probe_env(self) -> SafeACFEnv:
        data_type = self.config.data_types[0]
        compressibility, entropy = CONTENT_PARAMETERS[data_type]
        transport = self.config.real_protocols.transports[0]
        transport_capability = SURROGATE_TRANSPORT_CAPABILITIES[transport]
        profile = self.network_profiles[self.config.network_profiles[0]]
        return SafeACFEnv(
            network_profile=profile,
            file_size_bytes=self.config.file_sizes_mib[0] * 1024 * 1024,
            superblock_size=self.config.superblock_size,
            compressibility=compressibility,
            entropy_bits=entropy,
            seed=self.config.seed,
            backend=SurrogateBackend(
                profile,
                transport_name=transport_capability,
            ),
            security_policy=self._surrogate_security_policy(),
            transport_evidence=TransportSecurityEvidence.none("experiment-surrogate"),
        )

    def _load_models(
        self,
    ) -> tuple[
        object | None,
        MaskedBehaviorCloningNetwork | None,
        OfflineQPolicy | None,
        StateBuilder,
        OODDetector | None,
        dict[str, object],
    ]:
        probe = self._probe_env()
        metadata: dict[str, object] = {
            "action_schema_hash": probe.codec.schema_hash,
            "state_schema_hash": probe.state_builder.schema_hash,
            "state_stats_hash": probe.state_builder.stats_hash,
            "ppo": None,
            "behavior_cloning": None,
            "offline_q": None,
            "ood_detector": None,
        }
        ppo_model = None
        bc_model = None
        cql_policy = None
        cql_model_dir = self.cql_model_dir
        expected_cql_model_hash = self.expected_cql_model_hash
        if self.candidate_registry_root is not None:
            from sacf_rl.online.registry import CandidateRegistry

            registry = CandidateRegistry(self.candidate_registry_root)
            resolved_id = registry.active_id if self.candidate_id is None else self.candidate_id
            if resolved_id is None:
                raise ValueError("candidate registry has no active candidate")
            record = registry.get(resolved_id)
            cql_model_dir = registry.model_directory(resolved_id, require_active=True)
            expected_cql_model_hash = record.candidate_model_hash
            self.candidate_id = resolved_id
        if self.ppo_model_dir is not None:
            ppo_model, ppo_metadata = load_maskable_ppo(self.ppo_model_dir, probe)
            metadata["ppo"] = ppo_metadata
        runtime_state_builder = probe.state_builder.clone(frozen=True)
        if cql_model_dir is not None:
            cql_policy = OfflineQPolicy(
                cql_model_dir,
                probe.codec,
                runtime_state_builder if self.ppo_model_dir is not None else None,
                expected_reward_schema_hash=DURATION_REWARD_SCHEMA_HASH,
                expected_candidate_model_hash=expected_cql_model_hash,
            )
            runtime_state_builder = cql_policy.state_builder.clone(frozen=True)
            metadata_path = cql_model_dir / "training_metadata.json"
            metadata["offline_q"] = (
                json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata_path.is_file()
                else {
                    "candidate_model_hash": cql_policy.candidate_hash,
                    "policy_version": cql_policy.policy_version,
                }
            )
        metadata["state_stats_hash"] = runtime_state_builder.stats_hash
        if self.bc_model_path is not None:
            bc_state_builder = load_behavior_cloning_state_builder(self.bc_model_path)
            if self.ppo_model_dir is None and cql_model_dir is None:
                runtime_state_builder = bc_state_builder
                metadata["state_stats_hash"] = runtime_state_builder.stats_hash
            elif (
                bc_state_builder.schema_hash != runtime_state_builder.schema_hash
                or bc_state_builder.stats_hash != runtime_state_builder.stats_hash
            ):
                raise ValueError("behavioral-cloning normalization differs from the active policy")
            bc_model = load_behavior_cloning(
                self.bc_model_path,
                codec=probe.codec,
                state_schema_hash=runtime_state_builder.schema_hash,
                state_stats_hash=runtime_state_builder.stats_hash,
            )
            metrics_path = self.bc_model_path.with_name("bc_metrics.json")
            metadata["behavior_cloning"] = (
                json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {"loaded": True}
            )
        ood_detector = None
        if self.ood_detector_path is not None:
            ood_detector = OODDetector.load(
                self.ood_detector_path,
                state_schema_hash=runtime_state_builder.schema_hash,
                state_stats_hash=runtime_state_builder.stats_hash,
            )
            if cql_policy is not None and ood_detector.detector_hash != cql_policy.ood_detector_hash:
                raise ValueError("runtime OOD detector is not bound to the active CQL candidate")
        elif cql_policy is not None:
            ood_detector = cql_policy.ood_detector
            metadata["ood_detector"] = ood_detector.to_dict()
        probe.close()
        return ppo_model, bc_model, cql_policy, runtime_state_builder, ood_detector, metadata

    def _run_surrogate(
        self,
        *,
        transfer_id: str,
        method: str,
        file_size_mib: int,
        data_type: str,
        profile_name: str,
        transport: str,
        seed: int,
        ppo_model: object | None,
        bc_model: MaskedBehaviorCloningNetwork | None,
        cql_policy: OfflineQPolicy | None,
        state_builder: StateBuilder,
        ood_detector: OODDetector | None,
        logger: JsonEventLogger,
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        compressibility, entropy = CONTENT_PARAMETERS[data_type]
        try:
            transport_capability = SURROGATE_TRANSPORT_CAPABILITIES[transport]
        except KeyError as exc:
            raise ValueError(f"unsupported surrogate target transport: {transport}") from exc
        profile = self.network_profiles[profile_name]
        env = SafeACFEnv(
            network_profile=profile,
            file_size_bytes=file_size_mib * 1024 * 1024,
            superblock_size=self.config.superblock_size,
            compressibility=compressibility,
            entropy_bits=entropy,
            seed=seed,
            backend=SurrogateBackend(
                profile,
                transport_name=transport_capability,
            ),
            security_policy=self._surrogate_security_policy(),
            transport_evidence=TransportSecurityEvidence.none("experiment-surrogate"),
        )
        env.state_builder = state_builder.clone(frozen=True)
        observation, reset_info = env.reset(seed=seed)
        baselines = load_baselines(self.baseline_config_path, env.codec)
        selector = ExperimentMethodSelector(
            method,
            env,
            baselines,
            ppo_model=ppo_model,  # type: ignore[arg-type]
            bc_model=bc_model,
            cql_policy=cql_policy,
            ood_detector=ood_detector,
        )
        blocks: list[dict[str, object]] = []
        total_reward = 0.0
        fallback_count = 0
        illegal_actions = 0
        security_violations = 0
        previous_action: int | None = None
        terminated = False
        while not terminated:
            executed_block_id = env.latest_snapshot.block_id
            mask = env.action_masks()
            mask_hash = hashlib.sha256(mask.astype(np.uint8).tobytes()).hexdigest()
            decision = selector.choose(observation)
            if not mask[decision.executed_action_id]:
                illegal_actions += 1
                raise RuntimeError("experiment attempted illegal action")
            observation, reward, terminated, truncated, info = env.step(decision.executed_action_id)
            if truncated:
                raise RuntimeError("experiment episode was truncated")
            selector.observe(previous_action, decision)
            previous_action = decision.executed_action_id
            fallback_count += int(decision.fallback_used)
            security_violations += int(info["security_violations"])
            total_reward += float(reward)
            snapshot = info["snapshot"]
            boundary_block_id = int(snapshot["block_id"])
            if boundary_block_id != executed_block_id + 1:
                raise RuntimeError("surrogate outcome snapshot violated the block-boundary contract")
            simulator_audit_metrics = json.dumps(
                dict(info["simulator_audit_metrics"]),
                allow_nan=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            block_row: dict[str, object] = {
                "transfer_id": transfer_id,
                "method": method,
                "backend": "surrogate",
                "transport": transport,
                "transport_capability": transport_capability,
                "network_profile": profile_name,
                "domain_label": self.config.domain_label,
                "file_size_mib": file_size_mib,
                "data_type": data_type,
                "seed": seed,
                "block_id": executed_block_id,
                "boundary_block_id": boundary_block_id,
                "proposed_action_id": decision.proposed_action_id,
                "baseline_action_id": decision.baseline_action_id,
                "executed_action_id": decision.executed_action_id,
                "inference_ms": decision.inference_ms,
                "fallback_used": decision.fallback_used,
                "fallback_reasons": json.dumps(decision.reasons, separators=(",", ":")),
                "baseline_reference_bps": decision.baseline_reference_bps,
                "ood_score": decision.ood_score,
                "ood_threshold": decision.ood_threshold,
                "action_mask_hash": mask_hash,
                "legal_action_count": info["legal_action_count"],
                "compression_id": info["action"]["compression_id"],
                "fragment_size": info["action"]["fragment_size"],
                "crypto_profile": info["action"]["crypto_profile"],
                "duration_s": info["duration_s"],
                "elapsed_s": info["elapsed_s"],
                "reward": reward,
                "wire_bytes": info["wire_bytes"],
                "compressed_bytes": info["compressed_bytes"],
                "goodput_bps": snapshot["goodput_bps"],
                "srtt_ms": snapshot["srtt_ms"],
                "loss_rate": snapshot["loss_rate"],
                "cpu_percent": snapshot["cpu_percent"],
                "simulator_audit_metrics": simulator_audit_metrics,
                "security_violations": info["security_violations"],
                "reward_completion_time": info["reward_components"]["completion_time"],
                "reward_goodput": info["reward_components"]["goodput"],
                "reward_cpu": info["reward_components"]["cpu"],
                "reward_switching": info["reward_components"]["switching"],
                "reward_wire_overhead": info["reward_components"]["wire_overhead"],
                "action_schema_hash": reset_info["action_schema_hash"],
                "state_schema_hash": reset_info["state_schema_hash"],
                "state_stats_hash": env.state_builder.stats_hash,
            }
            blocks.append(block_row)
            logger.log("surrogate_block", action_mask=mask.tolist(), **block_row)
        elapsed_s = float(blocks[-1]["elapsed_s"])
        transfer = {
            "transfer_id": transfer_id,
            "method": method,
            "backend": "surrogate",
            "transport": transport,
            "transport_capability": transport_capability,
            "network_profile": profile_name,
            "domain_label": self.config.domain_label,
            "file_size_mib": file_size_mib,
            "data_type": data_type,
            "seed": seed,
            "completed": True,
            "elapsed_s": elapsed_s,
            "goodput_mbps": file_size_mib * 8 / max(elapsed_s, 1e-9),
            "blocks": len(blocks),
            "simulator_audit_record_count": len(blocks),
            "total_reward": total_reward,
            "median_block_s": statistics.median(float(row["duration_s"]) for row in blocks),
            "p95_block_s": _percentile([float(row["duration_s"]) for row in blocks], 95),
            "fallback_count": fallback_count,
            "security_violations": security_violations,
            "illegal_actions": illegal_actions,
            "hash_failures": 0,
            "authentication_failures": 0,
            "integrity_check": "not_applicable_surrogate",
        }
        logger.log("surrogate_transfer_complete", **transfer)
        env.close()
        return transfer, blocks

    def _run_real(
        self,
        *,
        run_dir: Path,
        transfer_id: str,
        method: str,
        transport: str,
        file_size_mib: int,
        data_type: str,
        seed: int,
        ppo_model: object | None,
        bc_model: MaskedBehaviorCloningNetwork | None,
        cql_policy: OfflineQPolicy | None,
        state_builder: StateBuilder,
        ood_detector: OODDetector | None,
        logger: JsonEventLogger,
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        if method == "OfflinePPO" and ppo_model is None:
            raise MethodUnavailable(f"{method} requires a supplied OfflinePPO model")
        if method == "OfflineQ" and cql_policy is None:
            raise MethodUnavailable("OfflineQ requires a supplied CQL candidate")
        if method in {"Shadow", "Guarded"} and ppo_model is None and cql_policy is None:
            raise MethodUnavailable(f"{method} requires a supplied PPO or CQL candidate")
        if method == "BC" and bc_model is None:
            raise MethodUnavailable("BC requires a supplied behavior-cloning model")
        if method == "Guarded" and ood_detector is None:
            raise MethodUnavailable("Guarded requires a calibrated, schema-bound OOD detector")
        source = run_dir / "data" / f"{transfer_id}.bin"
        source_hash = _generate_content(source, file_size_mib * 1024 * 1024, data_type, seed)
        destination = run_dir / "real" / transfer_id / "received.bin"
        artifact_dir = run_dir / "real" / transfer_id / "transport"
        key_material = experiment_key_provider(self.config.key_mode, seed=seed).provide(
            transfer_id=transfer_id
        )
        security_policy = self.project.security_policy
        codec = ActionCodec()
        compressibility, entropy = CONTENT_PARAMETERS[data_type]
        source_size = source.stat().st_size
        total_blocks = math.ceil(source_size / self.config.superblock_size) if source_size else 0
        backend = "tcp_tls13_loopback" if transport == "tls" else "quic_tls13_loopback"
        transport_name = "tcp_tls13" if transport == "tls" else "quic_v1_tls13"
        trajectory_buffer = TrajectoryBuffer(capacity=max(total_blocks, 1))
        policy_session = RealPolicySessionBuilder(
            method=method,
            source_size=source_size,
            superblock_size=self.config.superblock_size,
            compressibility=compressibility,
            entropy_bits=entropy,
            seed=seed,
            backend=backend,
            transport_name=transport_name,
            security_policy=security_policy,
            baseline_config_path=self.baseline_config_path,
            state_builder=state_builder,
            episode_id=transfer_id,
            scenario_id="localhost_unshaped_protocol_validation",
            network_profile="localhost_unshaped",
            ppo_model=ppo_model,
            bc_model=bc_model,
            cql_policy=cql_policy,
            ood_detector=ood_detector,
            trajectory_buffer=trajectory_buffer,
        )

        if transport == "tls":
            report = run_tls_loopback_transfer(
                source,
                destination,
                artifact_dir=artifact_dir,
                superblock_size=self.config.superblock_size,
                compression_levels=self.project.compression_levels,
                file_key=key_material.key,
                security_policy=security_policy,
                decision_session_factory=policy_session.create,
            )
        elif transport == "quic":
            from sacf_rl.experiments.quic_transfer import run_quic_loopback_transfer

            report = run_quic_loopback_transfer(
                source,
                destination,
                artifact_dir=artifact_dir,
                superblock_size=self.config.superblock_size,
                compression_levels=self.project.compression_levels,
                file_key=key_material.key,
                security_policy=security_policy,
                decision_session_factory=policy_session.create,
            )
        else:
            raise ValueError(f"unsupported real transport: {transport}")
        if policy_session.policy is None:
            raise RuntimeError("real protocol did not create a policy session")
        if policy_session.initial_snapshot is None:
            raise RuntimeError("real protocol did not preserve pre-transfer telemetry")
        policy = policy_session.policy
        outcome_snapshots = policy_session.outcome_snapshots
        if not (
            len(report.block_records)
            == len(policy.decisions)
            == len(policy.transitions)
            == len(outcome_snapshots)
            == report.blocks
        ):
            raise RuntimeError("real protocol block evidence is incomplete")
        destination_hash = sha256_file(destination)
        hash_failures = int(source_hash != destination_hash)
        durations = [record.duration_s for record in report.block_records]
        trajectory_path = run_dir / "raw" / "trajectories" / f"{transfer_id}.jsonl"
        trajectory_count = trajectory_buffer.export_jsonl(trajectory_path)
        pre_telemetry_path = run_dir / "raw" / "pre_telemetry" / f"{transfer_id}.json"
        pre_telemetry_path.parent.mkdir(parents=True, exist_ok=True)
        pre_telemetry_path.write_text(
            json.dumps(policy_session.initial_snapshot.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )
        transfer = {
            "transfer_id": transfer_id,
            "method": method,
            "backend": backend,
            "network_profile": "localhost_unshaped",
            "domain_label": self.config.domain_label,
            "file_size_mib": file_size_mib,
            "data_type": data_type,
            "seed": seed,
            "completed": report.result.completed,
            "elapsed_s": report.elapsed_s,
            "goodput_mbps": file_size_mib * 8 / max(report.elapsed_s, 1e-9),
            "blocks": report.blocks,
            "total_reward": sum(item.reward for item in policy.transitions),
            "median_block_s": statistics.median(durations) if durations else 0.0,
            "p95_block_s": _percentile(durations, 95),
            "fallback_count": sum(int(item.fallback_used) for item in policy.decisions),
            "security_violations": 0,
            "illegal_actions": 0,
            "hash_failures": hash_failures,
            "authentication_failures": 0,
            "integrity_check": "sha256_match" if hash_failures == 0 else "sha256_mismatch",
            "negotiated_protocol": report.negotiated_protocol,
            "cipher_suite": report.cipher_suite,
            "handshake_s": report.handshake_s,
            "bytes_framed": report.bytes_framed,
            "decision_initialization": "verified_handshake_evidence_then_receiver_confirmed_superblocks",
            "dynamic_policy_decisions": len(policy.decisions),
            "rl_transition_count": trajectory_count,
            "trajectory_path": trajectory_path.relative_to(run_dir).as_posix(),
            "pre_telemetry_path": pre_telemetry_path.relative_to(run_dir).as_posix(),
            "policy_version": policy.policy_version,
            "candidate_model_hash": None if cql_policy is None else cql_policy.candidate_hash,
            "reward_schema_hash": DURATION_REWARD_SCHEMA_HASH,
            "receiver_confirmed_blocks": len(report.block_records),
            "peer_identity_verified": report.security_evidence.peer_identity_verified,
            "forward_secrecy_verified": report.security_evidence.forward_secrecy_verified,
            "execution_scope": "localhost_unshaped_protocol_validation",
            "weak_network_shaping_verified": False,
            "key_mode": key_material.provenance.mode,
            "predictable_test_key": key_material.provenance.predictable,
            "production_key_eligible": key_material.provenance.production_eligible,
            "security_claim_eligible": key_material.provenance.security_claim_eligible,
        }
        block_rows: list[dict[str, object]] = []
        elapsed_s = 0.0
        for record, decision_record, transition, snapshot in zip(
            report.block_records,
            policy.decisions,
            policy.transitions,
            outcome_snapshots,
            strict=True,
        ):
            elapsed_s += record.duration_s
            row: dict[str, object] = {
                "transfer_id": transfer_id,
                "method": method,
                "backend": backend,
                "network_profile": "localhost_unshaped",
                "domain_label": self.config.domain_label,
                "file_size_mib": file_size_mib,
                "data_type": data_type,
                "seed": seed,
                "block_id": record.block_id,
                "proposed_action_id": decision_record.proposed_action_id,
                "baseline_action_id": decision_record.baseline_action_id,
                "executed_action_id": decision_record.executed_action_id,
                "inference_ms": decision_record.inference_ms,
                "fallback_used": decision_record.fallback_used,
                "fallback_reasons": json.dumps(decision_record.fallback_reasons, separators=(",", ":")),
                "baseline_reference_bps": decision_record.baseline_reference_bps,
                "ood_score": decision_record.ood_score,
                "ood_threshold": None if ood_detector is None else ood_detector.threshold,
                "action_mask_hash": decision_record.action_mask_hash,
                "legal_action_count": decision_record.legal_action_count,
                "compression_id": record.config.compression_id,
                "fragment_size": record.config.fragment_size,
                "crypto_profile": record.config.crypto_profile.value,
                "config_version": record.config.config_version,
                "block_start_monotonic_ns": record.started_monotonic_ns,
                "block_end_monotonic_ns": record.completed_monotonic_ns,
                "duration_s": record.duration_s,
                "elapsed_s": elapsed_s,
                "reward": transition.reward,
                "wire_bytes": record.bytes_framed,
                "plain_bytes": record.receipt.plain_bytes,
                "receiver_processing_s": record.receipt.processing_ns / 1_000_000_000,
                "receiver_confirmed": record.receipt.accepted,
                "receipt_accepted": record.receipt.accepted,
                "receipt_file_id": record.receipt.file_id,
                "receipt_block_id": record.receipt.block_id,
                "receipt_config_version": record.receipt.config_version,
                "receipt_plain_bytes": record.receipt.plain_bytes,
                "receipt_processing_ns": record.receipt.processing_ns,
                "receipt_block_sha256": record.receipt.block_sha256,
                "receipt_reason": record.receipt.reason,
                "goodput_bps": snapshot.goodput_bps,
                "send_rate_bps": snapshot.send_rate_bps,
                "srtt_ms": snapshot.srtt_ms,
                "loss_rate": snapshot.loss_rate,
                "retransmissions": snapshot.retransmissions,
                "pto_count": snapshot.pto_count,
                "cwnd_bytes": snapshot.cwnd_bytes,
                "bytes_in_flight": snapshot.bytes_in_flight,
                "cpu_percent": snapshot.cpu_percent,
                "transport_metrics": json.dumps(dict(record.transport_metrics), sort_keys=True, separators=(",", ":")),
                "granularity": "receiver_confirmed_superblock_closed_loop",
                "security_violations": 0,
                "action_schema_hash": codec.schema_hash,
                "state_schema_hash": state_builder.schema_hash,
                "state_stats_hash": state_builder.stats_hash,
                "reward_schema_hash": transition.reward_schema_hash,
                "reward_action_id": transition.reward_action_id,
                "policy_version": transition.policy_version,
                "scenario_id": transition.scenario_id,
                "key_mode": key_material.provenance.mode,
            }
            block_rows.append(row)
            logger.log("real_protocol_block", **row)
        logger.log("real_protocol_transfer_complete", **transfer)
        return transfer, block_rows

    def run(self) -> ExperimentRunResult:
        run_id = _auto_run_id(self.config) if self.config.run_id == "auto" else self.config.run_id
        run_dir = self.artifact_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "raw").mkdir(parents=True)
        resolved = self.config.to_dict()
        resolved["run_id"] = run_id
        (run_dir / "resolved_config.yaml").write_text(
            yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8"
        )
        (run_dir / "environment.json").write_text(
            json.dumps(self._environment(), indent=2, sort_keys=True), encoding="utf-8"
        )
        ppo_model, bc_model, cql_policy, state_builder, ood_detector, model_metadata = self._load_models()
        (run_dir / "model_metadata.json").write_text(
            json.dumps(model_metadata, indent=2, sort_keys=True), encoding="utf-8"
        )
        transfers: list[dict[str, object]] = []
        block_rows: list[dict[str, object]] = []
        skipped: list[dict[str, object]] = []
        transfer_index = 0
        with JsonEventLogger(run_dir / "raw" / "events.jsonl", run_id, "experiment_runner") as logger:
            if self.config.surrogate:
                for method in self.config.methods:
                    for file_size_mib in self.config.file_sizes_mib:
                        for data_type in self.config.data_types:
                            for profile_name in self.config.network_profiles:
                                for transport in self.config.real_protocols.transports:
                                    transport_capability = SURROGATE_TRANSPORT_CAPABILITIES[transport]
                                    for repetition in range(self.config.repetitions):
                                        seed = _paired_condition_seed(
                                            self.config.seed,
                                            backend="surrogate",
                                            transport=transport,
                                            profile_name=profile_name,
                                            file_size_mib=file_size_mib,
                                            data_type=data_type,
                                            repetition=repetition,
                                        )
                                        transfer_id = f"sim-{transfer_index:06d}-{transport}"
                                        transfer_index += 1
                                        try:
                                            transfer, blocks = self._run_surrogate(
                                                transfer_id=transfer_id,
                                                method=method,
                                                file_size_mib=file_size_mib,
                                                data_type=data_type,
                                                profile_name=profile_name,
                                                transport=transport,
                                                seed=seed,
                                                ppo_model=ppo_model,
                                                bc_model=bc_model,
                                                cql_policy=cql_policy,
                                                state_builder=state_builder,
                                                ood_detector=ood_detector,
                                                logger=logger,
                                            )
                                            transfers.append(transfer)
                                            block_rows.extend(blocks)
                                        except MethodUnavailable as exc:
                                            item = {
                                                "transfer_id": transfer_id,
                                                "method": method,
                                                "backend": "surrogate",
                                                "transport": transport,
                                                "transport_capability": transport_capability,
                                                "reason": str(exc),
                                            }
                                            skipped.append(item)
                                            logger.log("combination_skipped", **item)
            real = self.config.real_protocols
            if real.enabled and real.execution_scope == "linux_netem":
                item = {
                    "transfer_id": "real-matrix-linux-netem",
                    "method": "matrix",
                    "backend": "linux_three_namespace_netem",
                    "reason": (
                        "run the privileged dedicated runner: python -m "
                        "sacf_rl.experiments.linux_netem_runner --config <CONFIG> "
                        "--output <OUTPUT> --apply"
                    ),
                }
                skipped.append(item)
                logger.log("combination_skipped", **item)
            if real.enabled and real.execution_scope == "localhost_validation":
                for method in real.methods:
                    for transport in real.transports:
                        for file_size_mib in real.file_sizes_mib:
                            for data_type in real.data_types:
                                for repetition in range(self.config.repetitions):
                                    seed = _paired_condition_seed(
                                        self.config.seed,
                                        backend="localhost_protocol",
                                        transport=transport,
                                        file_size_mib=file_size_mib,
                                        data_type=data_type,
                                        repetition=repetition,
                                    )
                                    transfer_id = f"real-{transfer_index:06d}-{transport}"
                                    transfer_index += 1
                                    try:
                                        transfer, blocks = self._run_real(
                                            run_dir=run_dir,
                                            transfer_id=transfer_id,
                                            method=method,
                                            transport=transport,
                                            file_size_mib=file_size_mib,
                                            data_type=data_type,
                                            seed=seed,
                                            ppo_model=ppo_model,
                                            bc_model=bc_model,
                                            cql_policy=cql_policy,
                                            state_builder=state_builder,
                                            ood_detector=ood_detector,
                                            logger=logger,
                                        )
                                        transfers.append(transfer)
                                        block_rows.extend(blocks)
                                    except MethodUnavailable as exc:
                                        item = {"transfer_id": transfer_id, "method": method, "backend": transport, "reason": str(exc)}
                                        skipped.append(item)
                                        logger.log("combination_skipped", **item)
        summaries = summarize_transfers(transfers)
        write_csv(run_dir / "per_transfer.csv", transfers)
        write_csv(run_dir / "per_block.csv", block_rows)
        write_csv(run_dir / "summary.csv", summaries)
        (run_dir / "skipped.json").write_text(json.dumps(skipped, indent=2, sort_keys=True), encoding="utf-8")
        command = (
            "python -m sacf_rl experiment "
            "--config '<CONFIG>' --artifact-root '<ARTIFACT_ROOT>'"
        )
        if self.ppo_model_dir is not None:
            command += " --ppo-model-dir '<MODEL_DIR>'"
        if self.bc_model_path is not None:
            command += " --bc-model-path '<BC_MODEL_PATH>'"
        if self.candidate_registry_root is not None:
            command += " --candidate-registry-root '<REGISTRY_ROOT>'"
            if self.candidate_id is not None:
                command += f" --candidate-id '{self.candidate_id}'"
        write_report(
            run_dir / "report.md",
            run_id=run_id,
            summaries=summaries,
            transfer_count=len(transfers),
            block_count=len(block_rows),
            skipped=skipped,
            test_command=command,
        )
        inventory: dict[str, object] = {"run_id": run_id, "files": {}}
        for path in sorted(run_dir.rglob("*")):
            if path.is_file() and path.name != "manifest.json":
                inventory["files"][path.relative_to(run_dir).as_posix()] = {
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
        (run_dir / "manifest.json").write_text(json.dumps(inventory, indent=2, sort_keys=True), encoding="utf-8")
        result = ExperimentRunResult(
            run_id=run_id,
            run_dir=str(run_dir),
            transfers=len(transfers),
            block_rows=len(block_rows),
            skipped=len(skipped),
            security_violations=sum(int(row.get("security_violations", 0)) for row in transfers),
            illegal_actions=sum(int(row.get("illegal_actions", 0)) for row in transfers),
            report_path=str(run_dir / "report.md"),
        )
        return result
