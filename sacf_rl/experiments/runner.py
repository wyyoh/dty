"""Unified, source-backed SACF-RL experiment runner."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import random
import secrets
import statistics
from typing import Any

import numpy as np
import psutil
import yaml

from sacf_rl.common.capabilities import detect_capabilities
from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.jsonlog import JsonEventLogger
from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import DecisionPolicy, load_baselines
from sacf_rl.data_plane.models import BlockConfig
from sacf_rl.experiments.experiment_config import CONTENT_PARAMETERS, ExperimentConfig, load_experiment_config
from sacf_rl.experiments.experiment_methods import ExperimentMethodSelector, MethodUnavailable
from sacf_rl.experiments.experiment_output import summarize_transfers, write_csv, write_report
from sacf_rl.experiments.quic_transfer import run_quic_loopback_transfer
from sacf_rl.experiments.tls_transfer import run_tls_loopback_transfer
from sacf_rl.rl.behavior_cloning import MaskedBehaviorCloningNetwork, load_behavior_cloning
from sacf_rl.rl.env import SafeACFEnv
from sacf_rl.rl.network import load_network_profiles
from sacf_rl.rl.training import load_maskable_ppo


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
    ) -> None:
        self.config_path = Path(config_path)
        self.config = load_experiment_config(self.config_path)
        self.artifact_root = Path(artifact_root)
        self.ppo_model_dir = None if ppo_model_dir is None else Path(ppo_model_dir)
        self.bc_model_path = None if bc_model_path is None else Path(bc_model_path)
        package_root = Path(__file__).resolve().parents[1]
        self.network_profiles = load_network_profiles(package_root / "configs" / "network_profiles.yaml")
        self.baseline_config_path = package_root / "configs" / "baselines.yaml"
        missing_profiles = set(self.config.network_profiles) - self.network_profiles.keys()
        if missing_profiles:
            raise ValueError(f"unknown network profiles: {sorted(missing_profiles)}")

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
                name: importlib.metadata.version(name)
                for name in (
                    "numpy", "torch", "gymnasium", "stable-baselines3", "sb3-contrib",
                    "zstandard", "cryptography", "gmssl", "aioquic",
                )
            },
        }

    def _probe_env(self) -> SafeACFEnv:
        data_type = self.config.data_types[0]
        compressibility, entropy = CONTENT_PARAMETERS[data_type]
        return SafeACFEnv(
            network_profile=self.network_profiles[self.config.network_profiles[0]],
            file_size_bytes=self.config.file_sizes_mib[0] * 1024 * 1024,
            superblock_size=self.config.superblock_size,
            compressibility=compressibility,
            entropy_bits=entropy,
            seed=self.config.seed,
        )

    def _load_models(self) -> tuple[object | None, MaskedBehaviorCloningNetwork | None, dict[str, object]]:
        probe = self._probe_env()
        metadata: dict[str, object] = {
            "action_schema_hash": probe.codec.schema_hash,
            "state_schema_hash": probe.state_builder.schema_hash,
            "ppo": None,
            "behavior_cloning": None,
        }
        ppo_model = None
        bc_model = None
        if self.ppo_model_dir is not None:
            ppo_model, ppo_metadata = load_maskable_ppo(self.ppo_model_dir, probe)
            metadata["ppo"] = ppo_metadata
        if self.bc_model_path is not None:
            bc_model = load_behavior_cloning(
                self.bc_model_path,
                codec=probe.codec,
                state_schema_hash=probe.state_builder.schema_hash,
            )
            metrics_path = self.bc_model_path.with_name("bc_metrics.json")
            metadata["behavior_cloning"] = (
                json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.is_file() else {"loaded": True}
            )
        probe.close()
        return ppo_model, bc_model, metadata

    def _run_surrogate(
        self,
        *,
        transfer_id: str,
        method: str,
        file_size_mib: int,
        data_type: str,
        profile_name: str,
        seed: int,
        ppo_model: object | None,
        bc_model: MaskedBehaviorCloningNetwork | None,
        logger: JsonEventLogger,
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        compressibility, entropy = CONTENT_PARAMETERS[data_type]
        env = SafeACFEnv(
            network_profile=self.network_profiles[profile_name],
            file_size_bytes=file_size_mib * 1024 * 1024,
            superblock_size=self.config.superblock_size,
            compressibility=compressibility,
            entropy_bits=entropy,
            seed=seed,
        )
        observation, reset_info = env.reset(seed=seed)
        baselines = load_baselines(self.baseline_config_path, env.codec)
        selector = ExperimentMethodSelector(
            method,
            env,
            baselines,
            ppo_model=ppo_model,  # type: ignore[arg-type]
            bc_model=bc_model,
        )
        blocks: list[dict[str, object]] = []
        total_reward = 0.0
        fallback_count = 0
        illegal_actions = 0
        security_violations = 0
        previous_action: int | None = None
        terminated = False
        while not terminated:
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
            block_row: dict[str, object] = {
                "transfer_id": transfer_id,
                "method": method,
                "backend": "surrogate",
                "network_profile": profile_name,
                "file_size_mib": file_size_mib,
                "data_type": data_type,
                "seed": seed,
                "block_id": snapshot["block_id"],
                "proposed_action_id": decision.proposed_action_id,
                "baseline_action_id": decision.baseline_action_id,
                "executed_action_id": decision.executed_action_id,
                "inference_ms": decision.inference_ms,
                "fallback_used": decision.fallback_used,
                "fallback_reasons": json.dumps(decision.reasons, separators=(",", ":")),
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
                "security_violations": info["security_violations"],
                "reward_completion_time": info["reward_components"]["completion_time"],
                "reward_goodput": info["reward_components"]["goodput"],
                "reward_cpu": info["reward_components"]["cpu"],
                "reward_switching": info["reward_components"]["switching"],
                "reward_wire_overhead": info["reward_components"]["wire_overhead"],
                "action_schema_hash": reset_info["action_schema_hash"],
                "state_schema_hash": reset_info["state_schema_hash"],
            }
            blocks.append(block_row)
            logger.log("surrogate_block", action_mask=mask.tolist(), **block_row)
        elapsed_s = float(blocks[-1]["elapsed_s"])
        transfer = {
            "transfer_id": transfer_id,
            "method": method,
            "backend": "surrogate",
            "network_profile": profile_name,
            "file_size_mib": file_size_mib,
            "data_type": data_type,
            "seed": seed,
            "completed": True,
            "elapsed_s": elapsed_s,
            "goodput_mbps": file_size_mib * 8 / max(elapsed_s, 1e-9),
            "blocks": len(blocks),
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

    def _fixed_real_action(self, method: str) -> tuple[BlockConfig, str]:
        probe = self._probe_env()
        probe.reset(seed=self.config.seed)
        baselines = load_baselines(self.baseline_config_path, probe.codec)
        if method not in baselines:
            probe.close()
            raise MethodUnavailable(f"{method} has no open-loop real-protocol adapter")
        mask = probe.action_masks()
        action_id = int(baselines[method].decide(probe.latest_snapshot, mask, probe.codec))
        action = probe.codec.decode(action_id)
        probe.close()
        return BlockConfig(action.compression_id, action.fragment_size, action.crypto_profile, 1), "stable_good_initial_observation"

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
        logger: JsonEventLogger,
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        config, initialization = self._fixed_real_action(method)
        source = run_dir / "data" / f"{transfer_id}.bin"
        source_hash = _generate_content(source, file_size_mib * 1024 * 1024, data_type, seed)
        destination = run_dir / "real" / transfer_id / "received.bin"
        artifact_dir = run_dir / "real" / transfer_id / "transport"
        file_key = random.Random(seed ^ 0x5ACF).randbytes(32)

        def decision(block_id: int, _plaintext: bytes) -> BlockConfig:
            return BlockConfig(config.compression_id, config.fragment_size, config.crypto_profile, block_id + 1)

        if transport == "tls":
            report = run_tls_loopback_transfer(
                source,
                destination,
                artifact_dir=artifact_dir,
                superblock_size=self.config.superblock_size,
                compression_levels={0: 0, 1: 1, 2: 6, 3: 15},
                file_key=file_key,
                decision=decision,
            )
            backend = "tcp_tls13_loopback"
        elif transport == "quic":
            report = run_quic_loopback_transfer(
                source,
                destination,
                artifact_dir=artifact_dir,
                superblock_size=self.config.superblock_size,
                compression_levels={0: 0, 1: 1, 2: 6, 3: 15},
                file_key=file_key,
                decision=decision,
            )
            backend = "quic_tls13_loopback"
        else:
            raise ValueError(f"unsupported real transport: {transport}")
        destination_hash = sha256_file(destination)
        hash_failures = int(source_hash != destination_hash)
        transfer = {
            "transfer_id": transfer_id,
            "method": method,
            "backend": backend,
            "network_profile": "localhost_unshaped",
            "file_size_mib": file_size_mib,
            "data_type": data_type,
            "seed": seed,
            "completed": report.result.completed,
            "elapsed_s": report.elapsed_s,
            "goodput_mbps": file_size_mib * 8 / max(report.elapsed_s, 1e-9),
            "blocks": report.blocks,
            "total_reward": "",
            "median_block_s": "",
            "p95_block_s": "",
            "fallback_count": 0,
            "security_violations": 0,
            "illegal_actions": 0,
            "hash_failures": hash_failures,
            "authentication_failures": 0,
            "integrity_check": "sha256_match" if hash_failures == 0 else "sha256_mismatch",
            "negotiated_protocol": report.negotiated_protocol,
            "cipher_suite": report.cipher_suite,
            "handshake_s": report.handshake_s,
            "bytes_framed": report.bytes_framed,
            "decision_initialization": initialization,
        }
        block_rows = [
            {
                "transfer_id": transfer_id,
                "method": method,
                "backend": backend,
                "network_profile": "localhost_unshaped",
                "file_size_mib": file_size_mib,
                "data_type": data_type,
                "seed": seed,
                "block_id": block_id,
                "compression_id": config.compression_id,
                "fragment_size": config.fragment_size,
                "crypto_profile": config.crypto_profile.value,
                "duration_s": "",
                "granularity": "configuration_only_no_per_block_transport_timer",
                "security_violations": 0,
            }
            for block_id in range(report.blocks)
        ]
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
        ppo_model, bc_model, model_metadata = self._load_models()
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
                                for repetition in range(self.config.repetitions):
                                    seed = self.config.seed + transfer_index + repetition
                                    transfer_id = f"sim-{transfer_index:06d}"
                                    transfer_index += 1
                                    try:
                                        transfer, blocks = self._run_surrogate(
                                            transfer_id=transfer_id,
                                            method=method,
                                            file_size_mib=file_size_mib,
                                            data_type=data_type,
                                            profile_name=profile_name,
                                            seed=seed,
                                            ppo_model=ppo_model,
                                            bc_model=bc_model,
                                            logger=logger,
                                        )
                                        transfers.append(transfer)
                                        block_rows.extend(blocks)
                                    except MethodUnavailable as exc:
                                        item = {"transfer_id": transfer_id, "method": method, "backend": "surrogate", "reason": str(exc)}
                                        skipped.append(item)
                                        logger.log("combination_skipped", **item)
            real = self.config.real_protocols
            if real.enabled:
                for method in real.methods:
                    for transport in real.transports:
                        for file_size_mib in real.file_sizes_mib:
                            for data_type in real.data_types:
                                for repetition in range(self.config.repetitions):
                                    seed = self.config.seed + 1_000_000 + transfer_index + repetition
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
            f"& '.\\.venv_route_b\\Scripts\\python.exe' -m sacf_rl experiment "
            f"--config '.\\sacf_rl\\configs\\{self.config_path.name}' --artifact-root '.\\artifacts\\experiments'"
        )
        if self.ppo_model_dir is not None:
            command += " --ppo-model-dir '<MODEL_DIR>'"
        if self.bc_model_path is not None:
            command += " --bc-model-path '<BC_MODEL_PATH>'"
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

