"""Reusable closed-loop policy session for local and Linux protocol clients."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Mapping, TYPE_CHECKING

import numpy as np
import psutil

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import load_baselines
from sacf_rl.control_plane.policy_runner import PolicyRunner
from sacf_rl.control_plane.risk import OODDetector
from sacf_rl.control_plane.safety import SafetyShield
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.experiments.protocol_session import BlockSessionRecord, DecisionFunction
from sacf_rl.online.buffer import DURATION_REWARD_SCHEMA_HASH, TrajectoryBuffer
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence

if TYPE_CHECKING:
    from sacf_rl.online.policy import OfflineQPolicy


GuardEventHandler = Callable[[tuple[str, ...]], Mapping[str, object] | None]


def metric_float(metrics: Any, name: str) -> float | None:
    value = metrics.get(name) if hasattr(metrics, "get") else None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
        return number if np.isfinite(number) and number >= 0 else None
    return None


def metric_int(metrics: Any, name: str) -> int | None:
    value = metric_float(metrics, name)
    return None if value is None else int(value)


class RealPolicySessionBuilder:
    """Create one PolicyRunner after verified transport evidence exists."""

    def __init__(
        self,
        *,
        method: str,
        source_size: int,
        superblock_size: int,
        compressibility: float,
        entropy_bits: float,
        seed: int,
        backend: str,
        transport_name: str,
        security_policy: SecurityPolicy,
        baseline_config_path: str | Path,
        state_builder: StateBuilder,
        episode_id: str,
        scenario_id: str,
        network_profile: str | None = None,
        ppo_model: object | None = None,
        bc_model: object | None = None,
        cql_policy: "OfflineQPolicy | None" = None,
        ood_detector: OODDetector | None = None,
        trajectory_buffer: TrajectoryBuffer | None = None,
        guard_event_handler: GuardEventHandler | None = None,
        max_memory_mib: float = 512.0,
        observation_transform: Callable[[np.ndarray], np.ndarray] | None = None,
        action_mask_transform: Callable[[np.ndarray], np.ndarray] | None = None,
        ablation_metadata: Mapping[str, object] | None = None,
        ablation_evidence: Mapping[str, object] | None = None,
    ) -> None:
        if source_size <= 0:
            raise ValueError("real policy source_size must be positive")
        if method == "OfflineQ" and cql_policy is None:
            raise ValueError("OfflineQ requires a CQL candidate")
        if method in {"Shadow", "Guarded"} and cql_policy is None and ppo_model is None:
            raise ValueError(f"{method} requires a CQL or PPO candidate")
        self.method = method
        self.source_size = source_size
        self.superblock_size = superblock_size
        self.compressibility = compressibility
        self.entropy_bits = entropy_bits
        self.seed = seed
        self.backend = backend
        self.transport_name = transport_name
        self.security_policy = security_policy
        self.state_builder = state_builder
        self.episode_id = episode_id
        self.scenario_id = scenario_id
        self.network_profile = network_profile or scenario_id
        self.ppo_model = ppo_model
        self.bc_model = bc_model
        self.cql_policy = cql_policy
        self.ood_detector = ood_detector
        self.trajectory_buffer = trajectory_buffer
        self.guard_event_handler = guard_event_handler
        self.guard_registry_events: list[dict[str, object]] = []
        self.max_memory_mib = max_memory_mib
        self.observation_transform = observation_transform
        self.action_mask_transform = action_mask_transform
        self.ablation_metadata = dict(ablation_metadata or {})
        self.ablation_evidence = dict(ablation_evidence or {})
        if bool(self.ablation_metadata) != bool(self.ablation_evidence):
            raise ValueError("ablation metadata and invocation evidence must be supplied together")
        if self.ablation_metadata and any(
            self.ablation_evidence.get(name) != value
            for name, value in self.ablation_metadata.items()
        ):
            raise ValueError("ablation invocation evidence differs from canonical metadata")
        self.codec = ActionCodec()
        self.baselines = load_baselines(baseline_config_path, self.codec)
        self.total_blocks = math.ceil(source_size / superblock_size)
        self.policy: PolicyRunner | None = None
        self.initial_snapshot: TelemetrySnapshot | None = None
        self.outcome_snapshots: list[TelemetrySnapshot] = []
        if cql_policy is not None and (
            cql_policy.state_builder.schema_hash != state_builder.schema_hash
            or cql_policy.state_builder.stats_hash != state_builder.stats_hash
        ):
            raise ValueError("CQL candidate and runtime StateBuilder do not match")
        if cql_policy is not None and cql_policy.reward_schema_hash != DURATION_REWARD_SCHEMA_HASH:
            raise ValueError("CQL candidate reward schema is incompatible with real transfer rewards")

    def _learned_selector(self, observation: np.ndarray, mask: np.ndarray) -> int:
        if self.method == "BC":
            if self.bc_model is None:
                raise RuntimeError("BC model is unavailable")
            import torch

            with torch.no_grad():
                logits = self.bc_model(  # type: ignore[operator]
                    torch.from_numpy(observation).unsqueeze(0),
                    torch.from_numpy(mask).unsqueeze(0),
                )
                return int(logits.argmax(dim=1).item())
        if self.method == "OfflineQ" or (
            self.method in {"Shadow", "Guarded"} and self.cql_policy is not None
        ):
            if self.cql_policy is None:
                raise RuntimeError(f"{self.method} CQL candidate is unavailable")
            return self.cql_policy.select(observation, mask)
        if self.ppo_model is None:
            raise RuntimeError(f"{self.method} model is unavailable")
        action, _state = self.ppo_model.predict(  # type: ignore[attr-defined]
            observation,
            deterministic=True,
            action_masks=mask,
        )
        return int(np.asarray(action).item())

    def create(
        self,
        evidence: TransportSecurityEvidence,
        initial_metrics: Any,
    ) -> tuple[DecisionFunction, Any]:
        if self.policy is not None:
            raise RuntimeError("policy session factory was invoked more than once")
        initial = TelemetrySnapshot(
            timestamp_s=0.0,
            backend=self.backend,
            transport=self.transport_name,
            block_id=0,
            file_size_bytes=self.source_size,
            bytes_sent=0,
            bytes_acked=0,
            bandwidth_estimate_bps=metric_float(initial_metrics, "delivery_rate_bps"),
            srtt_ms=metric_float(initial_metrics, "srtt_ms"),
            min_rtt_ms=metric_float(initial_metrics, "min_rtt_ms"),
            rttvar_ms=metric_float(initial_metrics, "rttvar_ms"),
            retransmissions=metric_int(initial_metrics, "retransmissions"),
            pto_count=metric_int(initial_metrics, "pto_count"),
            cwnd_bytes=metric_int(initial_metrics, "cwnd_bytes"),
            bytes_in_flight=metric_int(initial_metrics, "bytes_in_flight"),
            content_entropy_bits=self.entropy_bits,
            compressibility=self.compressibility,
        )
        self.initial_snapshot = initial
        if self.method == "OfflineQ" or (
            self.method in {"Shadow", "Guarded"} and self.cql_policy is not None
        ):
            assert self.cql_policy is not None
            policy_version = self.cql_policy.policy_version
        elif self.method in PolicyRunner.LEARNED_METHODS:
            policy_version = "loaded-learned-policy"
        else:
            policy_version = f"baseline:{self.method}"
        self.policy = PolicyRunner(
            method=self.method,
            initial_snapshot=initial,
            codec=self.codec,
            state_builder=self.state_builder.clone(frozen=True),
            shield=SafetyShield(self.codec),
            security_policy=self.security_policy,
            transport_evidence=evidence,
            baselines=self.baselines,
            superblock_size=self.superblock_size,
            max_memory_mib=self.max_memory_mib,
            episode_id=self.episode_id,
            scenario_id=self.scenario_id,
            network_profile=self.network_profile,
            seed=self.seed,
            candidate_selector=(
                self._learned_selector if self.method in PolicyRunner.LEARNED_METHODS else None
            ),
            ood_detector=self.ood_detector,
            trajectory_buffer=self.trajectory_buffer,
            policy_version=policy_version,
            reward_schema_hash=DURATION_REWARD_SCHEMA_HASH,
            observation_transform=self.observation_transform,
            action_mask_transform=self.action_mask_transform,
            ablation_metadata=self.ablation_metadata,
        )
        cumulative_plain = 0
        previous_retransmissions = metric_int(initial_metrics, "retransmissions") or 0
        previous_config: tuple[int, int, str] | None = None
        blocks_since_switch = 0
        elapsed = 0.0

        def observe_block(record: BlockSessionRecord) -> None:
            nonlocal cumulative_plain, previous_retransmissions
            nonlocal previous_config, blocks_since_switch, elapsed
            metrics = record.transport_metrics
            cumulative_plain += record.receipt.plain_bytes
            elapsed += record.duration_s
            retransmissions = metric_int(metrics, "retransmissions")
            retransmission_delta = max((retransmissions or 0) - previous_retransmissions, 0)
            if retransmissions is not None:
                previous_retransmissions = retransmissions
            packet_count = max(math.ceil(record.bytes_framed / 1400), 1)
            loss_rate = (
                min(retransmission_delta / packet_count, 1.0)
                if retransmissions is not None
                else None
            )
            config_tuple = (
                record.config.compression_id,
                record.config.fragment_size,
                record.config.crypto_profile.value,
            )
            switched = previous_config is not None and config_tuple != previous_config
            blocks_since_switch = 0 if switched else blocks_since_switch + 1
            previous_config = config_tuple
            snapshot = TelemetrySnapshot(
                timestamp_s=elapsed,
                backend=self.backend,
                transport=self.transport_name,
                block_id=record.block_id + 1,
                file_size_bytes=self.source_size,
                bytes_sent=cumulative_plain,
                bytes_acked=cumulative_plain,
                goodput_bps=record.receipt.plain_bytes * 8 / max(record.duration_s, 1e-9),
                send_rate_bps=record.bytes_framed * 8 / max(record.duration_s, 1e-9),
                bandwidth_estimate_bps=metric_float(metrics, "delivery_rate_bps"),
                srtt_ms=metric_float(metrics, "srtt_ms"),
                min_rtt_ms=metric_float(metrics, "min_rtt_ms"),
                rttvar_ms=metric_float(metrics, "rttvar_ms"),
                loss_rate=loss_rate,
                retransmissions=retransmissions,
                timeout_count=metric_int(metrics, "timeout_count"),
                pto_count=metric_int(metrics, "pto_count"),
                cwnd_bytes=metric_int(metrics, "cwnd_bytes"),
                bytes_in_flight=metric_int(metrics, "bytes_in_flight"),
                pacing_rate_bps=metric_float(metrics, "pacing_rate_bps"),
                delivery_rate_bps=metric_float(metrics, "delivery_rate_bps"),
                app_feedback_delay_ms=record.duration_s * 1000,
                cpu_percent=float(psutil.cpu_percent(interval=None)),
                memory_mib=psutil.Process().memory_info().rss / (1024 * 1024),
                content_entropy_bits=self.entropy_bits,
                compressibility=self.compressibility,
                current_compression_id=record.config.compression_id,
                current_fragment_size=record.config.fragment_size,
                current_crypto_profile=record.config.crypto_profile.value,
                config_version=record.config.config_version,
                key_epoch=record.config.key_epoch,
                blocks_since_switch=blocks_since_switch,
            )
            self.outcome_snapshots.append(snapshot)
            assert self.policy is not None
            transition = self.policy.observe(
                snapshot,
                duration_s=record.duration_s,
                terminated=record.block_id + 1 == self.total_blocks,
            )
            if (
                transition.guard_intervened
                and self.guard_event_handler is not None
            ):
                event = self.guard_event_handler(transition.fallback_reasons)
                if event is not None:
                    recorded_event = dict(event)
                    self.guard_registry_events.append(recorded_event)
                    if recorded_event.get("rolled_back") is True:
                        self.policy.latch_guarded_baseline()
                        self.guard_event_handler = None

        return self.policy.decide, observe_block
