"""Maskable Gymnasium environment with one action per independent superblock."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

import gymnasium as gym
import numpy as np

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.safety import SafetyContext, SafetyShield
from sacf_rl.control_plane.state import StateBuilder
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.data_plane.models import ApplicationCryptoProfile
from sacf_rl.rl.backends import ComputeCalibration, StepBackend, StepRequest, SurrogateBackend
from sacf_rl.rl.network import NetworkProfile
from sacf_rl.rl.scenarios import EpisodeScenario, ScenarioSampler
from sacf_rl.security import SecurityPolicy, TransportSecurityEvidence


@dataclass(frozen=True, slots=True)
class RewardConfig:
    """Auditable weighted components; hard security remains outside reward."""

    completion_time: float = 1.0
    goodput: float = 0.10
    cpu: float = 0.05
    switching: float = 0.02
    wire_overhead: float = 0.05


class SafeACFEnv(gym.Env[np.ndarray, int]):
    """Dynamic transfer environment that executes only shield-approved actions."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        network_profile: NetworkProfile,
        file_size_bytes: int = 10 * 1024 * 1024,
        superblock_size: int = 4 * 1024 * 1024,
        compressibility: float = 0.55,
        entropy_bits: float = 5.5,
        seed: int = 20260729,
        episode_seed_stride: int = 1,
        reward_config: RewardConfig | None = None,
        backend: StepBackend | None = None,
        state_builder: StateBuilder | None = None,
        max_memory_mib: float = 256.0,
        scenario_sampler: ScenarioSampler | None = None,
        security_policy: SecurityPolicy | None = None,
        transport_evidence: TransportSecurityEvidence | None = None,
    ) -> None:
        super().__init__()
        if file_size_bytes <= 0 or superblock_size not in (1048576, 2097152, 4194304, 8388608):
            raise ValueError("file_size_bytes must be positive and superblock_size must be 1/2/4/8 MiB")
        if not 0 <= compressibility <= 1 or not 0 <= entropy_bits <= 8:
            raise ValueError("content features outside valid ranges")
        initial_scenario = None if scenario_sampler is None else scenario_sampler.sample(seed)
        self.network_profile = network_profile if initial_scenario is None else initial_scenario.network_profile
        self.file_size_bytes = file_size_bytes if initial_scenario is None else initial_scenario.file_size_bytes
        self.superblock_size = superblock_size
        self.compressibility = compressibility if initial_scenario is None else initial_scenario.compressibility
        self.entropy_bits = entropy_bits if initial_scenario is None else initial_scenario.entropy_bits
        self.base_seed = seed
        if not isinstance(episode_seed_stride, int) or isinstance(episode_seed_stride, bool) or episode_seed_stride < 1:
            raise ValueError("episode_seed_stride must be a positive integer")
        self.episode_seed_stride = episode_seed_stride
        self.reward_config = reward_config or RewardConfig()
        if scenario_sampler is not None and backend is not None:
            raise ValueError("scenario_sampler requires the surrogate backend managed by the environment")
        self.backend = backend or SurrogateBackend(
            self.network_profile,
            transport_name=(
                "simulated_reliable_stream"
                if initial_scenario is None
                else initial_scenario.transport
            ),
        )
        self.codec = ActionCodec()
        self.shield = SafetyShield(self.codec)
        self.state_builder = state_builder or StateBuilder(history_length=8)
        self.max_memory_mib = max_memory_mib
        self.security_policy = security_policy or SecurityPolicy.application_only_test(
            name="surrogate-application-only"
        )
        self.transport_evidence = transport_evidence or TransportSecurityEvidence.none(
            "surrogate-no-transport-security"
        )
        self.fallback_action_id = self.codec.encode(1, 65536, ApplicationCryptoProfile.AES_256_GCM)
        self.action_space = gym.spaces.Discrete(len(self.codec))
        self.observation_space = gym.spaces.Box(
            low=-10.0,
            high=10.0,
            shape=(self.state_builder.observation_size,),
            dtype=np.float32,
        )
        self._episode_seed = seed
        self._reset_count = 0
        self._scenario_sampler = scenario_sampler
        self._scenario: EpisodeScenario | None = initial_scenario
        self._profile_offset_s = 0.0 if initial_scenario is None else initial_scenario.profile_offset_s
        self._history: list[TelemetrySnapshot] = []
        self._current_action_id: int | None = None
        self._blocks_since_switch = 0
        self._block_id = 0
        self._bytes_complete = 0
        self._elapsed_s = 0.0

    @property
    def latest_snapshot(self) -> TelemetrySnapshot:
        return self._history[-1]

    @property
    def total_blocks(self) -> int:
        return math.ceil(self.file_size_bytes / self.superblock_size)

    def _initial_snapshot(self) -> TelemetrySnapshot:
        return TelemetrySnapshot(
            timestamp_s=0.0,
            backend=self.backend.name,
            transport=(
                getattr(self.backend, "transport_name", "simulated_reliable_stream")
                if self.backend.name == "surrogate"
                else "loopback_memory"
            ),
            block_id=0,
            file_size_bytes=self.file_size_bytes,
            bytes_sent=0,
            bytes_acked=0,
            # Link-profile capacity is hidden simulator truth, not telemetry.
            bandwidth_estimate_bps=None,
            # No block has completed at reset.  Keeping all block-derived
            # transport observations missing prevents simulator truth from
            # creating a different cold-start mask than real endpoints.
            srtt_ms=None,
            min_rtt_ms=None,
            rttvar_ms=None,
            loss_rate=None,
            reorder_rate=None,
            duplicate_rate=None,
            content_entropy_bits=self.entropy_bits,
            compressibility=self.compressibility,
            current_compression_id=0,
            current_fragment_size=65536,
            current_crypto_profile="NONE",
            config_version=1,
            blocks_since_switch=0,
        )

    def _safety_context(self) -> SafetyContext:
        return SafetyContext(
            security_policy=self.security_policy,
            transport_evidence=self.transport_evidence,
            allowed_compression_ids=frozenset({0, 1, 2, 3}),
            at_superblock_boundary=True,
            proposed_key_epoch=0,
            current_key_epoch=0,
            nonce_state_ok=True,
            cooldown_blocks=1,
            blocks_since_switch=self._blocks_since_switch,
            max_memory_mib=self.max_memory_mib,
            superblock_size=self.superblock_size,
            current_action_id=self._current_action_id,
            fallback_action_id=self.fallback_action_id,
            real_experiment=True,
            transport_profile_locked=True,
        )

    def action_masks(self) -> np.ndarray:
        """sb3-contrib hook; compute a fresh hard mask for the current boundary."""

        return self.shield.legal_mask(self._safety_context()).mask.copy()

    def preview_action(self, action: int):
        """Evaluate one legal surrogate action without advancing environment state."""

        if self.backend.name != "surrogate":
            raise RuntimeError("action preview is available only for the deterministic surrogate")
        mask = self.action_masks()
        if not self.codec.validate(int(action)) or not mask[int(action)]:
            raise ValueError("cannot preview an illegal action")
        action_id = int(action)
        plain_bytes = min(self.superblock_size, self.file_size_bytes - self._bytes_complete)
        return self.backend.execute(
            StepRequest(
                block_id=self._block_id,
                total_blocks=self.total_blocks,
                plain_bytes=plain_bytes,
                cumulative_plain_bytes=self._bytes_complete,
                file_size_bytes=self.file_size_bytes,
                start_time_s=self._profile_offset_s + self._elapsed_s,
                action=self.codec.decode(action_id),
                switched=self._current_action_id is not None and action_id != self._current_action_id,
                compressibility=self.compressibility,
                entropy_bits=self.entropy_bits,
                seed=self._episode_seed,
            )
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is None:
            self._episode_seed = self.base_seed + self._reset_count * self.episode_seed_stride
            self._reset_count += 1
        else:
            self._episode_seed = seed
            expected = self.base_seed + self._reset_count * self.episode_seed_stride
            if seed == expected:
                self._reset_count += 1
        if self._scenario_sampler is not None:
            scenario = self._scenario_sampler.sample(self._episode_seed)
            self._scenario = scenario
            self.network_profile = scenario.network_profile
            self.file_size_bytes = scenario.file_size_bytes
            self.compressibility = scenario.compressibility
            self.entropy_bits = scenario.entropy_bits
            self._profile_offset_s = scenario.profile_offset_s
            self.backend = SurrogateBackend(
                self.network_profile,
                transport_name=scenario.transport,
                compute_calibration=ComputeCalibration(
                    cpu_load_fraction=scenario.cpu_load_fraction,
                    compression_throughput_scale=scenario.compression_throughput_scale,
                    crypto_throughput_scale=scenario.crypto_throughput_scale,
                ),
            )
        self._block_id = 0
        self._bytes_complete = 0
        self._elapsed_s = 0.0
        self._current_action_id = None
        self._blocks_since_switch = 0
        self.backend.reset(seed=self._episode_seed, file_size_bytes=self.file_size_bytes, superblock_size=self.superblock_size)
        self._history = [self._initial_snapshot()]
        observation = self.state_builder.build(self._history)
        return observation, {
            "action_schema_hash": self.codec.schema_hash,
            "state_schema_hash": self.state_builder.schema_hash,
            "network_profile": self.network_profile.name,
            "seed": self._episode_seed,
            "scenario": None if self._scenario is None else self._scenario.to_dict(),
        }

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._bytes_complete >= self.file_size_bytes:
            raise RuntimeError("step called after episode completion")
        mask = self.action_masks()
        if not self.codec.validate(int(action)) or not mask[int(action)]:
            raise ValueError(f"illegal action at block boundary: {action}")
        action_id = int(action)
        spec = self.codec.decode(action_id)
        switched = self._current_action_id is not None and action_id != self._current_action_id
        plain_bytes = min(self.superblock_size, self.file_size_bytes - self._bytes_complete)
        result = self.backend.execute(
            StepRequest(
                block_id=self._block_id,
                total_blocks=self.total_blocks,
                plain_bytes=plain_bytes,
                cumulative_plain_bytes=self._bytes_complete,
                file_size_bytes=self.file_size_bytes,
                start_time_s=self._profile_offset_s + self._elapsed_s,
                action=spec,
                switched=switched,
                compressibility=self.compressibility,
                entropy_bits=self.entropy_bits,
                seed=self._episode_seed,
            )
        )
        self._elapsed_s += result.duration_s
        self._bytes_complete += plain_bytes
        self._block_id += 1
        self._blocks_since_switch = 0 if switched else self._blocks_since_switch + 1
        self._current_action_id = action_id
        self._history.append(result.snapshot)
        self._history = self._history[-self.state_builder.history_length :]

        overhead_ratio = result.wire_bytes / max(plain_bytes, 1) - 1.0
        components = {
            "completion_time": -result.duration_s,
            "goodput": math.log1p((result.snapshot.goodput_bps or 0.0) / 1_000_000),
            "cpu": -(result.snapshot.cpu_percent or 0.0) / 100,
            "switching": -float(switched),
            "wire_overhead": -max(overhead_ratio, 0.0),
        }
        weights = asdict(self.reward_config)
        reward = float(sum(weights[name] * value for name, value in components.items()))
        terminated = self._bytes_complete >= self.file_size_bytes
        observation = self.state_builder.build(self._history)
        info: dict[str, Any] = {
            "action_id": action_id,
            "action": spec.to_dict(),
            "action_schema_hash": self.codec.schema_hash,
            "state_schema_hash": self.state_builder.schema_hash,
            "legal_action_count": int(np.count_nonzero(mask)),
            "reward_components": components,
            "reward_weights": weights,
            "snapshot": result.snapshot.to_dict(),
            "wire_bytes": result.wire_bytes,
            "compressed_bytes": result.compressed_bytes,
            "duration_s": result.duration_s,
            "simulator_audit_metrics": dict(result.simulator_audit_metrics),
            "elapsed_s": self._elapsed_s,
            "security_violations": 0,
            "scenario_id": None if self._scenario is None else self._scenario.scenario_id,
            "scenario": None if self._scenario is None else self._scenario.to_dict(),
            "episode_seed": self._episode_seed,
            "network_profile": self.network_profile.name,
        }
        return observation, reward, terminated, False, info
