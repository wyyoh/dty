from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from sacf_rl.data_plane.models import ApplicationCryptoProfile
from sacf_rl.rl.backends import LoopbackMeasuredBackend
from sacf_rl.rl.env import SafeACFEnv
from sacf_rl.rl.network import load_network_profiles


def profiles_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "network_profiles.yaml"


def test_all_required_dynamic_profiles_load_and_integrate_capacity() -> None:
    profiles = load_network_profiles(profiles_path())
    assert set(profiles) >= {
        "stable_good", "stable_weak", "bandwidth_drop", "rtt_spike",
        "burst_loss", "recovery", "mixed_mobile",
    }
    profile = profiles["bandwidth_drop"]
    duration = profile.transmit_duration(80_000_000, 14.0)
    assert duration > 1.0
    assert profile.conditions_at(16.0).bandwidth_mbps == 2


def test_safe_env_runs_one_masked_step_per_superblock() -> None:
    profile = load_network_profiles(profiles_path())["mixed_mobile"]
    env = SafeACFEnv(network_profile=profile, file_size_bytes=2 * 1048576, superblock_size=1048576, seed=7)
    observation, metadata = env.reset(seed=7)
    assert observation.dtype == np.float32
    assert observation.shape == env.observation_space.shape
    assert metadata["network_profile"] == "mixed_mobile"
    action = env.codec.encode(2, 65536, ApplicationCryptoProfile.AES_256_GCM)
    assert env.action_masks()[action]
    observation, reward, terminated, truncated, info = env.step(action)
    assert not terminated and not truncated
    assert np.isfinite(reward)
    assert info["security_violations"] == 0
    assert set(info["reward_components"]) == {
        "completion_time", "goodput", "cpu", "switching", "wire_overhead"
    }
    _observation, _reward, terminated, _truncated, info = env.step(action)
    assert terminated
    assert info["snapshot"]["bytes_acked"] == 2 * 1048576


def test_safe_env_rejects_unavailable_action_before_execution() -> None:
    profile = load_network_profiles(profiles_path())["stable_weak"]
    env = SafeACFEnv(network_profile=profile, file_size_bytes=1048576, superblock_size=1048576)
    env.reset()
    unavailable = env.codec.encode(1, 65536, ApplicationCryptoProfile.SM4_GCM)
    assert not env.action_masks()[unavailable]
    with pytest.raises(ValueError, match="illegal action"):
        env.step(unavailable)


def test_loopback_backend_executes_real_byte_pipeline() -> None:
    profile = load_network_profiles(profiles_path())["stable_good"]
    backend = LoopbackMeasuredBackend({0: 0, 1: 1, 2: 6, 3: 15})
    env = SafeACFEnv(
        network_profile=profile,
        file_size_bytes=65536,
        superblock_size=1048576,
        backend=backend,
        compressibility=0.5,
        seed=11,
    )
    env.reset(seed=11)
    action = env.codec.encode(1, 16384, ApplicationCryptoProfile.AES_256_GCM)
    _observation, _reward, terminated, _truncated, info = env.step(action)
    assert terminated
    assert info["snapshot"]["backend"] == "loopback_measured"
    assert info["snapshot"]["block_id"] == 1
    assert info["security_violations"] == 0
