"""Simulation and RL features, loaded only when their optional extra is used."""

from __future__ import annotations

from typing import Any


__all__ = ["NetworkProfile", "RewardConfig", "SafeACFEnv", "load_network_profiles"]


def __getattr__(name: str) -> Any:
    if name in {"RewardConfig", "SafeACFEnv"}:
        from sacf_rl.rl.env import RewardConfig, SafeACFEnv

        return {"RewardConfig": RewardConfig, "SafeACFEnv": SafeACFEnv}[name]
    if name in {"NetworkProfile", "load_network_profiles"}:
        from sacf_rl.rl.network import NetworkProfile, load_network_profiles

        return {"NetworkProfile": NetworkProfile, "load_network_profiles": load_network_profiles}[name]
    raise AttributeError(name)
