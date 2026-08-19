"""Deterministic baselines sharing the same legal-action contract."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import yaml

from sacf_rl.control_plane.actions import ActionCodec, ActionSpec
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.data_plane.models import ApplicationCryptoProfile


class DecisionPolicy(Protocol):
    """Common baseline/learner interface."""

    name: str

    def decide(self, snapshot: TelemetrySnapshot, action_mask: np.ndarray, codec: ActionCodec) -> int:
        """Return one action ID that is true in ``action_mask``."""


def _check_mask(action_mask: np.ndarray, codec: ActionCodec) -> np.ndarray:
    mask = np.asarray(action_mask, dtype=np.bool_)
    if mask.shape != (len(codec),) or not np.any(mask):
        raise ValueError("action_mask must match codec and contain a legal action")
    return mask


def _first_legal(mask: np.ndarray) -> int:
    return int(np.flatnonzero(mask)[0])


@dataclass(slots=True)
class ConservativeFallbackPolicy:
    """Prefer authenticated, moderate-cost actions and always remain deterministic."""

    preferred: Sequence[tuple[int, int, ApplicationCryptoProfile]]
    name: str = "conservative_fallback"

    def decide(self, snapshot: TelemetrySnapshot, action_mask: np.ndarray, codec: ActionCodec) -> int:
        mask = _check_mask(action_mask, codec)
        for compression_id, fragment_size, crypto_profile in self.preferred:
            candidate = codec.encode(compression_id, fragment_size, crypto_profile)
            if mask[candidate]:
                return candidate
        if codec.validate(codec.encode(0, 65536, ApplicationCryptoProfile.AES_256_GCM)):
            candidate = codec.encode(0, 65536, ApplicationCryptoProfile.AES_256_GCM)
            if mask[candidate]:
                return candidate
        return _first_legal(mask)


@dataclass(slots=True)
class FCSTPolicy:
    """Fixed configuration selected before evaluation."""

    fixed_action_id: int
    fallback: ConservativeFallbackPolicy
    name: str = "FCST"

    def decide(self, snapshot: TelemetrySnapshot, action_mask: np.ndarray, codec: ActionCodec) -> int:
        mask = _check_mask(action_mask, codec)
        if codec.validate(self.fixed_action_id) and mask[self.fixed_action_id]:
            return self.fixed_action_id
        return self.fallback.decide(snapshot, mask, codec)


@dataclass(slots=True)
class TTTPolicy:
    """Three-tier threshold baseline loaded from an explicit YAML profile."""

    loss_threshold: float
    severe_loss_threshold: float
    rtt_threshold_ms: float
    severe_rtt_threshold_ms: float
    stable_action_id: int
    weak_action_id: int
    severe_action_id: int
    fallback: ConservativeFallbackPolicy
    name: str = "TTT"

    def decide(self, snapshot: TelemetrySnapshot, action_mask: np.ndarray, codec: ActionCodec) -> int:
        mask = _check_mask(action_mask, codec)
        loss = snapshot.loss_rate or 0.0
        rtt = snapshot.srtt_ms or 0.0
        if loss >= self.severe_loss_threshold or rtt >= self.severe_rtt_threshold_ms:
            candidate = self.severe_action_id
        elif loss >= self.loss_threshold or rtt >= self.rtt_threshold_ms:
            candidate = self.weak_action_id
        else:
            candidate = self.stable_action_id
        return candidate if codec.validate(candidate) and mask[candidate] else self.fallback.decide(snapshot, mask, codec)


@dataclass(slots=True)
class ACFETeacherPolicy:
    """Finite legal-space cost oracle used as teacher and deterministic fallback."""

    name: str = "ACFE"

    @staticmethod
    def _compression_ratio(level: int, compressibility: float) -> float:
        gain = {0: 0.0, 1: 0.40, 2: 0.58, 3: 0.68}[level]
        return max(0.04, 1.0 - gain * compressibility)

    @staticmethod
    def _crypto_throughput_mib(profile: ApplicationCryptoProfile) -> float:
        return {
            ApplicationCryptoProfile.NONE: math.inf,
            ApplicationCryptoProfile.SM4_CTR: 0.35,
            ApplicationCryptoProfile.SM4_CBC: 0.22,
            ApplicationCryptoProfile.SM4_CBC_HMAC_SM3: 0.20,
            ApplicationCryptoProfile.SM4_GCM: 0.20,
            ApplicationCryptoProfile.AES_256_GCM: 500.0,
            ApplicationCryptoProfile.MOCK_AEAD: 1000.0,
        }[profile]

    def predicted_cost(self, action: ActionSpec, snapshot: TelemetrySnapshot) -> float:
        remaining = max(snapshot.file_size_bytes - snapshot.bytes_acked, 1)
        compressibility = snapshot.compressibility if snapshot.compressibility is not None else 0.4
        ratio = self._compression_ratio(action.compression_id, compressibility)
        wire_payload = remaining * ratio
        fragment_count = max(1, math.ceil(wire_payload / action.fragment_size))
        wire_bytes = wire_payload + fragment_count * 480
        measured_goodput = snapshot.goodput_bps
        if measured_goodput is not None:
            # Goodput already includes recovery and loss. Applying (1-loss) again
            # would charge the same observed impairment twice.
            network_s = wire_bytes * 8 / max(measured_goodput, 1.0)
        else:
            raw_capacity = snapshot.bandwidth_estimate_bps or 5_000_000.0
            loss = min(snapshot.loss_rate or 0.0, 0.95)
            network_s = wire_bytes * 8 / max(raw_capacity, 1.0) / max(1.0 - loss, 0.05)
        compression_mib_s = {0: math.inf, 1: 120.0, 2: 60.0, 3: 25.0}[action.compression_id]
        compression_s = 0.0 if math.isinf(compression_mib_s) else remaining / (1024 * 1024) / compression_mib_s
        crypto_mib_s = self._crypto_throughput_mib(action.crypto_profile)
        crypto_s = 0.0 if math.isinf(crypto_mib_s) else 2 * wire_payload / (1024 * 1024) / crypto_mib_s
        current_switch = (
            action.compression_id != snapshot.current_compression_id
            or action.fragment_size != snapshot.current_fragment_size
            or action.crypto_profile.value != snapshot.current_crypto_profile
        )
        return network_s + compression_s + crypto_s + (0.002 if current_switch else 0.0)

    def decide(self, snapshot: TelemetrySnapshot, action_mask: np.ndarray, codec: ActionCodec) -> int:
        mask = _check_mask(action_mask, codec)
        legal = (codec.decode(int(index)) for index in np.flatnonzero(mask))
        return min(legal, key=lambda action: (self.predicted_cost(action, snapshot), action.action_id)).action_id


@dataclass(slots=True)
class BDPHeuristicPolicy:
    """Select a logical fragment near the observed bandwidth-delay product."""

    fallback: ConservativeFallbackPolicy
    name: str = "BDP"

    def decide(self, snapshot: TelemetrySnapshot, action_mask: np.ndarray, codec: ActionCodec) -> int:
        mask = _check_mask(action_mask, codec)
        bandwidth = snapshot.bandwidth_estimate_bps or snapshot.goodput_bps
        rtt_ms = snapshot.srtt_ms
        if bandwidth is None or rtt_ms is None:
            return self.fallback.decide(snapshot, mask, codec)
        bdp_bytes = max(4096.0, bandwidth * (rtt_ms / 1000) / 8)
        compressibility = snapshot.compressibility or 0.0
        compression_id = 2 if compressibility >= 0.5 else 1 if compressibility >= 0.2 else 0
        legal_actions = [codec.decode(int(index)) for index in np.flatnonzero(mask)]
        preferred = [
            action for action in legal_actions
            if action.compression_id == compression_id
            and action.crypto_profile in {
                ApplicationCryptoProfile.AES_256_GCM,
                ApplicationCryptoProfile.SM4_CBC_HMAC_SM3,
                ApplicationCryptoProfile.SM4_GCM,
            }
        ]
        candidates = preferred or legal_actions
        return min(candidates, key=lambda action: (abs(math.log2(action.fragment_size / bdp_bytes)), action.action_id)).action_id


@dataclass(slots=True)
class SequentialPolicy:
    """One-pass coordinate optimization: compression, then fragmentation, then crypto."""

    fallback: ConservativeFallbackPolicy
    teacher: ACFETeacherPolicy
    name: str = "Sequential"

    def decide(self, snapshot: TelemetrySnapshot, action_mask: np.ndarray, codec: ActionCodec) -> int:
        mask = _check_mask(action_mask, codec)
        try:
            current = codec.encode(
                snapshot.current_compression_id,
                snapshot.current_fragment_size,
                ApplicationCryptoProfile(snapshot.current_crypto_profile),
            )
        except ValueError:
            current = self.fallback.decide(snapshot, mask, codec)
        if not mask[current]:
            current = self.fallback.decide(snapshot, mask, codec)
        selected = codec.decode(current)

        compression_candidates = [
            action for action in codec.list_actions()
            if mask[action.action_id]
            and action.fragment_size == selected.fragment_size
            and action.crypto_profile == selected.crypto_profile
        ]
        if compression_candidates:
            selected = min(compression_candidates, key=lambda action: (self.teacher.predicted_cost(action, snapshot), action.action_id))
        fragment_candidates = [
            action for action in codec.list_actions()
            if mask[action.action_id]
            and action.compression_id == selected.compression_id
            and action.crypto_profile == selected.crypto_profile
        ]
        if fragment_candidates:
            selected = min(fragment_candidates, key=lambda action: (self.teacher.predicted_cost(action, snapshot), action.action_id))
        crypto_candidates = [
            action for action in codec.list_actions()
            if mask[action.action_id]
            and action.compression_id == selected.compression_id
            and action.fragment_size == selected.fragment_size
        ]
        if crypto_candidates:
            selected = min(crypto_candidates, key=lambda action: (self.teacher.predicted_cost(action, snapshot), action.action_id))
        return selected.action_id


def _action_tuple(raw: dict[str, object]) -> tuple[int, int, ApplicationCryptoProfile]:
    return (
        int(raw["compression_id"]),
        int(raw["fragment_size"]),
        ApplicationCryptoProfile(str(raw["crypto_profile"])),
    )


def load_baselines(path: str | Path, codec: ActionCodec) -> dict[str, DecisionPolicy]:
    """Load FCST/TTT/fallback profiles and return all deterministic baselines."""

    with Path(path).open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("unsupported baseline configuration schema")
    fallback_raw = raw["fallback"]["preferred"]
    fallback = ConservativeFallbackPolicy(tuple(_action_tuple(item) for item in fallback_raw))
    fcst_tuple = _action_tuple(raw["fcst"])
    fcst = FCSTPolicy(codec.encode(*fcst_tuple), fallback)
    ttt_raw = raw["ttt"]
    ttt = TTTPolicy(
        loss_threshold=float(ttt_raw["loss_threshold"]),
        severe_loss_threshold=float(ttt_raw["severe_loss_threshold"]),
        rtt_threshold_ms=float(ttt_raw["rtt_threshold_ms"]),
        severe_rtt_threshold_ms=float(ttt_raw["severe_rtt_threshold_ms"]),
        stable_action_id=codec.encode(*_action_tuple(ttt_raw["stable"])),
        weak_action_id=codec.encode(*_action_tuple(ttt_raw["weak"])),
        severe_action_id=codec.encode(*_action_tuple(ttt_raw["severe"])),
        fallback=fallback,
    )
    teacher = ACFETeacherPolicy()
    return {
        "fallback": fallback,
        "FCST": fcst,
        "TTT": ttt,
        "Sequential": SequentialPolicy(fallback, teacher),
        "ACFE": teacher,
        "BDP": BDPHeuristicPolicy(fallback),
    }
