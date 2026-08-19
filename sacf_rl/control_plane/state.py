"""Fixed float32 history construction with explicit missing-value masks."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from sacf_rl.control_plane.telemetry import TelemetrySnapshot


STATE_SCHEMA_VERSION = 2
FEATURE_NAMES = (
    "progress_ratio",
    "ack_ratio",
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
    "transport_tcp_tls",
    "transport_quic_tls",
    "backend_surrogate",
    "log_cwnd_bytes",
    "log_bytes_in_flight",
    "log_pacing_rate_bps",
    "log_delivery_rate_bps",
    "app_feedback_delay_s",
    "queue_delay_s",
    "cpu_fraction",
    "log_memory_mib",
    "log_compression_mbps",
    "log_encryption_mbps",
    "log_decryption_mbps",
    "entropy_fraction",
    "compressibility",
    "compression_id_fraction",
    "fragment_size_fraction",
    "crypto_security_fraction",
    "blocks_since_switch_fraction",
    "failure_count_fraction",
)


def _log(value: float | int | None) -> float | None:
    return None if value is None else math.log1p(max(float(value), 0.0))


def _clip(value: float | None, low: float, high: float) -> float | None:
    return None if value is None else min(max(float(value), low), high)


def _crypto_fraction(profile: str) -> float:
    ranks = {
        "NONE": 0.0,
        "SM4_CTR": 1 / 3,
        "SM4_CBC": 1 / 3,
        "SM4_CBC_HMAC_SM3": 1.0,
        "SM4_GCM": 1.0,
        "AES_256_GCM": 1.0,
        "MOCK_AEAD": 1.0,
    }
    return ranks.get(profile, 0.0)


def _features(snapshot: TelemetrySnapshot) -> tuple[np.ndarray, np.ndarray]:
    file_size = max(snapshot.file_size_bytes, 1)
    failure_count = snapshot.authentication_failures + snapshot.decryption_failures + snapshot.decompression_failures
    raw: tuple[float | None, ...] = (
        _clip(snapshot.bytes_sent / file_size, 0, 1),
        _clip(snapshot.bytes_acked / max(snapshot.bytes_sent, 1), 0, 1),
        _log(snapshot.goodput_bps),
        _log(snapshot.send_rate_bps),
        _log(snapshot.bandwidth_estimate_bps),
        _clip(None if snapshot.srtt_ms is None else snapshot.srtt_ms / 1000, 0, 10),
        _clip(None if snapshot.min_rtt_ms is None else snapshot.min_rtt_ms / 1000, 0, 10),
        _clip(None if snapshot.rttvar_ms is None else snapshot.rttvar_ms / 1000, 0, 10),
        snapshot.loss_rate,
        snapshot.reorder_rate,
        snapshot.duplicate_rate,
        _log(snapshot.retransmissions),
        _log(snapshot.timeout_count),
        _log(snapshot.pto_count),
        float("tcp" in snapshot.transport.lower() and "tls" in snapshot.transport.lower()),
        float("quic" in snapshot.transport.lower()),
        float(snapshot.backend.lower() in {"surrogate", "simulation", "simulated"}),
        _log(snapshot.cwnd_bytes),
        _log(snapshot.bytes_in_flight),
        _log(snapshot.pacing_rate_bps),
        _log(snapshot.delivery_rate_bps),
        _clip(None if snapshot.app_feedback_delay_ms is None else snapshot.app_feedback_delay_ms / 1000, 0, 30),
        _clip(None if snapshot.queue_delay_ms is None else snapshot.queue_delay_ms / 1000, 0, 30),
        None if snapshot.cpu_percent is None else snapshot.cpu_percent / 100,
        _log(snapshot.memory_mib),
        _log(snapshot.compression_mbps),
        _log(snapshot.encryption_mbps),
        _log(snapshot.decryption_mbps),
        None if snapshot.content_entropy_bits is None else snapshot.content_entropy_bits / 8,
        snapshot.compressibility,
        snapshot.current_compression_id / 3,
        math.log2(max(snapshot.current_fragment_size, 4096) / 4096) / 10,
        _crypto_fraction(snapshot.current_crypto_profile),
        min(snapshot.blocks_since_switch / 8, 1),
        min(failure_count / 4, 1),
    )
    missing = np.fromiter((value is None for value in raw), dtype=np.float32)
    values = np.fromiter((0.0 if value is None else float(value) for value in raw), dtype=np.float32)
    return values, missing


class StateBuilder:
    """Build K=8 normalized histories and persist their exact schema/stats."""

    def __init__(
        self,
        history_length: int = 8,
        mean: Sequence[float] | None = None,
        std: Sequence[float] | None = None,
        *,
        fitted: bool | None = None,
        frozen: bool = False,
    ) -> None:
        if history_length < 1:
            raise ValueError("history_length must be positive")
        if (mean is None) != (std is None):
            raise ValueError("normalization mean and std must be supplied together")
        self.history_length = history_length
        count = len(FEATURE_NAMES)
        self.mean = np.zeros(count, dtype=np.float32) if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = np.ones(count, dtype=np.float32) if std is None else np.asarray(std, dtype=np.float32)
        if self.mean.shape != (count,) or self.std.shape != (count,):
            raise ValueError("normalization vectors do not match feature schema")
        if np.any(~np.isfinite(self.mean)) or np.any(~np.isfinite(self.std)) or np.any(self.std <= 0):
            raise ValueError("normalization stats must be finite with positive std")
        self._fitted = (mean is not None) if fitted is None else bool(fitted)
        self._frozen = bool(frozen)
        if self._frozen:
            self.mean.setflags(write=False)
            self.std.setflags(write=False)

    @property
    def is_fitted(self) -> bool:
        """Whether the statistics were explicitly estimated or supplied."""

        return self._fitted

    @property
    def is_frozen(self) -> bool:
        """Whether subsequent fitting is prohibited."""

        return self._frozen

    def freeze(self) -> "StateBuilder":
        """Freeze normalization statistics before dataset creation or training."""

        self._frozen = True
        self.mean.setflags(write=False)
        self.std.setflags(write=False)
        return self

    def clone(self, *, frozen: bool | None = None) -> "StateBuilder":
        """Create an independent builder with identical schema and statistics."""

        return StateBuilder(
            self.history_length,
            self.mean.copy(),
            self.std.copy(),
            fitted=self._fitted,
            frozen=self._frozen if frozen is None else frozen,
        )

    @property
    def observation_size(self) -> int:
        return self.history_length * len(FEATURE_NAMES) * 2

    @property
    def schema_hash(self) -> str:
        payload = json.dumps(
            {"version": STATE_SCHEMA_VERSION, "history_length": self.history_length, "features": FEATURE_NAMES},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    @property
    def stats_hash(self) -> str:
        payload = self.mean.astype("<f4").tobytes() + self.std.astype("<f4").tobytes()
        return hashlib.sha256(payload).hexdigest()

    def fit(self, snapshots: Iterable[TelemetrySnapshot]) -> None:
        """Fit mean/std using only present values; missing values retain neutral stats."""

        if self._frozen:
            raise RuntimeError("normalization statistics are frozen")
        rows: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        for snapshot in snapshots:
            values, missing = _features(snapshot)
            rows.append(values)
            masks.append(missing)
        if not rows:
            raise ValueError("at least one snapshot is required to fit normalization")
        matrix = np.stack(rows)
        missing_matrix = np.stack(masks).astype(bool)
        means = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        stds = np.ones(len(FEATURE_NAMES), dtype=np.float32)
        for index in range(len(FEATURE_NAMES)):
            present = matrix[~missing_matrix[:, index], index]
            if present.size:
                means[index] = float(np.mean(present))
                deviation = float(np.std(present))
                stds[index] = deviation if deviation > 1e-6 else 1.0
        self.mean = means
        self.std = stds
        self._fitted = True

    def build(self, history: Sequence[TelemetrySnapshot]) -> np.ndarray:
        """Return chronological normalized values followed by missing masks."""

        selected = list(history[-self.history_length :])
        rows: list[np.ndarray] = []
        missing_rows: list[np.ndarray] = []
        padding = self.history_length - len(selected)
        for _ in range(padding):
            rows.append(np.zeros(len(FEATURE_NAMES), dtype=np.float32))
            missing_rows.append(np.ones(len(FEATURE_NAMES), dtype=np.float32))
        for snapshot in selected:
            values, missing = _features(snapshot)
            normalized = np.clip((values - self.mean) / self.std, -10.0, 10.0)
            normalized[missing.astype(bool)] = 0.0
            rows.append(normalized.astype(np.float32))
            missing_rows.append(missing)
        combined = np.concatenate([np.stack(rows), np.stack(missing_rows)], axis=1).reshape(-1)
        if combined.shape != (self.observation_size,) or combined.dtype != np.float32:
            raise RuntimeError("state construction violated fixed schema")
        return combined

    def save(self, path: str | Path) -> None:
        """Persist version, ordering, normalization, and hashes with the model."""

        payload = {
            "version": STATE_SCHEMA_VERSION,
            "history_length": self.history_length,
            "features": list(FEATURE_NAMES),
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "fitted": self._fitted,
            "frozen": self._frozen,
            "schema_hash": self.schema_hash,
            "stats_hash": self.stats_hash,
        }
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "StateBuilder":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw.get("version") != STATE_SCHEMA_VERSION or tuple(raw.get("features", ())) != FEATURE_NAMES:
            raise ValueError("state schema version or feature order mismatch")
        builder = cls(
            raw["history_length"],
            raw["mean"],
            raw["std"],
            fitted=bool(raw.get("fitted", True)),
            frozen=bool(raw.get("frozen", True)),
        )
        if raw.get("schema_hash") != builder.schema_hash or raw.get("stats_hash") != builder.stats_hash:
            raise ValueError("state schema or normalization hash mismatch")
        return builder
