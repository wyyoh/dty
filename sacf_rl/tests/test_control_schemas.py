from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.state import FEATURE_NAMES, STATE_SCHEMA_VERSION, StateBuilder
from sacf_rl.control_plane.telemetry import TelemetrySnapshot
from sacf_rl.data_plane.models import ApplicationCryptoProfile


def snapshot(**overrides: object) -> TelemetrySnapshot:
    values: dict[str, object] = {
        "timestamp_s": 1.0,
        "backend": "simulated",
        "transport": "simulated",
        "block_id": 0,
        "file_size_bytes": 10_000,
        "bytes_sent": 1_000,
        "bytes_acked": 900,
        "goodput_bps": 1_000_000.0,
        "srtt_ms": 100.0,
        "loss_rate": 0.02,
        "cpu_percent": 20.0,
        "memory_mib": 64.0,
        "compressibility": 0.5,
        "content_entropy_bits": 5.0,
        "current_compression_id": 1,
        "current_fragment_size": 65536,
        "current_crypto_profile": "AES_256_GCM",
    }
    values.update(overrides)
    return TelemetrySnapshot(**values)  # type: ignore[arg-type]


def test_telemetry_preserves_missing_protocol_fields() -> None:
    value = snapshot(goodput_bps=None, cwnd_bytes=None, pto_count=None)
    assert value.to_dict()["cwnd_bytes"] is None
    with pytest.raises(ValueError, match="bytes_acked"):
        snapshot(bytes_sent=1, bytes_acked=2)


def test_state_is_fixed_float32_with_padding_and_missing_mask() -> None:
    builder = StateBuilder(history_length=8)
    state = builder.build([snapshot(goodput_bps=None)])
    assert state.dtype == np.float32
    assert state.shape == (builder.observation_size,)
    rows = state.reshape(8, len(FEATURE_NAMES) * 2)
    assert np.all(rows[:7, len(FEATURE_NAMES) :] == 1.0)
    goodput_index = FEATURE_NAMES.index("log_previous_block_goodput_bps")
    assert rows[-1, goodput_index] == 0.0
    assert rows[-1, len(FEATURE_NAMES) + goodput_index] == 1.0


def test_state_schema_and_normalization_round_trip(tmp_path: Path) -> None:
    builder = StateBuilder()
    builder.fit([snapshot(goodput_bps=1e6), snapshot(goodput_bps=2e6, srtt_ms=None)])
    assert builder.is_fitted
    assert not builder.is_frozen
    builder.freeze()
    assert builder.is_frozen
    with pytest.raises(RuntimeError, match="frozen"):
        builder.fit([snapshot()])
    with pytest.raises(ValueError, match="read-only"):
        builder.mean[0] = 1.0
    path = tmp_path / "state-schema.json"
    builder.save(path)
    loaded = StateBuilder.load(path)
    assert loaded.schema_hash == builder.schema_hash
    assert loaded.stats_hash == builder.stats_hash
    assert loaded.is_fitted and loaded.is_frozen
    assert loaded.clone().stats_hash == loaded.stats_hash
    assert np.array_equal(loaded.build([snapshot()]), builder.build([snapshot()]))


def test_v3_learning_feature_contract_is_exact_and_excludes_audit_fields() -> None:
    assert STATE_SCHEMA_VERSION == 3
    assert FEATURE_NAMES == (
        "progress_ratio",
        "ack_ratio",
        "log_previous_block_goodput_bps",
        "log_previous_block_effective_framed_rate_bps",
        "srtt_s",
        "min_rtt_s",
        "rttvar_s",
        "transport_tcp_tls",
        "transport_quic_tls",
        "log_cwnd_bytes",
        "entropy_fraction",
        "compressibility",
        "compression_id_fraction",
        "fragment_size_fraction",
        "crypto_security_fraction",
        "blocks_since_switch_fraction",
    )
    assert not {
        "backend_surrogate", "loss_rate", "log_retransmissions",
        "log_timeout_count", "log_pto_count", "log_bytes_in_flight",
        "log_pacing_rate_bps", "log_delivery_rate_bps",
        "app_feedback_delay_s", "queue_delay_s", "cpu_fraction",
        "log_memory_mib", "failure_count_fraction",
    } & set(FEATURE_NAMES)


def test_state_builder_rejects_v2_artifact(tmp_path: Path) -> None:
    path = tmp_path / "state-schema.json"
    StateBuilder().freeze().save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    raw["version"] = 2
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="schema version|feature order"):
        StateBuilder.load(path)


def test_backend_provenance_cannot_change_v3_learning_state() -> None:
    builder = StateBuilder(history_length=1)
    surrogate = snapshot(backend="surrogate")
    real = snapshot(backend="tcp_tls13_netem")
    assert np.array_equal(builder.build([surrogate]), builder.build([real]))


def test_action_ids_are_stable_and_transport_is_absent(tmp_path: Path) -> None:
    codec = ActionCodec()
    assert len(codec) == 4 * 6 * 7
    assert codec.encode(0, 4096, ApplicationCryptoProfile.NONE) == 0
    assert codec.encode(0, 4096, ApplicationCryptoProfile.MOCK_AEAD) == 6
    assert codec.encode(1, 4096, ApplicationCryptoProfile.NONE) == 42
    path = tmp_path / "actions.json"
    codec.save(path)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert "transport" not in " ".join(raw["fields"])
    assert ActionCodec.load_and_validate(path).schema_hash == codec.schema_hash


def test_action_codec_rejects_invalid_ids_and_tuples() -> None:
    codec = ActionCodec()
    with pytest.raises(ValueError):
        codec.decode(-1)
    with pytest.raises(ValueError):
        codec.decode(len(codec))
    with pytest.raises(ValueError):
        codec.encode(5, 4096, ApplicationCryptoProfile.NONE)
