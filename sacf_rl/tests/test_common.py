from __future__ import annotations

import json
from pathlib import Path

import pytest

from sacf_rl.cli import main
from sacf_rl.common.capabilities import detect_capabilities
from sacf_rl.common.config import load_project_config, validate_project_config
from sacf_rl.common.hashing import sha256_bytes, sha256_file
from sacf_rl.common.jsonlog import JsonEventLogger


def test_default_config_is_valid_and_complete() -> None:
    config = load_project_config()
    assert config.superblock_size == 4 * 1024 * 1024
    assert config.fragment_sizes == (4096, 16384, 65536, 262144, 1048576, 4194304)
    assert config.compression_levels == {0: 0, 1: 1, 2: 6, 3: 15}


def test_config_rejects_unknown_fragment_size() -> None:
    raw = load_project_config().to_dict()
    raw["fragment_sizes"] = [12345]
    with pytest.raises(ValueError, match="unsupported"):
        validate_project_config(raw)


def test_capabilities_never_claim_handwritten_sm4_gcm() -> None:
    capabilities = detect_capabilities()
    assert capabilities.sm4_gcm_vetted is False
    assert any("SM4-GCM" in note for note in capabilities.notes)


def test_streaming_hash_matches_bytes(tmp_path: Path) -> None:
    data = b"sacf-rl" * 1000
    source = tmp_path / "source.bin"
    source.write_bytes(data)
    assert sha256_file(source, chunk_size=31) == sha256_bytes(data)


def test_json_logger_redacts_secrets(tmp_path: Path) -> None:
    path = tmp_path / "events.jsonl"
    with JsonEventLogger(path, "run-1", "test") as logger:
        logger.log("crypto", key="secret", nested={"plaintext": "private", "ok": True})
    event = json.loads(path.read_text(encoding="utf-8"))
    assert event["key"] == "<redacted>"
    assert event["nested"]["plaintext"] == "<redacted>"
    assert event["nested"]["ok"] is True


def test_generate_data_is_deterministic(tmp_path: Path) -> None:
    first = tmp_path / "a.bin"
    second = tmp_path / "b.bin"
    assert main(["generate-data", "--output", str(first), "--size-mib", "1", "--seed", "7"]) == 0
    assert main(["generate-data", "--output", str(second), "--size-mib", "1", "--seed", "7"]) == 0
    assert first.stat().st_size == 1024 * 1024
    assert sha256_file(first) == sha256_file(second)

