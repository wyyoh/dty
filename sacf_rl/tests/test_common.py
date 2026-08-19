from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from sacf_rl.cli import main
from sacf_rl.common.capabilities import detect_capabilities
from sacf_rl.common.config import load_project_config, validate_project_config
from sacf_rl.common.hashing import sha256_bytes, sha256_file
from sacf_rl.common.jsonlog import JsonEventLogger


def test_default_config_is_valid_and_complete() -> None:
    config = load_project_config()
    assert config.schema_version == 2
    assert config.superblock_size == 4 * 1024 * 1024
    assert config.fragment_sizes == (4096, 16384, 65536, 262144, 1048576, 4194304)
    assert config.compression_levels == {0: 0, 1: 1, 2: 6, 3: 15}
    assert config.security_policy.required_application.data_authentication
    assert config.security_policy.required_combined.peer_authentication
    assert config.security_policy.required_combined.forward_secrecy


def test_schema_v1_security_level_is_expanded_to_capability_vector() -> None:
    raw = load_project_config().to_dict()
    raw["schema_version"] = 1
    raw.pop("security_policy")
    raw["crypto_profiles"] = ["AES_256_GCM"]
    raw["security_level"] = 3
    raw["minimum_tag_bits"] = 128
    config = validate_project_config(raw)
    assert config.schema_version == 2
    assert config.security_policy.required_application.data_authentication
    assert config.security_policy.required_combined.peer_authentication
    assert config.security_policy.required_combined.forward_secrecy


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


def test_experiment_candidate_id_requires_registry_root(tmp_path: Path) -> None:
    config = Path(__file__).resolve().parents[1] / "configs" / "experiment_smoke.yaml"
    with pytest.raises(SystemExit) as raised:
        main([
            "experiment",
            "--config", str(config),
            "--artifact-root", str(tmp_path / "artifacts"),
            "--candidate-id", "orphan-candidate",
        ])
    assert raised.value.code == 2
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize("profile", ["NONE", "SM4_CTR", "SM4_CBC"])
def test_transfer_cli_cannot_bypass_default_application_policy(tmp_path: Path, profile: str) -> None:
    source = tmp_path / "source.bin"
    destination = tmp_path / f"unsafe-{profile}.bin"
    source.write_bytes(b"security-policy")
    with pytest.raises(SystemExit) as raised:
        main([
            "transfer", "--backend", "loopback", "--source", str(source),
            "--output", str(destination), "--crypto", profile,
        ])
    assert raised.value.code == 2
    assert not destination.exists()


def test_transfer_cli_empty_file_cannot_bypass_legacy_level3(tmp_path: Path) -> None:
    raw = load_project_config().to_dict()
    raw["schema_version"] = 1
    raw.pop("security_policy")
    raw["crypto_profiles"] = ["AES_256_GCM"]
    raw["security_level"] = 3
    raw["minimum_tag_bits"] = 128
    config = tmp_path / "legacy-level3.yaml"
    config.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    source = tmp_path / "empty.bin"
    destination = tmp_path / "must-not-exist.bin"
    source.write_bytes(b"")
    with pytest.raises(SystemExit) as raised:
        main([
            "transfer", "--backend", "loopback", "--config", str(config),
            "--source", str(source), "--output", str(destination),
            "--crypto", "AES_256_GCM",
        ])
    assert raised.value.code == 2
    assert not destination.exists()
