from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from sacf_rl.experiments.linux_netem_runner import (
    CONDITION_HASH_DOMAIN,
    NETEM_SCHEDULE_HASH_DOMAIN,
    _ProfileScheduler,
    _flatten_blocks,
    _paired_condition_seed,
    _profile_exposure_evidence,
    _scenario_evidence,
    _schedule_overlap,
    _security_evidence_complete,
)
from sacf_rl.experiments.real_policy import (
    REAL_LEARNING_STATE_EXCLUSIONS,
    REAL_LEARNING_TELEMETRY_SEMANTICS,
)
from sacf_rl.rl.network import NetworkConditions, NetworkProfile, NetworkSegment


def _profile() -> NetworkProfile:
    conditions = NetworkConditions(5.0, 40.0, 0.01, 2.0, 0.0, 0.0)
    return NetworkProfile("scheduler-test", (NetworkSegment(0.0, 60.0, conditions),))


def _dynamic_profile() -> NetworkProfile:
    conditions = NetworkConditions(5.0, 40.0, 0.01, 2.0, 0.0, 0.0)
    return NetworkProfile(
        "dynamic-scheduler-test",
        (
            NetworkSegment(0.0, 10.0, conditions),
            NetworkSegment(10.0, 20.0, conditions),
            NetworkSegment(20.0, 30.0, conditions),
        ),
    )


def _security(transport: str, role: str) -> dict[str, object]:
    is_quic = transport == "quic"
    evidence: dict[str, object] = {
        "profile": "QUIC_TLS13" if is_quic else "TLS13",
        "capabilities": {
            "confidentiality": True,
            "data_integrity": True,
            "data_authentication": True,
            "peer_authentication": role == "client",
            "forward_secrecy": True,
            "tag_bits": 128,
        },
        "negotiated_protocol": "QUICv1/TLS1.3" if is_quic else "TLSv1.3",
        "cipher_suite": "AES_256_GCM",
        "peer_identity_verified": role == "client",
        "forward_secrecy_verified": True,
        "evidence_source": (
            f"aioquic-{role}-verified-handshake"
            if is_quic
            else f"python-ssl-{role}-verified-handshake"
        ),
        "endpoint_role": role,
        "test_only": False,
    }
    if is_quic:
        evidence["negotiated_quic_version"] = 1
    return evidence


def _scenario(profile: NetworkProfile | None = None, **overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "profile": profile or _profile(),
        "file_size_mib": 10,
        "data_type": "mixed",
        "transport": "tls",
        "repetition": 2,
        "comparison_seed": 12345,
        "domain_label": "held_out",
        "superblock_size": 4 * 1024 * 1024,
    }
    values.update(overrides)
    return _scenario_evidence(**values)  # type: ignore[arg-type]


class FakeTopology:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0
        self.last_seed: int | None = None

    def apply_conditions(
        self,
        _conditions: NetworkConditions,
        *,
        random_seed: int | None = None,
    ) -> None:
        self.calls += 1
        self.last_seed = random_seed
        if self.fail:
            raise RuntimeError("synthetic tc failure")

    def condition_attestation(self) -> dict[str, object]:
        assert self.last_seed is not None
        return {
            "condition": {"base_seed": self.last_seed},
            "qdisc_seed_attestation": {
                "server_to_client": {"matched": True, "raw": "seeded"},
                "client_to_server": {"matched": True, "raw": "seeded"},
            },
        }


def _wait_for(path: Path, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError(path)
        time.sleep(0.005)


def test_profile_scheduler_uses_a_transfer_start_barrier(tmp_path: Path) -> None:
    ready = tmp_path / "ready.json"
    start = tmp_path / "start.json"
    ready.write_text("{}", encoding="utf-8")
    topology = FakeTopology()
    scheduler = _ProfileScheduler(  # type: ignore[arg-type]
        topology,
        _profile(),
        ready_file=ready,
        start_file=start,
        random_seed=17,
        ready_timeout_s=1,
    )
    scheduler.start()
    _wait_for(start)
    scheduler.stop()
    payload = json.loads(start.read_text(encoding="utf-8"))
    assert payload["profile_start_monotonic_ns"] > 0
    assert topology.calls == 1
    assert scheduler.events[0]["applied_elapsed_s"] == 0.0
    assert scheduler.events[0]["condition_attestation"]["condition"]["base_seed"] == 18


def test_profile_scheduler_conditions_handshake_then_starts_transfer_clock(tmp_path: Path) -> None:
    ready = tmp_path / "ready.json"
    conditioned = tmp_path / "conditioned.json"
    transfer_ready = tmp_path / "transfer-ready.json"
    transfer_start = tmp_path / "transfer-start.json"
    ready.write_text("{}", encoding="utf-8")
    topology = FakeTopology()
    scheduler = _ProfileScheduler(  # type: ignore[arg-type]
        topology,
        _profile(),
        ready_file=ready,
        start_file=conditioned,
        transfer_ready_file=transfer_ready,
        transfer_start_file=transfer_start,
        random_seed=17,
        ready_timeout_s=1,
    )
    scheduler.start()
    _wait_for(conditioned)
    assert not transfer_start.exists()
    assert topology.calls == 1
    transfer_ready.write_text("{}", encoding="utf-8")
    _wait_for(transfer_start)
    scheduler.stop()
    conditioned_payload = json.loads(conditioned.read_text(encoding="utf-8"))
    start_payload = json.loads(transfer_start.read_text(encoding="utf-8"))
    assert conditioned_payload["profile_conditioned_monotonic_ns"] <= start_payload["profile_start_monotonic_ns"]
    assert topology.calls == 2
    assert scheduler.events[0]["netem_seed"] == 18


def test_real_scenario_identity_is_stable_and_method_independent() -> None:
    comparison_seed = _paired_condition_seed(
        20260729,
        profile_name="scheduler-test",
        transport="tls",
        file_size_mib=10,
        data_type="mixed",
        repetition=2,
    )
    paired = {
        method: _scenario(comparison_seed=comparison_seed)
        for method in ("FCST", "ACFE")
    }
    assert paired["FCST"] == paired["ACFE"]
    assert paired["FCST"]["condition_hash_domain"] == CONDITION_HASH_DOMAIN
    assert paired["FCST"]["netem_schedule_hash_domain"] == NETEM_SCHEDULE_HASH_DOMAIN
    assert paired["FCST"]["scenario_id"] == f"linux-netem-{paired['FCST']['condition_hash']}"
    assert "method" not in paired["FCST"]["condition"]  # type: ignore[operator]


def test_real_scenario_identity_changes_with_every_bound_condition() -> None:
    baseline = _scenario()
    variants = (
        _scenario(file_size_mib=100),
        _scenario(data_type="incompressible"),
        _scenario(transport="quic"),
        _scenario(repetition=3),
        _scenario(comparison_seed=54321),
        _scenario(domain_label="extrapolation"),
        _scenario(superblock_size=1024 * 1024),
    )
    assert all(item["scenario_id"] != baseline["scenario_id"] for item in variants)
    assert all(item["condition_hash"] != baseline["condition_hash"] for item in variants)

    changed_conditions = NetworkConditions(5.0, 40.0, 0.02, 2.0, 0.0, 0.0)
    changed_profile = NetworkProfile(
        _profile().name,
        (NetworkSegment(0.0, 60.0, changed_conditions),),
    )
    changed_schedule = _scenario(changed_profile)
    assert changed_schedule["netem_schedule_hash"] != baseline["netem_schedule_hash"]
    assert changed_schedule["scenario_id"] != baseline["scenario_id"]


def test_schedule_overlap_preserves_cross_segment_exposure() -> None:
    schedule = [
        {
            "segment": 0,
            "applied_monotonic_ns": 1_000_000_000,
            "conditions": {"bandwidth_mbps": 10.0, "delay_ms": 20.0},
        },
        {
            "segment": 1,
            "applied_monotonic_ns": 6_000_000_000,
            "conditions": {"bandwidth_mbps": 2.0, "delay_ms": 100.0},
        },
    ]
    segment, weighted, overlaps = _schedule_overlap(schedule, 1_000_000_000, 11_000_000_000)
    assert segment == "mixed"
    assert weighted == {"bandwidth_mbps": 6.0, "delay_ms": 60.0}
    assert [item["fraction"] for item in overlaps] == [0.5, 0.5]


def test_flattened_real_blocks_keep_audit_resources_out_of_learning_state() -> None:
    duration_s = 1.0
    payload = {
        "timing": {
            "client_transfer_start_monotonic_ns": 1_000_000_000,
            "client_transfer_start_wall_time_ns": 2_000_000_000,
        },
        "block_records": [{
            "block_id": 0,
            "started_monotonic_ns": 1_000_000_000,
            "completed_monotonic_ns": 2_000_000_000,
            "duration_s": duration_s,
            "bytes_framed": 1200,
            "config": {
                "compression_id": 1,
                "fragment_size": 65536,
                "crypto_profile": "AES_256_GCM",
            },
            "receipt": {
                "accepted": True,
                "version": 2,
                "file_id": "f" * 32,
                "block_id": 0,
                "config_version": 1,
                "block_sha256": "a" * 64,
                "reason": "",
                "plain_bytes": 1024,
                "processing_ns": 100,
            },
            "transport_metrics": {},
        }],
        "decisions": [{
            "proposed_action_id": 61,
            "baseline_action_id": 61,
            "executed_action_id": 61,
            "inference_ms": 1.0,
            "fallback_used": False,
            "fallback_reasons": [],
            "legal_action_count": 1,
        }],
        "transitions": [{
            "action_mask": [True],
            "next_action_mask": [False],
            "reward": -duration_s,
            "reward_action_id": 61,
        }],
        "outcome_snapshots": [{
            "app_feedback_delay_ms": None,
            "cpu_percent": None,
            "memory_mib": None,
        }],
        "runtime_audit_metrics": [{
            "block_id": 0,
            "receiver_confirmed_block_duration_s": duration_s,
            "host_cpu_percent": 73.5,
            "process_rss_mib": 384.0,
            "learning_state_exclusions": list(REAL_LEARNING_STATE_EXCLUSIONS),
        }],
        "learning_state_telemetry_semantics": dict(REAL_LEARNING_TELEMETRY_SEMANTICS),
    }
    schedule = [{
        "segment": 0,
        "applied_monotonic_ns": 1_000_000_000,
        "conditions": {"bandwidth_mbps": 10.0, "delay_ms": 20.0},
    }]

    row = _flatten_blocks(payload, {}, schedule)[0]
    assert row["duration_s"] == duration_s
    assert row["receiver_confirmed_block_duration_s"] == duration_s
    assert row["host_cpu_percent"] == 73.5
    assert row["process_rss_mib"] == 384.0
    assert row["learning_state_app_feedback_delay_ms"] is None
    assert row["learning_state_cpu_percent"] is None
    assert row["learning_state_memory_mib"] is None

    payload["outcome_snapshots"][0]["memory_mib"] = 384.0
    with pytest.raises(RuntimeError, match="leaked into the learning state"):
        _flatten_blocks(payload, {}, schedule)


def test_dynamic_claim_requires_block_exposure_to_every_planned_segment() -> None:
    profile = _dynamic_profile()
    schedule = [{"segment": index} for index in range(3)]
    blocks = [
        {
            "netem_segment": "mixed",
            "netem_segment_overlap": json.dumps([
                {"segment": 0, "overlap_ns": 5},
                {"segment": 1, "overlap_ns": 5},
            ]),
        },
    ]
    incomplete = _profile_exposure_evidence(profile, schedule, blocks)
    assert incomplete["netem_segment_indices_expected"] == "[0,1,2]"
    assert incomplete["netem_segment_indices_observed"] == "[0,1]"
    assert incomplete["netem_segments_observed"] == 2
    assert incomplete["profile_exposure_complete"] is False
    assert incomplete["dynamic_claim_eligible"] is False

    blocks.append({
        "netem_segment": 2,
        "netem_segment_overlap": json.dumps([
            {"segment": 2, "overlap_ns": 10},
        ]),
    })
    complete = _profile_exposure_evidence(profile, schedule, blocks)
    assert complete["netem_segment_indices_observed"] == "[0,1,2]"
    assert complete["netem_segments_observed"] == 3
    assert complete["profile_exposure_complete"] is True
    assert complete["dynamic_claim_eligible"] is True


@pytest.mark.parametrize("transport", ["tls", "quic"])
def test_security_evidence_completeness_is_transport_and_role_bound(
    transport: str,
) -> None:
    client = _security(transport, "client")
    server = _security(transport, "server")
    assert _security_evidence_complete(client, server, transport=transport)

    wrong_source = dict(client)
    wrong_source["evidence_source"] = "test-controlled-channel-fixture"
    assert not _security_evidence_complete(wrong_source, server, transport=transport)

    no_integrity = dict(client)
    no_integrity["capabilities"] = {
        **client["capabilities"],  # type: ignore[dict-item]
        "data_integrity": False,
    }
    assert not _security_evidence_complete(no_integrity, server, transport=transport)

    no_peer_auth = dict(client)
    no_peer_auth["peer_identity_verified"] = False
    assert not _security_evidence_complete(no_peer_auth, server, transport=transport)


def test_profile_scheduler_propagates_tc_failures(tmp_path: Path) -> None:
    ready = tmp_path / "ready.json"
    start = tmp_path / "start.json"
    ready.write_text("{}", encoding="utf-8")
    scheduler = _ProfileScheduler(  # type: ignore[arg-type]
        FakeTopology(fail=True),
        _profile(),
        ready_file=ready,
        start_file=start,
        random_seed=17,
        ready_timeout_s=1,
    )
    scheduler.start()
    _wait_for(start)
    with pytest.raises(RuntimeError, match="scheduler failed"):
        scheduler.stop()
    assert "synthetic tc failure" in json.loads(start.read_text(encoding="utf-8"))["error"]
