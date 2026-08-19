from __future__ import annotations

import json
from pathlib import Path
import time

import pytest

from sacf_rl.experiments.linux_netem_runner import (
    CONDITION_HASH_DOMAIN,
    NETEM_SCHEDULE_HASH_DOMAIN,
    _ProfileScheduler,
    _paired_condition_seed,
    _scenario_evidence,
    _schedule_overlap,
)
from sacf_rl.rl.network import NetworkConditions, NetworkProfile, NetworkSegment


def _profile() -> NetworkProfile:
    conditions = NetworkConditions(5.0, 40.0, 0.01, 2.0, 0.0, 0.0)
    return NetworkProfile("scheduler-test", (NetworkSegment(0.0, 60.0, conditions),))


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

    def apply_conditions(
        self,
        _conditions: NetworkConditions,
        *,
        random_seed: int | None = None,
    ) -> None:
        self.calls += 1
        if self.fail:
            raise RuntimeError("synthetic tc failure")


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
        ready_timeout_s=1,
    )
    scheduler.start()
    _wait_for(start)
    scheduler.stop()
    payload = json.loads(start.read_text(encoding="utf-8"))
    assert payload["profile_start_monotonic_ns"] > 0
    assert topology.calls == 1
    assert scheduler.events[0]["applied_elapsed_s"] == 0.0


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


def test_profile_scheduler_propagates_tc_failures(tmp_path: Path) -> None:
    ready = tmp_path / "ready.json"
    start = tmp_path / "start.json"
    ready.write_text("{}", encoding="utf-8")
    scheduler = _ProfileScheduler(  # type: ignore[arg-type]
        FakeTopology(fail=True),
        _profile(),
        ready_file=ready,
        start_file=start,
        ready_timeout_s=1,
    )
    scheduler.start()
    _wait_for(start)
    with pytest.raises(RuntimeError, match="scheduler failed"):
        scheduler.stop()
    assert "synthetic tc failure" in json.loads(start.read_text(encoding="utf-8"))["error"]
