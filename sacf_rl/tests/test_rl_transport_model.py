from __future__ import annotations

import math
import random
from dataclasses import replace

import pytest

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.data_plane.models import ApplicationCryptoProfile
from sacf_rl.rl.backends import StepRequest, SurrogateBackend
from sacf_rl.rl.network import NetworkConditions, NetworkProfile, NetworkSegment
from sacf_rl.rl.protocol_model import GilbertElliottLoss, TransportModelConfig, simulate_reliable_stream


def constant_profile(*, bandwidth: float, delay: float, loss: float = 0.0) -> NetworkProfile:
    return NetworkProfile(
        "constant",
        (NetworkSegment(0.0, 120.0, NetworkConditions(bandwidth, delay, loss, 0.0, 0.0, 0.0)),),
    )


def request(fragment_size: int, *, seed: int = 7) -> StepRequest:
    codec = ActionCodec()
    action = codec.decode(codec.encode(0, fragment_size, ApplicationCryptoProfile.AES_256_GCM))
    return StepRequest(
        block_id=0,
        total_blocks=1,
        plain_bytes=4 * 1024 * 1024,
        cumulative_plain_bytes=0,
        file_size_bytes=4 * 1024 * 1024,
        start_time_s=0.0,
        action=action,
        switched=False,
        compressibility=0.02,
        entropy_bits=7.95,
        seed=seed,
    )


def test_weighted_conditions_span_network_stages_and_trace_tail() -> None:
    first = NetworkConditions(10.0, 10.0, 0.01, 1.0, 0.0, 0.0)
    second = NetworkConditions(30.0, 30.0, 0.03, 3.0, 0.02, 0.01)
    profile = NetworkProfile(
        "two-stage",
        (NetworkSegment(0.0, 1.0, first), NetworkSegment(1.0, 2.0, second)),
    )
    weighted = profile.average_conditions(0.5, 2.5)
    assert weighted.duration_s == pytest.approx(2.0)
    assert weighted.bandwidth_mbps == pytest.approx(25.0)
    assert weighted.delay_ms == pytest.approx(25.0)
    assert weighted.loss_rate == pytest.approx(0.025)
    assert weighted.reorder_rate == pytest.approx(0.015)
    assert weighted.duplicate_rate == pytest.approx(0.0075)


def test_raw_serialization_does_not_apply_loss_twice() -> None:
    profile = constant_profile(bandwidth=8.0, delay=50.0, loss=0.25)
    assert profile.serialization_duration(8_000_000, 0.0) == pytest.approx(1.0)
    assert profile.transmit_duration(8_000_000, 0.0) > 1.0


def test_gilbert_elliott_loss_has_target_mean_and_multi_packet_bursts() -> None:
    process = GilbertElliottLoss(random.Random(99))
    outcomes = [process.lost(0.10) for _ in range(10_000)]
    observed = sum(outcomes) / len(outcomes)
    longest = max(len(run) for run in "".join("1" if lost else "0" for lost in outcomes).split("0"))
    assert 0.07 <= observed <= 0.13
    assert longest >= 3


def test_recovery_counts_transport_packets_and_adds_rtt_delay() -> None:
    settings = TransportModelConfig(mss_bytes=1400)
    clean = simulate_reliable_stream(
        constant_profile(bandwidth=10.0, delay=50.0),
        wire_bytes=1024 * 1024,
        start_s=0.0,
        seed=7,
        block_id=0,
        config=settings,
    )
    lossy = simulate_reliable_stream(
        constant_profile(bandwidth=10.0, delay=50.0, loss=0.10),
        wire_bytes=1024 * 1024,
        start_s=0.0,
        seed=7,
        block_id=0,
        config=settings,
    )
    assert clean.payload_packets == math.ceil(1024 * 1024 / settings.mss_bytes)
    assert clean.retransmissions == 0
    assert lossy.retransmissions > 1  # A one-fragment application block can lose many transport packets.
    assert lossy.transmission_attempts == lossy.payload_packets + lossy.retransmissions
    assert lossy.duration_s > clean.duration_s
    assert lossy.observed_loss_rate == pytest.approx(
        lossy.retransmissions / lossy.transmission_attempts
    )


def test_rtt_changes_window_limited_recovery_time() -> None:
    low_rtt = simulate_reliable_stream(
        constant_profile(bandwidth=20.0, delay=10.0, loss=0.05),
        wire_bytes=512 * 1024,
        start_s=0.0,
        seed=19,
        block_id=0,
    )
    high_rtt = simulate_reliable_stream(
        constant_profile(bandwidth=20.0, delay=200.0, loss=0.05),
        wire_bytes=512 * 1024,
        start_s=0.0,
        seed=19,
        block_id=0,
    )
    assert high_rtt.srtt_ms > low_rtt.srtt_ms
    assert high_rtt.duration_s > low_rtt.duration_s


def test_transport_transition_is_pure_for_oracle_preview() -> None:
    profile = constant_profile(bandwidth=6.0, delay=80.0, loss=0.05)
    arguments = dict(wire_bytes=512 * 1024, start_s=3.0, seed=123, block_id=0)
    assert simulate_reliable_stream(profile, **arguments) == simulate_reliable_stream(profile, **arguments)


def test_transport_continuation_carries_cwnd_rto_and_burst_state_across_blocks() -> None:
    profile = constant_profile(bandwidth=8.0, delay=100.0, loss=0.50)
    first = simulate_reliable_stream(
        profile,
        wire_bytes=1400,
        start_s=0.0,
        seed=22,
        block_id=0,
    )
    assert first.ended_in_bad_loss_state is True
    second = simulate_reliable_stream(
        profile,
        wire_bytes=1400,
        start_s=first.duration_s,
        seed=22,
        block_id=1,
        state=first.next_state,
    )
    repeated_preview = simulate_reliable_stream(
        profile,
        wire_bytes=1400,
        start_s=first.duration_s,
        seed=22,
        block_id=1,
        state=first.next_state,
    )
    assert repeated_preview == second
    assert second.initial_cwnd_bytes == first.final_cwnd_bytes
    assert second.initial_rto_s == first.final_rto_s
    assert second.started_in_bad_loss_state is True
    assert second.next_state.last_block_id == 1


def test_oracle_preview_branches_do_not_pollute_executed_continuation() -> None:
    profile = constant_profile(bandwidth=8.0, delay=80.0, loss=0.05)
    speculative = SurrogateBackend(profile)
    speculative.reset(seed=44, file_size_bytes=8 * 1024 * 1024, superblock_size=4 * 1024 * 1024)
    small_request = replace(request(4096, seed=44), total_blocks=2, file_size_bytes=8 * 1024 * 1024)
    chosen_request = replace(request(262144, seed=44), total_blocks=2, file_size_bytes=8 * 1024 * 1024)
    _discarded_preview = speculative.execute(small_request)
    chosen_preview = speculative.execute(chosen_request)
    chosen_actual = speculative.execute(chosen_request)
    assert chosen_actual == chosen_preview
    next_request = replace(
        chosen_request,
        block_id=1,
        cumulative_plain_bytes=4 * 1024 * 1024,
        start_time_s=chosen_actual.duration_s,
        switched=False,
    )
    continued = speculative.execute(next_request)

    control = SurrogateBackend(profile)
    control.reset(seed=44, file_size_bytes=8 * 1024 * 1024, superblock_size=4 * 1024 * 1024)
    control_first = control.execute(chosen_request)
    control_next = control.execute(replace(next_request, start_time_s=control_first.duration_s))
    assert continued == control_next


def test_non_initial_transport_block_requires_explicit_continuation() -> None:
    with pytest.raises(ValueError, match="explicit transport continuation"):
        simulate_reliable_stream(
            constant_profile(bandwidth=8.0, delay=80.0),
            wire_bytes=64 * 1024,
            start_s=1.0,
            seed=1,
            block_id=1,
        )


def test_cross_stage_transfer_reports_time_weighted_bandwidth() -> None:
    profile = NetworkProfile(
        "drop",
        (
            NetworkSegment(0.0, 0.1, NetworkConditions(100.0, 10.0, 0.0, 0.0, 0.0, 0.0)),
            NetworkSegment(0.1, 120.0, NetworkConditions(1.0, 200.0, 0.0, 0.0, 0.0, 0.0)),
        ),
    )
    result = simulate_reliable_stream(
        profile,
        wire_bytes=1024 * 1024,
        start_s=0.0,
        seed=11,
        block_id=0,
    )
    assert result.duration_s > 0.1
    assert 1_000_000 < result.bandwidth_estimate_bps < 100_000_000
    assert result.srtt_ms > 20.0


def test_surrogate_cwnd_is_not_derived_from_fragment_size() -> None:
    backend = SurrogateBackend(constant_profile(bandwidth=50.0, delay=20.0))
    small = backend.execute(request(4096))
    large = backend.execute(request(4 * 1024 * 1024))
    assert small.snapshot.cwnd_bytes is not None
    assert large.snapshot.cwnd_bytes is not None
    assert small.snapshot.cwnd_bytes < 1024 * 1024
    assert large.snapshot.cwnd_bytes < 1024 * 1024
    assert small.snapshot.cwnd_bytes != 2 * 4096
    assert large.snapshot.cwnd_bytes != 2 * 4 * 1024 * 1024


def test_surrogate_decision_snapshot_hides_model_truth_and_uses_boundary_gauges() -> None:
    backend = SurrogateBackend(
        constant_profile(bandwidth=50.0, delay=20.0),
        transport_name="tcp_tls13",
    )
    result = backend.execute(request(65536))
    assert result.snapshot.transport == "tcp_tls13"
    assert result.snapshot.block_id == 1
    assert result.snapshot.bandwidth_estimate_bps is None
    assert result.snapshot.pacing_rate_bps is None
    assert result.snapshot.delivery_rate_bps is None
    assert result.snapshot.timeout_count is None
    assert result.snapshot.pto_count is None
    assert result.snapshot.bytes_in_flight == 0
    assert result.snapshot.peak_bytes_in_flight is not None
    assert result.snapshot.peak_bytes_in_flight > 0
    assert result.simulator_audit_metrics["model_bandwidth_capacity_bps"] == 50_000_000
    assert result.simulator_audit_metrics["model_peak_bytes_in_flight"] == result.snapshot.peak_bytes_in_flight
    with pytest.raises(TypeError):
        result.simulator_audit_metrics["model_bandwidth_capacity_bps"] = 1  # type: ignore[index]


def test_frame_overhead_and_pipeline_fill_create_a_middle_size_optimum() -> None:
    backend = SurrogateBackend(constant_profile(bandwidth=100.0, delay=20.0))
    sizes = (4096, 16384, 65536, 262144, 1048576, 4194304)
    durations = {size: backend.execute(request(size)).duration_s for size in sizes}
    best = min(durations, key=durations.get)
    assert best == 262144
    assert durations[best] < durations[4096]
    assert durations[best] < durations[4194304]


def test_network_conditions_can_shift_the_fragment_optimum() -> None:
    sizes = (4096, 16384, 65536, 262144, 1048576, 4194304)
    fast = SurrogateBackend(constant_profile(bandwidth=100.0, delay=20.0))
    constrained = SurrogateBackend(constant_profile(bandwidth=5.0, delay=120.0, loss=0.03))
    fast_durations = {size: fast.execute(request(size)).duration_s for size in sizes}
    constrained_durations = {size: constrained.execute(request(size)).duration_s for size in sizes}
    assert min(fast_durations, key=fast_durations.get) == 262144
    assert min(constrained_durations, key=constrained_durations.get) == 4194304


def test_surrogate_request_is_repeatable_and_does_not_mutate_hidden_state() -> None:
    backend = SurrogateBackend(constant_profile(bandwidth=8.0, delay=80.0, loss=0.03))
    block = request(65536, seed=44)
    assert backend.execute(block) == backend.execute(block)
