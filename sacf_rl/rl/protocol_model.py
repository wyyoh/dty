"""Packet-level reliable-stream surrogate used by the RL environment.

The model deliberately keeps application frames and transport packets separate.
Logical fragmentation changes serialized bytes and application scheduling costs in
``backends.py``; this module sees only the resulting byte stream and packetizes it
at a configurable MSS.  Packet loss therefore never means "retransmit one
application fragment".

The transition is a pure function of its inputs.  This matters because the
environment previews several actions when evaluating an oracle.  A preview must
not advance hidden congestion or random-number state.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

from sacf_rl.rl.network import NetworkConditions, NetworkProfile, WeightedNetworkConditions


@dataclass(frozen=True, slots=True)
class TransportModelConfig:
    """Explicit protocol-model assumptions, all expressed in transport units."""

    mss_bytes: int = 1400
    initial_cwnd_packets: int = 10
    maximum_cwnd_packets: int = 256
    slow_start_threshold_packets: int = 64
    minimum_rto_s: float = 0.200
    maximum_rto_s: float = 60.0
    maximum_rounds: int = 20000

    def __post_init__(self) -> None:
        if self.mss_bytes < 256:
            raise ValueError("mss_bytes must be at least 256")
        if not 1 <= self.initial_cwnd_packets <= self.maximum_cwnd_packets:
            raise ValueError("initial congestion window is outside the configured range")
        if not self.initial_cwnd_packets <= self.slow_start_threshold_packets <= self.maximum_cwnd_packets:
            raise ValueError("slow-start threshold is outside the configured range")
        if self.minimum_rto_s <= 0 or self.maximum_rto_s < self.minimum_rto_s or self.maximum_rounds < 1:
            raise ValueError("recovery timing and maximum_rounds must be positive")


@dataclass(frozen=True, slots=True)
class TransportContinuation:
    """Immutable reliable-stream state carried between application superblocks.

    The state contains transport units only.  In particular, it has no logical
    fragment size or fragment count.  A caller can branch from one continuation
    to preview several actions, then retain only the continuation returned by the
    action that was actually executed.
    """

    last_block_id: int
    cwnd_packets: int
    slow_start_threshold_packets: int
    srtt_s: float
    rttvar_s: float
    min_rtt_s: float
    rto_s: float
    loss_bad_state: bool
    loss_initialized: bool

    def __post_init__(self) -> None:
        if self.last_block_id < -1:
            raise ValueError("last_block_id must be -1 or a completed block id")
        if self.cwnd_packets < 1 or self.slow_start_threshold_packets < 2:
            raise ValueError("congestion state must contain positive packet windows")
        if min(self.srtt_s, self.rttvar_s, self.min_rtt_s, self.rto_s) <= 0:
            raise ValueError("RTT and timeout continuation fields must be positive")


@dataclass(frozen=True, slots=True)
class TransportTransition:
    """One deterministic packet-level transfer and its integrated telemetry."""

    duration_s: float
    payload_packets: int
    transmission_attempts: int
    retransmissions: int
    timeout_count: int
    pto_count: int
    final_cwnd_bytes: int
    peak_bytes_in_flight: int
    delivery_rate_bps: float
    bandwidth_estimate_bps: float
    srtt_ms: float
    min_rtt_ms: float
    rttvar_ms: float
    observed_loss_rate: float
    reorder_rate: float
    duplicate_rate: float
    queue_delay_ms: float
    app_feedback_delay_ms: float
    initial_cwnd_bytes: int
    initial_rto_s: float
    started_in_bad_loss_state: bool
    ended_in_bad_loss_state: bool
    final_rto_s: float
    next_state: TransportContinuation


class GilbertElliottLoss:
    """Two-state burst-loss process parameterized by a target mean loss rate.

    The good state has a small residual loss probability.  The bad state is both
    substantially lossier and persistent.  Transition probabilities are derived
    so the stationary mean remains close to ``target_loss``.  Network-profile
    changes can update the target without resetting the burst state.
    """

    def __init__(
        self,
        rng: random.Random,
        *,
        bad_state: bool = False,
        initialized: bool = False,
    ) -> None:
        self._rng = rng
        self._bad = bool(bad_state)
        self._initialized = bool(initialized)

    @property
    def bad_state(self) -> bool:
        return self._bad

    @property
    def initialized(self) -> bool:
        return self._initialized

    @staticmethod
    def _parameters(target_loss: float) -> tuple[float, float, float, float, float]:
        target = min(max(float(target_loss), 0.0), 0.95)
        if target == 0:
            return 0.0, 0.0, 0.0, 1.0, 0.0
        good_loss = min(0.02, 0.10 * target)
        bad_loss = min(0.98, max(0.35, 4.0 * target))
        stationary_bad = min(max((target - good_loss) / max(bad_loss - good_loss, 1e-9), 0.0), 0.95)
        mean_bad_burst = 2.0 + 8.0 * target
        bad_to_good = min(1.0, 1.0 / mean_bad_burst)
        good_to_bad = (
            stationary_bad * bad_to_good / max(1.0 - stationary_bad, 1e-9)
        )
        return good_loss, bad_loss, min(good_to_bad, 1.0), bad_to_good, stationary_bad

    def lost(self, target_loss: float) -> bool:
        good_loss, bad_loss, good_to_bad, bad_to_good, stationary_bad = self._parameters(target_loss)
        if good_loss == bad_loss == 0:
            self._bad = False
            self._initialized = True
            return False
        if not self._initialized:
            self._bad = self._rng.random() < stationary_bad
            self._initialized = True
        elif self._bad:
            if self._rng.random() < bad_to_good:
                self._bad = False
        elif self._rng.random() < good_to_bad:
            self._bad = True
        probability = bad_loss if self._bad else good_loss
        return self._rng.random() < probability


def _seed(seed: int, block_id: int) -> int:
    """Derive common random numbers without including the selected action."""

    return ((int(seed) & ((1 << 64) - 1)) * 0x9E3779B185EBCA87 + int(block_id) * 0xC2B2AE3D27D4EB4F) & (
        (1 << 64) - 1
    )


def _sample_rtt_s(
    conditions: NetworkConditions | WeightedNetworkConditions,
    rng: random.Random,
) -> float:
    jitter = rng.uniform(-conditions.jitter_ms, conditions.jitter_ms)
    return max((2.0 * conditions.delay_ms + jitter) / 1000.0, 1e-4)


def initial_transport_state(
    conditions: NetworkConditions,
    config: TransportModelConfig | None = None,
) -> TransportContinuation:
    """Construct the only cold-start state; later blocks must carry it forward."""

    settings = config or TransportModelConfig()
    srtt_s = max(2.0 * conditions.delay_ms / 1000.0, 1e-4)
    rttvar_s = max(conditions.jitter_ms / 1000.0, srtt_s / 2.0, 1e-4)
    return TransportContinuation(
        last_block_id=-1,
        cwnd_packets=settings.initial_cwnd_packets,
        slow_start_threshold_packets=settings.slow_start_threshold_packets,
        srtt_s=srtt_s,
        rttvar_s=rttvar_s,
        min_rtt_s=srtt_s,
        rto_s=min(settings.maximum_rto_s, max(settings.minimum_rto_s, srtt_s + 4.0 * rttvar_s)),
        loss_bad_state=False,
        loss_initialized=False,
    )


def _update_rtt(
    srtt_s: float,
    rttvar_s: float,
    min_rtt_s: float,
    sample_s: float,
) -> tuple[float, float, float]:
    updated_var = 0.75 * rttvar_s + 0.25 * abs(srtt_s - sample_s)
    updated_srtt = 0.875 * srtt_s + 0.125 * sample_s
    return updated_srtt, updated_var, min(min_rtt_s, sample_s)


def simulate_reliable_stream(
    profile: NetworkProfile,
    *,
    wire_bytes: int,
    start_s: float,
    seed: int,
    block_id: int,
    config: TransportModelConfig | None = None,
    state: TransportContinuation | None = None,
) -> TransportTransition:
    """Simulate one reliable byte stream using MSS packets and RTT recovery.

    Each unsuccessful packet remains outstanding and is sent in a later flight.
    A flight with some delivery uses an RTT-scale fast-recovery penalty; a flight
    with no progress uses an RTO/PTO-scale penalty.  Link serialization is
    integrated across piecewise network-profile boundaries.
    """

    if wire_bytes <= 0:
        raise ValueError("wire_bytes must be positive")
    if start_s < 0 or block_id < 0:
        raise ValueError("start_s and block_id must be non-negative")
    settings = config or TransportModelConfig()
    if state is None and block_id != 0:
        raise ValueError("a non-initial block requires an explicit transport continuation")
    continuation = state or initial_transport_state(profile.conditions_at(start_s), settings)
    if state is not None and continuation.last_block_id != block_id - 1:
        raise ValueError("transport continuation does not immediately precede block_id")
    if (
        continuation.cwnd_packets > settings.maximum_cwnd_packets
        or continuation.slow_start_threshold_packets > settings.maximum_cwnd_packets
        or continuation.rto_s > settings.maximum_rto_s
    ):
        raise ValueError("transport continuation exceeds configured transport limits")
    rng = random.Random(_seed(seed, block_id))
    loss_process = GilbertElliottLoss(
        rng,
        bad_state=continuation.loss_bad_state,
        initialized=continuation.loss_initialized,
    )
    payload_packets = math.ceil(wire_bytes / settings.mss_bytes)
    remaining_packets = payload_packets
    cursor = float(start_s)
    cwnd_packets = continuation.cwnd_packets
    initial_cwnd_packets = cwnd_packets
    slow_start_threshold = continuation.slow_start_threshold_packets
    srtt_s = continuation.srtt_s
    rttvar_s = continuation.rttvar_s
    min_rtt_s = continuation.min_rtt_s
    rto_s = continuation.rto_s
    initial_rto_s = rto_s
    started_in_bad_loss_state = continuation.loss_bad_state
    peak_inflight_packets = 0
    attempts = 0
    retransmissions = 0
    timeout_count = 0
    pto_count = 0
    queue_delay_total_s = 0.0
    rounds = 0

    while remaining_packets:
        rounds += 1
        if rounds > settings.maximum_rounds:
            raise RuntimeError("packet-level surrogate exceeded maximum recovery rounds")
        flight_packets = min(max(1, int(cwnd_packets)), remaining_packets)
        peak_inflight_packets = max(peak_inflight_packets, flight_packets)

        base_serialization_s = profile.serialization_duration(
            flight_packets * settings.mss_bytes * 8,
            cursor,
        )
        starting_conditions = profile.conditions_at(cursor)
        base_round_s = max(base_serialization_s, 2.0 * starting_conditions.delay_ms / 1000.0, 1e-6)
        conditions = profile.average_conditions(cursor, cursor + base_round_s)

        lost_packets = sum(loss_process.lost(conditions.loss_rate) for _ in range(flight_packets))
        delivered_packets = flight_packets - lost_packets
        duplicate_packets = sum(rng.random() < conditions.duplicate_rate for _ in range(flight_packets))
        reordered_packets = sum(rng.random() < conditions.reorder_rate for _ in range(flight_packets))
        attempts += flight_packets
        retransmissions += lost_packets

        serialized_packets = flight_packets + duplicate_packets
        serialization_s = profile.serialization_duration(
            serialized_packets * settings.mss_bytes * 8,
            cursor,
        )
        rtt_s = _sample_rtt_s(conditions, rng)
        if delivered_packets:
            # Karn's rule: do not feed an all-lost flight into the RTT estimator.
            srtt_s, rttvar_s, min_rtt_s = _update_rtt(srtt_s, rttvar_s, min_rtt_s, rtt_s)
        flight_bytes = flight_packets * settings.mss_bytes
        bdp_bytes = conditions.bandwidth_mbps * 1_000_000 * rtt_s / 8
        queue_delay_total_s += max(flight_bytes - bdp_bytes, 0.0) * 8 / (
            conditions.bandwidth_mbps * 1_000_000
        )
        if reordered_packets:
            queue_delay_total_s += min(
                conditions.jitter_ms / 1000.0 * reordered_packets / max(flight_packets, 1),
                rtt_s / 4,
            )

        cursor += max(serialization_s, rtt_s)
        remaining_packets -= delivered_packets
        if lost_packets:
            slow_start_threshold = max(2, cwnd_packets // 2)
            cwnd_packets = max(2, slow_start_threshold)
            if delivered_packets:
                cursor += rtt_s
                rto_s = min(
                    settings.maximum_rto_s,
                    max(settings.minimum_rto_s, srtt_s + 4.0 * rttvar_s),
                )
            else:
                recovery_s = max(2.0 * rtt_s, rto_s, settings.minimum_rto_s)
                cursor += recovery_s
                timeout_count += 1
                pto_count += 1
                rto_s = min(settings.maximum_rto_s, max(recovery_s, 2.0 * rto_s))
        elif cwnd_packets < slow_start_threshold:
            cwnd_packets = min(settings.maximum_cwnd_packets, cwnd_packets + flight_packets)
            rto_s = min(
                settings.maximum_rto_s,
                max(settings.minimum_rto_s, srtt_s + 4.0 * rttvar_s),
            )
        else:
            cwnd_packets = min(settings.maximum_cwnd_packets, cwnd_packets + 1)
            rto_s = min(
                settings.maximum_rto_s,
                max(settings.minimum_rto_s, srtt_s + 4.0 * rttvar_s),
            )

    instantaneous_feedback = profile.conditions_at(cursor)
    feedback_horizon = max(2.0 * instantaneous_feedback.delay_ms / 1000.0, 1e-4)
    feedback_conditions = profile.average_conditions(cursor, cursor + feedback_horizon)
    feedback_s = _sample_rtt_s(feedback_conditions, rng)
    srtt_s, rttvar_s, min_rtt_s = _update_rtt(srtt_s, rttvar_s, min_rtt_s, feedback_s)
    rto_s = min(
        settings.maximum_rto_s,
        max(settings.minimum_rto_s, srtt_s + 4.0 * rttvar_s),
    )
    cursor += feedback_s
    duration_s = max(cursor - start_s, 1e-6)
    weighted = profile.average_conditions(start_s, cursor)

    next_state = TransportContinuation(
        last_block_id=block_id,
        cwnd_packets=int(cwnd_packets),
        slow_start_threshold_packets=int(slow_start_threshold),
        srtt_s=srtt_s,
        rttvar_s=rttvar_s,
        min_rtt_s=min_rtt_s,
        rto_s=rto_s,
        loss_bad_state=loss_process.bad_state,
        loss_initialized=loss_process.initialized,
    )
    return TransportTransition(
        duration_s=duration_s,
        payload_packets=payload_packets,
        transmission_attempts=attempts,
        retransmissions=retransmissions,
        timeout_count=timeout_count,
        pto_count=pto_count,
        final_cwnd_bytes=int(cwnd_packets) * settings.mss_bytes,
        peak_bytes_in_flight=peak_inflight_packets * settings.mss_bytes,
        delivery_rate_bps=wire_bytes * 8 / duration_s,
        bandwidth_estimate_bps=weighted.bandwidth_mbps * 1_000_000,
        srtt_ms=srtt_s * 1000,
        min_rtt_ms=min_rtt_s * 1000,
        rttvar_ms=rttvar_s * 1000,
        observed_loss_rate=retransmissions / max(attempts, 1),
        reorder_rate=weighted.reorder_rate,
        duplicate_rate=weighted.duplicate_rate,
        queue_delay_ms=queue_delay_total_s / max(rounds, 1) * 1000,
        app_feedback_delay_ms=feedback_s * 1000,
        initial_cwnd_bytes=initial_cwnd_packets * settings.mss_bytes,
        initial_rto_s=initial_rto_s,
        started_in_bad_loss_state=started_in_bad_loss_state,
        ended_in_bad_loss_state=loss_process.bad_state,
        final_rto_s=rto_s,
        next_state=next_state,
    )
