"""Metric helpers for experiment tables and plots."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .transmission import TransmissionResult


def calculate_transmission_time(result: TransmissionResult) -> float:
    """Return total transmission time in seconds.

    Args:
        result: TransmissionResult produced by TransmissionModel.

    Returns:
        End-to-end delay T_total in seconds.
    """

    return result.total_time_seconds


def calculate_throughput(
    file_size_or_result: int | TransmissionResult,
    total_time: float | None = None,
) -> float:
    """Calculate application-level throughput in Mbps.

    Args:
        file_size_or_result: Original file size in bytes, or a TransmissionResult
            for backward-compatible calls from experiment record builders.
        total_time: End-to-end delay in seconds. Required when the first
            argument is a file size.

    Returns:
        Throughput in Mbps, calculated as original_file_bits / total_time.
    """

    if isinstance(file_size_or_result, TransmissionResult):
        return file_size_or_result.throughput_mbps
    if total_time is None:
        raise ValueError("total_time is required when calculating throughput from file size.")
    if file_size_or_result <= 0:
        raise ValueError("file_size must be positive.")
    if total_time <= 0:
        return 0.0
    return file_size_or_result * 8 / total_time / 1_000_000


def calculate_security_compliance(selected_security_level: int, required_security_level: int) -> bool:
    """Check whether the selected security level satisfies the requirement.

    Args:
        selected_security_level: Security level provided by an encryption mode.
        required_security_level: Minimum security level required by the user.

    Returns:
        True if selected_security_level is greater than or equal to the required
        level, otherwise False.
    """

    return selected_security_level >= required_security_level


def is_security_compliant(security_level: int, minimum_security_level: int) -> bool:
    """Backward-compatible alias for calculate_security_compliance."""

    return calculate_security_compliance(security_level, minimum_security_level)


def calculate_retransmission_overhead(
    fragment_count_or_result: int | TransmissionResult,
    loss_rate: float | None = None,
    fragment_size: int | None = None,
    bandwidth: float | None = None,
    rtt: float | None = None,
    max_retries: int | None = None,
) -> float:
    """Calculate expected retransmission overhead in seconds.

    By default fragments are retried until delivery, giving p/(1-p) expected
    retransmissions per fragment.  ``max_retries`` selects a truncated retry
    process instead.

    Args:
        fragment_count_or_result: Fragment count, or a TransmissionResult for
            backward-compatible metric extraction.
        loss_rate: Packet loss probability.
        fragment_size: Fragment size in bytes.
        bandwidth: Bandwidth in bytes/s.
        rtt: Round-trip time in seconds.

    Returns:
        Expected retransmission overhead T_retrans in seconds.
    """

    if isinstance(fragment_count_or_result, TransmissionResult):
        return fragment_count_or_result.retransmission_overhead_seconds

    if loss_rate is None or fragment_size is None or bandwidth is None or rtt is None:
        raise ValueError("loss_rate, fragment_size, bandwidth, and rtt are required.")
    if fragment_count_or_result <= 0:
        raise ValueError("fragment_count must be positive.")
    if not 0 <= loss_rate < 1:
        raise ValueError("loss_rate must be in [0, 1).")
    if fragment_size <= 0:
        raise ValueError("fragment_size must be positive.")
    if bandwidth <= 0:
        raise ValueError("bandwidth must be positive.")
    if rtt < 0:
        raise ValueError("rtt must be non-negative.")

    if max_retries is not None and max_retries < 0:
        raise ValueError("max_retries must be non-negative or None.")
    retry_factor = (
        loss_rate / (1.0 - loss_rate)
        if max_retries is None
        else sum(loss_rate**attempt for attempt in range(1, max_retries + 1))
    )
    expected_retransmissions = fragment_count_or_result * retry_factor
    return expected_retransmissions * (fragment_size / bandwidth + rtt)


def calculate_retransmission_overhead_bytes(
    fragment_count: int,
    loss_rate: float,
    fragment_size: int,
    max_retries: int | None = None,
) -> float:
    """Calculate expected retransmitted bytes under independent packet loss.

    Args:
        fragment_count: Number of fragments in the transfer.
        loss_rate: Packet loss probability.
        fragment_size: Fragment size in bytes.

    Returns:
        Expected retransmitted bytes.
    """

    if fragment_count <= 0:
        raise ValueError("fragment_count must be positive.")
    if not 0 <= loss_rate < 1:
        raise ValueError("loss_rate must be in [0, 1).")
    if fragment_size <= 0:
        raise ValueError("fragment_size must be positive.")
    if max_retries is not None and max_retries < 0:
        raise ValueError("max_retries must be non-negative or None.")
    retry_factor = (
        loss_rate / (1.0 - loss_rate)
        if max_retries is None
        else sum(loss_rate**attempt for attempt in range(1, max_retries + 1))
    )
    return fragment_count * retry_factor * fragment_size


def build_metric_record(
    *,
    method_name: str,
    transmission_result: TransmissionResult,
    security_level: int,
    minimum_security_level: int,
    extra_fields: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a flat record suitable for CSV export.

    Args:
        method_name: Name of the evaluated method.
        transmission_result: TransmissionModel output.
        security_level: Security level selected by the encryption mode.
        minimum_security_level: Required minimum security level.
        extra_fields: Optional extra scalar fields for experiment sweeps.

    Returns:
        Flat dictionary that can be written to CSV or plotted.
    """

    record: dict[str, Any] = {
        "method": method_name,
        "transmission_time_seconds": calculate_transmission_time(transmission_result),
        "throughput_mbps": calculate_throughput(transmission_result),
        "retransmission_overhead_seconds": calculate_retransmission_overhead(transmission_result),
        "retransmission_overhead_bytes": transmission_result.retransmission_overhead_bytes,
        "security_level": security_level,
        "minimum_security_level": minimum_security_level,
        "security_compliance": calculate_security_compliance(security_level, minimum_security_level),
    }
    record.update(asdict(transmission_result))
    if extra_fields:
        record.update(extra_fields)
    return record
