"""Unit tests for transmission delay and metric formulas."""

from __future__ import annotations

import unittest

from src.metrics import (
    calculate_retransmission_overhead,
    calculate_security_compliance,
    calculate_throughput,
)
from src.transmission import TransmissionModel


class TestTransmissionModel(unittest.TestCase):
    """Verify the paper delay model components."""

    def test_delay_breakdown_formula(self) -> None:
        """TransmissionModel should implement T_total component summation."""

        model = TransmissionModel(
            rtt_alpha=0.05,
            recovery_cost_per_fragment_seconds=0.00002,
            network_packet_payload_bytes=64 * 1024,
        )
        result = model.calculate(
            original_size_bytes=100 * 1024 * 1024,
            compressed_size_bytes=65 * 1024 * 1024,
            fragment_size_bytes=64 * 1024,
            fragment_count=1040,
            bandwidth_bytes_per_second=10 * 1024 * 1024,
            rtt_seconds=0.05,
            loss_rate=0.02,
            compression_time_seconds=0.6,
            fragmentation_time_seconds=0.0104,
            encryption_time_seconds=0.325,
        )

        expected_transmission_time = 6.5 + 52 * 0.05
        expected_retransmission_time = 1040 * (0.02 / 0.98) * ((64 * 1024) / (10 * 1024 * 1024) + 0.05)
        expected_receiving_time = 1040 * 0.00002
        expected_total_time = (
            0.6
            + 0.0104
            + 0.325
            + expected_transmission_time
            + expected_retransmission_time
            + expected_receiving_time
        )

        self.assertAlmostEqual(result.transmission_time_seconds, expected_transmission_time)
        self.assertAlmostEqual(result.retransmission_time_seconds, expected_retransmission_time)
        self.assertAlmostEqual(result.receiving_time_seconds, expected_receiving_time)
        self.assertAlmostEqual(result.total_time_seconds, expected_total_time)
        self.assertAlmostEqual(result.total_time, expected_total_time)
        self.assertAlmostEqual(result.transmission_time, expected_transmission_time)
        self.assertAlmostEqual(result.retransmission_overhead, expected_retransmission_time)

    def test_larger_wire_fragment_has_higher_effective_loss(self) -> None:
        small = TransmissionModel(network_packet_payload_bytes=1400).calculate(
            original_size_bytes=4096, compressed_size_bytes=4096,
            fragment_size_bytes=4096, fragment_count=1,
            bandwidth_bytes_per_second=1_000_000, rtt_seconds=0.05,
            loss_rate=0.02, compression_time_seconds=0,
            fragmentation_time_seconds=0, encryption_time_seconds=0,
        )
        large = TransmissionModel(network_packet_payload_bytes=1400).calculate(
            original_size_bytes=65536, compressed_size_bytes=65536,
            fragment_size_bytes=65536, fragment_count=1,
            bandwidth_bytes_per_second=1_000_000, rtt_seconds=0.05,
            loss_rate=0.02, compression_time_seconds=0,
            fragmentation_time_seconds=0, encryption_time_seconds=0,
        )
        self.assertGreater(large.packets_per_fragment, small.packets_per_fragment)
        self.assertGreater(large.effective_fragment_loss_rate, small.effective_fragment_loss_rate)
        self.assertGreater(large.retransmission_time_seconds, small.retransmission_time_seconds)

    def test_reliable_stream_semantics_are_not_silently_accepted(self) -> None:
        with self.assertRaises(ValueError):
            TransmissionModel(recovery_semantics="tcp_reliable_stream")


class TestMetrics(unittest.TestCase):
    """Verify standalone metric helpers."""

    def test_calculate_throughput(self) -> None:
        """Throughput should be original file bits divided by total time."""

        self.assertAlmostEqual(calculate_throughput(100_000_000, 10.0), 80.0)

    def test_calculate_security_compliance(self) -> None:
        """Security compliance should compare selected and required levels."""

        self.assertTrue(calculate_security_compliance(3, 2))
        self.assertTrue(calculate_security_compliance(2, 2))
        self.assertFalse(calculate_security_compliance(1, 2))

    def test_calculate_retransmission_overhead(self) -> None:
        """Retransmission overhead should use expected lost fragments."""

        overhead = calculate_retransmission_overhead(
            fragment_count_or_result=100,
            loss_rate=0.02,
            fragment_size=1024,
            bandwidth=1024 * 1024,
            rtt=0.05,
        )
        expected = 100 * (0.02 / 0.98) * (1024 / (1024 * 1024) + 0.05)
        self.assertAlmostEqual(overhead, expected)


if __name__ == "__main__":
    unittest.main()
