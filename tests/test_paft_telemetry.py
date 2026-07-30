from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from src.paft.domain import NetworkObservation
from src.paft.telemetry import AppAckTelemetry, QuicQlogTelemetry, parse_linux_tcp_info


class TestNetworkObservation(unittest.TestCase):
    def test_missing_protocol_metrics_remain_none(self) -> None:
        observation = NetworkObservation(
            monotonic_ns=1,
            protocol="test",
            source="unit",
        )
        self.assertIsNone(observation.srtt_ms)
        self.assertIsNone(observation.cwnd_bytes)

    def test_invalid_burst_score_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            NetworkObservation(
                monotonic_ns=1,
                protocol="test",
                source="unit",
                burst_score=1.1,
            )


class TestAppAckTelemetry(unittest.TestCase):
    def test_ack_events_produce_common_metrics(self) -> None:
        telemetry = AppAckTelemetry(protocol="tcp_tls13", window_seconds=10)
        telemetry.record_send(0, 1000, timestamp_ns=0)
        telemetry.record_ack(0, timestamp_ns=100_000_000)
        telemetry.record_send(1, 2000, timestamp_ns=200_000_000)
        telemetry.record_ack(1, timestamp_ns=320_000_000)
        telemetry.record_loss(timestamp_ns=350_000_000)
        observation = telemetry.snapshot(timestamp_ns=400_000_000)
        self.assertAlmostEqual(observation.app_feedback_delay_ms or 0, 102.5)
        self.assertIsNone(observation.srtt_ms)
        self.assertGreater(observation.delivery_rate_mbps or 0, 0)
        self.assertGreater(observation.loss_event_rate_hz or 0, 0)
        self.assertEqual(observation.retransmissions, 1)
        self.assertEqual(observation.bytes_in_flight, 0)

    def test_trace_replay_handles_overlapping_fragments(self) -> None:
        rows = [
            {"sequence": 0, "payload_bytes": 100, "send_ns": 0, "ack_ns": 300},
            {"sequence": 1, "payload_bytes": 100, "send_ns": 100, "ack_ns": 400},
        ]
        telemetry = AppAckTelemetry.from_trace_rows(rows, protocol="quic_v1_tls13")
        self.assertEqual(telemetry.latest_event_ns, 400)
        observation = telemetry.snapshot(timestamp_ns=telemetry.latest_event_ns)
        self.assertEqual(observation.metadata["acked_events_in_window"], 2)
        self.assertEqual(observation.bytes_in_flight, 0)


class TestTcpInfoParser(unittest.TestCase):
    def test_parse_stable_linux_prefix(self) -> None:
        header = [1, 0, 2, 0, 0, 0, 0, 0]
        values = [0] * 24
        values[0] = 250_000
        values[2] = 1448
        values[4] = 3
        values[6] = 1
        values[7] = 1
        values[15] = 50_000
        values[16] = 5_000
        values[17] = 20
        values[18] = 10
        values[23] = 7
        raw = struct.pack("=8B24I", *header, *values)
        info = parse_linux_tcp_info(raw)
        self.assertEqual(info.cwnd_bytes, 14_480)
        self.assertEqual(info.bytes_in_flight, 4_344)
        self.assertEqual(info.srtt_us, 50_000)
        self.assertEqual(info.total_retransmissions, 7)


class TestQuicQlogTelemetry(unittest.TestCase):
    def test_qlog_list_event_shape(self) -> None:
        payload = {
            "traces": [
                {
                    "events": [
                        [0, "recovery", "metrics_updated", {
                            "smoothed_rtt": 50,
                            "rtt_variance": 5,
                            "cwnd": 12000,
                            "bytes_in_flight": 4000,
                        }],
                        [100, "recovery", "packet_lost", {}],
                        [200, "recovery", "packet_lost", {}],
                        [300, "recovery", "packet_acked", {}],
                    ]
                }
            ]
        }
        telemetry = QuicQlogTelemetry.from_payload(payload)
        observation = telemetry.snapshot(timestamp_ns=1)
        self.assertEqual(observation.srtt_ms, 50)
        self.assertEqual(observation.cwnd_bytes, 12000)
        self.assertEqual(observation.retransmissions, 2)
        self.assertGreater(observation.burst_score or 0, 0)

    def test_qlog_file_reader(self) -> None:
        payload = {
            "events": [
                {"time": 0, "name": "recovery:metrics_updated", "data": {"smoothed_rtt": 25}},
                {"time": 1000, "name": "recovery:packet_lost", "data": {}},
            ]
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "trace.qlog"
            path.write_text(json.dumps(payload), encoding="utf-8")
            observation = QuicQlogTelemetry.from_file(path).snapshot(timestamp_ns=1)
        self.assertEqual(observation.srtt_ms, 25)
        self.assertEqual(observation.loss_event_rate_hz, 1)


if __name__ == "__main__":
    unittest.main()
