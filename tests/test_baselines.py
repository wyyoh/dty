"""Unit tests for ablation baseline helpers."""

from __future__ import annotations

import unittest

from src.baselines import (
    run_ablation_comparison,
    run_fcst,
    run_fcst_best_static,
    run_horizontal_comparison,
    run_only_compression,
    run_only_encryption,
    run_only_fragmentation,
    run_qst,
    run_tuned_qst,
    run_tuned_ttt,
    run_ttt,
)
from src.fragmentation import MB


class TestAblationBaselines(unittest.TestCase):
    """Verify single-module optimization baseline outputs."""

    def test_single_ablation_output_schema(self) -> None:
        """Each ablation helper should return the required common fields."""

        common_args = {
            "file_size": 100 * MB,
            "bandwidth": 10.0,
            "rtt": 50.0,
            "loss_rate": 0.02,
            "security_req": 2,
        }

        for runner in [run_only_compression, run_only_fragmentation, run_only_encryption]:
            with self.subTest(runner=runner.__name__):
                result = runner(**common_args)
                self.assertIn("scheme_name", result)
                self.assertIn("total_time", result)
                self.assertIn("throughput", result)
                self.assertIn("retransmission_overhead", result)
                self.assertIn("selected_strategy", result)
                self.assertIn("security_compliance", result)
                self.assertTrue(result["security_compliance"])
                self.assertGreater(result["total_time"], 0)

    def test_ablation_comparison_dataframe(self) -> None:
        """The comparison should return ACFE plus three ablation rows."""

        dataframe = run_ablation_comparison(
            file_size=100 * MB,
            bandwidth=10.0,
            rtt=50.0,
            loss_rate=0.02,
            security_req=2,
        )

        self.assertEqual(len(dataframe), 7)
        self.assertEqual(
            set(dataframe["scheme_name"]),
            {"ACFE", "Only-Compression", "Only-Fragmentation", "Only-Encryption",
             "Compression+Fragmentation", "Fragmentation+Encryption", "Compression+Encryption"},
        )
        self.assertTrue(dataframe["security_compliance"].all())


class TestHorizontalBaselines(unittest.TestCase):
    """Verify horizontal comparison baseline outputs."""

    def test_transport_baseline_output_schema(self) -> None:
        """FCST, TTT, and QST should expose the same core fields."""

        common_args = {
            "file_size": 100 * MB,
            "bandwidth": 10.0,
            "rtt": 50.0,
            "loss_rate": 0.02,
            "security_req": 2,
        }

        for runner in [run_fcst, run_fcst_best_static, run_ttt, run_tuned_ttt, run_qst, run_tuned_qst]:
            with self.subTest(runner=runner.__name__):
                result = runner(**common_args)
                self.assertIn("scheme_name", result)
                self.assertIn("total_time", result)
                self.assertIn("throughput", result)
                self.assertIn("retransmission_overhead", result)
                self.assertIn("selected_strategy", result)
                self.assertIn("security_compliance", result)
                self.assertTrue(result["security_compliance"])
                self.assertGreater(result["total_time"], 0)

    def test_horizontal_comparison_dataframe(self) -> None:
        """Horizontal comparison should return FCST, TTT, QST, and ACFE."""

        dataframe = run_horizontal_comparison(
            file_size=100 * MB,
            bandwidth=10.0,
            rtt=50.0,
            loss_rate=0.02,
            security_req=2,
        )

        self.assertEqual(len(dataframe), 7)
        self.assertEqual(
            set(dataframe["scheme_name"]),
            {"FCST", "FCST-BestStatic", "TTT", "Tuned-TTT", "QST", "Tuned-QST", "ACFE"},
        )
        for column in [
            "scheme_name",
            "total_time",
            "throughput",
            "retransmission_overhead",
            "security_compliance",
            "selected_strategy",
        ]:
            self.assertIn(column, dataframe.columns)
        self.assertTrue(dataframe["security_compliance"].all())


if __name__ == "__main__":
    unittest.main()
