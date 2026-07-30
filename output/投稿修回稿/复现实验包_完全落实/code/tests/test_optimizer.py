"""Unit tests for the ACFE optimizer."""

from __future__ import annotations

import unittest

from src.environment import NetworkEnvironment
from src.fragmentation import MB
from src.optimizer import ACFEOptimizer
from src.transmission import TransmissionModel


class TestACFEOptimizer(unittest.TestCase):
    """Verify ACFE strategy enumeration and security filtering."""

    def test_optimize_returns_best_and_all_candidates(self) -> None:
        """The Route-B space should prune non-AEAD modes before cost evaluation."""

        optimizer = ACFEOptimizer()
        environment = NetworkEnvironment(
            bandwidth_MBps=10.0,
            rtt_ms=50.0,
            loss_rate=0.02,
        )

        result = optimizer.optimize(
            file_size_bytes=100 * MB,
            environment=environment,
            security_req=2,
        )

        self.assertEqual(result.candidate_count, 120)
        self.assertEqual(result.feasible_count, 72)
        self.assertEqual(result.skipped_count, 48)
        self.assertTrue(result.best_strategy.security_compliant)
        self.assertGreater(result.best_strategy.total_time, 0)
        self.assertEqual(len(result.candidate_records), 120)
        self.assertTrue(all(row["pruned_before_cost_evaluation"] for row in result.pruned_candidates))

    def test_delivery_constraint_excludes_low_success_candidates(self) -> None:
        optimizer = ACFEOptimizer(
            transmission_model=TransmissionModel(max_retries=5),
            minimum_delivery_success_probability=0.99,
        )
        environment = NetworkEnvironment(
            bandwidth_MBps=10.0,
            rtt_ms=50.0,
            loss_rate=0.05,
        )
        result = optimizer.optimize(
            file_size_bytes=1 * MB,
            environment=environment,
            security_req=2,
        )
        self.assertTrue(result.best_strategy.operational_compliant)
        self.assertGreaterEqual(
            result.best_strategy.transmission.delivery_success_probability, 0.99
        )
        self.assertTrue(any(not row["operational_compliance"] for row in result.candidate_records if not row.get("pruned_before_cost_evaluation")))


if __name__ == "__main__":
    unittest.main()
