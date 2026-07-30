"""Fair-baseline tests for Route-B experiments."""

from __future__ import annotations

import unittest

from src.fragmentation import MB
from src.optimizer import ACFEOptimizer
from src.route_b_baselines import (
    EvaluationScenario,
    fit_heldout_best_static,
    fixed_profile_parameters,
    run_fixed_profile,
    run_sequential_cfe,
)


class TestRouteBBaselines(unittest.TestCase):
    def setUp(self) -> None:
        self.optimizer = ACFEOptimizer()
        self.scenario = EvaluationScenario("test", 10 * MB, 5.0, 100.0, 0.02)

    def test_fixed_profile_is_declared_before_evaluation(self) -> None:
        expected = fixed_profile_parameters("AEAD")
        actual = run_fixed_profile(self.optimizer, self.scenario, "AEAD")
        self.assertEqual(actual.parameters, expected)
        self.assertTrue(actual.security_compliant)

    def test_heldout_static_returns_a_feasible_tuple(self) -> None:
        training = (
            EvaluationScenario("train-a", 5 * MB, 2.0, 150.0, 0.05),
            EvaluationScenario("train-b", 20 * MB, 10.0, 30.0, 0.01),
        )
        parameters, scores = fit_heldout_best_static(
            self.optimizer, training, "AEAD"
        )
        self.assertTrue(scores)
        evaluated = self.optimizer.evaluate_strategy(
            file_size_bytes=self.scenario.file_size_bytes,
            environment=self.scenario.environment,
            compression_level=parameters.compression_level,
            fragment_size_bytes=parameters.fragment_size_bytes,
            encryption_mode=parameters.encryption_mode,
            security_req="AEAD",
        )
        self.assertTrue(evaluated.security_compliant)

    def test_global_search_is_no_slower_than_one_pass_sequential(self) -> None:
        sequential = run_sequential_cfe(self.optimizer, self.scenario, "AEAD")
        global_best = self.optimizer.optimize(
            file_size_bytes=self.scenario.file_size_bytes,
            environment=self.scenario.environment,
            security_req="AEAD",
        ).best_strategy
        self.assertLessEqual(global_best.total_time, sequential.total_time + 1e-12)


if __name__ == "__main__":
    unittest.main()
