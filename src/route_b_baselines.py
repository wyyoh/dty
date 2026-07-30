"""Fair, same-model baselines for the Route-B evaluation.

Every method below uses the same compression, fragmentation, encryption, and
transmission models as ACFE.  This avoids the unsupported TCP/QUIC penalty
factors used by the earlier draft.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable

from .encryption import SecurityRequirement, resolve_security_requirement
from .environment import NetworkEnvironment
from .fragmentation import KB
from .optimizer import (
    ACFEOptimizer,
    ACFEParameterSet,
    ACFECandidateResult,
    DEFAULT_COMPRESSION_LEVELS,
    DEFAULT_ENCRYPTION_MODES,
    DEFAULT_FRAGMENT_SIZES_BYTES,
)


@dataclass(frozen=True)
class EvaluationScenario:
    """One file/network condition used for training or evaluation."""

    scenario_id: str
    file_size_bytes: int
    bandwidth_MBps: float
    rtt_ms: float
    loss_rate: float

    @property
    def environment(self) -> NetworkEnvironment:
        return NetworkEnvironment(
            bandwidth_MBps=self.bandwidth_MBps,
            rtt_ms=self.rtt_ms,
            loss_rate=self.loss_rate,
        )


FIXED_MODE_BY_REQUIREMENT = {
    "CONF": "SM4-CTR",
    "AEAD": "SM4-GCM",
    "AEAD_FS": "TLS13-SM4-GCM-SM3",
    "AEAD_NO_COMP": "SM4-GCM",
}


def candidate_record(
    method: str,
    candidate: ACFECandidateResult,
    *,
    fitted_on: str = "none",
) -> dict[str, object]:
    """Flatten a baseline result without hiding the selected strategy."""

    return {
        "method": method,
        "fitted_on": fitted_on,
        "total_time_seconds": candidate.total_time,
        "throughput_mbps": candidate.throughput,
        "retransmission_seconds": candidate.retransmission_overhead,
        "compression_level": candidate.parameters.compression_level,
        "fragment_size_bytes": candidate.parameters.fragment_size_bytes,
        "fragment_count": candidate.fragmentation.fragment_count,
        "encryption_mode": candidate.parameters.encryption_mode,
        "security_compliant": candidate.security_compliant,
        "operational_compliant": candidate.operational_compliant,
        "delivery_success_probability": candidate.transmission.delivery_success_probability,
    }


def _evaluate(
    optimizer: ACFEOptimizer,
    scenario: EvaluationScenario,
    parameters: ACFEParameterSet,
    security_requirement: int | str | SecurityRequirement,
) -> ACFECandidateResult:
    return optimizer.evaluate_strategy(
        file_size_bytes=scenario.file_size_bytes,
        environment=scenario.environment,
        compression_level=parameters.compression_level,
        fragment_size_bytes=parameters.fragment_size_bytes,
        encryption_mode=parameters.encryption_mode,
        security_req=security_requirement,
    )


def fixed_profile_parameters(
    security_requirement: int | str | SecurityRequirement,
) -> ACFEParameterSet:
    """Return the declared static profile, independent of the test scenario."""

    requirement = resolve_security_requirement(security_requirement)
    return ACFEParameterSet(
        compression_level=1 if requirement.compression_permitted else 0,
        fragment_size_bytes=64 * KB,
        encryption_mode=FIXED_MODE_BY_REQUIREMENT[requirement.requirement_id],
    )


def run_fixed_profile(
    optimizer: ACFEOptimizer,
    scenario: EvaluationScenario,
    security_requirement: int | str | SecurityRequirement,
) -> ACFECandidateResult:
    """Evaluate a predeclared, non-adaptive secure-transfer profile."""

    return _evaluate(
        optimizer, scenario, fixed_profile_parameters(security_requirement), security_requirement
    )


def fit_heldout_best_static(
    optimizer: ACFEOptimizer,
    training_scenarios: Iterable[EvaluationScenario],
    security_requirement: int | str | SecurityRequirement,
) -> tuple[ACFEParameterSet, list[dict[str, object]]]:
    """Fit one static tuple on training scenarios using normalized delay.

    Normalizing each delay by that scenario's ACFE oracle prevents the largest
    file from dominating the static-profile selection.  Test scenarios must not
    be included in ``training_scenarios``.
    """

    scenarios = tuple(training_scenarios)
    if not scenarios:
        raise ValueError("At least one held-out training scenario is required.")
    requirement = resolve_security_requirement(security_requirement)
    compression_levels = (
        DEFAULT_COMPRESSION_LEVELS if requirement.compression_permitted else (0,)
    )
    encryption_modes = tuple(
        mode for mode in DEFAULT_ENCRYPTION_MODES
        if optimizer.encryption_model.is_mode_compliant(mode, requirement)
    )
    oracle = {
        scenario.scenario_id: optimizer.optimize(
            file_size_bytes=scenario.file_size_bytes,
            environment=scenario.environment,
            security_req=requirement,
        ).best_strategy.total_time
        for scenario in scenarios
    }
    scores: list[dict[str, object]] = []
    for compression_level, fragment_size, encryption_mode in product(
        compression_levels, DEFAULT_FRAGMENT_SIZES_BYTES, encryption_modes
    ):
        parameters = ACFEParameterSet(compression_level, fragment_size, encryption_mode)
        ratios = []
        for scenario in scenarios:
            candidate = _evaluate(optimizer, scenario, parameters, requirement)
            ratios.append(
                candidate.total_time / oracle[scenario.scenario_id]
                if candidate.operational_compliant else float("inf")
            )
        scores.append({
            "compression_level": compression_level,
            "fragment_size_bytes": fragment_size,
            "encryption_mode": encryption_mode,
            "mean_normalized_delay": sum(ratios) / len(ratios),
        })
    best = min(
        scores,
        key=lambda row: (
            float(row["mean_normalized_delay"]),
            int(row["compression_level"]),
            int(row["fragment_size_bytes"]),
            str(row["encryption_mode"]),
        ),
    )
    return (
        ACFEParameterSet(
            int(best["compression_level"]),
            int(best["fragment_size_bytes"]),
            str(best["encryption_mode"]),
        ),
        scores,
    )


def run_sequential_cfe(
    optimizer: ACFEOptimizer,
    scenario: EvaluationScenario,
    security_requirement: int | str | SecurityRequirement,
) -> ACFECandidateResult:
    """Run one C→F→E coordinate pass using the same feasible candidate sets."""

    requirement = resolve_security_requirement(security_requirement)
    parameters = fixed_profile_parameters(requirement)
    compression_levels = DEFAULT_COMPRESSION_LEVELS if requirement.compression_permitted else (0,)

    compression_candidates = [
        _evaluate(
            optimizer, scenario,
            ACFEParameterSet(level, parameters.fragment_size_bytes, parameters.encryption_mode),
            requirement,
        )
        for level in compression_levels
    ]
    selected = min(
        compression_candidates,
        key=lambda candidate: (not candidate.operational_compliant, candidate.total_time),
    )
    parameters = selected.parameters

    fragmentation_candidates = [
        _evaluate(
            optimizer, scenario,
            ACFEParameterSet(parameters.compression_level, size, parameters.encryption_mode),
            requirement,
        )
        for size in DEFAULT_FRAGMENT_SIZES_BYTES
    ]
    selected = min(
        fragmentation_candidates,
        key=lambda candidate: (not candidate.operational_compliant, candidate.total_time),
    )
    parameters = selected.parameters

    encryption_candidates = [
        _evaluate(
            optimizer, scenario,
            ACFEParameterSet(parameters.compression_level, parameters.fragment_size_bytes, mode),
            requirement,
        )
        for mode in DEFAULT_ENCRYPTION_MODES
        if optimizer.encryption_model.is_mode_compliant(mode, requirement)
    ]
    return min(
        (candidate for candidate in encryption_candidates if candidate.operational_compliant),
        key=lambda candidate: candidate.total_time,
    )
