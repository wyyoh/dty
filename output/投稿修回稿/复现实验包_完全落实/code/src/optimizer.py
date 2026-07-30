"""ACFE cooperative optimization under security constraints.

ACFE stands for Adaptive Compression-Fragmentation-Encryption. The optimizer
enumerates the candidate strategy space, filters out strategies that do not meet
the requested security level, and selects the feasible strategy with minimum
end-to-end delay.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .compression import CompressionModel, CompressionResult
from .encryption import (
    EncryptionModel,
    EncryptionResult,
    SecurityRequirement,
    resolve_security_requirement,
)
from .environment import NetworkEnvironment
from .fragmentation import FragmentationModel, FragmentationResult, SUPPORTED_FRAGMENT_SIZES_BYTES
from .transmission import TransmissionModel, TransmissionResult


DEFAULT_COMPRESSION_LEVELS = (0, 1, 2, 3)
DEFAULT_FRAGMENT_SIZES_BYTES = SUPPORTED_FRAGMENT_SIZES_BYTES
DEFAULT_ENCRYPTION_MODES = (
    "SM4-CTR",
    "SM4-CBC",
    "SM4-CBC-HMAC-SM3",
    "SM4-GCM",
    "TLS13-SM4-GCM-SM3",
)


@dataclass(frozen=True)
class ACFEParameterSet:
    """Decision variables for one ACFE strategy."""

    compression_level: int
    fragment_size_bytes: int
    encryption_mode: str


@dataclass(frozen=True)
class ACFECandidateResult:
    """Evaluation result for one ACFE candidate strategy."""

    parameters: ACFEParameterSet
    compression: CompressionResult
    fragmentation: FragmentationResult
    encryption: EncryptionResult
    transmission: TransmissionResult
    security_compliant: bool
    operational_compliant: bool = True

    @property
    def total_time(self) -> float:
        """Return end-to-end delay of this strategy in seconds."""

        return self.transmission.total_time_seconds

    @property
    def throughput(self) -> float:
        """Return application-level throughput in Mbps."""

        return self.transmission.throughput_mbps

    @property
    def retransmission_overhead(self) -> float:
        """Return expected retransmission delay in seconds."""

        return self.transmission.retransmission_overhead_seconds

    @property
    def time_breakdown(self) -> dict[str, float]:
        """Return the delay breakdown used to explain strategy selection."""

        return self.transmission.detail_breakdown

    def to_strategy_record(self) -> dict[str, object]:
        """Convert the candidate into a flat explainability record."""

        return {
            "compression_level": self.parameters.compression_level,
            "compression_ratio": self.compression.compression_ratio,
            "compressed_size_bytes": self.compression.compressed_size_bytes,
            "fragment_size_bytes": self.parameters.fragment_size_bytes,
            "fragment_count": self.fragmentation.fragment_count,
            "encryption_mode": self.parameters.encryption_mode,
            "security_level": self.encryption.security_level,
            "security_capabilities": {
                "confidentiality": self.encryption.capabilities.confidentiality,
                "integrity": self.encryption.capabilities.integrity,
                "authentication": self.encryption.capabilities.authentication,
                "data_authentication": self.encryption.capabilities.authentication,
                "peer_authentication": self.encryption.capabilities.peer_authentication,
                "forward_secrecy": self.encryption.capabilities.forward_secrecy,
                "tag_bits": self.encryption.capabilities.tag_bits,
            },
            "crypto_overhead_bytes": self.encryption.crypto_overhead_bytes,
            "transmitted_size_bytes": self.transmission.transmitted_size_bytes,
            "delivery_success_probability": self.transmission.delivery_success_probability,
            "packets_per_fragment": self.transmission.packets_per_fragment,
            "effective_fragment_loss_rate": self.transmission.effective_fragment_loss_rate,
            "total_time": self.total_time,
            "throughput": self.throughput,
            "retransmission_overhead": self.retransmission_overhead,
            "security_compliance": self.security_compliant,
            "operational_compliance": self.operational_compliant,
            "time_breakdown": self.time_breakdown,
        }


@dataclass(frozen=True)
class ACFEOptimizationResult:
    """Optimization output containing the best strategy and all candidates."""

    best_strategy: ACFECandidateResult
    candidate_results: list[ACFECandidateResult]
    required_security_level: int | str | SecurityRequirement
    pruned_candidates: list[dict[str, object]]

    @property
    def feasible_candidates(self) -> list[ACFECandidateResult]:
        """Return candidates satisfying security and delivery constraints."""

        return [
            candidate for candidate in self.candidate_results
            if candidate.security_compliant and candidate.operational_compliant
        ]

    @property
    def skipped_candidates(self) -> list[ACFECandidateResult]:
        """Backward-compatible view; pruned combinations have no cost result."""

        return []

    @property
    def candidate_count(self) -> int:
        """Return total number of enumerated strategies."""

        return len(self.candidate_results) + len(self.pruned_candidates)

    @property
    def feasible_count(self) -> int:
        """Return number of security-compliant strategies."""

        return len(self.feasible_candidates)

    @property
    def skipped_count(self) -> int:
        """Return number of strategies skipped by the security constraint."""

        return len(self.pruned_candidates)

    @property
    def candidate_records(self) -> list[dict[str, object]]:
        """Return all candidate strategies as flat explainability records."""

        return [candidate.to_strategy_record() for candidate in self.candidate_results] + self.pruned_candidates


class ACFEOptimizer:
    """Adaptive Compression-Fragmentation-Encryption optimizer.

    The implementation intentionally uses exhaustive enumeration over the paper
    strategy space. This makes the method deterministic, reproducible, and easy
    to analyze before adding more advanced pruning or heuristic search.
    """

    def __init__(
        self,
        *,
        compression_model: CompressionModel | None = None,
        fragmentation_model: FragmentationModel | None = None,
        encryption_model: EncryptionModel | None = None,
        transmission_model: TransmissionModel | None = None,
        minimum_delivery_success_probability: float = 0.0,
    ) -> None:
        """Create an ACFE optimizer with injectable component models."""

        self.compression_model = compression_model or CompressionModel()
        self.fragmentation_model = fragmentation_model or FragmentationModel()
        self.encryption_model = encryption_model or EncryptionModel()
        self.transmission_model = transmission_model or TransmissionModel()
        if not 0.0 <= minimum_delivery_success_probability <= 1.0:
            raise ValueError("minimum_delivery_success_probability must be in [0, 1].")
        self.minimum_delivery_success_probability = float(
            minimum_delivery_success_probability
        )

    def optimize(
        self,
        *,
        file_size_bytes: int,
        environment: NetworkEnvironment,
        security_req: int | str | SecurityRequirement,
        compression_levels: Iterable[int] = DEFAULT_COMPRESSION_LEVELS,
        fragment_sizes_bytes: Iterable[int] = DEFAULT_FRAGMENT_SIZES_BYTES,
        encryption_modes: Iterable[str] = DEFAULT_ENCRYPTION_MODES,
        allow_insecure_fallback: bool = False,
        verbose: bool = False,
    ) -> ACFEOptimizationResult:
        """Run ACFE optimization and return the best strategy plus all candidates.

        Args:
            file_size_bytes: Input file size S in bytes.
            environment: Network condition containing B, RTT, and loss rate p.
            security_req: Required minimum security level.
            compression_levels: Candidate compression levels.
            fragment_sizes_bytes: Candidate fragment sizes in bytes.
            encryption_modes: Candidate SM4-based encryption modes.
            allow_insecure_fallback: When True, choose the fastest infeasible
                strategy only if no candidate satisfies the security requirement.
                This is used for fixed baselines, not for the proposed ACFE.
            verbose: When True, print an explanation of the selected strategy.

        Returns:
            ACFEOptimizationResult containing the optimal strategy and every
            evaluated candidate strategy.
        """

        requirement = resolve_security_requirement(security_req)
        candidate_results: list[ACFECandidateResult] = []
        pruned_candidates: list[dict[str, object]] = []
        best_strategy: ACFECandidateResult | None = None
        best_insecure_strategy: ACFECandidateResult | None = None

        for compression_level in compression_levels:
            for fragment_size_bytes in fragment_sizes_bytes:
                for encryption_mode in encryption_modes:
                    failures = list(
                        self.encryption_model.mode_failure_reasons(encryption_mode, requirement)
                    )
                    if compression_level != 0 and not requirement.compression_permitted:
                        failures.append("compression_not_permitted")
                    if failures and not allow_insecure_fallback:
                        pruned_candidates.append({
                            "compression_level": compression_level,
                            "fragment_size_bytes": fragment_size_bytes,
                            "encryption_mode": encryption_mode,
                            "security_compliance": False,
                            "pruned_before_cost_evaluation": True,
                            "security_failure_reasons": ";".join(failures),
                            "security_requirement": requirement.requirement_id,
                        })
                        continue
                    candidate = self.evaluate_strategy(
                        file_size_bytes=file_size_bytes,
                        environment=environment,
                        compression_level=compression_level,
                        fragment_size_bytes=fragment_size_bytes,
                        encryption_mode=encryption_mode,
                        security_req=security_req,
                    )
                    candidate_results.append(candidate)

                    if not candidate.security_compliant or not candidate.operational_compliant:
                        if (
                            allow_insecure_fallback
                            and (
                                best_insecure_strategy is None
                                or candidate.total_time < best_insecure_strategy.total_time
                            )
                        ):
                            best_insecure_strategy = candidate
                        continue

                    if best_strategy is None or candidate.total_time < best_strategy.total_time:
                        best_strategy = candidate

        if best_strategy is None:
            if allow_insecure_fallback and best_insecure_strategy is not None:
                best_strategy = best_insecure_strategy
            else:
                raise RuntimeError("No ACFE candidate satisfies the security constraint.")

        result = ACFEOptimizationResult(
            best_strategy=best_strategy,
            candidate_results=candidate_results,
            required_security_level=security_req,
            pruned_candidates=pruned_candidates,
        )
        if verbose:
            self.print_selection_reason(result)
        return result

    def evaluate_strategy(
        self,
        *,
        file_size_bytes: int,
        environment: NetworkEnvironment,
        compression_level: int,
        fragment_size_bytes: int,
        encryption_mode: str,
        security_req: int | str | SecurityRequirement,
    ) -> ACFECandidateResult:
        """Evaluate one ACFE strategy.

        Args:
            file_size_bytes: Original file size S in bytes.
            environment: Network condition containing bandwidth, RTT, and loss.
            compression_level: Candidate compression level c.
            fragment_size_bytes: Candidate fragment size f.
            encryption_mode: Candidate encryption mode m.
            security_req: Required minimum security level.

        Returns:
            ACFECandidateResult containing component outputs, total delay,
            throughput, retransmission overhead, and security compliance.
        """

        parameters = ACFEParameterSet(
            compression_level=compression_level,
            fragment_size_bytes=fragment_size_bytes,
            encryption_mode=encryption_mode,
        )
        compression = self.compression_model.estimate(file_size_bytes, compression_level)
        fragmentation = self.fragmentation_model.estimate(
            payload_size_bytes=compression.compressed_size_bytes,
            fragment_size_bytes=fragment_size_bytes,
        )
        requirement = resolve_security_requirement(security_req)
        encryption = self.encryption_model.estimate(
            payload_size_bytes=fragmentation.payload_size_bytes,
            mode_name=encryption_mode,
            required_security_level=requirement,
            fragment_count=fragmentation.fragment_count,
            fragment_size_bytes=fragmentation.fragment_size_bytes,
        )
        transmission = self.transmission_model.estimate(
            original_file_size_bytes=file_size_bytes,
            fragmentation_result=fragmentation,
            environment=environment,
            compression_time_seconds=compression.compression_time_seconds,
            fragmentation_time_seconds=fragmentation.fragmentation_time_seconds,
            encryption_result=encryption,
        )

        return ACFECandidateResult(
            parameters=parameters,
            compression=compression,
            fragmentation=fragmentation,
            encryption=encryption,
            transmission=transmission,
            security_compliant=(
                encryption.security_compliance
                and (compression_level == 0 or requirement.compression_permitted)
            ),
            operational_compliant=(
                transmission.delivery_success_probability
                >= self.minimum_delivery_success_probability
            ),
        )

    def search(
        self,
        *,
        file_size_bytes: int,
        environment: NetworkEnvironment,
        compression_levels: Iterable[int],
        fragment_sizes_bytes: Iterable[int],
        encryption_modes: Iterable[str],
        minimum_security_level: int,
        allow_insecure_fallback: bool = False,
    ) -> ACFECandidateResult:
        """Backward-compatible wrapper returning only the selected strategy."""

        optimization_result = self.optimize(
            file_size_bytes=file_size_bytes,
            environment=environment,
            security_req=minimum_security_level,
            compression_levels=compression_levels,
            fragment_sizes_bytes=fragment_sizes_bytes,
            encryption_modes=encryption_modes,
            allow_insecure_fallback=allow_insecure_fallback,
            verbose=False,
        )
        return optimization_result.best_strategy

    def evaluate_candidate(
        self,
        *,
        file_size_bytes: int,
        environment: NetworkEnvironment,
        parameters: ACFEParameterSet,
        minimum_security_level: int,
    ) -> ACFECandidateResult:
        """Backward-compatible wrapper for evaluating one parameter set."""

        return self.evaluate_strategy(
            file_size_bytes=file_size_bytes,
            environment=environment,
            compression_level=parameters.compression_level,
            fragment_size_bytes=parameters.fragment_size_bytes,
            encryption_mode=parameters.encryption_mode,
            security_req=minimum_security_level,
        )

    def print_selection_reason(self, optimization_result: ACFEOptimizationResult) -> None:
        """Print a concise explanation for the selected ACFE strategy."""

        best = optimization_result.best_strategy
        print("ACFE selected the minimum-delay strategy among security-compliant candidates.")
        print(f"Enumerated candidates: {optimization_result.candidate_count}")
        print(f"Security-compliant candidates: {optimization_result.feasible_count}")
        print(f"Skipped by security constraint: {optimization_result.skipped_count}")
        print(f"Required security level: {optimization_result.required_security_level}")
        print("")
        print("Best strategy:")
        print(f"  compression_level: {best.parameters.compression_level}")
        print(f"  compression_ratio: {best.compression.compression_ratio:.2f}")
        print(f"  fragment_size_bytes: {best.parameters.fragment_size_bytes}")
        print(f"  fragment_count: {best.fragmentation.fragment_count}")
        print(f"  encryption_mode: {best.parameters.encryption_mode}")
        print(f"  security_level: {best.encryption.security_level}")
        print(f"  security_compliance: {best.security_compliant}")
        print(f"  total_time: {best.total_time:.6f} s")
        print(f"  throughput: {best.throughput:.6f} Mbps")
        print(f"  retransmission_overhead: {best.retransmission_overhead:.6f} s")
        print("")
        print("Time breakdown:")
        for key, value in best.time_breakdown.items():
            print(f"  {key}: {value:.6f} s")
        print("")
        print(
            "Reason: this strategy satisfies the security requirement and has "
            "the smallest T_total among all compliant candidates."
        )
