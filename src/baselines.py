"""Baseline methods for comparison with ACFE."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Iterable

from .environment import NetworkEnvironment
from .fragmentation import KB, MB
from .optimizer import (
    DEFAULT_COMPRESSION_LEVELS,
    DEFAULT_ENCRYPTION_MODES,
    DEFAULT_FRAGMENT_SIZES_BYTES,
    ACFEOptimizer,
    ACFEParameterSet,
    ACFECandidateResult,
    ACFEOptimizationResult,
)


DEFAULT_ABLATION_COMPRESSION_LEVEL = 1
DEFAULT_ABLATION_FRAGMENT_SIZE_BYTES = 64 * KB
FCST_ENCRYPTION_BY_SECURITY_LEVEL = {
    1: "SM4-CTR",
    2: "SM4-GCM",
    3: "TLS13-SM4-GCM-SM3",
}
DEFAULT_CALIBRATION_FILE_SIZE_BYTES = 100 * MB
DEFAULT_CALIBRATION_BANDWIDTH_MBPS = 10.0
DEFAULT_CALIBRATION_RTT_MS = 50.0
DEFAULT_CALIBRATION_LOSS_RATE = 0.02


@dataclass(frozen=True)
class BaselineDefinition:
    """Fixed or partially optimized baseline setting."""

    name: str
    compression_levels: tuple[int, ...]
    fragment_sizes_bytes: tuple[int, ...]
    encryption_modes: tuple[str, ...]
    description: str


class BaselineRunner:
    """Evaluates fixed baselines and one-dimensional optimization baselines."""

    def __init__(self, optimizer: ACFEOptimizer | None = None) -> None:
        self.optimizer = optimizer or ACFEOptimizer()

    def evaluate_baseline(
        self,
        *,
        baseline: BaselineDefinition,
        file_size_bytes: int,
        environment: NetworkEnvironment,
        minimum_security_level: int,
    ) -> ACFECandidateResult:
        """Evaluate a baseline using the same models as ACFE."""

        return self.optimizer.search(
            file_size_bytes=file_size_bytes,
            environment=environment,
            compression_levels=baseline.compression_levels,
            fragment_sizes_bytes=baseline.fragment_sizes_bytes,
            encryption_modes=baseline.encryption_modes,
            minimum_security_level=minimum_security_level,
            allow_insecure_fallback=True,
        )

    def evaluate_all(
        self,
        *,
        baselines: Iterable[BaselineDefinition],
        file_size_bytes: int,
        environment: NetworkEnvironment,
        minimum_security_level: int,
    ) -> dict[str, ACFECandidateResult]:
        """Evaluate multiple baselines and return results keyed by method name."""

        results: dict[str, ACFECandidateResult] = {}
        for baseline in baselines:
            results[baseline.name] = self.evaluate_baseline(
                baseline=baseline,
                file_size_bytes=file_size_bytes,
                environment=environment,
                minimum_security_level=minimum_security_level,
            )
        return results


def build_default_baselines(
    *,
    candidate_compression_levels: Iterable[int],
    candidate_fragment_sizes_bytes: Iterable[int],
    candidate_encryption_modes: Iterable[str],
    default_fragment_size_bytes: int,
    default_encryption_mode: str,
) -> list[BaselineDefinition]:
    """Create standard comparison methods used by experiment scripts."""

    compression_levels = tuple(candidate_compression_levels)
    fragment_sizes = tuple(candidate_fragment_sizes_bytes)
    encryption_modes = tuple(candidate_encryption_modes)

    return [
        BaselineDefinition(
            name="FCST",
            compression_levels=(2,),
            fragment_sizes_bytes=(default_fragment_size_bytes,),
            encryption_modes=(default_encryption_mode,),
            description="Fixed compression, segmentation, and SM4 transmission.",
        ),
        BaselineDefinition(
            name="TCP_TLS",
            compression_levels=(0,),
            fragment_sizes_bytes=(default_fragment_size_bytes * 4,),
            encryption_modes=("SM4-CBC",),
            description="TCP/TLS-style fixed pipeline with no compression optimization.",
        ),
        BaselineDefinition(
            name="QUIC",
            compression_levels=(0,),
            fragment_sizes_bytes=(default_fragment_size_bytes,),
            encryption_modes=("SM4-GCM",),
            description="QUIC-style authenticated encryption with fixed packetization.",
        ),
        BaselineDefinition(
            name="CompressionOnly",
            compression_levels=compression_levels,
            fragment_sizes_bytes=(default_fragment_size_bytes,),
            encryption_modes=(default_encryption_mode,),
            description="Only compression level is optimized.",
        ),
        BaselineDefinition(
            name="FragmentationOnly",
            compression_levels=(0,),
            fragment_sizes_bytes=fragment_sizes,
            encryption_modes=(default_encryption_mode,),
            description="Only fragment size is optimized.",
        ),
        BaselineDefinition(
            name="EncryptionOnly",
            compression_levels=(0,),
            fragment_sizes_bytes=(default_fragment_size_bytes,),
            encryption_modes=encryption_modes,
            description="Only encryption mode is optimized under the security constraint.",
        ),
    ]


def evaluate_fixed_parameter_set(
    *,
    optimizer: ACFEOptimizer,
    file_size_bytes: int,
    environment: NetworkEnvironment,
    parameters: ACFEParameterSet,
    minimum_security_level: int,
) -> ACFECandidateResult:
    """Evaluate one explicit baseline parameter set."""

    return optimizer.evaluate_candidate(
        file_size_bytes=file_size_bytes,
        environment=environment,
        parameters=parameters,
        minimum_security_level=minimum_security_level,
    )


def select_default_compliant_encryption_mode(
    security_req: int,
    candidate_modes: Iterable[str] = DEFAULT_ENCRYPTION_MODES,
) -> str:
    """Select the lowest-cost encryption mode satisfying a security level.

    Args:
        security_req: Required minimum security level.
        candidate_modes: Candidate encryption modes to consider.

    Returns:
        Name of the compliant mode with the smallest simulated encryption cost.
    """

    encryption_model = ACFEOptimizer().encryption_model
    compliant_profiles = [
        encryption_model.get_profile(mode_name)
        for mode_name in candidate_modes
        if encryption_model.is_mode_compliant(mode_name, security_req)
    ]
    if not compliant_profiles:
        raise RuntimeError(f"No encryption mode satisfies security_req={security_req}.")
    return min(
        compliant_profiles,
        key=lambda profile: (
            profile.encryption_cost_per_MB,
            profile.startup_cost_per_fragment_seconds,
        ),
    ).mode_name


def _create_environment(*, bandwidth: float, rtt: float, loss_rate: float) -> NetworkEnvironment:
    """Create a NetworkEnvironment from ablation function scalar inputs."""

    return NetworkEnvironment(
        bandwidth_MBps=float(bandwidth),
        rtt_ms=float(rtt),
        loss_rate=float(loss_rate),
    )


def _candidate_to_ablation_record(
    *,
    scheme_name: str,
    candidate: ACFECandidateResult,
) -> dict[str, object]:
    """Convert one optimizer candidate into the required ablation output format."""

    selected_strategy = {
        "compression_level": candidate.parameters.compression_level,
        "compression_ratio": candidate.compression.compression_ratio,
        "fragment_size": candidate.parameters.fragment_size_bytes,
        "fragment_count": candidate.fragmentation.fragment_count,
        "encryption_mode": candidate.parameters.encryption_mode,
        "security_level": candidate.encryption.security_level,
        "time_breakdown": candidate.time_breakdown,
    }
    return {
        "scheme_name": scheme_name,
        "total_time": candidate.total_time,
        "throughput": candidate.throughput,
        "retransmission_overhead": candidate.retransmission_overhead,
        "selected_strategy": selected_strategy,
        "security_compliance": candidate.security_compliant,
        "compression_level": candidate.parameters.compression_level,
        "compression_ratio": candidate.compression.compression_ratio,
        "fragment_size": candidate.parameters.fragment_size_bytes,
        "fragment_count": candidate.fragmentation.fragment_count,
        "encryption_mode": candidate.parameters.encryption_mode,
        "security_level": candidate.encryption.security_level,
        "T_comp": candidate.time_breakdown["T_comp"],
        "T_frag": candidate.time_breakdown["T_frag"],
        "T_enc": candidate.time_breakdown["T_enc"],
        "T_trans": candidate.time_breakdown["T_trans"],
        "T_retrans": candidate.time_breakdown["T_retrans"],
        "T_recv": candidate.time_breakdown["T_recv"],
    }


def _optimization_result_to_record(
    *,
    scheme_name: str,
    optimization_result: ACFEOptimizationResult,
) -> dict[str, object]:
    """Convert an optimization result into one ablation table row."""

    return _candidate_to_ablation_record(
        scheme_name=scheme_name,
        candidate=optimization_result.best_strategy,
    )


def _calculate_throughput_mbps(file_size: int, total_time: float) -> float:
    """Calculate application throughput in Mbps."""

    if total_time <= 0:
        return 0.0
    return file_size * 8 / total_time / 1_000_000


def _serialize_selected_strategy(dataframe):
    """Serialize nested selected_strategy values before CSV export."""

    dataframe["selected_strategy"] = dataframe["selected_strategy"].apply(
        lambda value: json.dumps(value, ensure_ascii=False, sort_keys=True)
    )
    return dataframe


def _run_transport_baseline(
    *,
    scheme_name: str,
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    compression_level: int,
    fragment_size: int,
    crypto_name: str,
    crypto_base_cost_per_MB: float,
    crypto_auth_extra_cost_per_MB: float,
    penalty_factor: float,
    optimizer: ACFEOptimizer | None = None,
) -> dict[str, object]:
    """Run an abstract transport baseline with a protocol penalty model."""

    optimizer = optimizer or ACFEOptimizer()
    environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    compression = optimizer.compression_model.estimate(file_size, compression_level)
    fragmentation = optimizer.fragmentation_model.estimate(
        payload_size_bytes=compression.compressed_size_bytes,
        fragment_size_bytes=fragment_size,
    )
    base_transmission = optimizer.transmission_model.calculate(
        original_size_bytes=file_size,
        compressed_size_bytes=compression.compressed_size_bytes,
        fragment_size_bytes=fragment_size,
        fragment_count=fragmentation.fragment_count,
        bandwidth_bytes_per_second=environment.bandwidth_bytes_per_second,
        rtt_seconds=environment.rtt_seconds,
        loss_rate=loss_rate,
        compression_time_seconds=compression.compression_time_seconds,
        fragmentation_time_seconds=fragmentation.fragmentation_time_seconds,
        encryption_time_seconds=0.0,
    )

    effective_security_level = 3 if security_req == 3 else 2
    crypto_cost_per_MB = crypto_base_cost_per_MB
    if security_req == 3:
        crypto_cost_per_MB += crypto_auth_extra_cost_per_MB
    crypto_time = (fragmentation.total_transmitted_size_bytes / MB) * crypto_cost_per_MB
    total_time = base_transmission.total_time_seconds * penalty_factor + crypto_time
    throughput = _calculate_throughput_mbps(file_size, total_time)
    retransmission_overhead = base_transmission.retransmission_overhead_seconds * penalty_factor
    time_breakdown = {
        "T_base": base_transmission.total_time_seconds,
        "protocol_penalty_factor": penalty_factor,
        "T_crypto": crypto_time,
        "T_total": total_time,
    }
    selected_strategy = {
        "compression_level": compression_level,
        "compression_ratio": compression.compression_ratio,
        "fragment_size": fragment_size,
        "fragment_count": fragmentation.fragment_count,
        "encryption_mode": crypto_name,
        "security_level": effective_security_level,
        "time_breakdown": time_breakdown,
    }

    return {
        "scheme_name": scheme_name,
        "total_time": total_time,
        "throughput": throughput,
        "retransmission_overhead": retransmission_overhead,
        "selected_strategy": selected_strategy,
        "security_compliance": effective_security_level >= security_req,
        "compression_level": compression_level,
        "compression_ratio": compression.compression_ratio,
        "fragment_size": fragment_size,
        "fragment_count": fragmentation.fragment_count,
        "encryption_mode": crypto_name,
        "security_level": effective_security_level,
        "T_base": base_transmission.total_time_seconds,
        "protocol_penalty_factor": penalty_factor,
        "T_crypto": crypto_time,
    }


def _select_best_transport_parameters(
    *,
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    scheme_name: str,
    crypto_name: str,
    crypto_base_cost_per_MB: float,
    crypto_auth_extra_cost_per_MB: float,
    penalty_factor: float,
    compression_levels: Iterable[int],
    fragment_sizes: Iterable[int],
    optimizer: ACFEOptimizer | None = None,
) -> tuple[int, int]:
    """Find the best compression/fragment pair for a transport baseline."""

    optimizer = optimizer or ACFEOptimizer()
    best_record: dict[str, object] | None = None
    best_parameters: tuple[int, int] | None = None

    for compression_level in compression_levels:
        for fragment_size in fragment_sizes:
            record = _run_transport_baseline(
                scheme_name=scheme_name,
                file_size=file_size,
                bandwidth=bandwidth,
                rtt=rtt,
                loss_rate=loss_rate,
                security_req=security_req,
                compression_level=compression_level,
                fragment_size=fragment_size,
                crypto_name=crypto_name,
                crypto_base_cost_per_MB=crypto_base_cost_per_MB,
                crypto_auth_extra_cost_per_MB=crypto_auth_extra_cost_per_MB,
                penalty_factor=penalty_factor,
                optimizer=optimizer,
            )
            if best_record is None or float(record["total_time"]) < float(best_record["total_time"]):
                best_record = record
                best_parameters = (compression_level, fragment_size)

    if best_parameters is None:
        raise RuntimeError("No transport baseline candidate was evaluated.")
    return best_parameters


def _evaluate_tuned_transport_baseline(
    *,
    scheme_name: str,
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    crypto_name: str,
    crypto_base_cost_per_MB: float,
    crypto_auth_extra_cost_per_MB: float,
    penalty_factor: float,
    compression_levels: Iterable[int],
    fragment_sizes: Iterable[int],
    optimizer: ACFEOptimizer | None = None,
) -> dict[str, object]:
    """Evaluate a transport baseline after fair one-/two-dimensional tuning."""

    optimizer = optimizer or ACFEOptimizer()
    compression_level, fragment_size = _select_best_transport_parameters(
        file_size=file_size,
        bandwidth=bandwidth,
        rtt=rtt,
        loss_rate=loss_rate,
        security_req=security_req,
        scheme_name=scheme_name,
        crypto_name=crypto_name,
        crypto_base_cost_per_MB=crypto_base_cost_per_MB,
        crypto_auth_extra_cost_per_MB=crypto_auth_extra_cost_per_MB,
        penalty_factor=penalty_factor,
        compression_levels=compression_levels,
        fragment_sizes=fragment_sizes,
        optimizer=optimizer,
    )
    return _run_transport_baseline(
        scheme_name=scheme_name,
        file_size=file_size,
        bandwidth=bandwidth,
        rtt=rtt,
        loss_rate=loss_rate,
        security_req=security_req,
        compression_level=compression_level,
        fragment_size=fragment_size,
        crypto_name=crypto_name,
        crypto_base_cost_per_MB=crypto_base_cost_per_MB,
        crypto_auth_extra_cost_per_MB=crypto_auth_extra_cost_per_MB,
        penalty_factor=penalty_factor,
        optimizer=optimizer,
    )


def run_only_compression(
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    optimizer: ACFEOptimizer | None = None,
) -> dict[str, object]:
    """Run the Only-Compression ablation scheme.

    Only the compression level is adaptive. Fragment size is fixed at 64 KB and
    the encryption mode is fixed to the lowest-cost mode satisfying
    ``security_req``.
    """

    optimizer = optimizer or ACFEOptimizer()
    environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    default_encryption_mode = select_default_compliant_encryption_mode(security_req)
    result = optimizer.optimize(
        file_size_bytes=file_size,
        environment=environment,
        security_req=security_req,
        compression_levels=DEFAULT_COMPRESSION_LEVELS,
        fragment_sizes_bytes=(DEFAULT_ABLATION_FRAGMENT_SIZE_BYTES,),
        encryption_modes=(default_encryption_mode,),
    )
    return _optimization_result_to_record(
        scheme_name="Only-Compression",
        optimization_result=result,
    )


def run_only_fragmentation(
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    optimizer: ACFEOptimizer | None = None,
) -> dict[str, object]:
    """Run the Only-Fragmentation ablation scheme.

    Compression is fixed to level 1. Only fragment size is adaptive. Encryption
    is fixed to the lowest-cost mode satisfying ``security_req``.
    """

    optimizer = optimizer or ACFEOptimizer()
    environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    default_encryption_mode = select_default_compliant_encryption_mode(security_req)
    result = optimizer.optimize(
        file_size_bytes=file_size,
        environment=environment,
        security_req=security_req,
        compression_levels=(DEFAULT_ABLATION_COMPRESSION_LEVEL,),
        fragment_sizes_bytes=DEFAULT_FRAGMENT_SIZES_BYTES,
        encryption_modes=(default_encryption_mode,),
    )
    return _optimization_result_to_record(
        scheme_name="Only-Fragmentation",
        optimization_result=result,
    )


def run_only_encryption(
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    optimizer: ACFEOptimizer | None = None,
) -> dict[str, object]:
    """Run the Only-Encryption ablation scheme.

    Compression is fixed to level 1 and fragment size is fixed at 64 KB. Only
    the encryption mode is selected from modes satisfying ``security_req``.
    """

    optimizer = optimizer or ACFEOptimizer()
    environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    result = optimizer.optimize(
        file_size_bytes=file_size,
        environment=environment,
        security_req=security_req,
        compression_levels=(DEFAULT_ABLATION_COMPRESSION_LEVEL,),
        fragment_sizes_bytes=(DEFAULT_ABLATION_FRAGMENT_SIZE_BYTES,),
        encryption_modes=DEFAULT_ENCRYPTION_MODES,
    )
    return _optimization_result_to_record(
        scheme_name="Only-Encryption",
        optimization_result=result,
    )


def _run_pairwise_ablation(
    *, scheme_name: str, file_size: int, bandwidth: float, rtt: float,
    loss_rate: float, security_req: int, compression_levels,
    fragment_sizes_bytes, encryption_modes, optimizer: ACFEOptimizer,
) -> dict[str, object]:
    """Run one two-module ablation with the third dimension fixed."""
    environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    result = optimizer.optimize(
        file_size_bytes=file_size,
        environment=environment,
        security_req=security_req,
        compression_levels=compression_levels,
        fragment_sizes_bytes=fragment_sizes_bytes,
        encryption_modes=encryption_modes,
    )
    return _optimization_result_to_record(scheme_name=scheme_name, optimization_result=result)


def run_ablation_comparison(
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
) -> "pandas.DataFrame":
    """Run ACFE plus three single-module and three pairwise ablations.

    Args:
        file_size: File size in bytes.
        bandwidth: Network bandwidth in MB/s.
        rtt: Round-trip time in milliseconds.
        loss_rate: Packet loss probability.
        security_req: Required minimum security level.

    Returns:
        pandas DataFrame with one row per scheme.
    """

    import pandas

    optimizer = ACFEOptimizer()
    environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    acfe_result = optimizer.optimize(
        file_size_bytes=file_size,
        environment=environment,
        security_req=security_req,
        compression_levels=DEFAULT_COMPRESSION_LEVELS,
        fragment_sizes_bytes=DEFAULT_FRAGMENT_SIZES_BYTES,
        encryption_modes=DEFAULT_ENCRYPTION_MODES,
    )

    default_mode = select_default_compliant_encryption_mode(security_req)
    rows = [
        run_only_compression(file_size, bandwidth, rtt, loss_rate, security_req, optimizer=optimizer),
        run_only_fragmentation(file_size, bandwidth, rtt, loss_rate, security_req, optimizer=optimizer),
        run_only_encryption(file_size, bandwidth, rtt, loss_rate, security_req, optimizer=optimizer),
        _run_pairwise_ablation(scheme_name="Compression+Fragmentation", file_size=file_size,
            bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate, security_req=security_req,
            compression_levels=DEFAULT_COMPRESSION_LEVELS, fragment_sizes_bytes=DEFAULT_FRAGMENT_SIZES_BYTES,
            encryption_modes=(default_mode,), optimizer=optimizer),
        _run_pairwise_ablation(scheme_name="Fragmentation+Encryption", file_size=file_size,
            bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate, security_req=security_req,
            compression_levels=(DEFAULT_ABLATION_COMPRESSION_LEVEL,), fragment_sizes_bytes=DEFAULT_FRAGMENT_SIZES_BYTES,
            encryption_modes=DEFAULT_ENCRYPTION_MODES, optimizer=optimizer),
        _run_pairwise_ablation(scheme_name="Compression+Encryption", file_size=file_size,
            bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate, security_req=security_req,
            compression_levels=DEFAULT_COMPRESSION_LEVELS, fragment_sizes_bytes=(DEFAULT_ABLATION_FRAGMENT_SIZE_BYTES,),
            encryption_modes=DEFAULT_ENCRYPTION_MODES, optimizer=optimizer),
        _optimization_result_to_record(scheme_name="ACFE", optimization_result=acfe_result),
    ]
    dataframe = pandas.DataFrame(rows)
    return _serialize_selected_strategy(dataframe)


def run_fcst(
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    optimizer: ACFEOptimizer | None = None,
) -> dict[str, object]:
    """Run FCST: Fixed-Config Secure Transmission.

    FCST represents a traditional static secure-transfer configuration. It uses
    fixed lightweight compression and fixed 64 KB fragments, then selects the
    default SM4 mode that corresponds to the required security level.
    """

    # Paper meaning: FCST is a fixed-configuration secure transfer baseline.
    optimizer = optimizer or ACFEOptimizer()
    environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    try:
        encryption_mode = FCST_ENCRYPTION_BY_SECURITY_LEVEL[security_req]
    except KeyError as exc:
        raise ValueError("security_req must be one of {1, 2, 3}.") from exc

    result = optimizer.optimize(
        file_size_bytes=file_size,
        environment=environment,
        security_req=security_req,
        compression_levels=(1,),
        fragment_sizes_bytes=(64 * KB,),
        encryption_modes=(encryption_mode,),
    )
    return _optimization_result_to_record(
        scheme_name="FCST",
        optimization_result=result,
    )


def run_fcst_best_static(
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    optimizer: ACFEOptimizer | None = None,
) -> dict[str, object]:
    """Run FCST-BestStatic with parameters calibrated on a default scenario.

    This baseline addresses fairness concerns: FCST is still static during test
    scenarios, but its fixed compression/fragment pair is selected from the same
    candidate set on a held-out default condition.
    """

    optimizer = optimizer or ACFEOptimizer()
    try:
        encryption_mode = FCST_ENCRYPTION_BY_SECURITY_LEVEL[security_req]
    except KeyError as exc:
        raise ValueError("security_req must be one of {1, 2, 3}.") from exc

    calibration_environment = _create_environment(
        bandwidth=DEFAULT_CALIBRATION_BANDWIDTH_MBPS,
        rtt=DEFAULT_CALIBRATION_RTT_MS,
        loss_rate=DEFAULT_CALIBRATION_LOSS_RATE,
    )
    calibrated = optimizer.optimize(
        file_size_bytes=DEFAULT_CALIBRATION_FILE_SIZE_BYTES,
        environment=calibration_environment,
        security_req=security_req,
        compression_levels=DEFAULT_COMPRESSION_LEVELS,
        fragment_sizes_bytes=DEFAULT_FRAGMENT_SIZES_BYTES,
        encryption_modes=(encryption_mode,),
    ).best_strategy

    test_environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    evaluated = optimizer.evaluate_strategy(
        file_size_bytes=file_size,
        environment=test_environment,
        compression_level=calibrated.parameters.compression_level,
        fragment_size_bytes=calibrated.parameters.fragment_size_bytes,
        encryption_mode=encryption_mode,
        security_req=security_req,
    )
    return _candidate_to_ablation_record(
        scheme_name="FCST-BestStatic",
        candidate=evaluated,
    )


def run_ttt(
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    optimizer: ACFEOptimizer | None = None,
) -> dict[str, object]:
    """Run TTT: Traditional TCP/TLS Transmission.

    TTT models a conventional TCP/TLS transfer without application-layer
    adaptive compression or active fragmentation optimization. TCP receives an
    additional penalty under higher RTT and packet loss.
    """

    # Paper meaning: TTT abstracts conventional TCP/TLS secure transmission.
    environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    tcp_penalty = 1 + 2 * loss_rate + environment.rtt_seconds
    return _run_transport_baseline(
        scheme_name="TTT",
        file_size=file_size,
        bandwidth=bandwidth,
        rtt=rtt,
        loss_rate=loss_rate,
        security_req=security_req,
        compression_level=0,
        fragment_size=1 * MB,
        crypto_name="TLS",
        crypto_base_cost_per_MB=0.006,
        crypto_auth_extra_cost_per_MB=0.003,
        penalty_factor=tcp_penalty,
        optimizer=optimizer,
    )


def run_tuned_ttt(
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    optimizer: ACFEOptimizer | None = None,
) -> dict[str, object]:
    """Run Tuned-TTT with fair compression/fragment tuning.

    The TLS abstraction and TCP penalty remain unchanged, but the method is
    allowed to choose compression level and fragment size from the same
    candidate space used by ACFE.
    """

    environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    tcp_penalty = 1 + 2 * loss_rate + environment.rtt_seconds
    return _evaluate_tuned_transport_baseline(
        scheme_name="Tuned-TTT",
        file_size=file_size,
        bandwidth=bandwidth,
        rtt=rtt,
        loss_rate=loss_rate,
        security_req=security_req,
        crypto_name="TLS",
        crypto_base_cost_per_MB=0.006,
        crypto_auth_extra_cost_per_MB=0.003,
        penalty_factor=tcp_penalty,
        compression_levels=DEFAULT_COMPRESSION_LEVELS,
        fragment_sizes=DEFAULT_FRAGMENT_SIZES_BYTES,
        optimizer=optimizer,
    )


def run_qst(
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    optimizer: ACFEOptimizer | None = None,
) -> dict[str, object]:
    """Run QST: QUIC-based Secure Transmission.

    QST represents a newer secure transport baseline. It does not jointly
    optimize compression, fragmentation, and encryption like ACFE, but it uses a
    moderate fixed compression level and 256 KB QUIC-style packetization with a
    smaller RTT/loss penalty than TCP.
    """

    # Paper meaning: QST abstracts QUIC-based secure transmission.
    environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    quic_penalty = 1 + 1.2 * loss_rate + 0.5 * environment.rtt_seconds
    return _run_transport_baseline(
        scheme_name="QST",
        file_size=file_size,
        bandwidth=bandwidth,
        rtt=rtt,
        loss_rate=loss_rate,
        security_req=security_req,
        compression_level=1,
        fragment_size=256 * KB,
        crypto_name="QUIC-TLS",
        crypto_base_cost_per_MB=0.005,
        crypto_auth_extra_cost_per_MB=0.002,
        penalty_factor=quic_penalty,
        optimizer=optimizer,
    )


def run_tuned_qst(
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
    optimizer: ACFEOptimizer | None = None,
) -> dict[str, object]:
    """Run Tuned-QST with fair compression/fragment tuning.

    QUIC-TLS crypto and the QUIC penalty model are fixed, while compression and
    fragment size are selected from the same candidate grid as ACFE.
    """

    environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    quic_penalty = 1 + 1.2 * loss_rate + 0.5 * environment.rtt_seconds
    return _evaluate_tuned_transport_baseline(
        scheme_name="Tuned-QST",
        file_size=file_size,
        bandwidth=bandwidth,
        rtt=rtt,
        loss_rate=loss_rate,
        security_req=security_req,
        crypto_name="QUIC-TLS",
        crypto_base_cost_per_MB=0.005,
        crypto_auth_extra_cost_per_MB=0.002,
        penalty_factor=quic_penalty,
        compression_levels=DEFAULT_COMPRESSION_LEVELS,
        fragment_sizes=DEFAULT_FRAGMENT_SIZES_BYTES,
        optimizer=optimizer,
    )


def run_horizontal_comparison(
    file_size: int,
    bandwidth: float,
    rtt: float,
    loss_rate: float,
    security_req: int,
) -> "pandas.DataFrame":
    """Run FCST, TTT, QST, and ACFE for horizontal comparison.

    Args:
        file_size: File size in bytes.
        bandwidth: Network bandwidth in MB/s.
        rtt: Round-trip time in milliseconds.
        loss_rate: Packet loss probability.
        security_req: Required minimum security level.

    Returns:
        pandas DataFrame with unified baseline output fields.
    """

    import pandas

    optimizer = ACFEOptimizer()
    environment = _create_environment(bandwidth=bandwidth, rtt=rtt, loss_rate=loss_rate)
    acfe_result = optimizer.optimize(
        file_size_bytes=file_size,
        environment=environment,
        security_req=security_req,
        compression_levels=DEFAULT_COMPRESSION_LEVELS,
        fragment_sizes_bytes=DEFAULT_FRAGMENT_SIZES_BYTES,
        encryption_modes=DEFAULT_ENCRYPTION_MODES,
    )
    rows = [
        run_fcst(file_size, bandwidth, rtt, loss_rate, security_req, optimizer=optimizer),
        run_fcst_best_static(file_size, bandwidth, rtt, loss_rate, security_req, optimizer=optimizer),
        run_ttt(file_size, bandwidth, rtt, loss_rate, security_req, optimizer=optimizer),
        run_tuned_ttt(file_size, bandwidth, rtt, loss_rate, security_req, optimizer=optimizer),
        run_qst(file_size, bandwidth, rtt, loss_rate, security_req, optimizer=optimizer),
        run_tuned_qst(file_size, bandwidth, rtt, loss_rate, security_req, optimizer=optimizer),
        _optimization_result_to_record(scheme_name="ACFE", optimization_result=acfe_result),
    ]
    dataframe = pandas.DataFrame(rows)
    required_columns = [
        "scheme_name",
        "total_time",
        "throughput",
        "retransmission_overhead",
        "security_compliance",
        "selected_strategy",
    ]
    optional_columns = [column for column in dataframe.columns if column not in required_columns]
    dataframe = dataframe[required_columns + optional_columns]
    return _serialize_selected_strategy(dataframe)
