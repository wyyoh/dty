"""Default parameters for ACFE weak-network transmission experiments.

This module keeps the paper experiment settings in one place. Sizes use binary
units (1 KB = 1024 bytes, 1 MB = 1024 KB) because the simulated object is a file.
Network bandwidth follows the paper notation B and is expressed in MB/s.
"""

from __future__ import annotations


KB = 1024
MB = 1024 * KB
GB = 1024 * MB


# Paper-defined network parameter space.
DEFAULT_BANDWIDTH_MB_PER_SECOND = 10.0
BANDWIDTH_CANDIDATES_MB_PER_SECOND = [1.0, 2.0, 5.0, 10.0, 20.0]

DEFAULT_RTT_MS = 50.0
RTT_CANDIDATES_MS = [10.0, 30.0, 50.0, 100.0, 200.0, 300.0]

DEFAULT_LOSS_RATE = 0.02
LOSS_RATE_CANDIDATES = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]


# Paper-defined file-size parameter space.
SMALL_FILE_SIZES_BYTES = [1 * KB, 10 * KB, 100 * KB, 1 * MB]
LARGE_FILE_SIZE_MB_CANDIDATES = list(range(0, 1001, 100))
LARGE_FILE_SIZES_BYTES = [size_mb * MB for size_mb in LARGE_FILE_SIZE_MB_CANDIDATES]


SECURITY_LEVELS = [1, 2, 3]
SECURITY_REQUIREMENT_IDS = ["CONF", "AEAD", "AEAD_FS"]
DEFAULT_MINIMUM_SECURITY_LEVEL = 2


EXPERIMENT_CONFIG = {
    "file_sizes_bytes": LARGE_FILE_SIZES_BYTES,
    "small_file_sizes_bytes": SMALL_FILE_SIZES_BYTES,
    "large_file_sizes_bytes": LARGE_FILE_SIZES_BYTES,
    "file_size_groups": {
        "small": SMALL_FILE_SIZES_BYTES,
        "large": LARGE_FILE_SIZES_BYTES,
    },
    "network": {
        "bandwidth_MBps": DEFAULT_BANDWIDTH_MB_PER_SECOND,
        "rtt_ms": DEFAULT_RTT_MS,
        "loss_rate": DEFAULT_LOSS_RATE,
    },
    "network_sweeps": {
        "bandwidth_MBps": BANDWIDTH_CANDIDATES_MB_PER_SECOND,
        "rtt_ms": RTT_CANDIDATES_MS,
        "loss_rates": LOSS_RATE_CANDIDATES,
    },
    "security": {
        "minimum_security_level": DEFAULT_MINIMUM_SECURITY_LEVEL,
        "security_levels": SECURITY_LEVELS,
        "default_requirement_id": "AEAD",
        "requirement_ids": SECURITY_REQUIREMENT_IDS,
    },
    "compression": {
        "candidate_levels": [0, 1, 2, 3],
    },
    "fragmentation": {
        "candidate_fragment_sizes_bytes": [4 * KB, 16 * KB, 64 * KB, 256 * KB, 1 * MB, 4 * MB],
        "default_fragment_size_bytes": 64 * KB,
    },
    "encryption": {
        "candidate_modes": [
            "SM4-CTR",
            "SM4-CBC",
            "SM4-CBC-HMAC-SM3",
            "SM4-GCM",
            "TLS13-SM4-GCM-SM3",
        ],
        "default_mode": "SM4-GCM",
    },
    "experiment": {
        "default_file_size_bytes": 100 * MB,
        "random_seed": 42,
    },
    "simulation": {
        "monte_carlo_repeats": 200,
        "confidence_level": 0.95,
        "effective_pipeline_depth": 20,
        "max_retries": None,
        "route_b_model_version": "2.0",
    },
}
