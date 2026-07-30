"""Print a complete delay breakdown for a representative transmission case."""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.compression import CompressionModel
from src.encryption import EncryptionModel
from src.environment import NetworkEnvironment
from src.fragmentation import KB, MB, FragmentationModel
from src.transmission import TransmissionModel


def main() -> None:
    """Run the 100 MB, 10 MB/s, 50 ms RTT, 2% loss demonstration case."""

    original_size_bytes = 100 * MB
    environment = NetworkEnvironment(
        bandwidth_MBps=10.0,
        rtt_ms=50.0,
        loss_rate=0.02,
    )

    compression_result = CompressionModel().estimate(
        original_size_bytes=original_size_bytes,
        level=2,
    )
    fragmentation_result = FragmentationModel().estimate(
        payload_size_bytes=compression_result.compressed_size_bytes,
        fragment_size_bytes=64 * KB,
    )
    encryption_result = EncryptionModel().estimate(
        payload_size_bytes=fragmentation_result.total_transmitted_size_bytes,
        mode_name="SM4-CBC",
        required_security_level=2,
    )
    transmission_result = TransmissionModel().estimate(
        original_file_size_bytes=original_size_bytes,
        fragmentation_result=fragmentation_result,
        environment=environment,
        compression_time_seconds=compression_result.compression_time_seconds,
        encryption_time_seconds=encryption_result.encryption_time_seconds,
    )

    print("Transmission delay breakdown")
    print(f"Original size: {original_size_bytes / MB:.2f} MB")
    print(f"Compressed size: {compression_result.compressed_size_bytes / MB:.2f} MB")
    print(f"Compression level: {compression_result.level}")
    print(f"Fragment size: {fragmentation_result.fragment_size_bytes / KB:.0f} KB")
    print(f"Fragment count: {fragmentation_result.fragment_count}")
    print(f"Encryption mode: {encryption_result.mode_name}")
    print(f"Security compliance: {encryption_result.security_compliance}")
    print(f"Bandwidth: {environment.bandwidth_MBps:.2f} MB/s")
    print(f"RTT: {environment.rtt_ms:.2f} ms")
    print(f"Loss rate: {environment.loss_rate:.2%}")
    print("")
    for key, value in transmission_result.detail_breakdown.items():
        print(f"{key}: {value:.6f} s")
    print(f"Throughput: {transmission_result.throughput_mbps:.6f} Mbps")
    print(f"Retransmission overhead: {transmission_result.retransmission_overhead_seconds:.6f} s")
    print(f"Expected retransmitted bytes: {transmission_result.retransmission_overhead_bytes:.2f}")


if __name__ == "__main__":
    main()
