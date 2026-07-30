"""Generate deterministic test files for localhost real-network validation."""

from __future__ import annotations

import argparse
import random
from pathlib import Path


KB = 1024
MB = 1024 * KB
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "data" / "real_network_test"


def generate_test_file(path: Path, size_bytes: int, seed: int = 42) -> None:
    """Generate a deterministic partially compressible binary file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed + size_bytes)
    pattern = (
        b"ACFE weak-network secure transmission validation block. "
        b"Compression-fragmentation-encryption cooperative optimization.\n"
    )
    chunk_size = 1024 * 1024
    written = 0
    with path.open("wb") as file_obj:
        while written < size_bytes:
            remaining = min(chunk_size, size_bytes - written)
            patterned_size = int(remaining * 0.7)
            random_size = remaining - patterned_size
            patterned = (pattern * (patterned_size // len(pattern) + 1))[:patterned_size]
            random_bytes = bytes(rng.getrandbits(8) for _ in range(random_size))
            file_obj.write(patterned + random_bytes)
            written += remaining


def generate_all(output_dir: Path = DEFAULT_OUTPUT_DIR) -> list[Path]:
    """Generate 1 MB, 10 MB, and 100 MB test files."""

    specs = [
        ("test_1MB.bin", 1 * MB),
        ("test_10MB.bin", 10 * MB),
        ("test_100MB.bin", 100 * MB),
    ]
    generated_paths: list[Path] = []
    for file_name, size_bytes in specs:
        output_path = output_dir / file_name
        if not output_path.exists() or output_path.stat().st_size != size_bytes:
            generate_test_file(output_path, size_bytes)
        generated_paths.append(output_path)
    return generated_paths


def main() -> None:
    """CLI entrypoint for test-file generation."""

    parser = argparse.ArgumentParser(description="Generate deterministic ACFE test files.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    for path in generate_all(args.output_dir):
        print(path)


if __name__ == "__main__":
    main()
