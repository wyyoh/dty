"""Basic unit tests for compression, fragmentation, and encryption models."""

from __future__ import annotations

import unittest
import json
import tempfile
from pathlib import Path

from src.compression import BYTES_PER_MB as COMPRESSION_BYTES_PER_MB
from src.compression import CompressionModel
from src.encryption import BYTES_PER_MB as ENCRYPTION_BYTES_PER_MB
from src.encryption import EncryptionModel
from src.fragmentation import KB, FragmentationModel


class TestCompressionModel(unittest.TestCase):
    """Verify compression ratios and simulated processing costs."""

    def test_level_outputs(self) -> None:
        """Each configured compression level should return expected values."""

        model = CompressionModel()
        expected_profiles = {
            0: (1.00, 0.0000),
            1: (0.85, 0.0022),
            2: (0.65, 0.0080),
            3: (0.45, 0.0230),
        }

        for level, (expected_ratio, expected_cost) in expected_profiles.items():
            with self.subTest(level=level):
                result = model.estimate(COMPRESSION_BYTES_PER_MB, level)
                self.assertEqual(result.compressed_size_bytes, int(COMPRESSION_BYTES_PER_MB * expected_ratio))
                self.assertAlmostEqual(result.compression_ratio, expected_ratio)
                self.assertAlmostEqual(result.compression_time_seconds, expected_cost)
                self.assertAlmostEqual(result.compression_time, expected_cost)

    def test_invalid_level(self) -> None:
        """Unsupported compression levels should fail explicitly."""

        with self.assertRaises(ValueError):
            CompressionModel().estimate(COMPRESSION_BYTES_PER_MB, 9)

    def test_load_measured_corpus_profile(self) -> None:
        payload = {
            "profiles": {
                "office": {
                    "levels": {
                        str(level): {
                            "compression_ratio": ratio,
                            "compression_cost_per_MiB": cost,
                        }
                        for level, ratio, cost in (
                            (0, 1.0, 0.0),
                            (1, 0.88, 0.04),
                            (2, 0.89, 0.06),
                            (3, 0.89, 0.09),
                        )
                    }
                }
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profiles.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            model = CompressionModel.from_corpus_calibration(path, "office")
        result = model.estimate(COMPRESSION_BYTES_PER_MB, 1)
        self.assertAlmostEqual(result.compression_ratio, 0.88)
        self.assertAlmostEqual(result.compression_time_seconds, 0.04)


class TestFragmentationModel(unittest.TestCase):
    """Verify fragment counts and metadata overhead."""

    def test_fragmentation_output(self) -> None:
        """A 100 KB payload with 16 KB fragments should produce seven fragments."""

        model = FragmentationModel(metadata_cost_bytes=32)
        result = model.estimate(payload_size_bytes=100 * KB, fragment_size_bytes=16 * KB)

        self.assertEqual(result.fragment_count, 7)
        self.assertEqual(result.fragmentation_overhead_bytes, 224)
        self.assertEqual(result.fragmentation_overhead, 224)
        self.assertEqual(result.header_overhead_bytes, 224)
        self.assertEqual(result.total_transmitted_size_bytes, 100 * KB + 224)

    def test_invalid_fragment_size(self) -> None:
        """Unsupported fragment sizes should fail explicitly."""

        with self.assertRaises(ValueError):
            FragmentationModel().estimate(payload_size_bytes=100 * KB, fragment_size_bytes=8 * KB)


class TestEncryptionModel(unittest.TestCase):
    """Verify SM4-style encryption costs and security compliance."""

    def test_mode_outputs(self) -> None:
        """Each configured encryption mode should expose expected level and cost."""

        model = EncryptionModel()
        expected_profiles = {
            "SM4-CTR": (1, False, False),
            "SM4-CBC": (1, False, False),
            "SM4-CBC-HMAC-SM3": (2, True, True),
            "SM4-GCM": (2, True, True),
            "TLS13-SM4-GCM-SM3": (3, True, True),
        }

        for mode_name, (expected_level, authenticated, compliant) in expected_profiles.items():
            with self.subTest(mode_name=mode_name):
                result = model.estimate(
                    payload_size_bytes=ENCRYPTION_BYTES_PER_MB,
                    mode_name=mode_name,
                    required_security_level=2,
                )
                self.assertEqual(result.security_level, expected_level)
                self.assertGreater(result.encryption_time_seconds, 0)
                self.assertGreater(result.crypto_overhead_bytes, 0)
                self.assertEqual(result.authenticated, authenticated)
                self.assertEqual(result.security_compliance, compliant)

    def test_level_three_compliance(self) -> None:
        """Level 3 requirements should reject non-authenticated lower-level modes."""

        model = EncryptionModel()
        ctr_result = model.estimate(ENCRYPTION_BYTES_PER_MB, "SM4-CTR", required_security_level=3)
        gcm_result = model.estimate(ENCRYPTION_BYTES_PER_MB, "SM4-GCM", required_security_level=3)
        tls_result = model.estimate(
            ENCRYPTION_BYTES_PER_MB, "TLS13-SM4-GCM-SM3", required_security_level=3
        )

        self.assertFalse(ctr_result.security_compliance)
        self.assertFalse(gcm_result.security_compliance)
        self.assertTrue(tls_result.security_compliance)
        self.assertFalse(gcm_result.capabilities.peer_authentication)
        self.assertTrue(tls_result.capabilities.peer_authentication)

    def test_per_fragment_overhead_couples_fragmentation(self) -> None:
        model = EncryptionModel()
        one = model.estimate(
            ENCRYPTION_BYTES_PER_MB, "SM4-GCM", 2,
            fragment_count=1, fragment_size_bytes=ENCRYPTION_BYTES_PER_MB,
        )
        many = model.estimate(
            ENCRYPTION_BYTES_PER_MB, "SM4-GCM", 2,
            fragment_count=16, fragment_size_bytes=ENCRYPTION_BYTES_PER_MB // 16,
        )
        self.assertGreater(many.crypto_overhead_bytes, one.crypto_overhead_bytes)
        self.assertGreater(many.encryption_time_seconds, one.encryption_time_seconds)

    def test_invalid_mode(self) -> None:
        """Unsupported encryption modes should fail explicitly."""

        with self.assertRaises(ValueError):
            EncryptionModel().estimate(ENCRYPTION_BYTES_PER_MB, "SM4-UNKNOWN")


if __name__ == "__main__":
    unittest.main()
