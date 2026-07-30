"""Known-answer and tamper tests for Route-B SM4 fragment protection."""

from __future__ import annotations

import unittest

from real_network_test.crypto_adapter import (
    _sm4_gcm_decrypt,
    _sm4_gcm_encrypt,
    decrypt_fragment,
    encrypt_fragment,
)
from real_network_test.protocol import b64_to_bytes, bytes_to_b64


class TestSM4GCMKnownAnswer(unittest.TestCase):
    """Verify the implementation against the RFC 8998 SM4-GCM vector."""

    def test_rfc8998_vector(self) -> None:
        key = bytes.fromhex("0123456789ABCDEFFEDCBA9876543210")
        nonce = bytes.fromhex("00001234567800000000ABCD")
        plaintext = bytes.fromhex(
            "AAAAAAAAAAAAAAAABBBBBBBBBBBBBBBB"
            "CCCCCCCCCCCCCCCCDDDDDDDDDDDDDDDD"
            "EEEEEEEEEEEEEEEEFFFFFFFFFFFFFFFF"
            "EEEEEEEEEEEEEEEEAAAAAAAAAAAAAAAA"
        )
        aad = bytes.fromhex("FEEDFACEDEADBEEFFEEDFACEDEADBEEFABADDAD2")
        expected_ciphertext = bytes.fromhex(
            "17F399F08C67D5EE19D0DC9969C4BB7D"
            "5FD46FD3756489069157B282BB200735"
            "D82710CA5C22F0CCFA7CBF93D496AC15"
            "A56834CBCF98C397B4024A2691233B8D"
        )
        expected_tag = bytes.fromhex("83DE3541E4C2B58177E065A9BF7B62EC")

        ciphertext, tag = _sm4_gcm_encrypt(key, nonce, plaintext, aad)
        self.assertEqual(ciphertext, expected_ciphertext)
        self.assertEqual(tag, expected_tag)
        self.assertEqual(
            _sm4_gcm_decrypt(key, nonce, ciphertext, aad, tag),
            plaintext,
        )


class TestFragmentProtection(unittest.TestCase):
    """Verify strict SM4 round trips and authenticated tamper rejection."""

    def test_all_modes_round_trip(self) -> None:
        plaintext = b"route-b fragment payload" * 11
        aad = b"fragment-id=17"
        for mode in (
            "SM4-CTR",
            "SM4-CBC",
            "SM4-CBC-HMAC-SM3",
            "SM4-GCM",
            "TLS13-SM4-GCM-SM3",
        ):
            with self.subTest(mode=mode):
                payload = encrypt_fragment(mode, plaintext, aad=aad)
                self.assertEqual(payload["backend"], "gmssl-route-b")
                self.assertEqual(decrypt_fragment(payload), plaintext)

    def test_authenticated_modes_reject_ciphertext_tamper(self) -> None:
        for mode in ("SM4-CBC-HMAC-SM3", "SM4-GCM", "TLS13-SM4-GCM-SM3"):
            with self.subTest(mode=mode):
                payload = encrypt_fragment(mode, b"authenticated fragment", aad=b"seq=9")
                ciphertext = bytearray(b64_to_bytes(payload["ciphertext"]))
                ciphertext[0] ^= 0x01
                payload["ciphertext"] = bytes_to_b64(bytes(ciphertext))
                with self.assertRaises(ValueError):
                    decrypt_fragment(payload)

    def test_authenticated_modes_reject_aad_tamper(self) -> None:
        for mode in ("SM4-CBC-HMAC-SM3", "SM4-GCM", "TLS13-SM4-GCM-SM3"):
            with self.subTest(mode=mode):
                payload = encrypt_fragment(mode, b"authenticated fragment", aad=b"seq=9")
                payload["aad"] = bytes_to_b64(b"seq=10")
                with self.assertRaises(ValueError):
                    decrypt_fragment(payload)

    def test_non_sm4_backend_is_rejected(self) -> None:
        payload = encrypt_fragment("SM4-GCM", b"payload")
        payload["backend"] = "aes-fallback"
        with self.assertRaises(ValueError):
            decrypt_fragment(payload)


if __name__ == "__main__":
    unittest.main()
