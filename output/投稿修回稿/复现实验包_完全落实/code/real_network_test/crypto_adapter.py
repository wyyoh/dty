"""Strict per-fragment SM4 constructions used by Route-B validation.

No AES or stream-cipher fallback is permitted.  If ``gmssl`` is unavailable,
the validation fails explicitly so that a surrogate implementation can never be
mistaken for SM4 evidence.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from typing import Any

from .protocol import b64_to_bytes, bytes_to_b64


DEFAULT_KEY = b"ACFE-route-b-key-material"
BLOCK_SIZE = 16


def _load_sm4():
    try:
        from gmssl import func, sm4
    except Exception as exc:  # pragma: no cover - environment gate
        raise RuntimeError(
            "Route-B SM4 validation requires gmssl; AES fallback is disabled."
        ) from exc
    return func, sm4


def _derive_key(key: bytes, label: bytes) -> bytes:
    return hashlib.sha256(label + b"\x00" + key).digest()[:16]


def _sm4_block_encrypt(key: bytes, block: bytes) -> bytes:
    if len(block) != 16:
        raise ValueError("SM4 block must be exactly 16 bytes.")
    func, sm4 = _load_sm4()
    cryptor = sm4.CryptSM4()
    cryptor.set_key(key, sm4.SM4_ENCRYPT)
    return func.list_to_bytes(cryptor.one_round(cryptor.sk, func.bytes_to_list(block)))


def _xor(left: bytes, right: bytes) -> bytes:
    return bytes(a ^ b for a, b in zip(left, right))


def _inc32(counter: bytes) -> bytes:
    prefix = counter[:12]
    value = (int.from_bytes(counter[12:], "big") + 1) & 0xFFFFFFFF
    return prefix + value.to_bytes(4, "big")


def _gf_mul(x: int, y: int) -> int:
    z = 0
    v = y
    reduction = 0xE1000000000000000000000000000000
    for bit_index in range(128):
        if (x >> (127 - bit_index)) & 1:
            z ^= v
        v = (v >> 1) ^ reduction if v & 1 else v >> 1
    return z


def _blocks(data: bytes):
    for offset in range(0, len(data), 16):
        block = data[offset : offset + 16]
        yield block + b"\x00" * (16 - len(block))


def _ghash(hash_subkey: bytes, aad: bytes, ciphertext: bytes) -> bytes:
    y = 0
    h = int.from_bytes(hash_subkey, "big")
    for block in _blocks(aad):
        y = _gf_mul(y ^ int.from_bytes(block, "big"), h)
    for block in _blocks(ciphertext):
        y = _gf_mul(y ^ int.from_bytes(block, "big"), h)
    lengths = (len(aad) * 8).to_bytes(8, "big") + (len(ciphertext) * 8).to_bytes(8, "big")
    y = _gf_mul(y ^ int.from_bytes(lengths, "big"), h)
    return y.to_bytes(16, "big")


def _sm4_gcm_encrypt(key: bytes, nonce: bytes, plaintext: bytes, aad: bytes) -> tuple[bytes, bytes]:
    if len(nonce) != 12:
        raise ValueError("SM4-GCM nonce must be 12 bytes.")
    h = _sm4_block_encrypt(key, b"\x00" * 16)
    j0 = nonce + b"\x00\x00\x00\x01"
    counter = j0
    output = bytearray()
    for offset in range(0, len(plaintext), 16):
        counter = _inc32(counter)
        chunk = plaintext[offset : offset + 16]
        output.extend(_xor(chunk, _sm4_block_encrypt(key, counter)[: len(chunk)]))
    ciphertext = bytes(output)
    tag = _xor(_sm4_block_encrypt(key, j0), _ghash(h, aad, ciphertext))
    return ciphertext, tag


def _sm4_gcm_decrypt(key: bytes, nonce: bytes, ciphertext: bytes, aad: bytes, tag: bytes) -> bytes:
    h = _sm4_block_encrypt(key, b"\x00" * 16)
    j0 = nonce + b"\x00\x00\x00\x01"
    expected = _xor(_sm4_block_encrypt(key, j0), _ghash(h, aad, ciphertext))
    if not hmac.compare_digest(expected, tag):
        raise ValueError("SM4-GCM authentication tag mismatch.")
    counter = j0
    output = bytearray()
    for offset in range(0, len(ciphertext), 16):
        counter = _inc32(counter)
        chunk = ciphertext[offset : offset + 16]
        output.extend(_xor(chunk, _sm4_block_encrypt(key, counter)[: len(chunk)]))
    return bytes(output)


def _sm4_ctr(key: bytes, nonce: bytes, data: bytes) -> bytes:
    if len(nonce) != 16:
        raise ValueError("SM4-CTR counter must be 16 bytes.")
    counter = nonce
    output = bytearray()
    for offset in range(0, len(data), 16):
        chunk = data[offset : offset + 16]
        output.extend(_xor(chunk, _sm4_block_encrypt(key, counter)[: len(chunk)]))
        counter = (int.from_bytes(counter, "big") + 1).to_bytes(16, "big")
    return bytes(output)


def _sm4_cbc_encrypt(key: bytes, iv: bytes, plaintext: bytes) -> bytes:
    _, sm4 = _load_sm4()
    cryptor = sm4.CryptSM4()
    cryptor.set_key(key, sm4.SM4_ENCRYPT)
    return cryptor.crypt_cbc(iv, plaintext)


def _sm4_cbc_decrypt(key: bytes, iv: bytes, ciphertext: bytes) -> bytes:
    _, sm4 = _load_sm4()
    cryptor = sm4.CryptSM4()
    cryptor.set_key(key, sm4.SM4_DECRYPT)
    return cryptor.crypt_cbc(iv, ciphertext)


def encrypt_fragment(
    mode_name: str,
    plaintext: bytes,
    key: bytes = DEFAULT_KEY,
    *,
    aad: bytes = b"",
    nonce: bytes | None = None,
) -> dict[str, Any]:
    """Encrypt one fragment with a strict SM4 construction."""

    enc_key = _derive_key(key, b"enc")
    mac_key = hashlib.sha256(b"mac\x00" + key).digest()
    if mode_name == "SM4-CTR":
        nonce = nonce or os.urandom(16)
        ciphertext = _sm4_ctr(enc_key, nonce, plaintext)
        tag = b""
    elif mode_name in {"SM4-CBC", "SM4-CBC-HMAC-SM3"}:
        nonce = nonce or os.urandom(16)
        ciphertext = _sm4_cbc_encrypt(enc_key, nonce, plaintext)
        tag = (
            hmac.new(mac_key, aad + nonce + ciphertext, "sm3").digest()
            if mode_name == "SM4-CBC-HMAC-SM3" else b""
        )
    elif mode_name in {"SM4-GCM", "TLS13-SM4-GCM-SM3"}:
        nonce = nonce or os.urandom(12)
        ciphertext, tag = _sm4_gcm_encrypt(enc_key, nonce, plaintext, aad)
    else:
        raise ValueError(f"Unsupported Route-B SM4 mode: {mode_name}")
    return {
        "backend": "gmssl-route-b",
        "mode_name": mode_name,
        "nonce": bytes_to_b64(nonce),
        "ciphertext": bytes_to_b64(ciphertext),
        "tag": bytes_to_b64(tag),
        "aad": bytes_to_b64(aad),
    }


def decrypt_fragment(payload: dict[str, Any], key: bytes = DEFAULT_KEY) -> bytes:
    """Authenticate/decrypt a Route-B fragment."""

    if payload.get("backend") != "gmssl-route-b":
        raise ValueError("Non-SM4 fallback payload rejected by Route-B validation.")
    mode_name = payload["mode_name"]
    nonce = b64_to_bytes(payload["nonce"])
    ciphertext = b64_to_bytes(payload["ciphertext"])
    tag = b64_to_bytes(payload.get("tag", ""))
    aad = b64_to_bytes(payload.get("aad", ""))
    enc_key = _derive_key(key, b"enc")
    mac_key = hashlib.sha256(b"mac\x00" + key).digest()
    if mode_name == "SM4-CTR":
        return _sm4_ctr(enc_key, nonce, ciphertext)
    if mode_name == "SM4-CBC":
        return _sm4_cbc_decrypt(enc_key, nonce, ciphertext)
    if mode_name == "SM4-CBC-HMAC-SM3":
        expected = hmac.new(mac_key, aad + nonce + ciphertext, "sm3").digest()
        if not hmac.compare_digest(expected, tag):
            raise ValueError("SM4-CBC-HMAC-SM3 tag mismatch.")
        return _sm4_cbc_decrypt(enc_key, nonce, ciphertext)
    if mode_name in {"SM4-GCM", "TLS13-SM4-GCM-SM3"}:
        return _sm4_gcm_decrypt(enc_key, nonce, ciphertext, aad, tag)
    raise ValueError(f"Unsupported Route-B SM4 mode: {mode_name}")
