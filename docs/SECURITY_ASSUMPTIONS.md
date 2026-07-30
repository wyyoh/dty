# Security assumptions

## Trust and scope

The transport may provide TLS 1.3 or QUIC protection. Application crypto is an independent profile used when policy requires object-level protection. The controller selects application compression, logical fragmentation, and application crypto only. It cannot renegotiate transport ciphers or weaken an established secure channel.

Per-file key material is supplied by the caller or generated with a cryptographic RNG. Purpose-separated encryption and authentication keys are derived from the file key, file ID, key epoch, and purpose. Keys, plaintext, full authentication tags, and sensitive absolute paths are excluded from logs.

## Profile policy

Bare SM4-CTR and SM4-CBC provide confidentiality only and are ineligible when authentication is required. SM4-CBC-HMAC-SM3 uses Encrypt-then-MAC, independent derived keys, constant-time tag comparison, and authentication before decryption. SM4-GCM remains unavailable until a vetted library backend is integrated; the legacy hand-written GHASH code is excluded. AES-256-GCM is exposed under its exact name through `cryptography` as a vetted real-AEAD portability profile and is never labelled SM4. MOCK_AEAD is marked test-only and excluded from real experiments.

Nonce derivation binds file ID, epoch, block, and fragment. Nonce state is monotonic and persistent for a transfer. A retransmission reuses identical ciphertext. Rollback, duplicate allocation for different plaintext, or silent counter wrap aborts the transfer.

The current threat model covers network observation, modification, duplication, reordering, and loss. It does not claim endpoint compromise resistance, side-channel resistance of third-party Python implementations, or long-term key storage protection.
