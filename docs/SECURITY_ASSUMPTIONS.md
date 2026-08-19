# Security assumptions

## Trust and scope

The transport may provide TLS 1.3 or QUIC protection. Application crypto is an independent profile used when policy requires object-level protection. The controller selects application compression, logical fragmentation, and application crypto only. It cannot renegotiate transport ciphers or weaken an established secure channel.

Security requirements are represented as explicit capability vectors. `required_application` must be supplied by the application crypto profile itself; `required_combined` may additionally use observed transport capabilities. Confidentiality, data integrity, data authentication, peer authentication, forward secrecy, and minimum tag size are evaluated separately. A TLS/QUIC enum or manifest value is descriptive and never counts as handshake evidence.

The default project policy is strict Level 3. It requires authenticated application protection with a tag of at least 128 bits, plus verified peer identity and forward secrecy from the live transport. It cannot run over `TransportSecurityProfile.NONE`; schema-v1 Level 3 configurations expand to the same capability requirements.

Simulation and loopback use an explicit application-only test policy. The command-line example loads `sacf_rl/configs/loopback_application_only.yaml`, whose transport allowlist contains only `NONE`. Such a run validates local transformation, authentication and recovery. It is not a real transfer and supplies no evidence of peer authentication, forward secrecy or weak-network performance.

Per-file key material is supplied by the caller or generated with a cryptographic RNG. Purpose-separated encryption and authentication keys are derived from the file key, file ID, key epoch, and purpose. Keys, plaintext, full authentication tags, and sensitive absolute paths are excluded from logs.

Experiment matrices may select `deterministic_test_only` keys to make protocol-performance runs reproducible. Their provenance is written as predictable and ineligible for a production security claim. The ordinary transfer command uses `SecureRandomKeyProvider`; deterministic generation requires the explicit `--deterministic-test-key` flag.

## Profile policy

Bare SM4-CTR and SM4-CBC provide confidentiality only and are ineligible when authentication is required. SM4-CBC-HMAC-SM3 uses Encrypt-then-MAC, independent derived keys, constant-time tag comparison, and authentication before decryption. SM4-GCM remains unavailable until a vetted library backend is integrated; the legacy hand-written GHASH code is excluded. AES-256-GCM is exposed under its exact name through `cryptography` as a vetted real-AEAD portability profile and is never labelled SM4. MOCK_AEAD is marked test-only and excluded from real experiments.

Every CLI, loopback, TLS, and QUIC sender decision is checked by the same `SecurityValidator` before encoding. Protocol receivers independently validate each `ConfigUpdate`, reject unsafe updates before acknowledgement, and verify that the subsequent superblock header exactly matches the accepted configuration.

Local TLS and QUIC protocol tests generate an ephemeral localhost certificate and install that certificate as the client's explicit trust anchor. Hostname and certificate verification are mandatory. The recorded transport evidence comes from the completed full TLS 1.3 handshake; disabling verification cannot satisfy peer-authentication requirements. These ephemeral test credentials are not a production PKI.

Nonce derivation binds file ID, epoch, block, and fragment. Nonce state is monotonic and persistent for a transfer. A retransmission reuses identical ciphertext. Rollback, duplicate allocation for different plaintext, or silent counter wrap aborts the transfer.

The current threat model covers network observation, modification, duplication, reordering, and loss. It does not claim endpoint compromise resistance, side-channel resistance of third-party Python implementations, or long-term key storage protection.

The candidate registry directory and the process that produces an `EvaluationBundle` are local trusted authorities. Content-addressed evidence, cross-process locking, atomic replacement, and artifact revalidation detect accidental corruption and unauthorized changes made without control of that trust boundary. They do not attest that a malicious evaluator supplied truthful measurements, and they do not resist an administrator who can rewrite both the registry and its artifacts. Deployments requiring that stronger boundary must place the registry under restricted ACLs and add an external signature or append-only attestation service.
