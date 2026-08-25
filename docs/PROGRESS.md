# SACF-RL progress

## Stage A — complete

- Legacy baseline: 36/36 `unittest` cases passed on 2026-07-29 before new implementation.
- Python environment: 3.12.1 in `.venv_route_b`.
- Installed runtime: zstandard 0.25.0, PyYAML 6.0.3, psutil 7.2.2, Gymnasium 1.3.0, Torch 2.13.0, Stable-Baselines3/sb3-contrib 2.9.0, aioquic 1.3.0, pytest 8.4.2.
- Added package metadata, conservative capability detection, validated YAML configuration, deterministic data generation, hashing, redacted JSON logging, and architecture/protocol/experiment/security documents.
- Exact optional manuscript `docs/original_paper.docx` was not present; no content was inferred from a similarly named file.

- Editable installation succeeded with all declared extras.
- `python -m pytest -q`: 42 passed (36 legacy + 6 SACF-RL) on 2026-07-29.
- `python -m sacf_rl doctor`: status `ok`; Windows correctly reports TCP_INFO/netem unavailable, SM4-CBC-HMAC-SM3 available, and vetted SM4-GCM unavailable.
- Deterministic 1 MiB smoke input: SHA-256 `03acef8a7fe2ed73bd371f44841bea839058dc5530f5b5ad536633d928dd92cb`.

## Stage B — complete

- Added independent 1/2/4/8 MiB superblocks, logical zstd levels 0..3, all six fragment sizes, strict reassembly, and exact SHA-256 validation.
- Added canonical `FileManifest`, `SuperBlockHeader`, `FragmentHeader`, `ConfigUpdate`, `ConfigAck`, `TransferResult`, and length-prefixed protected frames.
- Added purpose-separated KDF, monotonic nonce high-water state, identical-ciphertext retransmission reuse, rollback/reuse tests, and no secret logging.
- Added SM4-CTR, SM4-CBC, SM4-CBC-HMAC-SM3 Encrypt-then-MAC, named AES-256-GCM, and test-only MOCK_AEAD. Vetted SM4-GCM remains masked.
- `python -m pytest -q`: 82 passed on 2026-07-29.
- 10 MiB AES-256-GCM smoke transfer completed with matching SHA-256 `4f26503c9dd388285e4979295655bdb5473fb51515315ae3573d835ce93742fc`.
- 1 MiB incompressible SM4-CBC-HMAC-SM3 smoke transfer completed with matching SHA-256 `e10a1b6ff8677357b8a886e51a15b59bcfcd115ac1dff5764d3d239f0ea540dc`; measured local encode/decode total was about 10.1 s on this Windows Python backend.

## Stage C — complete

- Added one read-only `TelemetrySnapshot` schema for simulation, loopback, TCP, and QUIC; unavailable fields remain `None`.
- Added K=8 float32 state history, explicit missing masks, clipping/log transforms, fitted normalization, schema/stats hashes, and save/load validation.
- Added 168 stable action IDs over 4 compression levels, 6 fragment sizes, and 7 application profiles. Transport security is absent from the action schema; unavailable profiles retain masked IDs.
- Added twelve-condition `SafetyShield`, hard-safe cooldown fallback, and abort when no safe fallback exists.
- Added FCST, YAML TTT, finite-space ACFE teacher, BDP heuristic, and conservative fallback under one legal-mask interface.
- Added RiskGuard triggers and baseline/shadow/guarded-RL/test-only-RL modes.
- `python -m pytest -q`: 100 passed on 2026-07-29.

## Stage D — complete

- Added seven validated dynamic network timelines with capacity integration across segment transitions.
- Added deterministic physical surrogate and actual byte-processing loopback step backends; every environment step is one superblock.
- Added configurable logged reward components while security remains a hard mask.
- Added teacher JSONL schema with full masks and legal-action cost vectors, masked BC, and optional shape-compatible BC-to-PPO actor initialization.
- Added MaskablePPO collection/evaluation masks, 256/128 MLP, fixed seeds, checkpoints, JSON training events, package/config/schema metadata, and strict load validation.
- `python -m pytest -q`: 107 passed on 2026-07-29.
- Stage-D smoke: 30 teacher records, BC validation accuracy/legal rate 1.0/1.0, 64 PPO steps, then three held-out `bandwidth_drop` evaluations with zero illegal actions and zero security violations.

## Stage E — complete

- Added bounded SACF message framing over actual TCP/TLS and QUIC streams, including Manifest, ConfigUpdate/Ack, headers, fragments, and final result.
- Added short-lived localhost certificates via `cryptography`; transport ciphers are negotiated by TLS/aioquic and remain outside the action space.
- Added read-only Linux TCP_INFO and aioquic recovery hooks; unsupported fields remain `None`. QUIC qlog is retained as raw evidence.
- Added dry-run/apply Linux netem namespace/veth lifecycle with root/tool checks, list-form subprocess calls, owned cleanup, and shell-metacharacter rejection.
- `python -m pytest -q`: 112 passed on 2026-07-29.
- Actual 1 MiB TLS 1.3 transfer: `TLS_AES_256_GCM_SHA384`, matching SHA-256, 0.0306 s application session on localhost.
- Actual 1 MiB QUIC v1/TLS 1.3 transfer: `AES_256_GCM_SHA384`, matching SHA-256, qlog written, 1.0663 s application session on localhost.
- These loopback numbers validate protocol execution and are not labelled weak-network performance results. Windows TCP_INFO is unavailable and was not imputed.

## Stage F — complete

- Added a thread-safe bounded store for V3 `(s,a,r,s',done,mask)` transitions, cancellation-aware waits, canonical reward validation, scenario evidence and JSONL import/export.
- Added a bounded asynchronous masked-discrete-CQL learner. Reward and TD targets use only the action that actually ran; Shadow proposals remain separate audit fields.
- Unsafe, invalid, hash-failed, authentication-failed, mixed-schema or mixed-normalization trajectories are refused for training.
- Added an atomic relative-path candidate registry, paired-evidence safety/completion/median/p95 gate, full candidate-directory integrity checks, explicit manual promotion, activation history, guarded rollback and statistics-hash validation.

## Stage G — complete

- Added strict smoke/full experiment YAML, eleven method adapters, dynamic surrogate episodes, actual TLS/QUIC baseline rows, deterministic content generation, and explicit unsupported-combination skips.
- Added raw JSON events, per-block/per-transfer/summary CSV, resolved config, environment/model metadata, report, qlog, restored files, and SHA-256 artifact manifest.
- Replaced the mojibake legacy README and removed the unsafe AES-as-SM4-fallback instruction.
- Added `docs/PAPER_INNOVATION_MAP.md` linking three defensible innovations to code and evidence while preserving simulation/localhost/netem boundaries.
- Final `pip check`: no broken requirements. Final compile check succeeded.
- Final `python -m pytest -q`: 119 passed on 2026-07-29.
- Stage-G smoke run `20260729T131748Z-4d641c38`: 22 transfer rows, 22 block rows, 0 skipped, 0 security violations, 0 illegal actions, 0 hash failures, and 0 authentication failures.
- Every file listed in the smoke-run manifest rehashed successfully with zero mismatches.

## Stage H — review remediation complete

- Unified application and transport security as explicit capability vectors and routed CLI, loopback, experiment, TLS and QUIC checks through one validator.
- Added verified handshake evidence, receiver-side pre-ACK validation and accepted-config-to-header binding.
- Upgraded the application protocol to version 2 with receiver-confirmed `BlockReceipt` messages.
- Added `PolicyRunner` to real TLS/QUIC transfers. Every next-block decision consumes the previous block's measured duration, receipt and protocol telemetry.
- Added complete real-transition export, masked CQL candidate training, context-matched baseline EWMA and a fitted, hash-bound diagonal Mahalanobis OOD detector.
- Randomized PPO training profiles, offsets, file sizes, content, host load and compute calibration; separated training/evaluation domains; froze fitted normalizers; grouped BC splits by profile/seed/episode.
- Replaced the linear loss surrogate with an MSS packet-recovery model using seeded Gilbert–Elliott bursts, cwnd/RTT recovery and RTO/PTO costs. Logical fragments no longer determine congestion windows or transport retransmission units.
- Added a privileged client/router/server Linux netem runner with bidirectional shaping, route/ping/qdisc validation, cross-process TLS/QUIC, per-block evidence and dry-run protection against false performance rows.
- Added secure-random production keys and explicit deterministic-test-key provenance.
- Base-install `doctor`, compile checks, TLS/QUIC closed-loop tests, Linux dry-run tests and the full suite passed on 2026-08-19.
- The final test count is reported by the current `python -m pytest -q` run instead of being copied into this document.

## Remaining research execution outside the MVP

- Run `experiment_full.yaml` with the prescribed repetitions before using its output in the paper.
- Execute the prepared Linux three-namespace netem matrix on a suitable privileged host; this Windows verification produced no Linux performance rows.
- Integrate a vetted SM4-GCM library backend if that profile is required. It remains masked today.
- Treat the 64-step policy and localhost timings as engineering smoke evidence. They are not formal performance claims.
