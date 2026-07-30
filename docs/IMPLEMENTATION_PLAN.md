# SACF-RL implementation plan

## Goal and non-negotiable rules

The deliverable is a runnable, reproducible system that transfers bytes, records protocol telemetry, selects only legal configurations, trains and evaluates policies, and emits raw evidence. Security capability is a hard feasibility constraint. Policy actions never modify TCP or QUIC congestion control, pacing, or negotiated transport cipher suites.

No result enters a paper table without a raw event trail, effective configuration, seed, action-schema hash, runtime metadata, and end-to-end SHA-256 verification. MOCK_AEAD is limited to tests and simulation.

## Ordered stages and acceptance gates

1. **A — repository and environment:** package metadata, capability doctor, deterministic data generator, six design documents, test baseline.
2. **B — data plane:** independent superblocks, zstd compression, six logical fragment sizes, canonical protocol objects, key/nonce management, authenticated encryption, loopback transfer, integrity tests.
3. **C — control plane:** telemetry schema, state history, stable action codec, twelve-condition SafetyShield, baselines, RiskGuard, shadow decisions.
4. **D — simulation and learning:** dynamic network timeline, Gymnasium environment, teacher trajectories, behavioral cloning, MaskablePPO train/save/load/evaluate.
5. **E — real protocols:** TCP/TLS and aioquic adapters, read-only telemetry, safe Linux netem adapter, platform skips.
6. **F — online shadow learning:** bounded trajectory store, candidate registry, asynchronous learner, evaluation gate, manual promotion, automatic rollback.
7. **G — experiments and reporting:** baseline matrix, per-transfer/per-block CSV, JSON events, summaries, model metadata, reproducible Markdown report.

Each stage is complete only after its tests and smoke command pass and `docs/PROGRESS.md` records evidence. Existing ACFE analytical code remains a teacher/baseline and is not presented as a protocol-real measurement.

## Compatibility and source audit

The workspace contains the legacy analytical ACFE model under `src/` and protocol experiments under `experiments/real_protocol/`. They are retained. The exact optional path `docs/original_paper.docx` is absent; `formatted_output/sources/paper_original.docx` appears to be an alternate copy and is not silently substituted as ground truth.

