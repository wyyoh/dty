# Experiment protocol

## Reproducibility unit

Every run records the resolved YAML, code/package versions, operating system, CPU, seed, network backend, network-profile timeline, action-schema hash, state-schema hash, transport/application security profiles, source digest, and destination digest. Raw events are append-only JSON Lines. Summary tables are derived from these events.

## Matrix

The full held-out surrogate matrix contains FCST, TTT, Sequential, ACFE teacher, BDP heuristic, behavior cloning, offline MaskablePPO, conservative OfflineQ, Shadow, Guarded RL, and Oracle. It uses 2, 8, and 12 MiB files, three content classes, and the disjoint burst-loss, recovery, and mixed-mobile evaluation profiles. Training profiles and file-size sets are defined separately in `rl.yaml`.

The staged real-protocol configs are `experiment_wsl_smoke.yaml`, `experiment_wsl_medium.yaml`, and `experiment_wsl_full.yaml`. Full contains 7 profiles × 2 transports × 10 deployable methods × 3 file sizes × 3 content classes × 8 repetitions: 10,080 physical transfers. A separate 1,008-row Oracle plan is analysis-only. The matrix runs through the dedicated Linux launcher in client/router/server namespaces. Both router interfaces are shaped so forward traffic and acknowledgements experience the configured profile. The sender and receiver are separate processes. Each run retains qdisc validation, exact monotonic block boundaries, segment-overlap weights, receiver-confirmed per-block rows, complete transitions and QUIC qlog where applicable.

`experiment_smoke.yaml` remains the localhost protocol-correctness configuration. The `experiment_wsl_*` configs require the privileged Linux launcher. A dry run emits only plans and provenance, never performance rows. Applied runs use immutable per-attempt records, retain failures, support filtered resume/retry, and reconstruct all aggregate CSV files from those records. See `WSL2_MATRIX_EXECUTION.md`.

## Metrics and validity

Primary metrics are completion time, goodput, p95 block latency, completion rate, and security violations. Secondary metrics include compression ratio, CPU time, retransmission/PTO signals where exposed, switching count, inference latency, fallback rate, authentication failures, and memory peak. A run is invalid if hashes differ, authentication/decompression fails, a security violation occurs, required raw files are missing, or a claimed real backend was simulated.

Training randomizes network profile, timeline offset, file size, content properties, host load and calibrated compute throughput. Evaluation uses disjoint profiles, file-size sets and seeds. BC and CQL split by `(network_profile, seed, episode)` group. Normalization statistics are fitted on the training domain, frozen and hash-bound to each model. Comparison seeds, source bytes and netem seeds are paired across methods for the same condition; method order is deterministically randomized then cyclically balanced across repetitions. Completion and capped-mean statistics retain failed tasks. Success-only distributions report median, Q1, Q3, nearest-rank p95, mean, sample standard deviation, and percentile-bootstrap median intervals.

An OfflineQ model may enter a deployment run only through an active registry record. Before promotion, an inactive candidate can enter a real run solely through an explicit, registry-owned held-out evaluation capability scoped to one TLS or QUIC transport in `linux_three_namespace_netem`. Promotion consumes one joint `EvaluationBundle` with at least 20 candidate/baseline raw transfer pairs. The builder validates raw run/attempt manifests and protocol evidence; the registry verifies exact sample/condition/group pairing, recomputes completion, median, nearest-rank p95 and all safety counts, rejects overlap with model-development groups, binds the candidate model and canonical split hashes, and compares only against the built-in pinned FCST artifact hash. The canonical bundle is copied to content-addressed registry-owned evidence storage. The registry rehashes the complete candidate directory before authorization, evaluation, promotion, rollback restoration and loading; direct CQL directory execution is not a public real-experiment path.

The full configuration uses deterministic test keys for reproducibility and labels them `predictable_test_key=true` and `security_claim_eligible=false`. Production-style manual transfers use a cryptographic random key unless the caller explicitly requests the test-only deterministic mode.
