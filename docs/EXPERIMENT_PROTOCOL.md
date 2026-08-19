# Experiment protocol

## Reproducibility unit

Every run records the resolved YAML, code/package versions, operating system, CPU, seed, network backend, network-profile timeline, action-schema hash, state-schema hash, transport/application security profiles, source digest, and destination digest. Raw events are append-only JSON Lines. Summary tables are derived from these events.

## Matrix

The full held-out surrogate matrix contains FCST, TTT, Sequential, ACFE teacher, BDP heuristic, behavior cloning, offline MaskablePPO, conservative OfflineQ, Shadow, Guarded RL, and Oracle. It uses 2, 8, and 12 MiB files, three content classes, and the disjoint burst-loss, recovery, and mixed-mobile evaluation profiles. Training profiles and file-size sets are defined separately in `rl.yaml`.

The full real-protocol matrix contains FCST, TTT, Sequential, ACFE, BDP, BC, OfflinePPO, OfflineQ, Shadow, and Guarded over TLS and QUIC. It runs through the dedicated Linux launcher in client/router/server namespaces. Both router interfaces are shaped so forward traffic and acknowledgements experience the configured profile. The sender and receiver are separate processes. Each run retains qdisc validation, exact monotonic block boundaries, segment-overlap weights, receiver-confirmed per-block rows, complete transitions and QUIC qlog where applicable.

`experiment_smoke.yaml` uses `localhost_validation` for protocol correctness. `experiment_full.yaml` uses `linux_netem`; the ordinary experiment runner skips its real rows and points to the privileged launcher. A dry run emits only the topology plan and resolved configuration.

## Metrics and validity

Primary metrics are completion time, goodput, p95 block latency, completion rate, and security violations. Secondary metrics include compression ratio, CPU time, retransmission/PTO signals where exposed, switching count, inference latency, fallback rate, authentication failures, and memory peak. A run is invalid if hashes differ, authentication/decompression fails, a security violation occurs, required raw files are missing, or a claimed real backend was simulated.

Training randomizes network profile, timeline offset, file size, content properties, host load and calibrated compute throughput. Evaluation uses disjoint profiles, file-size sets and seeds. BC and CQL split by `(network_profile, seed, episode)` group. Normalization statistics are fitted on the training domain, frozen and hash-bound to each model. Comparison seeds, source bytes and netem seeds are paired across methods for the same condition. Median and p95 are computed from raw repetitions; confidence intervals are reported only when the repetitions actually exist.

An OfflineQ candidate may enter a real run only through an active registry record. Promotion consumes one joint `EvaluationBundle` with at least 20 candidate/baseline raw transfer pairs. The registry verifies exact sample/condition/group pairing, recomputes completion, median, nearest-rank p95 and all safety counts, rejects overlap with model-development groups, binds the candidate model and canonical split hashes, and compares only against the built-in pinned FCST artifact hash. The canonical bundle is copied to content-addressed registry-owned evidence storage. The registry rehashes the complete candidate directory before evaluation, promotion, rollback restoration and loading; direct CQL directory execution is not a public real-experiment path.

The full configuration uses deterministic test keys for reproducibility and labels them `predictable_test_key=true` and `security_claim_eligible=false`. Production-style manual transfers use a cryptographic random key unless the caller explicitly requests the test-only deterministic mode.
