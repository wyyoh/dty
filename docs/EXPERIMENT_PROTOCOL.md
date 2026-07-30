# Experiment protocol

## Reproducibility unit

Every run records the resolved YAML, code/package versions, operating system, CPU, seed, network backend, network-profile timeline, action-schema hash, state-schema hash, transport/application security profiles, source digest, and destination digest. Raw events are append-only JSON Lines. Summary tables are derived from these events.

## Matrix

Methods: FCST, TTT, Sequential, ACFE teacher, BDP heuristic, behavioral cloning, offline MaskablePPO, Shadow, Guarded RL, and Oracle. File sizes: 1, 10, and 100 MiB. Content classes include compressible text-like, mixed, and incompressible deterministic data. Network profiles include stable good/weak, bandwidth drop, RTT spike, burst loss, recovery, and mixed mobile. Backends distinguish surrogate, loopback, TCP/TLS, and QUIC.

## Metrics and validity

Primary metrics are completion time, goodput, p95 block latency, completion rate, and security violations. Secondary metrics include compression ratio, CPU time, retransmission/PTO signals where exposed, switching count, inference latency, fallback rate, authentication failures, and memory peak. A run is invalid if hashes differ, authentication/decompression fails, a security violation occurs, required raw files are missing, or a claimed real backend was simulated.

Independent evaluation seeds and timelines are held out from training. Median and p95 are computed from raw repetitions; confidence intervals are reported only when the repetitions actually exist.

