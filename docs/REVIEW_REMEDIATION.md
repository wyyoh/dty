# Static-review remediation map

This document maps the ten findings from the review of commit `a7e76ecde9a924e60026f5c6e55f3bb2a6dd9f6f` to the current implementation and its executable evidence.

| Finding | Implemented change | Primary evidence |
|---|---|---|
| P0-1 policy bypass | One `SecurityValidator` validates CLI, loopback, experiment, TLS/QUIC sender and receiver decisions. Receivers reject a `ConfigUpdate` before ACK and bind the accepted configuration to the block header. | `security/policy.py`, `control_plane/safety.py`, `data_plane/pipeline.py`, `experiments/protocol_session.py`, `tests/test_security_policy.py`, `tests/test_real_protocols.py` |
| P0-2 scalar security level | Schema v2 represents application and combined requirements as capability vectors. The default remains strict Level 3; simulation and loopback require a separate application-only test configuration and cannot claim transport capabilities. Verified live-handshake evidence supplies peer authentication and forward secrecy, while enum labels alone supply none. Schema-v1 levels have an explicit compatibility mapping. | `security/policy.py`, `common/config.py`, `configs/default.yaml`, `configs/loopback_application_only.yaml`, `tests/test_security_policy.py` |
| P0-3 imitation labelled online RL | V3 trajectories contain complete reward-bearing transitions and validate the canonical duration reward. The asynchronous learner trains masked discrete CQL and attributes reward only to `executed_action_id`. Unexecuted Shadow proposals are excluded from TD targets. Candidate artifacts bind the model, split, normalizer and OOD detector. Promotion uses registry-owned content-addressed joint evidence, recomputes metrics from paired raw rows, pins the built-in FCST baseline and enforces an independent evaluation group. | `online/buffer.py`, `online/learner.py`, `online/evidence.py`, `online/gate.py`, `online/registry.py`, `test_online_shadow.py`, `test_promotion_boundary.py` |
| P1-4 static real protocols | `PolicyRunner` runs after a verified handshake and decides at every receiver-confirmed superblock boundary. TLS/QUIC expose per-block transport telemetry. The full real matrix includes BC, OfflinePPO, OfflineQ, Shadow and Guarded as well as engineering baselines. | `control_plane/policy_runner.py`, `experiments/real_policy.py`, `protocol_session.py`, `remote_endpoint.py` |
| P1-5 weak fragmentation surrogate | The surrogate uses MSS-sized packet recovery, a seeded Gilbert–Elliott process, cwnd/RTT recovery and RTO/PTO costs. Fragment size affects application framing, padding, processing, pipeline fill/drain and memory. It does not set cwnd or TCP/QUIC retransmission units. Cross-segment conditions are time weighted. | `rl/protocol_model.py`, `rl/network.py`, `rl/backends.py`, `test_rl_transport_model.py` |
| P1-6 single PPO trajectory | Training samples profiles, offsets, sizes, content, load and compute calibration across multiple seeded environments. YAML gamma, GAE, network layers and environment count enter the trainer. Fitted statistics are frozen and model-bound; action distributions are exported. Training and evaluation profile sets are disjoint. | `rl/scenarios.py`, `rl/env.py`, `rl/training.py`, `configs/rl.yaml` |
| P1-7 BC episode leakage | BC uses a deterministic group split keyed by network profile, seed and episode and writes `split_manifest.json`. Model metadata binds split and normalization hashes. | `rl/behavior_cloning.py`, `test_teacher_bc.py` |
| P2-8 optional dependencies | CLI command handlers and `rl` exports use lazy imports. Missing packages are reported only when their feature is invoked; `doctor` runs with base dependencies. Optional package versions resolve to `null` when absent. | `common/optional_dependencies.py`, `cli.py`, `rl/__init__.py`, `test_optional_dependencies.py` |
| P2-9 invalid Guarded baseline/OOD | Baseline references are context-keyed EWMAs updated only after a baseline action actually executes. A fitted diagonal Mahalanobis detector is saved with training statistics, schema and statistics hashes; Guarded consumes its score and threshold. | `control_plane/risk.py`, `control_plane/policy_runner.py`, `rl/training.py`, `test_baselines_and_guard.py` |
| P2-10 predictable keys | Secure random keys are the manual-transfer default. Deterministic experiment keys are explicitly marked predictable, test-only and ineligible for a production security claim. | `data_plane/key_provider.py`, `cli.py`, `test_key_provider.py` |

## Real weak-network execution boundary

`experiment_full.yaml` requires `linux_netem`. The dedicated launcher creates client/router/server namespaces, shapes both router-facing interfaces, runs sender and receiver in separate processes and preserves qdisc validation, per-block evidence, transitions, qlog and manifest hashes. Running it without `--apply` creates a plan and no performance CSV. The current Windows verification covers dry-run planning and localhost protocol correctness; it does not constitute Linux weak-network performance evidence.

## Verification command

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m pytest -q
```

The command must exit successfully. Its own summary is the authoritative test count for the checked-out revision; this document intentionally does not duplicate a fixed total.
