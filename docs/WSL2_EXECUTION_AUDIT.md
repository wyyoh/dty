# WSL2 execution audit

## Scope and status

This audit was performed against baseline commit
`0d5da5e52b4b1955b41658812a443630b07f483c` on branch
`codex/reviewer-remediation`. It distinguishes implementation readiness from
measured performance. At the time of this audit, the repository had passed its
unit and integration tests and an isolated three-namespace seeded-netem
capability smoke, but no formal WSL2 performance matrix had been run. Dry-run
plans are planning evidence only.

The formal execution label is fixed to:

```text
platform_class: WSL2
network_execution: linux_netns_veth_tc_netem
measurement_class: controlled_emulation
result_class: wsl2_netns_netem_real_protocol
execution_scope: linux_three_namespace_netem
```

Localhost protocol tests, Windows runs, dry runs, and surrogate rollouts cannot
receive that label.

## Environment finding

The validated WSL2 environment is Ubuntu 24.04 on a Linux-native repository
under `/root/research/dty`. The stock WSL kernel and Ubuntu `tc` did not accept
the netem `seed` attribute, so they are unsuitable for a formal paired matrix.
The capability smoke used Microsoft's signed WSL 2.7.12 kernel package
(`6.18.33.2-microsoft-standard-WSL2`) and a project-local `tc` built from the
kernel.org iproute2 6.18.0 release. `scripts/build_iproute2_seeded_netem.sh`
verifies the source digest and produces the binary selected with
`SACF_TC_BINARY`. The runner performs a live isolated-veth seed probe and
fails closed if either user space or the kernel cannot install and report the
requested seed.

## Reused and strengthened implementation

The repository already contained the action codec, hard safety mask, baseline
policies, real TLS/QUIC framing, per-block receipts, policy runner, protocol
telemetry adapters, candidate registry, and a Linux netem launcher. The WSL2
work retained those components and closed the following experiment-level gaps:

- The data path is client namespace -> router namespace -> server namespace,
  using two veth pairs. Only the router's two project-owned egress interfaces
  receive qdiscs. The WSL root interface and Windows networking are untouched.
- Topology creation is transactional. Partial setup failures and normal,
  exceptional, or interrupted exits attempt cleanup and record the result.
- TSO, GSO, and GRO are disabled and verified on project veth devices. Address,
  link, route, namespace forwarding, offload, and cleanup evidence is retained.
- Every profile segment uses deterministic, direction-specific netem seeds.
  The exact command and both `tc -s qdisc` responses are retained and checked
  against the expected seeds.
- The profile called `burst_loss` is explicitly represented as a correlated
  high-loss time window. Its evidence records `gilbert_elliott=false`; it must
  not be described as a Gilbert-Elliott process.
- TLS and QUIC run in separate namespace processes. TLS evidence is bound to
  the live TLS 1.3 socket. QUIC is pinned to aioquic 1.3.0 and QUIC v1, with
  recovery telemetry and qlog evidence.
- Each sender waits for a receiver-validated `BlockReceipt` before observing
  transport state and choosing the next superblock action. Successful block
  receipts and transitions are atomically checkpointed during the transfer.
- Stable task keys bind commit, config, condition, content seed, method,
  transport, action/state/statistics schemas, and frozen model identity.
  Attempts are immutable and support filtered resume and failure retry without
  overwriting the first failure.

## Real-method semantics

The deployable real-protocol set is FCST, TTT, Sequential, ACFE, BDP, BC,
OfflinePPO, OfflineQ, Shadow, and Guarded.

- FCST, TTT, Sequential, ACFE, and BDP are deterministic baselines.
- BC executes its frozen imitation policy subject to the same hard mask.
- OfflinePPO executes its frozen MaskablePPO policy.
- OfflineQ executes the frozen, registry-authorized discrete CQL policy.
- Shadow records a learned proposal and inference overhead while executing the
  FCST baseline. Its completion time is not evidence of learned-policy gain.
- Guarded proposes from OfflineQ when a valid candidate is present, otherwise
  from OfflinePPO. The hard safety mask remains authoritative; the risk guard
  can fall back to FCST. A real transfer records proposed, baseline, executed,
  fallback, OOD, receipt, reward, and next-state fields per block.

Oracle is excluded from the real method dispatcher. The matrix writes a
separate analysis-only plan whose permitted meanings are a deterministic replay
oracle or a separately labelled calibrated-surrogate upper bound. No real
online controller can inspect future outcomes.

## Frozen matrix sizes

| Stage | Real protocol transfers | Analysis-only Oracle rows | Meaning |
|---|---:|---:|---|
| smoke | 140 | 14 | 7 profiles x 2 transports x 10 methods x 1 size/content/repetition |
| medium | 1,260 | 126 | 7 x 2 x 10 x 1 size x 3 contents x 3 repetitions |
| full | 10,080 | 1,008 | 7 x 2 x 10 x 3 sizes x 3 contents x 8 repetitions |

The three configurations are `experiment_wsl_smoke.yaml`,
`experiment_wsl_medium.yaml`, and `experiment_wsl_full.yaml`. The planner uses
a scenario-outer, seeded, balanced method order. A dry run of each configuration
must report the counts above and must not create `per_transfer.csv`,
`per_block.csv`, `summary.csv`, or `action_timeline.csv`.

## Evidence produced by an applied run

An applied run retains `namespace_topology.json`, initial validation, exact
netem commands, per-segment qdisc/seed attestations, cleanup evidence,
environment and Git bindings, resolved config, model bindings, an immutable
attempt journal, failures and skips, per-transfer and per-block tables, action
timelines, statistics, paper-table scaffolding, and a content manifest.
Destination payloads are removed only after source/destination SHA-256 equality
is recorded. Failed, timed-out, authentication-failed, and integrity-failed
attempts remain part of the evidence and completion-rate denominator.

## Remaining operational gates

Implementation readiness does not satisfy the measurement gates. Formal data
may be cited only after all seven profiles are exercised in WSL2, frozen BC/PPO
models are retrained for the current schema, a CQL candidate is evaluated on
authorized held-out real TLS and QUIC pairs and manually promoted, TLS/QUIC and
100 MiB Guarded block-level smokes pass, and smoke, medium, then full matrices
complete under one clean frozen commit. Native-Linux replication remains a
separate follow-up and cannot be inferred from WSL2 output.
