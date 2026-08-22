# WSL2 controlled-emulation execution audit

## Audit scope and result classes

This audit separates implementation capability, completed capability checks,
surrogate validation, and real-protocol performance measurement. The latest
commit-bound WSL capability and protocol evidence was produced at
`1a6e09bab834d61a709841af243335357a9a6694`. Telemetry contract v3 is a later
schema migration and requires a new clean commit plus new BC/PPO/CQL/OOD
artifacts before formal measurement. Every formal run records its own Git
commit; the run manifest is authoritative when this document and an artifact
refer to different revisions.

Only an applied three-namespace run may use the following identity:

```text
platform_class: WSL2
execution_scope: linux_three_namespace_netem
network_execution: linux_netns_veth_tc_netem
measurement_class: controlled_emulation
result_class: wsl2_netns_netem_real_protocol
```

The label applies exclusively to protected-byte exchange between real TCP/TLS
or QUIC endpoints through a controlled WSL2 network emulator. Native-Linux,
physical-WAN, Internet, production deployment, Windows, localhost, dry-run,
RL-surrogate, profile-validation, and analysis-only Oracle measurements use
different result classes. The planner
sets the execution identity in
[`matrix_plan.py`](../sacf_rl/experiments/matrix_plan.py#L224-L245); the applied
runner derives the WSL2 result class in
[`linux_netem_runner.py`](../sacf_rl/experiments/linux_netem_runner.py#L1378-L1420).

## Verified WSL2 capability

The validated environment is Ubuntu 24.04.4 LTS on kernel
`6.18.33.2-microsoft-standard-WSL2`, with Python 3.12.3 and a Linux-native clone
at `/root/research/dty`. Formal netem work uses:

```text
SACF_TC_BINARY=/root/research/toolchains/iproute2-6.18.0/tc/tc
tc SHA-256=593b63c9d5acf162ffea57a7b1a77ec3cb08b611a0a32bc47b273f72401e6849
```

The original WSL kernel/user-space combination rejected the netem `seed`
attribute. The project uses a kernel with
`TCA_NETEM_PRNG_SEED` support and a project-local iproute2 6.18.0 `tc`.
[`build_iproute2_seeded_netem.sh`](../scripts/build_iproute2_seeded_netem.sh#L4-L42)
pins the source URL and source digest. The runtime performs a live seed probe,
records the selected binary version and digest, and stops if the parser,
kernel, or binary provenance is unsuitable
([`netem.py`](../sacf_rl/experiments/netem.py#L350-L462)).

All seven configured profiles were applied for their full durations at the
remediation baseline. The evidence root is:

```text
/root/research/dty/artifacts/netem_validation/c4e2946
```

| profile | configured segments | observed elapsed time | result |
|---|---:|---:|---|
| stable_good | 1 | 60.34 s | PASS |
| stable_weak | 1 | 60.40 s | PASS |
| bandwidth_drop | 3 | 50.40 s | PASS |
| rtt_spike | 3 | 45.38 s | PASS |
| burst_loss | 3 | 43.35 s | PASS |
| recovery | 2 | 40.41 s | PASS |
| mixed_mobile | 5 | 55.41 s | PASS |

The 18 segment records contain deterministic directional seeds, both router
egress qdisc attestations, active probes, and verified topology cleanup. The
root `summary.json` labels the run `capability_validation_only` and records
`performance_results_created=false`. These checks establish profile
applicability. They contain no file-transfer performance result. The validator
logic and its label are defined in
[`validate_wsl2_netem_profiles.py`](../scripts/validate_wsl2_netem_profiles.py#L109-L249)
and
[`validate_wsl2_netem_profiles.py`](../scripts/validate_wsl2_netem_profiles.py#L260-L316).

The active probe is connectivity evidence only. Nine of the 18 ping segments
reported 26 WSL clock-regression warnings, so their RTT values are excluded
from quantitative delay claims. In addition, `qdisc_after.txt` records the
post-cleanup namespace inventory, not a direct post-cleanup `tc qdisc` dump.
The no-residue conclusion is supported by the registered cleanup link probes
and a separate live namespace/veth/root-qdisc check. These limits do not alter
the seeded qdisc capability result.

For a new formal gate, `summary.json` is no longer sufficient. The validator
publishes an exclusive root `manifest.json` whose reusable verifier checks the
clean expected commit and live source/config/tool bindings, exact invocation,
resolved seven-profile/18-segment plan, child raw and canonical hashes,
semantic seed/qdisc/offload/ping/hold/cleanup evidence, and the exact regular
file and directory closure. Formal eligibility additionally fixes seed
`20260729`, probe count `20`, the documented profile order, and full-duration
holds measured from the post-apply monotonic timestamp. Subset runs remain
diagnostic and are explicitly ineligible. Any older evidence root that lacks
this root envelope must not be upgraded by inference; rerun it from the final
clean commit.

## Three-namespace data path

`LinuxNetemTopology` owns three network namespaces and two veth pairs:

```text
client namespace (10.241.1.2)
    -> router namespace (10.241.1.1 / 10.241.2.1)
    -> server namespace (10.241.2.2)
```

The router enables IPv4 forwarding. Netem is installed on `router->client`
and `router->server`, so data and acknowledgement directions receive the
configured impairment. Qdisc scope is limited to the two router-side project
veth devices; the WSL root interface and Windows host network remain outside
the topology. Setup commands are explicit in
[`netem.py`](../sacf_rl/experiments/netem.py#L264-L297), and directional qdisc
construction is explicit in
[`netem.py`](../sacf_rl/experiments/netem.py#L501-L536).

TSO, GSO, and GRO are disabled and read back on all four project veth devices
before measurement. Failure to verify an offload state aborts setup
([`netem.py`](../sacf_rl/experiments/netem.py#L299-L348)). Topology creation is
transactional. Setup failure, normal exit, exception, and interruption enter
owned-resource cleanup; remaining namespaces and root veth devices are probed
and recorded
([`netem.py`](../sacf_rl/experiments/netem.py#L675-L744)).

Every applied profile segment requires an explicit seed. A condition seed is
expanded into different client-to-server and server-to-client seeds. The
runner reads both qdiscs and requires each observed seed to match its planned
value
([`netem.py`](../sacf_rl/experiments/netem.py#L464-L474),
[`netem.py`](../sacf_rl/experiments/netem.py#L567-L664)). The `burst_loss`
profile is a timed correlated-random-loss window. Its recorded semantics are
`gilbert_elliott=false`, which excludes the Gilbert--Elliott packet-state
classification.

## Real TCP/TLS and QUIC decision loop

The namespace runner starts the receiver in the server namespace and the
sender/controller in the client namespace as separate processes. TLS uses a
TLS 1.3 socket. QUIC uses QUIC v1 with TLS 1.3 and writes qlog evidence. The
security validator binds the application session to the live channel before
the first block is accepted.

Both transports use the same receiver-confirmed superblock loop:

1. The controller builds a hard safety mask from the frozen application and
   transport policy, measured state, memory bound, cooldown, and current
   action.
2. The method proposes an action. Shadow or Guarded may replace that proposal
   with FCST according to their declared semantics.
3. The sender transmits `ConfigUpdate`, waits for `ConfigAck`, applies the
   chosen compression/fragmentation/application-crypto configuration, and
   transmits all protected frames.
4. The receiver authenticates, decodes, writes, flushes, and returns a
   `BlockReceipt` containing the plaintext length and block SHA-256.
5. The sender validates the receipt, samples TCP_INFO or QUIC recovery state,
   records the executed action and observed duration, and creates the next
   transition. The following superblock decision uses that updated state.

The synchronous TLS loop is implemented in
[`protocol_session.py`](../sacf_rl/experiments/protocol_session.py#L152-L249),
and the asynchronous QUIC loop is implemented in
[`protocol_session.py`](../sacf_rl/experiments/protocol_session.py#L384-L474).
`PolicyRunner` preserves proposed, FCST baseline, and executed action IDs and
binds reward to the executed action
([`policy_runner.py`](../sacf_rl/control_plane/policy_runner.py#L236-L323),
[`policy_runner.py`](../sacf_rl/control_plane/policy_runner.py#L325-L401)).

TCP_INFO exposes fields supported by the running Linux kernel, including
`bytes_retrans` at the Linux `tcp_info` offset used by this implementation.
aioquic 1.3 does not expose a stable retransmitted-byte counter; QUIC records
that field as `None` and retains available PTO/recovery values and qlog.
Unsupported telemetry stays unknown and is not converted to zero
([`telemetry_adapters.py`](../sacf_rl/experiments/telemetry_adapters.py#L65-L110),
[`telemetry_adapters.py`](../sacf_rl/experiments/telemetry_adapters.py#L112-L177)).

## Deployable method semantics

The real dispatcher accepts ten methods. Oracle is excluded from the real set
by configuration validation
([`experiment_config.py`](../sacf_rl/experiments/experiment_config.py#L13-L21)).

| method | real-protocol behavior |
|---|---|
| FCST | deterministic fixed safe configuration baseline |
| TTT | deterministic transmission-time baseline |
| Sequential | deterministic sequential-choice baseline |
| ACFE | deterministic model-based teacher/baseline |
| BDP | deterministic bandwidth-delay-product heuristic |
| BC | frozen masked behavior-cloning policy; the hard safety mask remains authoritative |
| OfflinePPO | frozen MaskablePPO policy with the runtime hard mask |
| OfflineQ | frozen registry-selected masked discrete CQL policy |
| Shadow | records a learned proposal and inference overhead, then executes FCST |
| Guarded | proposes with active CQL when available, otherwise frozen PPO; the risk guard may execute FCST |

Shadow completion time measures the FCST execution path plus controller
overhead; learned-policy speedup is outside that metric's interpretation.
Guarded requires a
schema-bound OOD detector and a context-matched FCST reference. Cold start,
illegal proposal, inference timeout, sustained degradation, RTT inflation,
OOD, or excessive switching can trigger FCST on the current real successful-
block path. The guard implementation also accepts timeout/PTO, CPU, queue and
processing-failure signals when a backend supplies them with the required
semantics. Telemetry v3 deliberately leaves those unavailable real-protocol
signals null; authentication or decode failures terminate the transfer. The
exact trigger implementation is defined in
[`risk.py`](../sacf_rl/control_plane/risk.py#L314-L416). Hard safety executes
before this risk decision and is independent of reward
([`safety.py`](../sacf_rl/control_plane/safety.py#L72-L181)).

## Oracle semantics

Oracle is a separate analysis artifact. `analysis_only_oracle_plan.json`
contains one planned Oracle row for each real-protocol condition, with no
physical-transfer task. The implemented surrogate Oracle:

- consumes the frozen matrix/analysis plans, experiment and profile configs,
  project config, calibration config, and hash-verified calibration evidence;
- refuses real attempt directories, real `per_transfer` or `per_block` rows,
  qlog, qdisc observations, and future network telemetry as inputs;
- enumerates every hard-mask-legal action at each surrogate superblock
  boundary using side-effect-free previews;
- selects minimum predicted one-step block duration, with action ID as the
  deterministic tie break, and commits only the selected branch;
- writes separate Oracle CSV, provenance, environment, report, and manifest
  files.

Its exact semantics are
`per_superblock_all_legal_action_preview_v1`. Its scope is a greedy
per-boundary calibrated-surrogate reference. Deployable control, global
action-sequence optimality, and real TLS/TCP or QUIC upper-bound claims fall
outside this scope. The planned transport value is a reporting stratum. Every
result row carries
`analysis_only=true`, `measurement_class=surrogate_model_output`,
`network_execution=not_executed`, and `real_protocol_executed=false`. The
plan checks are in
[`surrogate_oracle.py`](../sacf_rl/experiments/surrogate_oracle.py#L444-L558),
selection is in
[`surrogate_oracle.py`](../sacf_rl/experiments/surrogate_oracle.py#L661-L850),
and output isolation is in
[`surrogate_oracle.py`](../sacf_rl/experiments/surrogate_oracle.py#L968-L1234).

## Frozen matrix counts

The counts below are configured physical transfers and separate analysis rows;
they imply no run completion.

| stage | real-condition formula | physical transfers | Oracle analysis rows |
|---|---|---:|---:|
| smoke | 7 profiles x 2 transports x 1 size x 1 content x 1 repetition | 140 = 14 conditions x 10 methods | 14 |
| medium | 7 x 2 x 1 size x 3 contents x 3 repetitions | 1,260 = 126 conditions x 10 methods | 126 |
| full | 7 x 2 x 3 sizes x 3 contents x 8 repetitions | 10,080 = 1,008 conditions x 10 methods | 1,008 |

The sources are
[`experiment_wsl_smoke.yaml`](../sacf_rl/configs/experiment_wsl_smoke.yaml),
[`experiment_wsl_medium.yaml`](../sacf_rl/configs/experiment_wsl_medium.yaml),
and
[`experiment_wsl_full.yaml`](../sacf_rl/configs/experiment_wsl_full.yaml).
The preceding protocol-function check uses the separate two-transfer
[`experiment_wsl_protocol_smoke.yaml`](../sacf_rl/configs/experiment_wsl_protocol_smoke.yaml)
(`stable_good`, 1 MiB compressible, FCST, TLS plus QUIC); it is not counted as
the 140-transfer small matrix.
Within each condition, the planner derives a stable seeded method order and
cyclically rotates it by repetition
([`matrix_plan.py`](../sacf_rl/experiments/matrix_plan.py#L78-L103)). Every task
binds the condition, commit, config, model, action schema, state schema,
normalization statistics, and candidate-evaluation authorization in its stable
identity
([`matrix_plan.py`](../sacf_rl/experiments/matrix_plan.py#L163-L245)).

## Current stage ledger

| stage | status | authoritative evidence or required output |
|---|---|---|
| WSL2 preflight and dependency checks | completed through `1a6e09b` | Linux-native clone `/root/research/dty` |
| seeded-netem toolchain | completed | pinned `tc` path and SHA-256 above |
| seven-profile full-duration capability validation | completed at telemetry-v3 training commit, 7/7 PASS and 18/18 segments | `artifacts/netem_validation/c4e2946/summary.json`, SHA-256 `17508ba614da754e8a1b3c800869f4bb4d4167644dd7e5c27eb17c8f88b5ae10` |
| historical BC/PPO v2 freeze | archived; incompatible with telemetry v3 | `artifacts/models/frozen/bc-ppo` |
| telemetry v3 BC/PPO training/freezing | completed at clean `c4e294671d95ed7e196caab3139d4877e2e02c5c` | `artifacts/models/frozen/bc-ppo-v3`, BC/PPO actual-load audit PASS |
| final evaluation-code commit | pending the formal CQL-lineage hardening commit containing this audit | clean Git commit to be recorded by all later runs |
| seven-profile validation against final evaluation commit | pending rerun | new commit-bound validation root |
| FCST TLS/QUIC smoke | completed at `1a6e09b` as protocol-function evidence | `artifacts/smoke-matrix/fcst-protocol-1a6e09b` |
| historical 100 MiB Guarded/PPO diagnostics | completed at `1a6e09b`; v2 telemetry, all fallback, excluded from claims/training | two `guarded-ppo-*-1a6e09b` roots |
| telemetry-v3 Guarded TLS/QUIC smoke | pending after v3 model freeze | multi-block decisions with real receipts and dynamic segments |
| real in-domain CQL transition collection | pending | 288 physical transfers under `experiment_wsl_cql_collection.yaml` |
| CQL train, freeze, transport-scoped evaluation, gate, manual promotion | pending | registry candidate, two authorizations, 24-pair EvaluationBundle, gate record |
| complete 140-transfer smoke matrix | pending | applied smoke run root |
| complete 1,260-transfer medium matrix | pending | applied medium run root |
| complete 10,080-transfer full matrix | pending | applied full run root |
| surrogate Oracle, ablations, crypto benchmark, statistics, finalization | pending | separately labelled outputs bound to the final plan/run |
| native-Linux replication | pending follow-up | separate native-Linux result class |

The freeze created at `62ccefa` uses telemetry schema v2. It remains immutable
historical evidence and is rejected by v3 loaders. The replacement freeze at
`c4e294671d95ed7e196caab3139d4877e2e02c5c` uses telemetry schema v3, exact-16
features, K=8, observation size 256 and one shared frozen normalization state.
BC, PPO and the PPO OOD detector have been loaded through the real-client
loader. Formal CQL collection now waits only for the clean evaluation commit,
its full regression, the seven-profile revalidation and the protocol smokes.

## Reproducible command sequence

Run from `/root/research/dty` on the Linux filesystem. Set the pinned `tc`
before every privileged topology command:

```bash
cd /root/research/dty
source .venv-wsl/bin/activate
export SACF_TC_BINARY=/root/research/toolchains/iproute2-6.18.0/tc/tc

python -m pip check
python -m pytest -q
python -m compileall -q sacf_rl
python -m sacf_rl doctor
git diff --check
test -z "$(git status --porcelain)"
```

Keep model and applied-matrix output outside the repository whenever that
runner enforces a global clean-tree invariant. The seven-profile validator is
more narrowly scoped and does not require an `/artifacts/` ignore rule: its
preflight requires a globally clean tree before the fresh output root exists,
and its end/live checks allow only untracked files below that exact resolved
output root. Tracked changes, standard-visible untracked prefix siblings and
other standard-visible untracked paths fail closed. Any ignore rule matching
the output directory or a planned child/root evidence path is itself a
preflight failure; any actual untracked file hidden by repository-local or
global mutable excludes also fails. Content ignored solely by a committed
tracked rule such as `.venv/` remains compatible. The root manifest binds
`.git/info/exclude` and the effective `core.excludesFile` or XDG/HOME default
global-excludes file, and the producer/verifier recheck those bindings plus
exact closure visibility. Publish selected evidence only after manifest
verification.

Revalidate all profiles after freezing the final evaluation commit:

```bash
python scripts/validate_wsl2_netem_profiles.py \
  --profiles-config sacf_rl/configs/network_profiles.yaml \
  --output artifacts/netem_validation/<final-commit> \
  --profiles stable_good stable_weak bandwidth_drop rtt_spike burst_loss recovery mixed_mobile \
  --seed 20260729 \
  --probe-count 20 \
  --hold-full-duration
```

The telemetry-v3 BC/PPO training command is:

```bash
python -m sacf_rl train \
  --config sacf_rl/configs/rl.yaml \
  --output artifacts/models/frozen/bc-ppo-v3 \
  --mode all --seed 20260729 \
  --teacher-episodes 128 --bc-epochs 50 --timesteps 100000
```

The v3 model and normalization hashes are assigned only after this command
finishes and the freeze manifest passes independent verification. The former
v2 hashes must not be supplied to a v3 real-protocol run.

Run the two-transport FCST smoke and the separate multi-block Guarded
checks before collection or matrices:

```bash
PPO=artifacts/models/frozen/bc-ppo-v3/ppo

python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_protocol_smoke.yaml \
  --output artifacts/smoke-matrix/<run>-fcst-tls-quic \
  --apply --topology-prefix fsmk \
  --only-profile stable_good --only-transport tls quic \
  --only-method FCST --only-size 1 --only-content compressible --timeout-s 300

python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_full.yaml \
  --output artifacts/smoke-matrix/<run>-guarded-ppo-tls \
  --apply --topology-prefix gtls \
  --only-profile mixed_mobile --only-transport tls \
  --only-method Guarded --only-size 100 --only-content mixed \
  --start-index 9270 --ppo-model-dir "$PPO" \
  --ood-detector-path "$PPO/ood_detector.json" --timeout-s 300

python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_full.yaml \
  --output artifacts/smoke-matrix/<run>-guarded-ppo-quic \
  --apply --topology-prefix gquic \
  --only-profile mixed_mobile --only-transport quic \
  --only-method Guarded --only-size 100 --only-content mixed \
  --start-index 9990 --ppo-model-dir "$PPO" \
  --ood-detector-path "$PPO/ood_detector.json" --timeout-s 300
```

The exact CQL collection, authorization, evaluation, and promotion sequence is
specified in `docs/CQL_WSL2_AUDIT.md`. After manual CQL promotion, execute the
three complete matrices serially with one clean code/model binding:

```bash
for stage in smoke medium full; do
  python -m sacf_rl linux-netem \
    --config "sacf_rl/configs/experiment_wsl_${stage}.yaml" \
    --output "artifacts/${stage}-matrix/run-001" --apply \
    --ppo-model-dir artifacts/models/frozen/bc-ppo-v3/ppo \
    --bc-model-path artifacts/models/frozen/bc-ppo-v3/bc/bc_model.pt \
    --candidate-registry-root artifacts/models/frozen/candidate-registry \
    --candidate-id <active-candidate-id>
done

python scripts/finalize_full_run.py \
  --output artifacts/full-matrix/run-001
```

Use `--resume` with the same output root and identical bindings. Add
`--retry-failed` to create a new immutable attempt for failed task keys. Keep
roots from different commits, configs, schema hashes, models, candidate
authorizations, or platform classes separate.

## Evidence and trust boundary

An applied root retains the full matrix plan, Oracle plan, resolved
configuration, environment and Git state, a normalized secret-free project
configuration/security-policy snapshot, model-freeze bindings, storage plan,
namespace/offload evidence, initial validation, exact segment commands and
qdisc attestations, immutable attempt journals, endpoint results, block
receipts, transitions, failures/skips, qlog for QUIC, derived CSV files, and a
content manifest. The security-policy snapshot is canonically hashed and bound
to the root manifest
([`linux_netem_runner.py`](../sacf_rl/experiments/linux_netem_runner.py#L77-L179)).

The evidence system detects mutation under its hash and manifest model. Its
trust boundary includes the WSL root user, host administrator, custom kernel,
experiment operator, and evaluator. Root can alter clocks, processes,
namespaces, binaries, and evidence before hashing; the Windows host and WSL
hypervisor can affect scheduling. Formal operation assumes a controlled host,
restricted artifact directories, retained console logs, and reviewed toolchain
hashes. Add external signatures or an append-only attestation service when
artifacts cross an untrusted operator or machine boundary.

The completed seven-profile capability run and the frozen BC/PPO artifacts are
engineering evidence. No formal TCP/TLS or QUIC performance matrix has yet
completed. Paper claims about completion time, goodput, protocol superiority,
CQL benefit, Guarded adaptation, or Oracle gap remain pending until the
corresponding real-protocol artifacts pass manifest validation and statistical
finalization.
