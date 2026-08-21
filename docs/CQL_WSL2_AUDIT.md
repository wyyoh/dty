# CQL implementation, WSL2 evaluation, and promotion audit

## Audit conclusion and current status

The method named OfflineQ is implemented as masked discrete conservative
Q-learning. It is reward-driven and distinct from behavior cloning. Its
training, candidate evaluation, gate, and activation lifecycle are implemented
and tested. No formal CQL candidate has yet been trained from WSL2 real
TCP/TLS and QUIC transitions. No CQL model hash, held-out EvaluationBundle,
gate result, or active candidate exists for the paper run at the time of this
audit.

The previously completed BC/PPO artifacts use telemetry schema v2 and are
historical only. Telemetry v3 loaders reject them; new v3 normalization, BC,
PPO and OOD artifacts are required before data collection. Formal CQL claims
then require the pending 288-transfer in-domain collection, offline
training/freezing, separate
TLS and QUIC held-out authorizations, a 24-pair real-protocol EvaluationBundle,
the fixed gate, and evidence-specific manual promotion.

## Transition and reward contract

`RLTransition` version 3 is the training unit. Its canonical fields include:

```text
episode_id, transition_id, scenario_id, network_profile, seed
observation, action_mask
proposed_action_id, baseline_action_id, executed_action_id
behavior_policy_id, policy_version
reward, duration_s
next_observation, next_action_mask
terminated, truncated
action_schema_hash, state_schema_hash, state_stats_hash, reward_schema_hash
guard_intervened, fallback_reasons
security_violations, invalid_actions, hash_failures, authentication_failures
```

The reward contract is
`receiver_confirmed_negative_duration`, with
`reward = -duration_s`. `reward_action_id` is always
`executed_action_id`. A Shadow proposal is audit metadata. It receives no
reward unless the same action actually executed. Construction rejects an
executed action outside the current legal mask, a non-terminal row with no
legal next action, a Guard intervention that did not execute the baseline,
non-finite values, mismatched schemas, and duration-reward mismatch. The
contract is defined in
[`buffer.py`](../sacf_rl/online/buffer.py#L15-L167).

The real protocol runner calls `decide` once, waits for a receiver-validated
block receipt, samples transport state, then calls `observe` once. `observe`
writes the executed action, current and next masks, next observation, measured
duration, and safety counters
([`policy_runner.py`](../sacf_rl/control_plane/policy_runner.py#L236-L323),
[`policy_runner.py`](../sacf_rl/control_plane/policy_runner.py#L325-L401)). This
ordering prevents a proposed Shadow action or future block outcome from being
treated as the action that generated the current reward.

## WSL2 collection and dataset boundary

[`experiment_wsl_cql_collection.yaml`](../sacf_rl/configs/experiment_wsl_cql_collection.yaml)
defines the in-domain collection:

```text
4 profiles x 2 transports x 4 file sizes x 3 content types
x 1 repetition x 3 behavior methods = 288 physical transfers
```

The behavior methods are BC, OfflinePPO, and Shadow. BC and OfflinePPO execute
their frozen masked actions. During this pre-CQL collection, Shadow proposes
with frozen PPO and executes FCST. Its transitions therefore attribute reward
to FCST. The collection uses `secure_random` transfer keys and the real
three-namespace TLS/QUIC runner. This dataset is training-only and remains
excluded from held-out evaluation.

Formal export (`--require-complete-matrix`) accepts only the first completed
immutable attempt for each task. It requires:

- `linux_three_namespace_netem` scope and `linux_netns_veth_tc_netem` execution;
- an in-domain task and a manifested successful attempt;
- real WSL2 or native-Linux result class;
- secure-random, security-claim-eligible key evidence;
- matching source/destination SHA-256;
- complete transport security evidence;
- zero security, illegal-action, hash, and authentication failures;
- a manifested `transitions.jsonl` with canonical task/transition identities;
- one common action/state/statistics/reward binding across all exported rows;
- registered, hash-matching `full_matrix_plan.json`, `selection_scope.json`,
  `resolved_config.json`, and empty `skipped.json`;
- exact coverage of the 288-task BC/OfflinePPO/Shadow Cartesian plan;
- contiguous transitions from block 0 through one successful terminal row,
  with the planned superblock count and continuous next state/mask;
- complete, exact netem segment exposure for the 12 contract tasks combining
  `bandwidth_drop`/`rtt_spike`, TLS/QUIC, 48 MiB incompressible content, and
  the three behavior methods.

The exporter writes a dataset SHA-256 and a canonical manifest that enumerates
every contributing attempt and binds the dynamic-exposure contract.
The exporter rejects missing and failed collection tasks instead of converting
them into training rows. The 288-transfer collection requires complete
expected coverage before export.

After a formal export succeeds, treat its source run root as immutable. Do not
resume, retry, finalize or otherwise rewrite that root. Training, evaluation
authorization and authorized model resolution each re-read the registered
source manifest and attempt files; any later source-tree change invalidates the
candidate lineage.

## Algorithm trace

### Group split and tensors

Training splits complete episodes by
`(network_profile, seed, episode_id)`. At least two groups are required, and
the training and validation partitions are group-disjoint. Each partition must
have one action schema, state schema, normalization-statistics hash, and reward
schema. Rows containing a security, invalid-action, hash, or authentication
failure are rejected
([`learner.py`](../sacf_rl/online/learner.py#L43-L132)).

The tensors are:

```text
s       = observation
m       = action_mask
a       = executed_action_id
r       = receiver-confirmed reward
s'      = next_observation
m'      = next_action_mask
done    = terminated OR truncated
```

### Q-network and legal masks

The Q-network is a multilayer perceptron with hidden widths 256 and 128. Its
forward pass replaces illegal-action outputs with `-1e9`, so maximization and
`logsumexp` operate effectively over the legal set
([`behavior_cloning.py`](../sacf_rl/rl/behavior_cloning.py#L41-L56)). The same
masking rule applies during CQL training and runtime action selection.

For each training epoch, the implementation computes:

```text
Qexec = Qtheta(s, m)[a]
y     = r + gamma * (1 - done) * max_a' Qtarget(s', m')[a']
LTD   = SmoothL1(Qexec, y)
LCQL  = mean(logsumexp_a Qtheta(s, m)[a] - Qexec)
L     = LTD + alpha * LCQL
```

`gamma` defaults to 0.99 and `alpha` (`conservative_weight`) defaults to 1.0.
The target network starts from the online network and is synchronized every
five epochs. Gradient norm is clipped to 10. The exact implementation is in
[`learner.py`](../sacf_rl/online/learner.py#L135-L255). The saved payload names
the algorithm `masked_discrete_cql`; loading rejects any other identity
([`learner.py`](../sacf_rl/online/learner.py#L256-L373),
[`policy.py`](../sacf_rl/online/policy.py#L107-L149)).

This objective uses rewards and next states. BC uses masked cross-entropy on
teacher action labels and records `reward_used_for_loss=false`
([`behavior_cloning.py`](../sacf_rl/rl/behavior_cloning.py#L31-L56)). BC can
initialize behavior coverage or collect real transitions. BC and OfflineQ/CQL
remain separate objectives.

### OOD calibration and freeze

After training, the implementation fits an OOD detector on training current
and next observations. The detector binds the action schema, state schema,
normalization statistics, split manifest, candidate model, and reward schema.
The candidate directory contains `offline_q_model.pt`, `state_schema.json`,
`split_manifest.json`, `ood_detector.json`, `training_metadata.json`, and
`model_freeze_manifest.json`. The freeze manifest binds:

```text
Git commit and dirty-status hash
canonical training configuration and seed
primary model SHA-256
complete artifact tree
action/state/statistics/reward schema hashes
development split-manifest hash
```

Candidate registration and every later resolution rehash these files. Mutation
after freezing or registration causes a failure. Loading also requires frozen
normalization statistics and exact runtime schema dimensions
([`policy.py`](../sacf_rl/online/policy.py#L107-L247)).

## Frozen offline execution semantics

The formal matrix never updates CQL weights. Training runs outside the network
measurement process, produces an inactive registry record, and exits before
evaluation. The endpoint loads an immutable model for inference. General
real-protocol execution accepts OfflineQ only through the registry's ACTIVE
record. The public CLI rejects direct `--cql-model-dir` execution
([`cli.py`](../sacf_rl/cli.py#L520-L554)); the registry revalidates the model
directory and active ID on each resolution
([`registry.py`](../sacf_rl/online/registry.py#L854-L874)).

Runtime methods preserve three different action identities:

| method | proposed action | executed action | reward attribution |
|---|---|---|---|
| OfflineQ | active/authorized CQL argmax over legal actions | CQL proposal | executed CQL action |
| Shadow | CQL proposal when a CQL policy is present; PPO during pre-CQL collection | FCST | FCST |
| Guarded | CQL proposal when present, otherwise PPO | proposal or FCST after guard decision | executed action |

All three receive the hard SafetyShield mask before selection. A deployment
mask transform is subtractive: it may remove additional actions and never adds
an action excluded by the hard mask
([`policy_runner.py`](../sacf_rl/control_plane/policy_runner.py#L167-L178)).
Guarded additionally requires a schema-bound OOD detector. Its risk guard
checks inference time, legality, availability and quality of the FCST
reference, sustained goodput degradation, RTT inflation, timeout/PTO changes,
CPU pressure, queue growth, processing/authentication failures, OOD score, and
switching rate
([`risk.py`](../sacf_rl/control_plane/risk.py#L314-L416)). Guard fallback and
the selected reason are recorded per block. On the current real successful-
block path, inference, legality, FCST reference/goodput, RTT, OOD and switching
are available. Telemetry v3 keeps timeout/PTO, CPU and queue signals null until
stable equivalent counters exist, while authentication or decoding failures
terminate the transfer. Those unavailable inputs therefore cannot be claimed
as active real rollback triggers.

## Inactive-candidate evaluation authorization

An inactive candidate enters real execution only through the isolated
candidate-evaluation path. This path uses a registry-owned, content-addressed
capability with fixed fields:

```text
candidate and model/artifact/split/reward hashes
policy version
execution_scope = linux_three_namespace_netem
domain_label    = held_out
transport       = tls OR quic
purpose         = candidate_evaluation_only
issuance time and authorization hash
```

The operator must issue separate TLS and QUIC capabilities with explicit
authorization. The endpoint receives the authorization hash, loads the
registry-owned record, checks the run scope/domain/transport, rehashes the
candidate, and refuses an approved or active record through this evaluation
path. The implementation is in
[`registry.py`](../sacf_rl/online/registry.py#L724-L852).

[`experiment_wsl_candidate_evaluation.yaml`](../sacf_rl/configs/experiment_wsl_candidate_evaluation.yaml)
defines three held-out dynamic profiles, one 100 MiB size, two content types,
two repetitions, FCST and OfflineQ, and both transports. Each transport run
contains 12 conditions and 24 physical transfers. The joint evaluation has 24
candidate/FCST condition pairs, exceeding the fixed minimum of 20 pairs.

TLS and QUIC use separate immutable roots because one capability authorizes one
transport. `build_evaluation_bundle_from_runs` validates each child root, then
requires identical candidate, code, configuration, split, evaluator, and
pinned-FCST bindings and rejects duplicate condition pairs
([`evaluation_builder.py`](../sacf_rl/online/evaluation_builder.py#L1080-L1167)).

## EvaluationBundle, gate, and manual promotion

The canonical `EvaluationBundle` contains candidate/model/split, pinned FCST,
evaluator, config, code, and run-manifest hashes plus paired raw candidate and
baseline rows. Candidate and baseline must have identical unique
`(sample_id, condition_id)` pairs and group IDs. Evaluation groups and the
coarser `(network_profile, seed)` leakage keys must be disjoint from the CQL
training and validation groups
([`evidence.py`](../sacf_rl/online/evidence.py#L148-L305)).

The real-run builder verifies the clean Git-bound matrix plan, environment and
run manifests, immutable attempt manifests, live TLS 1.3 or QUIC/TLS 1.3
evidence, secure-random key eligibility, source/destination hashes, complete
block receipts, transition reward-to-executed-action binding, candidate
authorization, and exact FCST pairing
([`evaluation_builder.py`](../sacf_rl/online/evaluation_builder.py#L812-L1077)).
This builder admits only clean completed candidate/baseline pairs. A failure,
timeout, incomplete receipt set, missing pair, or changed file aborts bundle
construction. Completion-rate acceptance is fail-closed at the builder
boundary for this workflow. Failed attempts remain in their run roots, and the
builder rejects a partial bundle that omits them.

The registry copies the canonical bundle into content-addressed evidence
storage and recomputes metrics from raw rows. The fixed gate requires:

```text
at least 20 paired transfers
baseline and candidate completion rate = 1.0
candidate completion rate >= baseline completion rate
candidate median completion <= baseline median * 1.02
candidate nearest-rank p95 <= baseline p95 * 1.05
zero candidate security violations
zero candidate invalid actions
zero candidate hash failures
zero candidate authentication failures
zero corresponding baseline integrity/safety counters
exact candidate, split, evidence, gate-config, and pinned-FCST hashes
```

The gate definition is in
[`gate.py`](../sacf_rl/online/gate.py#L114-L250). A passing gate changes the
candidate from CANDIDATE/REJECTED to APPROVED. The model remains inactive.
The operator reviews the evidence hash and calls `offline-promote` with that
same hash. Promotion requires explicit manual approval, revalidates the current
gate configuration, bundle, candidate tree, split, and pinned baseline, then
sets the candidate ACTIVE
([`registry.py`](../sacf_rl/online/registry.py#L968-L1088),
[`cli.py`](../sacf_rl/cli.py#L520-L544)). A failed gate stays preserved as a
rejected candidate; the formal matrix accepts an ACTIVE candidate only.

## Historical v2 hash ledger

The following values were mechanically verified from the frozen BC/PPO v2
artifacts produced at commit
`62ccefadb4da052571179c6182558770cefad7d5`:

| binding | SHA-256 |
|---|---|
| action schema | `9cbdaf292bcf0d5634b247a3000ddba7ea1a517a00122795fca6043dbdc8af45` |
| state schema | `345f935fd3891512f5b411028d14ca45307ef655d1cc5575a09b53740161454e` |
| frozen state statistics | `5803cae836f7519081b7162f496c1f0c84232575fabc34035f7584067744daf7` |
| BC primary model | `f9e8ce2e9835fa034ebaea5ab43be3648de28d4256f73a72bc8f9e35aabcc457` |
| BC no-reward objective schema | `6242c9c8edc681d90186f954f96ca3d79c81b6fcbaf061e1fc7086736a00761d` |
| PPO primary model | `b7567cbde6c1daa223a44249b29f06300d71f20a4208a9f308b3db724ec6294c` |
| PPO surrogate reward schema | `9321e33d1323118f2c56184a0cb1e62d23e1691005d501d5e01c44f12cb15e13` |
| PPO OOD detector identity | `54a71604321d3255815f206ae8a98babf25c8e9d7355baa13843927790f46078` |
| real receiver-duration reward schema for CQL transitions | `ddeee3a04ce7331f19fba7ad0e5f34def3cd58f1eedbc95b1fc302d53c083382` |

These values are not valid telemetry-v3 inputs. The v3 freeze receives a new
state-schema hash, state-statistics hash, model hashes and OOD identity after
retraining.

## Verified telemetry-v3 BC/PPO freeze

The Linux-native training run completed at clean commit
`c4e294671d95ed7e196caab3139d4877e2e02c5c` with seed `20260729`.
The real client loader successfully deserialized BC, MaskablePPO and the PPO
OOD detector. PPO completed 100,352 environment steps; the requested 100,000
budget is rounded to the next complete `4 environments x 128 steps` rollout.

| binding | SHA-256 |
|---|---|
| action schema (168 actions) | `9cbdaf292bcf0d5634b247a3000ddba7ea1a517a00122795fca6043dbdc8af45` |
| state schema v3 (16 features, K=8, observation 256) | `36ecabdf12a1716904bf277f629b7800465e34bfe658439d17fb22863542a7d3` |
| shared frozen state statistics | `ac7ba6c4d75ccb04e5763a1450312abec76214eb9b2221523b394786620abaf4` |
| BC primary model | `0862a30d1a4ca51422aa23d6eee415870e30756724aa270b0c8c5967626bb0d7` |
| BC split manifest | `770fda7ee81a689774d0c8322d2736a963defe0f65dc1663d35b19249399fde3` |
| BC freeze manifest | `a9eccb9c792eb15aaa98987e235846b6cdf4e974af45607cbbd5cd2be51ff916` |
| BC no-reward objective schema | `6242c9c8edc681d90186f954f96ca3d79c81b6fcbaf061e1fc7086736a00761d` |
| PPO primary model | `3f61e2c9f0cf1847daf01b436c3131215e537d080a86f435ca50bdaf4b3f7e9a` |
| PPO split manifest | `d1bfbcb1b9f7ef09f10751caa021b4fde60499b3a398038215a56931a3564458` |
| PPO freeze manifest | `a193cf75e69441ad9c0638458612b3d3d85fa09e40d986a8f769da0d2470007e` |
| PPO OOD detector identity | `a8e34568ee78a5e1358cd6e17e53442fa5ebda20450e939253edea43f20bfdd0` |
| PPO surrogate reward schema | `9321e33d1323118f2c56184a0cb1e62d23e1691005d501d5e01c44f12cb15e13` |

PPO was trained independently; it was not initialized from BC. The two models
share the same frozen normalization statistics. The CQL candidate model,
split, CQL OOD detector, artifact manifest, TLS/QUIC authorizations, joint
evidence, gate and active-candidate hashes remain pending and must be recorded
from their generated artifacts.

## Reproducible CQL sequence

Run from the clean Linux-native clone with the pinned netem binary:

```bash
cd /root/research/dty
source .venv-wsl/bin/activate
export SACF_TC_BINARY=/root/research/toolchains/iproute2-6.18.0/tc/tc
```

Collect the 288 in-domain real-protocol transfers. Resume into the same root
with identical bindings if interrupted:

```bash
python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_cql_collection.yaml \
  --output artifacts/cql-training/run-001 --apply \
  --timeout-s 300 \
  --ppo-model-dir artifacts/models/frozen/bc-ppo-v3/ppo \
  --bc-model-path artifacts/models/frozen/bc-ppo-v3/bc/bc_model.pt

python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_cql_collection.yaml \
  --output artifacts/cql-training/run-001 --apply --resume --retry-failed \
  --timeout-s 300 \
  --ppo-model-dir artifacts/models/frozen/bc-ppo-v3/ppo \
  --bc-model-path artifacts/models/frozen/bc-ppo-v3/bc/bc_model.pt
```

Require 288 effective completed transfers with no unexplained skip before
export. Then export and train:

```bash
python scripts/export_effective_transitions.py \
  --run-root artifacts/cql-training/run-001 \
  --output artifacts/cql-training/transitions.jsonl \
  --methods BC OfflinePPO Shadow \
  --require-complete-matrix

python -m sacf_rl offline-learn \
  --trajectories artifacts/cql-training/transitions.jsonl \
  --trajectory-manifest artifacts/cql-training/transitions.jsonl.manifest.json \
  --require-formal-export \
  --state-schema artifacts/models/frozen/bc-ppo-v3/ppo/state_schema.json \
  --registry-root artifacts/models/frozen/candidate-registry \
  --minimum-records 1224 \
  --epochs 100 --seed 20260729 --timeout-s 1800
```

`offline-learn` revalidates the dataset, canonical manifest, registered source
run, plan artifacts, effective attempts, and transition-file hashes. It copies
the manifest into the candidate directory and binds its hash through training
configuration, split, model metadata, and the final freeze artifact set.
Candidate evaluation authorization fails closed when this lineage is absent or
changed. Record `<candidate-id>` from `offline-learn`, then issue and retain one
immutable authorization per transport:

```bash
python -m sacf_rl offline-authorize-evaluation \
  --registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <candidate-id> --transport tls --explicit-authorization

python -m sacf_rl offline-authorize-evaluation \
  --registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <candidate-id> --transport quic --explicit-authorization
```

Use the printed hashes exactly once for their matching roots:

```bash
python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_candidate_evaluation.yaml \
  --output artifacts/candidate-eval/tls --apply --only-transport tls \
  --timeout-s 300 \
  --candidate-registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <candidate-id> \
  --candidate-evaluation-authorization-hash <tls-authorization-hash>

python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_candidate_evaluation.yaml \
  --output artifacts/candidate-eval/quic --apply --only-transport quic \
  --timeout-s 300 \
  --candidate-registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <candidate-id> \
  --candidate-evaluation-authorization-hash <quic-authorization-hash>
```

Build one joint bundle, run the gate, review the emitted evidence hash, and
promote only after a pass:

```bash
python -m sacf_rl offline-build-bundle \
  --registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <candidate-id> \
  --run-root artifacts/candidate-eval/tls \
  --authorization-hash <tls-authorization-hash> \
  --run-root artifacts/candidate-eval/quic \
  --authorization-hash <quic-authorization-hash> \
  --output artifacts/candidate-eval/evaluation-bundle.json

python -m sacf_rl offline-gate \
  --registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <candidate-id> \
  --evaluation-bundle artifacts/candidate-eval/evaluation-bundle.json

python -m sacf_rl offline-promote \
  --registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <candidate-id> \
  --evidence-hash <reviewed-passing-evidence-hash>
```

## Trust boundary and permitted claims

Artifact hashes detect changes after canonicalization. The trust boundary
includes the evaluator, root user, kernel, clock, host, and local registry.
Keep the
registry and run roots under restricted operating-system permissions and add
external signatures or append-only attestation when evidence crosses an
untrusted boundary.

The implementation supports the algorithm label “masked discrete CQL”: it uses
executed-action rewards, next-state TD targets, a target Q-network, a
conservative legal-action penalty, and legal masking at training and inference.
This audit establishes no completion-time, goodput, safety, or robustness
improvement. Shadow results measure FCST execution plus proposal overhead. PPO
surrogate evaluation lies outside real-protocol evidence. CQL
performance claims remain pending until the real collection, joint held-out
TLS/QUIC bundle, fixed gate, manual promotion, and complete WSL2 matrices are
present and independently verified.
