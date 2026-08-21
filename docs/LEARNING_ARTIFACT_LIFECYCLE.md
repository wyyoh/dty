# Learning artifact lifecycle

BC, MaskablePPO and discrete CQL training now finish by writing `model_freeze_manifest.json` atomically. The manifest records the exact Git object ID and dirty-status hash, canonical training-config hash, seed, action schema, state schema, frozen normalization statistics, reward/objective schema, development split, primary model hash and every file in the artifact directory. Loading recomputes the manifest and rejects added, removed or changed files.

Telemetry contract v3 changes the state version, feature order and missing-value
distribution. Every v2 normalization file, BC/PPO model, CQL candidate and OOD
detector is therefore archival and rejected by current loaders; the v3 sequence
below starts from a new freeze root.

The three training paths persist the following minimum set:

| Family | Primary model | Required bindings |
|---|---|---|
| BC | `bc_model.pt` | teacher dataset and group split; action/state/statistics; explicit no-reward imitation objective; Git/config/seed |
| MaskablePPO | `model.zip` | on-policy seed-domain split; weighted reward definition; action/state/statistics; model-bound OOD detector; Git/config/seed |
| discrete CQL | `offline_q_model.pt` | transition dataset and group split; executed-action duration reward; action/state/statistics; model-bound OOD detector; Git/config/seed |

The CQL registry additionally revalidates the OOD detector, freeze manifest and complete candidate directory on registration, evaluation authorization, evidence import, gate evaluation, promotion and active loading. CQL remains reward-driven: the TD target uses the recorded executed action's reward and next state, and the conservative term compares its Q value with all legal actions. Shadow proposals that were not executed never enter the reward loss.

The accepted lifecycle is:

1. Collect complete real transitions with immutable scenario and schema identities.
2. Train CQL from development groups and atomically freeze the artifact directory.
3. Register the frozen directory as an inactive candidate.
4. Issue separate explicit held-out evaluation capabilities for TLS and QUIC.
5. Run the candidate and pinned FCST baseline in separate immutable TLS and QUIC roots on identical within-transport netem conditions, recording each capability hash.
6. Build a joint canonical bundle with `build_evaluation_bundle_from_runs`; each child root is fully verified before its non-overlapping paired rows are combined. Any provenance, security, hash, pairing or split failure aborts construction.
7. Import the bundle, run the fixed gate, review the evidence hash, then promote with explicit manual approval.

Formal WSL2 runners require a clean worktree.  Before creating the model and
experiment roots below, place them outside the repository or add the generated
artifact root to this clone only:

```bash
grep -qxF '/artifacts/' .git/info/exclude || printf '/artifacts/\n' >> .git/info/exclude
git check-ignore -q artifacts/new-formal-evidence
```

This local rule can be overridden deliberately when publishing finalized,
manifest-verified evidence; it must remain active while a formal run is in
progress.

There is no path from a training unit test or surrogate rollout to formal promotion evidence. The integration tests use synthetic filesystem fixtures solely to verify fail-closed mechanics and do not report performance results.

## Reproducible WSL2 training sequence

BC and PPO share one frozen normalization calibration when trained in a single
`train --mode all` invocation. A paper run should use a non-smoke budget and
retain the emitted trajectories, split manifests, learning curves, checkpoint
hashes, and freeze manifests. The reference command is:

```bash
python -m sacf_rl train \
  --config sacf_rl/configs/rl.yaml \
  --output artifacts/models/frozen/bc-ppo-v3 \
  --mode all --seed 20260729 \
  --teacher-episodes 128 --bc-epochs 50 --timesteps 100000
```

CQL is then trained from reward-bearing, receiver-confirmed real-protocol
transitions. `experiment_wsl_cql_collection.yaml` contains only the four
training profiles and the training file-size domain. BC and OfflinePPO execute
their learned actions; Shadow proposes with PPO and executes FCST, so all three
methods use the same frozen state statistics while still providing executed
action diversity. The collection contains 288 serial transfers and is not an
evaluation result.

```bash
sudo --preserve-env=PATH,SACF_TC_BINARY .venv-wsl/bin/python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_cql_collection.yaml \
  --output artifacts/cql-training/run-001 --apply \
  --timeout-s 300 \
  --ppo-model-dir artifacts/models/frozen/bc-ppo-v3/ppo \
  --bc-model-path artifacts/models/frozen/bc-ppo-v3/bc/bc_model.pt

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

Formal export accepts only a complete registered BC/OfflinePPO/Shadow matrix
with no skipped task. Each accepted in-domain attempt has matching source and
destination hashes, complete real transport evidence, no safety or security
failure, an immutable attempt-manifest hash, the canonical duration reward, and
the shared action/state/statistics/reward binding. The dynamic-exposure subset
covers every intended and observed netem segment. Export writes a canonical
dataset manifest identifying every contributing attempt. Offline training
revalidates and freezes that manifest. Candidate evaluation authorization
requires the frozen formal lineage. Held-out TLS and QUIC evaluation, gate
review, and explicit promotion follow the lifecycle above. Training rows stay
outside promotion evidence.
