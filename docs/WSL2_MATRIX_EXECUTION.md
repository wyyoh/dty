# WSL2 real-protocol matrix execution

## Evidence boundary

Run formal measurements from a clean clone on the WSL2 Linux filesystem, for example `~/research/dty`; do not use `/mnt/c` or `/mnt/d`. A dry run is planning evidence only and never creates performance CSV files. An applied WSL2 attempt is labelled `platform_class=WSL2`, `network_execution=linux_netns_veth_tc_netem`, `measurement_class=controlled_emulation`, and `result_class=wsl2_netns_netem_real_protocol`. Native Linux uses a separate result class. Localhost and surrogate outputs are not interchangeable with either class.

The deployable set is FCST, TTT, Sequential, ACFE, BDP, BC, OfflinePPO, OfflineQ, Shadow and Guarded. Oracle is emitted only in `analysis_only_oracle_plan.json`; its permitted future semantics are deterministic replay or a separately labelled calibrated surrogate. It is never dispatched as an online method. Shadow executes the baseline action, so its completion time cannot support a learned-policy speedup claim.

## Frozen matrices

| stage | profiles | transports | methods | size/content/repetitions | deployable | Oracle plan |
|---|---:|---:|---:|---|---:|---:|
| smoke | 7 | 2 | 10 | 1 MiB / mixed / 1 | 140 | 14 |
| medium | 7 | 2 | 10 | 10 MiB / 3 contents / 3 | 1,260 | 126 |
| full | 7 | 2 | 10 | 1, 10, 100 MiB / 3 contents / 8 | 10,080 | 1,008 |

The corresponding files are `sacf_rl/configs/experiment_wsl_smoke.yaml`, `experiment_wsl_medium.yaml`, and `experiment_wsl_full.yaml`. `native_linux_replication.yaml` defines a separate 240-transfer physical-Linux follow-up. The full planner iterates by scenario. It starts from a seeded random method order and cyclically rotates that order by repetition; every attempt records the complete order and its position.

## Preflight and plan

Install the complete environment and run the repository checks before applying a topology:

```bash
python3 -m venv .venv-wsl
source .venv-wsl/bin/activate
python -m pip install -U pip setuptools wheel
python -m pip install -e '.[rl,quic,test]'
python -m pip check
python -m pytest -q
python -m compileall -q sacf_rl
python -m sacf_rl doctor
git diff --check
test -z "$(git status --porcelain)"
```

Before generating any local model or experiment output, keep the generated
artifact root outside the repository or exclude it in this clone.  This is
required because every applied run fails closed on untracked files:

```bash
grep -qxF '/artifacts/' .git/info/exclude || printf '/artifacts/\n' >> .git/info/exclude
git check-ignore -q artifacts/new-formal-evidence
test -z "$(git status --porcelain)"
```

The clone-local rule leaves the repository `.gitignore` unchanged.  Publish
finalized evidence explicitly after the run; do not expose an active output
root to Git status while measurements are in progress.

Freeze BC, PPO and an active registry-selected OfflineQ candidate before planning. The runner hashes model directories, state schema/statistics, action schema, config bytes and commit into stable task identities. Absolute model paths are retained as provenance but are excluded from task identity, so moving the same frozen bundle into WSL2 does not renumber tasks.

Generate the full plan without measurements:

```bash
python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_full.yaml \
  --output artifacts/full-matrix-plan \
  --ppo-model-dir artifacts/models/frozen/bc-ppo-v3/ppo \
  --bc-model-path artifacts/models/frozen/bc-ppo-v3/bc/bc_model.pt \
  --candidate-registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <active-candidate-id>
```

Inspect `full_matrix_plan.json`, `analysis_only_oracle_plan.json`, `storage_plan.json`, `model_freeze_manifest.json`, `environment.json`, and `git_state.json`. The storage estimate includes reusable source payloads, structured per-block reserve, QUIC qlog reserve and a safety factor. Applied execution enforces this estimate as a hard free-space gate. Increase the floor with `--minimum-free-gib` when operational policy requires it.

## Seven-profile capability validation

Before any transfer timing run, validate the complete profile catalogue on the
owned three-namespace topology. The validator applies every segment with a
recorded deterministic seed, reads both router egress qdiscs, runs an active
ping probe, honours the configured segment duration, and verifies cleanup after
each profile. It never creates a performance CSV and labels its output
`capability_validation_only`.

```bash
export SACF_TC_BINARY=/root/research/toolchains/iproute2-6.18.0/tc/tc
sudo --preserve-env=PATH,SACF_TC_BINARY .venv-wsl/bin/python \
  scripts/validate_wsl2_netem_profiles.py \
  --output artifacts/netem_validation/run-001 \
  --hold-full-duration
```

Each profile directory contains `requested_profile.yaml`, per-segment JSON,
`qdisc_before.txt`, `qdisc_during.txt`, `qdisc_after.txt`, `probe.jsonl`,
`cleanup.txt`, and a content manifest. All seven entries in the root
`summary.json` must be `PASS` before protocol smoke tests begin.

## Applied stages and recovery

Use a new output directory for each stage:

```bash
sudo --preserve-env=PATH,SACF_TC_BINARY .venv-wsl/bin/python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_smoke.yaml \
  --output artifacts/smoke-matrix/run-001 --apply \
  --ppo-model-dir artifacts/models/frozen/bc-ppo-v3/ppo \
  --bc-model-path artifacts/models/frozen/bc-ppo-v3/bc/bc_model.pt \
  --candidate-registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <active-candidate-id>
```

After smoke acceptance, repeat with medium and full configs. Transfers remain serial within one topology. A committed attempt lives under `attempts/<task-key>/attempt-NNNN/`; `attempt.json` and its attempt manifest are immutable. Failures and timeouts remain in `failures.json`. A retry gets a new attempt number and cannot overwrite the first failure.

Formal WSL configurations use `secure_random` transfer keys. Deterministic
test keys are limited to protocol fixtures and cannot pass candidate evidence
construction or support a security claim.

Resume only with the same output, commit, config, models, schemas,
dependency/platform binding, and `--timeout-s`. The timeout is frozen into the
full-plan hash and every deployable task key. A resume or retry that changes it
fails before topology creation or transfer execution:

```bash
sudo --preserve-env=PATH,SACF_TC_BINARY .venv-wsl/bin/python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_full.yaml \
  --output artifacts/full-matrix/run-001 --apply --resume \
  --ppo-model-dir artifacts/models/frozen/bc-ppo-v3/ppo \
  --bc-model-path artifacts/models/frozen/bc-ppo-v3/bc/bc_model.pt \
  --candidate-registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <active-candidate-id>
```

This skips successful task keys and leaves prior failures untouched. Add `--retry-failed` to create new attempts for failed effective tasks. `--start-index N` uses the immutable global task index. `--only-profile`, `--only-transport`, `--only-method`, `--only-size`, and `--only-content` filter the full plan without changing task keys. Do not combine outputs from different frozen bindings.

## Inactive CQL evaluation across TLS and QUIC

An inactive candidate needs a separate held-out capability for each transport.
Issue the two capabilities explicitly:

```bash
python -m sacf_rl offline-authorize-evaluation \
  --registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <candidate-id> --transport tls --explicit-authorization
python -m sacf_rl offline-authorize-evaluation \
  --registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <candidate-id> --transport quic --explicit-authorization
```

Run the dedicated candidate-evaluation configuration twice, each into a new
root, selecting one transport and supplying its matching authorization hash.
The configuration uses the three held-out dynamic profiles, 100 MiB mixed and
incompressible payloads, and two repetitions. Its 12 conditions per transport
are long enough to expose every planned network segment; the joint bundle has
24 paired candidate/FCST rows and exceeds the fixed 20-sample gate minimum.

```bash
sudo --preserve-env=PATH,SACF_TC_BINARY .venv-wsl/bin/python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_candidate_evaluation.yaml \
  --output artifacts/candidate-eval/tls --apply --only-transport tls \
  --timeout-s 300 \
  --candidate-registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <candidate-id> \
  --candidate-evaluation-authorization-hash <tls-hash>

sudo --preserve-env=PATH,SACF_TC_BINARY .venv-wsl/bin/python -m sacf_rl linux-netem \
  --config sacf_rl/configs/experiment_wsl_candidate_evaluation.yaml \
  --output artifacts/candidate-eval/quic --apply --only-transport quic \
  --timeout-s 300 \
  --candidate-registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <candidate-id> \
  --candidate-evaluation-authorization-hash <quic-hash>
```

After both applied runs complete, build one joint bundle:

```bash
python -m sacf_rl offline-build-bundle \
  --registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id <candidate-id> \
  --run-root artifacts/candidate-eval/tls --authorization-hash <tls-hash> \
  --run-root artifacts/candidate-eval/quic --authorization-hash <quic-hash> \
  --output artifacts/candidate-eval/evaluation-bundle.json
```

Each evaluation task must have exactly one successful `attempt-0000`; do not
use `--retry-failed` on either promotion-evidence root. Preserve any failed
root and run the complete transport scope again under a new output root.
The builder fully verifies each immutable root, requires identical candidate,
code, config, split, evaluator, pinned-FCST, project/security and timeout
bindings, rejects duplicate condition pairs, and domain-hashes the child run
manifests. The bundle then
passes through `offline-gate` and the evidence-specific manual
`offline-promote` command. General deployment continues to require ACTIVE.

## Rebuildable statistics

The effective view selects the first completed attempt for a task; if no attempt completed, it retains the latest failure. `per_transfer.csv`, `per_block.csv`, `attempts.csv`, `summary.csv`, `paired_comparisons.csv`, `action_timeline.csv`, `report.md`, and paper tables are rebuilt from immutable attempts. Completion rate and capped mean include failed/time-out tasks; the cap is read only from the frozen plan timeout and must match every effective transfer row. Fields prefixed `success_` use completed tasks only and include median, Q1, Q3, nearest-rank p95, mean, sample standard deviation and a percentile bootstrap confidence interval. Paired comparisons use identical condition hashes and report missing pairs, completion-rate deltas, paired timing deltas and a paired bootstrap interval. Safety tables expose unknown evidence, ineligible claims and predictable test keys rather than treating absent evidence as proof. Dynamic-adaptation tables include only transfers that crossed the required profile phases; exclusions are counted separately.

Received payloads are deleted only after destination/source SHA-256 equality is established, and the cleanup result is recorded. Source bytes are reused across paired methods for the same scenario. CSV, JSON, per-attempt evidence, qdisc validation, failure records and manifests remain retained. `paper_claims.md` is an evidence index and deliberately generates no performance-superiority prose.
