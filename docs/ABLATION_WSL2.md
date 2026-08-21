# Strict ablation-only campaign

The campaign keeps the frozen state/action schemas, duration reward, PPO, and
CQL artifacts unchanged. `Reference` is Guarded-CQL. Every deployable variant
changes one inference-time component:

| Variant | Intervention | Real netns/TLS/QUIC |
|---|---|---|
| No-History | Keep only the latest history row; older rows become canonical padding | yes |
| No-Safety-Mask | Replace the hard mask with the schema-wide test mask | **no; surrogate test sandbox only** |
| No-RiskGuard | Execute the frozen CQL policy directly as OfflineQ; hard mask retained | yes |
| No-CQL | Use frozen PPO under the same Guarded controller | yes |
| Fixed-Fragment | Clamp the hard-safe mask to 64 KiB fragments | yes |
| Fixed-Compression | Clamp the hard-safe mask to compression ID 0 | yes |
| Fixed-Crypto | Clamp the hard-safe mask to AES-256-GCM | yes |
| No-content-feature | Occlude entropy and compressibility inputs | yes |
| No-protocol-telemetry | Occlude measured protocol/network inputs | yes |

The clamp is an intersection with the SafetyShield mask. It can remove actions
and cannot add one. Input occlusion preserves vector size, dtype, feature order,
normalization statistics, and schema hash. No ablation retrains a model.
Before writing an execution schedule or journal, the campaign loads both
frozen state artifacts, requires the current v3 feature contract, requires
identical PPO/CQL normalization statistics, validates their freeze-manifest
schema/reward bindings, and validates the PPO OOD detector against the same
contract. Version-2 or internally inconsistent artifacts fail this preflight.

After the framework commit is clean and both model families are frozen, create
a dry plan. The campaign root must be outside the repository or listed in the
clone-local `.git/info/exclude`; this keeps generated evidence out of Git's
formal clean-worktree check without changing the shared `.gitignore` policy.

```bash
printf '/artifacts/ablation-full/\n' >> .git/info/exclude
git check-ignore -q artifacts/ablation-full
```

Then run:

```bash
python -m sacf_rl.ablations run \
  --config sacf_rl/configs/ablation_wsl_full.yaml \
  --output artifacts/ablation-full \
  --ppo-model-dir artifacts/models/frozen/bc-ppo-v3/ppo \
  --candidate-registry-root artifacts/models/frozen/candidate-registry \
  --candidate-id CANDIDATE_ID
```

Add `--apply` only after the full main matrix has passed. Filters such as
`--only-profile mixed_mobile`, `--only-transport tls`, and `--only-size 100`
support a preflight. `--resume` continues only the unfinished prefix of the
same frozen schedule. Completed parent invocations are neither journaled nor
called again. One trailing `started` invocation is reconciled with the child
runner under `--resume` using its original attempt number when a child root
exists. If the crash preceded the child's output-directory creation, that child
is started once inside the same parent attempt. A directory created before its
immutable child plan is preserved under `recovery_quarantine/` with a tree
hash, then the same parent attempt starts from a clean child root. A parent
`failed` terminal, a
non-prefix/conflicting journal, or `--retry-failed` is rejected; rerun the
complete balanced sequence under a new output root instead.

The runner freezes `real_execution_schedule.json` before measurement. It
hash-orders the selected profile/transport/size/content/repetition units,
creates a hash-permuted base variant order, then applies a cyclic Latin
rotation to each exact repetition unit. Every child invocation is constrained
by `--only-repetition` and executes one repetition. Across the schedule, every
deployable variant occupies each order position equally when the unit count is
divisible by nine; otherwise position counts differ by at most one.
`real_execution_journal.json` records the actual invocation order and binds
each invocation to its unit ID, repetition, variant position, canonical
AblationSpec hash, and schedule hash.
A child invocation that completed its selected transfer remains a completed
order unit even when that transfer's result is failed or timed out; the failed
transfer evidence is retained and is not selectively retried in this root.

The final files are:

- `ablation_per_transfer.csv`
- `ablation_per_block.csv`
- `paired_ablation_raw.csv`
- `paired_ablation.csv`
- `ablation_manifest.json`
- `real_execution_schedule.json`
- `real_execution_journal.json`

Rows bind the canonical AblationSpec hash, variant, Guarded-CQL reference,
execution commit, model-training commit, execution-order evidence, and
base/effective action-mask hashes. Every imported transfer/block row must also
match its planned model-binding, current action/state/reward hashes, and frozen
normalization hash. Each completed transfer also carries a
content hash over its ordered base/effective mask trace. `paired_ablation_raw.csv`
contains a stable pair-key hash, the reference and variant task identities,
both spec identities, both mask-trace hashes, and their condition-level order
positions for the exact repetition unit.
Paired summaries remain stratified by TLS and QUIC; the two protocols are never
pooled. Failed and timed-out transfers remain in the per-transfer and raw-pair
evidence.

`No-Safety-Mask` runs automatically as a separate frozen-CQL surrogate
campaign under `surrogate_runs/no_safety_mask/`. Its plan has no transport
execution path. It does include an explicit target-transport condition for
each selected TLS/QUIC matrix cell, which drives only the surrogate transport
model and the v3 transport-indicator features. The execution environment
refuses every non-surrogate backend and
uses an all-ones proposal mask while retaining the frozen CQL model, bound OOD
detector, RiskGuard, FCST fallback, and an unchanged SafetyShield for
counterfactual evaluation. RiskGuard may replace a proposal before the
surrogate transition; the raw proposal remains available for the mask-removal
analysis. The plan freezes the validated project configuration and derives an
application-policy projection from its `required_application` capabilities and
application-profile allowlist. The projection admits only the `NONE` transport
profile and asserts no TLS/QUIC capability or evidence. Project-config, source
policy, and projected-policy hashes are carried into the plan and result rows.
The separate outputs are:

- `no_safety_mask_per_transfer.csv`
- `no_safety_mask_per_block.csv`
- `no_safety_mask_failed_conditions.csv`
- `no_safety_mask_attempts.csv`
- `no_safety_mask_summary.json`
- `manifest.json`

Each block records the proposed, baseline, and executed actions; RiskGuard
reasons; base/effective mask hashes; whether the proposal violates the base
mask; and the exact `failed_conditions` returned by SafetyShield. The summary
reports proposal counts, counterfactual unsafe-proposal counts/rates,
RiskGuard interventions, and both reason distributions. These files use
`result_class=surrogate_counterfactual_policy_probe`,
`real_protocol_executed=false`, and
`real_security_event_measurement=not_applicable_no_real_transport`. They contain
no real-security-violation metric and are never pooled with WSL2 TLS/QUIC rows.
