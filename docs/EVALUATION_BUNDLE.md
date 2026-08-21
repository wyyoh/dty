# OfflineQ promotion evidence

`sacf-rl offline-gate` accepts one `--evaluation-bundle` JSON file. Two independent summary files are not accepted. The registry canonicalizes this object, stores it at `evidence/<evidence_hash>/bundle.json`, recomputes all metrics from its raw rows, and records both `evidence_hash` and `gate_config_hash`.

## Canonical schema

```json
{
  "format_version": 1,
  "candidate_id": "registry candidate id",
  "candidate_model_hash": "64 lowercase hexadecimal characters",
  "candidate_split_manifest_hash": "sha256",
  "baseline_artifact_hash": "sha256",
  "evaluator_manifest_hash": "sha256",
  "config_manifest_hash": "sha256",
  "code_manifest_hash": "sha256",
  "run_manifest_hash": "sha256",
  "candidate_rows": ["EvaluationRow", "... at least 20"],
  "baseline_rows": ["EvaluationRow", "... at least 20"]
}
```

Each `EvaluationRow` has exactly these fields:

```json
{
  "sample_id": "non-empty stable sample id",
  "condition_id": "non-empty canonical condition id",
  "network_profile": "held-out profile name",
  "seed": 9001,
  "episode_id": "held-out episode id",
  "group_id": "sha256 of canonical {network_profile, seed, episode_id}",
  "completed": true,
  "completion_s": 9.42,
  "security_violations": 0,
  "invalid_actions": 0,
  "hash_failures": 0,
  "authentication_failures": 0
}
```

Candidate and baseline arrays must contain the same unique `(sample_id, condition_id)` pairs and the same group for every pair. Durations must be finite and non-negative; failure fields must be non-negative integers. Evaluation groups, including the coarser `(network_profile, seed)` leakage domain, must be disjoint from every training and validation group in the candidate's canonical `split_manifest.json`.

`baseline_artifact_hash` is not chosen by the submitted bundle. A normal registry automatically pins `trusted_fcst_baseline_artifact_hash()`, which covers the bytes and relative paths of:

- `control_plane/actions.py`;
- `control_plane/baselines.py`;
- `configs/baselines.yaml`.

Only tests may override this identity through the explicitly named `test_only_trusted_baseline_artifact_hash` constructor argument.

## API sequence

```python
registry = CandidateRegistry(registry_root)
lifecycle = ShadowLifecycle(registry)
reference = lifecycle.import_evaluation_bundle(candidate_id, bundle_path)
decision = lifecycle.evaluate_candidate(candidate_id, reference)
if decision.passed:
    lifecycle.promote(candidate_id, manual_approval=True)
```

`record_gate` and `ShadowLifecycle.evaluate_candidate` accept only a registry-owned `EvidenceReference` or its content hash. They do not accept caller-computed `EvaluationMetrics`.

The CLI deliberately separates evaluation from activation. Run `offline-gate` first, review its decision and evidence hash, then run `offline-promote --evidence-hash <reviewed hash>`. The second command refuses an evidence hash that differs from the approved registry record.

## Trust boundary

The evaluator and registry storage are trusted local components. Canonical hashes prove that the imported rows, candidate artifacts, split and pinned FCST implementation have not changed after validation; hashes alone do not prove that a hostile evaluator measured the reported transfers. Keep the registry under restricted operating-system permissions. If evidence crosses an untrusted machine or operator boundary, add an external signature or append-only attestation service before treating promotion as a production authorization decision.

Use `online.evaluation_builder.build_evaluation_bundle` to verify one completed
Linux matrix root; that public single-root API retains the canonical 20-pair
minimum. The normal promotion path uses `build_evaluation_bundle_from_runs`
with exactly two distinct roots: one separately authorized TLS root and one
separately authorized QUIC root. Each child must contain the exact 24 selected
tasks (12 candidate/FCST pairs) from its registered scope. The joint builder
applies the 20-pair minimum only after the two fully verified children are
combined. It requires identical candidate, code, config, split, evaluator,
pinned-baseline, project-config, security-policy and timeout bindings, and it
rejects overlapping condition pairs.

The verifier checks the registered selection scope, incremental run and
attempt manifests, immutable client/server results, per-transfer/per-block
agreement, the clean Git-bound plan, `linux_three_namespace_netem` scope,
`held_out` domain, real TLS 1.3 or QUIC-TLS evidence, secure-random key
eligibility, source/destination hashes, complete receiver receipts,
reward-to-executed-action binding, exact FCST pairing, candidate
model/policy/reward identities, and separation from every training or
validation `(network_profile, seed)` group. Every selected task must have one
published `attempt-0000` success and no failed, timed-out, retry, partial or
unpublished attempt. A failed evaluation root is preserved and replaced with
a new root; it is not repaired with `--retry-failed` for promotion evidence.

An inactive CQL candidate is readable only through an explicit evaluation capability:

```python
authorization = registry.authorize_candidate_evaluation(
    candidate_id,
    execution_scope="linux_three_namespace_netem",
    domain_label="held_out",
    transport="tls",  # issue a separate capability for QUIC
    explicit_authorization=True,
)
```

The runner passes only the registry-owned `authorization_hash` across the process boundary and records it in both the candidate `per_transfer` row and `client.json`. The endpoint resolves it with `candidate_evaluation_model_directory`; it cannot use that capability after the record becomes approved or active. Deployment continues to use `model_directory(..., require_active=True)`. Test fixtures exercise this path but are not performance evidence.

The public workflow is `offline-authorize-evaluation` for TLS and QUIC,
two filtered `linux-netem --apply` runs, `offline-build-bundle`,
`offline-gate`, evidence review, and `offline-promote`.
