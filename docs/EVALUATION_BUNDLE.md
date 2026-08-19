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

Before constructing the canonical rows, the trusted evaluator is responsible for rejecting any source run that is not a held-out Linux three-namespace netem execution. It must verify the transport/backend and domain label, the candidate `policy_version` and model hash, the FCST method identity, paired condition hashes, verified TLS/QUIC peer and forward-secrecy evidence, successful source/destination SHA-256 equality, and the run/config/code manifests. Surrogate, localhost, unshaped, incomplete, hash-mismatched, or falsely security-eligible deterministic-key rows must not be converted into promotion evidence. The current bundle schema records hashes supplied by that trusted evaluator; it does not provide an external attestation of those source checks.
