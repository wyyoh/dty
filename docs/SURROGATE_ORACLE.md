# Analysis-only surrogate Oracle

`scripts/run_surrogate_oracle.py` turns the Oracle entries in a frozen Linux
matrix plan into a separate model-output artifact. It never dispatches a TCP,
TLS, QUIC, namespace, or netem process and never reads an attempt directory,
`per_transfer.csv`, `per_block.csv`, qlog, qdisc observation, or future network
telemetry.

For every selected planned condition, the runner verifies the source experiment
configuration, Git commit, action/state schemas, network-profile timeline,
content seed, and canonical condition identity. At each superblock boundary it
enumerates the complete hard-mask-approved action set, previews every candidate
with a side-effect-free clone of the deterministic surrogate, selects minimum
predicted block duration with action ID as the tie break, and commits only the
selected branch. Candidate previews are retained in `oracle_candidates.csv`.

The semantics are `per_superblock_all_legal_action_preview_v1`. This is a
model-aided analysis reference. It is not a deployable controller, a global
proof of optimality over all action sequences, or a real-protocol upper bound.
The planned `tls`/`quic` value is retained as a reporting stratum. The current
surrogate models a reliable byte stream and does not claim to reproduce all
protocol-specific TLS/TCP or QUIC behavior.

The calibration file
`sacf_rl/configs/surrogate_oracle_calibration.yaml` separates empirically
anchored framing/pipeline coefficients from explicit analytical assumptions.
The runner verifies every calibration evidence hash before evaluation. It also
hashes the relevant implementation files, the network-profile catalog and each
profile timeline.

Run after producing a clean, commit-bound matrix plan:

```bash
python scripts/run_surrogate_oracle.py \
  --matrix-plan artifacts/full-matrix/<run-id>/full_matrix_plan.json \
  --analysis-plan artifacts/full-matrix/<run-id>/analysis_only_oracle_plan.json \
  --experiment-config sacf_rl/configs/experiment_wsl_full.yaml \
  --network-profiles sacf_rl/configs/network_profiles.yaml \
  --oracle-config sacf_rl/configs/surrogate_oracle_calibration.yaml \
  --project-config sacf_rl/configs/default.yaml \
  --repository-root . \
  --output artifacts/full-matrix/<run-id>/surrogate-oracle
```

The output is published atomically and contains:

- `oracle_candidates.csv`: every legal preview at every boundary;
- `oracle_per_block.csv`: selected surrogate branch and state/mask hashes;
- `oracle_per_transfer.csv`: one completed model-output row per planned Oracle condition;
- `oracle_summary.csv`: independent surrogate-only grouped statistics and deterministic bootstrap intervals;
- `oracle_provenance.json`: plan, configuration, Git, schema, calibration, evidence and input-boundary bindings;
- `oracle_environment.json`: execution environment labelled as model output;
- `oracle_report.md`: interpretation boundary;
- `oracle_manifest.json`: content-addressed file inventory.

Every CSV row carries `analysis_only=True`, `oracle_kind=surrogate_oracle`,
`measurement_class=surrogate_model_output`, `network_execution=not_executed`,
and `real_protocol_executed=False`. `oracle_summary.csv` rejects real-protocol
rows. These files must not be merged into WSL2 real-protocol performance tables.
