# SACF-RL experiment report — 20260729T131748Z-4d641c38

## Outcome

The run produced 22 completed/attempted transfer rows and 22 per-block rows. Recorded security violations: 0; recorded illegal actions: 0.

Surrogate results are model outputs. TCP/TLS and QUIC rows are actual localhost protocol executions. Unshaped localhost timings validate protocol behavior and are not weak-network performance claims.

## Summary

| Method | Backend | Profile | Size (MiB) | Data | Runs | Completion | Median s | P95 s | Mean goodput Mb/s |
|---|---|---|---:|---|---:|---:|---:|---:|---:|
| ACFE | surrogate | bandwidth_drop | 1 | mixed | 1 | 1.000 | 0.4041900740975438 | 0.4041900740975438 | 19.79266813481755 |
| ACFE | surrogate | mixed_mobile | 1 | mixed | 1 | 1.000 | 0.5778196211628795 | 0.5778196211628795 | 13.845151163090925 |
| BC | surrogate | bandwidth_drop | 1 | mixed | 1 | 1.000 | 0.39991982510931057 | 0.39991982510931057 | 20.004009548197192 |
| BC | surrogate | mixed_mobile | 1 | mixed | 1 | 1.000 | 0.5741991836383261 | 0.5741991836383261 | 13.932447533814333 |
| BDP | surrogate | bandwidth_drop | 1 | mixed | 1 | 1.000 | 7.09060496983734 | 7.09060496983734 | 1.1282535177225537 |
| BDP | surrogate | mixed_mobile | 1 | mixed | 1 | 1.000 | 7.279795091391049 | 7.279795091391049 | 1.0989320303068215 |
| FCST | quic_tls13_loopback | localhost_unshaped | 1 | incompressible | 1 | 1.000 | 0.9966826000018045 | 0.9966826000018045 | 8.026627534167362 |
| FCST | surrogate | bandwidth_drop | 1 | mixed | 1 | 1.000 | 0.4266961822278103 | 0.4266961822278103 | 18.748703019163298 |
| FCST | surrogate | mixed_mobile | 1 | mixed | 1 | 1.000 | 0.6445799504985847 | 0.6445799504985847 | 12.411183428544392 |
| FCST | tcp_tls13_loopback | localhost_unshaped | 1 | incompressible | 1 | 1.000 | 0.038916399935260415 | 0.038916399935260415 | 205.5688607709974 |
| Guarded | surrogate | bandwidth_drop | 1 | mixed | 1 | 1.000 | 0.4195800013043096 | 0.4195800013043096 | 19.066685674081555 |
| Guarded | surrogate | mixed_mobile | 1 | mixed | 1 | 1.000 | 0.6365241617580304 | 0.6365241617580304 | 12.568258175627804 |
| OfflinePPO | surrogate | bandwidth_drop | 1 | mixed | 1 | 1.000 | 0.42324410751203023 | 0.42324410751203023 | 18.90162168358743 |
| OfflinePPO | surrogate | mixed_mobile | 1 | mixed | 1 | 1.000 | 0.6407688151662835 | 0.6407688151662835 | 12.48500209537187 |
| Oracle | surrogate | bandwidth_drop | 1 | mixed | 1 | 1.000 | 0.39254042320425464 | 0.39254042320425464 | 20.38006668127852 |
| Oracle | surrogate | mixed_mobile | 1 | mixed | 1 | 1.000 | 0.5777319818144933 | 0.5777319818144933 | 13.84725141037589 |
| Sequential | surrogate | bandwidth_drop | 1 | mixed | 1 | 1.000 | 0.4000740927342271 | 0.4000740927342271 | 19.996296049378216 |
| Sequential | surrogate | mixed_mobile | 1 | mixed | 1 | 1.000 | 0.5748619124153566 | 0.5748619124153566 | 13.916385530547618 |
| Shadow | surrogate | bandwidth_drop | 1 | mixed | 1 | 1.000 | 0.4259779866751047 | 0.4259779866751047 | 18.780313185764772 |
| Shadow | surrogate | mixed_mobile | 1 | mixed | 1 | 1.000 | 0.6414946054006055 | 0.6414946054006055 | 12.47087650098647 |
| TTT | surrogate | bandwidth_drop | 1 | mixed | 1 | 1.000 | 0.4221958438932783 | 0.4221958438932783 | 18.948552231656315 |
| TTT | surrogate | mixed_mobile | 1 | mixed | 1 | 1.000 | 0.636265508225267 | 0.636265508225267 | 12.573367401785413 |

## Evidence files

- `resolved_config.yaml`: exact run matrix and seeds.
- `environment.json`: runtime capability and package metadata.
- `raw/events.jsonl`: append-only decision/transfer events.
- `per_block.csv`: actions, masks, reward components, telemetry, and durations.
- `per_transfer.csv`: completion, timing, integrity, fallback, and security totals.
- `summary.csv`: derived group statistics.
- `model_metadata.json`: copied schema/model metadata without secret keys.

## Reproduce

```powershell
& '.\.venv_route_b\Scripts\python.exe' -m sacf_rl experiment --config '.\sacf_rl\configs\experiment_smoke.yaml' --artifact-root '.\artifacts\experiments' --ppo-model-dir '<MODEL_DIR>' --bc-model-path '<BC_MODEL_PATH>'
```

The fixed seed controls generated content and policy evaluation. Real protocol certificates and file keys are ephemeral and never logged.
