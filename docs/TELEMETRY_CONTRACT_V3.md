# Telemetry contract v3

## Decision boundary

Every policy observation represents one receiver-confirmed boundary: block
`k - 1` has completed and the policy is about to choose block `k`.  The reset
observation is boundary zero.  No block has completed there, so goodput,
effective framed rate, RTT and congestion-window observations are `null` in
both surrogate and real backends.  A missing value and a measured zero remain
distinct through the state missing mask.

`TelemetrySnapshot.block_id` is the number of completed blocks and the next
block index.  Snapshot rates describe only the previous completed block:

- `goodput_bps = confirmed_plain_bytes * 8 / receiver_confirmed_duration_s`
- `send_rate_bps = framed_wire_bytes * 8 / receiver_confirmed_duration_s`

`receiver_confirmed_duration_s` starts after policy selection and hard-policy
validation, then covers ConfigUpdate/ConfigAck, transform/framing, transport
delivery and BlockReceipt.  Policy inference latency is recorded separately in
the decision evidence.  End-to-end transfer time still includes inference, so
method-level completion statistics retain controller overhead while the
previous-block rate features and duration reward use the same data-plane
denominator in real and surrogate backends.

Per-block evidence keeps `block_id` as the zero-based ID of the block that was
executed.  Surrogate CSV rows store the following decision boundary separately
as `boundary_block_id`; a successful row therefore satisfies
`boundary_block_id == block_id + 1`.

## Learning-state core

State schema version 3 contains the following 16 features, in this exact order.
All values are available with the same meaning at the same boundary in the
surrogate, TCP/TLS and QUIC paths.

| Feature | Source and meaning |
| --- | --- |
| `progress_ratio` | Confirmed plaintext bytes divided by file bytes |
| `ack_ratio` | Confirmed plaintext bytes divided by sent plaintext bytes |
| `log_previous_block_goodput_bps` | Log-scaled previous-block goodput |
| `log_previous_block_effective_framed_rate_bps` | Log-scaled previous-block framed-wire rate |
| `srtt_s`, `min_rtt_s`, `rttvar_s` | Boundary transport RTT gauges, in seconds |
| `transport_tcp_tls`, `transport_quic_tls` | Target/actual transport capability; exactly one is set for transport-stratified scenarios |
| `log_cwnd_bytes` | Log-scaled congestion window at the boundary |
| `entropy_fraction`, `compressibility` | Content measurements available before the decision |
| `compression_id_fraction`, `fragment_size_fraction`, `crypto_security_fraction` | Configuration active at the boundary |
| `blocks_since_switch_fraction` | Completed-block cooldown state |

The scenario sampler assigns TCP/TLS and QUIC by episode-seed modulo over the
configured transport list.  Sequential normalization and training episodes are
balanced, and the target transport is included in the scenario ID and manifest.
The generic surrogate experiment matrix is also transport-stratified.  Each
configured `tls` or `quic` condition constructs a backend labelled
`tcp_tls13` or `quic_v1_tls13`, respectively; it never emits the all-zero
transport one-hot used by the legacy protocol-neutral surrogate label.

## Audit and guard evidence

The following snapshot fields do not enter the v3 learning state:

`bandwidth_estimate_bps`, `loss_rate`, `reorder_rate`, `duplicate_rate`,
`retransmissions`, `timeout_count`, `pto_count`, `bytes_in_flight`,
`peak_bytes_in_flight`, `pacing_rate_bps`, `delivery_rate_bps`,
`app_feedback_delay_ms`, `queue_delay_ms`, `cpu_percent`, `memory_mib`, codec
throughputs and failure counters.

They remain available where their source establishes a precise meaning.  Guard
logic may consume valid raw fields independently of the learning-state schema.
Unavailable or non-equivalent values are `null`.

- TCP `retransmissions` is the interval delta between consecutive
  `tcpi_total_retrans` boundary samples.  Missing samples and counter resets
  produce `null`.  The cumulative native counter remains in
  `transport_metrics` and the runtime audit record.
- `bytes_in_flight` is an instantaneous post-receipt boundary gauge.  The
  surrogate completes a reliable block with a measured/modelled value of zero;
  its interval peak is stored as `peak_bytes_in_flight` and in simulator audit
  metrics.
- Simulator profile capacity, model delivery rate and the pacing proxy remain
  under explicit `model_*` audit names.  They are not exposed as measured
  bandwidth, delivery or pacing telemetry.  Generic surrogate and Oracle
  per-block artifacts persist these values as canonical JSON under
  `simulator_audit_metrics`; Oracle candidate rows retain the corresponding
  preview evidence as well.
- The protocol-agnostic reliable-stream model does not label recovery as TCP
  RTO or QUIC PTO.  Both event counters are `null` in its snapshot; model
  counters remain in simulator audit metrics.
- aioquic 1.3 `_pto_count` is a backoff state.  It is preserved as
  `pto_backoff_count` in raw QUIC evidence and never emitted as `pto_count`.
- Host CPU and process RSS are stored as `host_cpu_percent` and
  `process_rss_mib`.  They do not populate per-block learning fields.
- The initial real transport probe is stored as `pre_transport_metrics`; the
  cold-start learning snapshot does not consume it.

ConfigUpdate-to-ConfigAck RTT, a cross-backend bandwidth EWMA and a stable QUIC
retransmission counter are outside v3.  Each requires a separately calibrated
and versioned contract before entering a later learning schema.

## Migration rule

Version 2 normalization files, BC/PPO models, CQL policies, OOD detectors and
frozen manifests are incompatible with version 3.  Loaders compare version,
feature order, state-schema hash and normalization hash and reject old
artifacts.  Version 3 requires new normalization statistics and complete
BC/PPO/CQL/OOD retraining; historical v2 results remain immutable evidence.
