# CQL and WSL2 audit

## Algorithm identity

The method named OfflineQ/CQL is a masked discrete conservative Q-learning
implementation. It is separate from behavioral cloning. Every accepted
training record contains:

```text
observation
action_mask
executed_action_id
reward
next_observation
next_action_mask
terminated / truncated
action, state, statistics, and reward schema hashes
scenario and split identities
```

For the receiver-confirmed duration objective, the transition validator
requires `reward == -duration_s`. Reward is always attributed to the action
that actually executed. A Shadow proposal or an action rejected by SafetyShield
or RiskGuard is audit metadata and cannot be used as the reward-generating
action.

For a batch transition, training computes a legal-action-masked next-state
maximum and the TD target

```text
y = r + gamma * (1 - done) * max_a' Q_target(s', a')
```

and combines the executed-action TD loss with

```text
alpha * (logsumexp_a Q(s, a) - Q(s, executed_action))
```

over legal current actions. The artifact records the trainer name, gamma,
conservative weight, reward-action field, split manifest, schema hashes, losses,
and the fact that unexecuted proposals were excluded from reward loss. A model
that lacks these bindings is rejected as an unsupported candidate.

## Training and deployment boundary

CQL training is offline and asynchronous with respect to data collection; the
formal matrix never changes model weights. BC, PPO, CQL, and OOD artifacts are
frozen before measurement. Each freeze manifest binds the Git state, training
configuration, seed, complete artifact tree, action/state/statistics/reward
schemas, development split, and primary model hash. Loading recomputes the
manifest and rejects mutation.

Normal real-protocol execution accepts only an ACTIVE candidate selected from
the registry. A filesystem path or caller-selected model hash cannot bypass the
registry in the public WSL2 endpoint.

Cold-start evaluation of an inactive candidate uses a narrower capability:

1. Register the frozen candidate without activating it.
2. Explicitly authorize one `held_out` transport domain at a time for
   `linux_three_namespace_netem`.
3. Pass the content-addressed authorization hash into the final namespace
   client process. TLS and QUIC use separate immutable run roots because each
   capability authorizes exactly one transport.
4. Run candidate and pinned FCST baseline rows on identical condition IDs
   within each transport.
5. Construct one joint canonical bundle from both verified run manifests, transfer rows,
   block receipts, endpoint evidence, schema/model hashes, and authorization
   records.
6. Import the bundle, apply the fixed gate, review its evidence hash, and
   promote manually.

The authorization cannot be used for in-domain, extrapolation, localhost,
surrogate, another transport, another model, or general deployment. Promotion
does not occur from synthetic unit-test fixtures or summary metrics supplied in
isolation.

## Runtime semantics

- OfflineQ proposes and executes the CQL action after hard masking.
- Shadow may obtain its proposal from CQL, but always executes FCST. Its reward
  belongs to FCST and its transfer time measures baseline plus control overhead.
- Guarded prefers the authorized/active CQL proposal when present. It needs
  baseline history for its context and may execute FCST during cold start,
  illegal-action rejection, OOD, or degradation risk.
- SafetyShield is independent of learned scores and reward. Application crypto
  and live TLS/QUIC transport evidence are checked before a block can execute.
- Receiver authentication, decoding, or hash failures terminate the transfer
  and remain failures. They are not converted into favorable rewards.

The 1 MiB smoke verifies wiring but cannot demonstrate multi-block adaptation.
The required Guarded behavior check uses at least 100 MiB with the formal 4 MiB
superblock size on `mixed_mobile`, separately for TLS and QUIC. Evidence must
show multiple decisions and receiver-confirmed transitions, including state and
mask hashes, baseline/proposed/executed actions, fallback reason, OOD score,
inference latency, reward, and transport telemetry.

## Claims permitted by this audit

The code structure supports the name “masked discrete CQL” because it consumes
reward-bearing transitions, forms a TD target, applies a conservative Q penalty,
and masks illegal actions. This audit alone establishes no throughput or
completion-time improvement. Such claims require the completed, paired WSL2
real-protocol matrix and must be made within each transport, with failures and
timeouts retained. Shadow results cannot support a learned-policy speedup claim,
and an analysis-only Oracle cannot be reported as a real network method.
