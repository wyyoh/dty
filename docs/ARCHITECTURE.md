# SACF-RL architecture

## Component boundaries

The data plane turns a file into independently recoverable superblocks, compresses each block, fragments the compressed bytes, applies application-layer protection, transports frames, reassembles them, verifies authentication, decompresses, and validates the final SHA-256. A configuration version binds every frame to one superblock decision.

The control plane observes read-only protocol and host signals. `StateBuilder` produces a fixed float32 history. A policy proposes a stable action ID. `SafetyShield` recomputes legality at the boundary and rejects unavailable or unsafe profiles. `RiskGuard` can execute a deterministic fallback. The transport stack retains sole control over congestion control and negotiated TLS/QUIC ciphers.

The learning plane has two explicit paths. Teacher records support behavior-cloning initialization, and MaskablePPO trains in randomized surrogate environments with the same legality mask. Real executions produce complete V3 transitions containing current state, executed action, reward, next state, terminal flag, current and next masks, behavior identity, scenario identity, and schema/statistics hashes. The asynchronous candidate learner applies masked discrete CQL only to executed actions. Shadow proposals remain audit evidence and never inherit the reward of the baseline action that ran. Each CQL artifact includes a candidate-bound OOD detector. Registry activation requires integrity-checked artifacts, paired evaluation evidence, a passing gate and manual promotion.

The experiment plane owns run IDs, immutable resolved configs, environment metadata, raw JSON events, normalized CSV outputs, and reports. Simulation and real-protocol backends expose the same telemetry contract so their evidence remains distinguishable.

## Decision timing

One decision is permitted only at an independent superblock boundary. The default size is 4 MiB, with 1, 2, 4, and 8 MiB supported. For real TLS/QUIC sessions, the receiver authenticates, decodes, writes and flushes a block before returning a `BlockReceipt`. The sender then closes the transition with measured duration and transport telemetry and chooses the next block. Training runs outside the transfer thread. Inference has a deadline; timeout selects the fallback.

## Evidence boundaries

Surrogate, localhost protocol validation, remote unshaped validation, and Linux three-namespace netem are distinct execution scopes. The general experiment runner never substitutes localhost rows for a configuration that requests Linux netem. The privileged Linux runner records topology validation and qdisc state before producing performance CSV files.
