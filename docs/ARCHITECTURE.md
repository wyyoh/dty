# SACF-RL architecture

## Component boundaries

The data plane turns a file into independently recoverable superblocks, compresses each block, fragments the compressed bytes, applies application-layer protection, transports frames, reassembles them, verifies authentication, decompresses, and validates the final SHA-256. A configuration version binds every frame to one superblock decision.

The control plane observes read-only protocol and host signals. `StateBuilder` produces a fixed float32 history. A policy proposes a stable action ID. `SafetyShield` recomputes legality at the boundary and rejects unavailable or unsafe profiles. `RiskGuard` can execute a deterministic fallback. The transport stack retains sole control over congestion control and negotiated TLS/QUIC ciphers.

The learning plane consumes recorded trajectories asynchronously. Teacher decisions support behavioral cloning; MaskablePPO consumes the same legality mask. Candidate models enter the registry and require an evaluation gate plus manual promotion. Shadow mode logs policy decisions while executing a baseline.

The experiment plane owns run IDs, immutable resolved configs, environment metadata, raw JSON events, normalized CSV outputs, and reports. Simulation and real-protocol backends expose the same telemetry contract so their evidence remains distinguishable.

## Decision timing

One decision is permitted only at an independent superblock boundary. The default size is 4 MiB, with 1, 2, 4, and 8 MiB supported. Training never blocks a transfer. Inference has a deadline; timeout selects the fallback.

