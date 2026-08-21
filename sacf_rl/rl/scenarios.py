"""Seeded domain randomization with explicit train/evaluation partitions."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import random
from typing import Mapping, Sequence

from sacf_rl.rl.network import NetworkConditions, NetworkProfile, NetworkSegment


@dataclass(frozen=True, slots=True)
class EpisodeScenario:
    scenario_id: str
    split: str
    seed: int
    source_profile: str
    transport: str
    network_profile: NetworkProfile
    profile_offset_s: float
    file_size_bytes: int
    compressibility: float
    entropy_bits: float
    cpu_load_fraction: float
    compression_throughput_scale: float
    crypto_throughput_scale: float

    def to_dict(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "split": self.split,
            "seed": self.seed,
            "source_profile": self.source_profile,
            "transport": self.transport,
            "profile_offset_s": self.profile_offset_s,
            "file_size_bytes": self.file_size_bytes,
            "compressibility": self.compressibility,
            "entropy_bits": self.entropy_bits,
            "cpu_load_fraction": self.cpu_load_fraction,
            "compression_throughput_scale": self.compression_throughput_scale,
            "crypto_throughput_scale": self.crypto_throughput_scale,
        }


class ScenarioSampler:
    """Map an episode seed to one reproducible randomized training scenario."""

    def __init__(
        self,
        profiles: Mapping[str, NetworkProfile],
        *,
        profile_names: Sequence[str],
        file_sizes_bytes: Sequence[int],
        content_types: Sequence[str],
        transports: Sequence[str] = ("tcp_tls13", "quic_v1_tls13"),
        split: str,
    ) -> None:
        if split not in {"training", "evaluation"}:
            raise ValueError("scenario split must be training or evaluation")
        if not profile_names or not file_sizes_bytes or not content_types or not transports:
            raise ValueError("scenario domains must be non-empty")
        missing = set(profile_names) - profiles.keys()
        if missing:
            raise ValueError(f"unknown scenario profiles: {sorted(missing)}")
        if any(size <= 0 for size in file_sizes_bytes):
            raise ValueError("scenario file sizes must be positive")
        allowed_content = {"compressible", "mixed", "incompressible"}
        if not set(content_types) <= allowed_content:
            raise ValueError("unsupported scenario content type")
        allowed_transports = {"tcp_tls13", "quic_v1_tls13"}
        if not set(transports) <= allowed_transports or len(set(transports)) != len(transports):
            raise ValueError("unsupported or duplicate scenario transport")
        self.profiles = dict(profiles)
        self.profile_names = tuple(profile_names)
        self.file_sizes_bytes = tuple(int(value) for value in file_sizes_bytes)
        self.content_types = tuple(content_types)
        self.transports = tuple(transports)
        self.split = split

    @staticmethod
    def _content(rng: random.Random, kind: str) -> tuple[float, float]:
        ranges = {
            "compressible": ((0.78, 0.96), (1.0, 3.2)),
            "mixed": ((0.35, 0.70), (4.2, 6.5)),
            "incompressible": ((0.0, 0.12), (7.3, 8.0)),
        }
        compressibility_range, entropy_range = ranges[kind]
        return rng.uniform(*compressibility_range), rng.uniform(*entropy_range)

    @staticmethod
    def _perturb(profile: NetworkProfile, rng: random.Random, seed: int) -> NetworkProfile:
        bandwidth_scale = rng.uniform(0.80, 1.20)
        delay_scale = rng.uniform(0.85, 1.25)
        loss_delta = rng.uniform(-0.005, 0.015)
        jitter_scale = rng.uniform(0.80, 1.30)
        segments: list[NetworkSegment] = []
        for segment in profile.segments:
            original = segment.conditions
            conditions = NetworkConditions(
                bandwidth_mbps=max(original.bandwidth_mbps * bandwidth_scale, 0.05),
                delay_ms=max(original.delay_ms * delay_scale, 0.0),
                loss_rate=min(max(original.loss_rate + loss_delta, 0.0), 0.95),
                jitter_ms=max(original.jitter_ms * jitter_scale, 0.0),
                reorder_rate=original.reorder_rate,
                duplicate_rate=original.duplicate_rate,
            )
            segments.append(NetworkSegment(segment.start_s, segment.end_s, conditions))
        return NetworkProfile(f"{profile.name}@{seed}", tuple(segments))

    def sample(self, seed: int) -> EpisodeScenario:
        if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
            raise ValueError("scenario seed must be a non-negative integer")
        rng = random.Random(seed ^ (0x51A7 if self.split == "training" else 0xE7A1))
        profile_name = rng.choice(self.profile_names)
        source_profile = self.profiles[profile_name]
        profile = self._perturb(source_profile, rng, seed)
        offset_limit = max(source_profile.duration_s * 0.8, 0.0)
        offset = rng.uniform(0.0, offset_limit)
        content_type = rng.choice(self.content_types)
        compressibility, entropy = self._content(rng, content_type)
        # Keep short sequential calibration/training streams balanced.  The
        # target capability is still seed-deterministic and is bound into the
        # scenario identity; it is never inferred from the backend name.
        transport = self.transports[seed % len(self.transports)]
        payload = {
            "split": self.split,
            "seed": seed,
            "profile": profile_name,
            "offset": round(offset, 9),
            "file_size": rng.choice(self.file_sizes_bytes),
            "content_type": content_type,
            "transport": transport,
        }
        scenario_id = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        return EpisodeScenario(
            scenario_id=scenario_id,
            split=self.split,
            seed=seed,
            source_profile=profile_name,
            transport=transport,
            network_profile=profile,
            profile_offset_s=offset,
            file_size_bytes=int(payload["file_size"]),
            compressibility=compressibility,
            entropy_bits=entropy,
            cpu_load_fraction=rng.uniform(0.0, 0.45),
            compression_throughput_scale=rng.uniform(0.70, 1.30),
            crypto_throughput_scale=rng.uniform(0.70, 1.30),
        )

    def manifest(self) -> dict[str, object]:
        return {
            "split": self.split,
            "profile_names": list(self.profile_names),
            "file_sizes_bytes": list(self.file_sizes_bytes),
            "content_types": list(self.content_types),
            "transports": list(self.transports),
            "transport_assignment": "episode_seed_modulo_balanced",
            "seeded": True,
            "profile_start_offset_randomized": True,
            "network_perturbations": ["bandwidth", "delay", "loss", "jitter"],
            "compute_perturbations": ["cpu_load", "compression_throughput", "crypto_throughput"],
        }
