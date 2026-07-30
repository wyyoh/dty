"""Command-line interface for capability checks and reproducible workflows."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import secrets
import sys
from typing import Sequence

import yaml

from sacf_rl.common.capabilities import detect_capabilities
from sacf_rl.common.config import load_project_config
from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.jsonlog import JsonEventLogger
from sacf_rl.data_plane.models import ApplicationCryptoProfile, BlockConfig, TransportSecurityProfile
from sacf_rl.data_plane.pipeline import LoopbackTransferEngine
from sacf_rl.control_plane.baselines import ACFETeacherPolicy
from sacf_rl.rl.behavior_cloning import train_behavior_cloning
from sacf_rl.rl.dataset import collect_teacher_dataset
from sacf_rl.rl.env import RewardConfig, SafeACFEnv
from sacf_rl.rl.network import load_network_profiles
from sacf_rl.rl.training import evaluate_maskable_ppo, load_maskable_ppo, train_maskable_ppo
from sacf_rl.experiments.quic_transfer import run_quic_loopback_transfer
from sacf_rl.experiments.tls_transfer import run_tls_loopback_transfer
from sacf_rl.experiments.runner import ExperimentRunner


def _doctor(args: argparse.Namespace) -> int:
    config = load_project_config(args.config)
    report = {
        "status": "ok",
        "config": config.to_dict(),
        "capabilities": detect_capabilities().to_dict(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _generate_data(args: argparse.Namespace) -> int:
    if args.size_mib <= 0:
        raise ValueError("--size-mib must be positive")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    remaining = args.size_mib * 1024 * 1024
    chunk_size = 1024 * 1024
    with output.open("wb") as stream:
        while remaining:
            length = min(chunk_size, remaining)
            if args.kind == "compressible":
                prefix = f"sacf-rl-seed={args.seed};".encode("ascii")
                data = (prefix * (length // len(prefix) + 1))[:length]
            else:
                data = rng.randbytes(length)
            stream.write(data)
            remaining -= length
    print(json.dumps({
        "output": str(output),
        "size_bytes": output.stat().st_size,
        "sha256": sha256_file(output),
        "seed": args.seed,
        "kind": args.kind,
    }, indent=2, sort_keys=True))
    return 0


def _transfer(args: argparse.Namespace) -> int:
    config = load_project_config(args.config)
    profile = ApplicationCryptoProfile(args.crypto)
    selected = BlockConfig(
        compression_id=args.compression,
        fragment_size=args.fragment_size,
        crypto_profile=profile,
        config_version=1,
        key_epoch=0,
    )
    superblock_size = args.superblock_size or config.superblock_size
    decision = lambda _block_id, _plaintext: selected
    if args.backend == "loopback":
        engine = LoopbackTransferEngine(
            superblock_size=superblock_size,
            compression_levels=config.compression_levels,
            transport_profile=TransportSecurityProfile.NONE,
            real_experiment=not args.allow_mock,
        )
        if args.events is None:
            report = engine.transfer(args.source, args.output, decision=decision, file_id=args.file_id)
        else:
            with JsonEventLogger(args.events, args.run_id, "loopback") as logger:
                report = engine.transfer(
                    args.source,
                    args.output,
                    decision=decision,
                    file_id=args.file_id,
                    logger=logger,
                )
        payload = report.to_dict()
    else:
        if profile is ApplicationCryptoProfile.MOCK_AEAD:
            raise ValueError("MOCK_AEAD is forbidden on real protocol backends")
        artifact_dir = args.artifact_dir or (Path(args.output).parent / f"{args.backend}-artifacts")
        file_key = random.Random(args.run_id).randbytes(32) if args.deterministic_test_key else secrets.token_bytes(32)
        if args.backend == "tls":
            protocol_report = run_tls_loopback_transfer(
                args.source,
                args.output,
                artifact_dir=artifact_dir,
                superblock_size=superblock_size,
                compression_levels=config.compression_levels,
                file_key=file_key,
                decision=decision,
            )
        else:
            protocol_report = run_quic_loopback_transfer(
                args.source,
                args.output,
                artifact_dir=artifact_dir,
                superblock_size=superblock_size,
                compression_levels=config.compression_levels,
                file_key=file_key,
                decision=decision,
            )
        payload = protocol_report.to_dict()
        if args.events is not None:
            with JsonEventLogger(args.events, args.run_id, args.backend) as logger:
                logger.log("protocol_transfer_complete", **payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _load_rl_settings(path: Path | None) -> dict[str, object]:
    config_path = path or Path(__file__).resolve().parent / "configs" / "rl.yaml"
    with config_path.open("r", encoding="utf-8") as stream:
        raw = yaml.safe_load(stream)
    if not isinstance(raw, dict) or raw.get("schema_version") != 1:
        raise ValueError("unsupported RL configuration schema")
    return raw


def _network_profiles_path() -> Path:
    return Path(__file__).resolve().parent / "configs" / "network_profiles.yaml"


def _make_env_factory(profile_name: str, settings: dict[str, object], seed: int):
    profiles = load_network_profiles(_network_profiles_path())
    if profile_name not in profiles:
        raise ValueError(f"unknown network profile: {profile_name}")
    environment = settings["environment"]
    reward = settings["reward"]
    if not isinstance(environment, dict) or not isinstance(reward, dict):
        raise ValueError("RL config requires environment and reward mappings")
    reward_config = RewardConfig(**{key: float(value) for key, value in reward.items()})

    def factory(episode_seed: int = seed) -> SafeACFEnv:
        return SafeACFEnv(
            network_profile=profiles[profile_name],
            file_size_bytes=int(environment["file_size_bytes"]),
            superblock_size=int(environment["superblock_size"]),
            compressibility=float(environment["compressibility"]),
            entropy_bits=float(environment["entropy_bits"]),
            seed=episode_seed,
            reward_config=reward_config,
        )

    return factory


def _train(args: argparse.Namespace) -> int:
    settings = _load_rl_settings(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    seeded_factory = _make_env_factory(args.profile, settings, args.seed)
    result: dict[str, object] = {"mode": args.mode, "output": str(output)}
    if args.mode in {"all", "bc"}:
        dataset = collect_teacher_dataset(
            lambda episode_seed: seeded_factory(episode_seed),
            ACFETeacherPolicy(),
            episodes=args.teacher_episodes,
            seed=args.seed,
            output_path=output / "teacher_trajectories.jsonl",
        )
        result["teacher"] = dataset.__dict__ if hasattr(dataset, "__dict__") else {
            "records": dataset.records,
            "episodes": dataset.episodes,
            "mean_reward": dataset.mean_reward,
            "mean_duration_s": dataset.mean_duration_s,
            "security_violations": dataset.security_violations,
            "output_path": dataset.output_path,
        }
        bc = train_behavior_cloning(
            output / "teacher_trajectories.jsonl",
            output / "bc",
            epochs=args.bc_epochs,
            seed=args.seed,
        )
        result["behavior_cloning"] = {
            field: getattr(bc, field)
            for field in bc.__dataclass_fields__
        }
    if args.mode in {"all", "ppo"}:
        ppo_raw = settings["ppo"]
        if not isinstance(ppo_raw, dict):
            raise ValueError("RL config requires ppo mapping")
        training = train_maskable_ppo(
            lambda: seeded_factory(args.seed),
            output / "ppo",
            total_timesteps=args.timesteps,
            seed=args.seed,
            learning_rate=float(ppo_raw["learning_rate"]),
            n_steps=args.n_steps,
            batch_size=args.batch_size,
        )
        result["ppo"] = {
            field: getattr(training, field)
            for field in training.__dataclass_fields__
        }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    settings = _load_rl_settings(args.config)
    seeded_factory = _make_env_factory(args.profile, settings, args.seed)
    probe = seeded_factory(args.seed)
    model, metadata = load_maskable_ppo(args.model_dir, probe)
    probe.close()
    episodes = evaluate_maskable_ppo(
        model,
        lambda episode_seed: seeded_factory(episode_seed),
        seeds=[args.seed + index for index in range(args.episodes)],
    )
    payload = {
        "model_metadata": metadata,
        "episodes": [
            {field: getattr(episode, field) for field in episode.__dataclass_fields__}
            for episode in episodes
        ],
        "mean_reward": sum(episode.reward for episode in episodes) / len(episodes),
        "mean_elapsed_s": sum(episode.elapsed_s for episode in episodes) / len(episodes),
        "security_violations": sum(episode.security_violations for episode in episodes),
        "illegal_actions": sum(episode.illegal_actions for episode in episodes),
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _experiment(args: argparse.Namespace) -> int:
    result = ExperimentRunner(
        args.config,
        artifact_root=args.artifact_root,
        ppo_model_dir=args.ppo_model_dir,
        bc_model_path=args.bc_model_path,
    ).run()
    print(json.dumps(
        {field: getattr(result, field) for field in result.__dataclass_fields__},
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ))
    return 0


def _deferred(command: str) -> int:
    print(
        json.dumps({
            "status": "unavailable",
            "command": command,
            "reason": "component is not registered yet; complete the corresponding implementation stage",
        }),
        file=sys.stderr,
    )
    return 2


def build_parser() -> argparse.ArgumentParser:
    """Build the public command tree."""

    parser = argparse.ArgumentParser(prog="sacf-rl")
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="report runtime and security capabilities")
    doctor.add_argument("--config", type=Path)
    doctor.set_defaults(handler=_doctor)

    generate = subparsers.add_parser("generate-data", help="create deterministic evaluation data")
    generate.add_argument("--output", type=Path, required=True)
    generate.add_argument("--size-mib", type=int, required=True)
    generate.add_argument("--seed", type=int, default=20260729)
    generate.add_argument("--kind", choices=("compressible", "random"), default="compressible")
    generate.set_defaults(handler=_generate_data)

    transfer = subparsers.add_parser("transfer", help="execute a hash-verified loopback data-plane transfer")
    transfer.add_argument("--source", type=Path, required=True)
    transfer.add_argument("--output", type=Path, required=True)
    transfer.add_argument("--backend", choices=("loopback", "tls", "quic"), default="loopback")
    transfer.add_argument("--config", type=Path)
    transfer.add_argument("--superblock-size", type=int)
    transfer.add_argument("--compression", type=int, choices=(0, 1, 2, 3), default=2)
    transfer.add_argument("--fragment-size", type=int, default=65536)
    transfer.add_argument(
        "--crypto",
        choices=tuple(profile.value for profile in ApplicationCryptoProfile),
        default=ApplicationCryptoProfile.AES_256_GCM.value,
    )
    transfer.add_argument("--allow-mock", action="store_true", help="allow MOCK_AEAD for test-only runs")
    transfer.add_argument("--file-id", default=None)
    transfer.add_argument("--events", type=Path)
    transfer.add_argument("--artifact-dir", type=Path)
    transfer.add_argument("--deterministic-test-key", action="store_true", help="test-only reproducible per-run key; never logged")
    transfer.add_argument("--run-id", default="manual-loopback")
    transfer.set_defaults(handler=_transfer)

    train = subparsers.add_parser("train", help="collect teacher data, train BC, and/or train MaskablePPO")
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--config", type=Path)
    train.add_argument("--profile", default="mixed_mobile")
    train.add_argument("--mode", choices=("all", "bc", "ppo"), default="all")
    train.add_argument("--seed", type=int, default=20260729)
    train.add_argument("--teacher-episodes", type=int, default=8)
    train.add_argument("--bc-epochs", type=int, default=20)
    train.add_argument("--timesteps", type=int, default=4096)
    train.add_argument("--n-steps", type=int, default=128)
    train.add_argument("--batch-size", type=int, default=64)
    train.set_defaults(handler=_train)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a schema-validated MaskablePPO model")
    evaluate.add_argument("--model-dir", type=Path, required=True)
    evaluate.add_argument("--config", type=Path)
    evaluate.add_argument("--profile", default="bandwidth_drop")
    evaluate.add_argument("--episodes", type=int, default=5)
    evaluate.add_argument("--seed", type=int, default=20260829)
    evaluate.set_defaults(handler=_evaluate)

    experiment = subparsers.add_parser("experiment", help="run the source-backed surrogate and real-protocol matrix")
    experiment.add_argument("--config", type=Path, required=True)
    experiment.add_argument("--artifact-root", type=Path, default=Path("artifacts/experiments"))
    experiment.add_argument("--ppo-model-dir", type=Path)
    experiment.add_argument("--bc-model-path", type=Path)
    experiment.set_defaults(handler=_experiment)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one CLI command and convert validation errors to useful exits."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
