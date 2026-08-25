"""Command-line interface for capability checks and reproducible workflows."""

from __future__ import annotations

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
import random
import sys
from typing import Sequence

import yaml

from sacf_rl.common.capabilities import detect_capabilities
from sacf_rl.common.config import load_project_config
from sacf_rl.common.hashing import sha256_file
from sacf_rl.common.jsonlog import JsonEventLogger
from sacf_rl.common.optional_dependencies import require_optional
from sacf_rl.data_plane.key_provider import DeterministicTestKeyProvider, SecureRandomKeyProvider
from sacf_rl.data_plane.models import ApplicationCryptoProfile, BlockConfig, TransportSecurityProfile
from sacf_rl.data_plane.pipeline import LoopbackTransferEngine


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
    security_policy = config.security_policy.with_test_crypto(args.allow_mock)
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
            security_policy=security_policy,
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
        if args.deterministic_test_key:
            public_seed = int.from_bytes(hashlib.sha256(args.run_id.encode("utf-8")).digest(), "big")
            key_material = DeterministicTestKeyProvider(public_seed).provide(transfer_id=args.run_id)
        else:
            key_material = SecureRandomKeyProvider().provide(transfer_id=args.run_id)
        if args.backend == "tls":
            from sacf_rl.experiments.tls_transfer import run_tls_loopback_transfer

            protocol_report = run_tls_loopback_transfer(
                args.source,
                args.output,
                artifact_dir=artifact_dir,
                superblock_size=superblock_size,
                compression_levels=config.compression_levels,
                file_key=key_material.key,
                security_policy=security_policy,
                decision=decision,
            )
        else:
            require_optional("aioquic", feature="QUIC transfer", extra="quic")
            from sacf_rl.experiments.quic_transfer import run_quic_loopback_transfer

            protocol_report = run_quic_loopback_transfer(
                args.source,
                args.output,
                artifact_dir=artifact_dir,
                superblock_size=superblock_size,
                compression_levels=config.compression_levels,
                file_key=key_material.key,
                security_policy=security_policy,
                decision=decision,
            )
        payload = protocol_report.to_dict()
        payload["key_provenance"] = key_material.provenance.to_dict()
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
    environment = raw.get("environment")
    if not isinstance(environment, dict):
        raise ValueError("RL config requires an environment mapping")
    training_profiles = environment.get("training_profiles")
    evaluation_profiles = environment.get("evaluation_profiles")
    if not isinstance(training_profiles, list) or not isinstance(evaluation_profiles, list):
        raise ValueError("RL config requires training_profiles and evaluation_profiles")
    overlap = set(training_profiles) & set(evaluation_profiles)
    if overlap:
        raise ValueError(f"training/evaluation network profiles must be disjoint: {sorted(overlap)}")
    training_sizes = environment.get("training_file_sizes_bytes")
    evaluation_sizes = environment.get("evaluation_file_sizes_bytes")
    if not isinstance(training_sizes, list) or not isinstance(evaluation_sizes, list):
        raise ValueError("RL config requires training_file_sizes_bytes and evaluation_file_sizes_bytes")
    size_overlap = set(training_sizes) & set(evaluation_sizes)
    if size_overlap:
        raise ValueError(f"training/evaluation file sizes must be disjoint: {sorted(size_overlap)}")
    for split in ("training", "evaluation"):
        transports = environment.get(f"{split}_transports")
        if (
            not isinstance(transports, list)
            or not transports
            or not all(isinstance(value, str) for value in transports)
            or set(transports) != {"tcp_tls13", "quic_v1_tls13"}
        ):
            raise ValueError(
                f"environment.{split}_transports must cover tcp_tls13 and quic_v1_tls13"
            )
    return raw


def _network_profiles_path() -> Path:
    return Path(__file__).resolve().parent / "configs" / "network_profiles.yaml"


def _make_env_factory(
    profile_name: str | None,
    settings: dict[str, object],
    seed: int,
    *,
    split: str,
):
    from sacf_rl.rl.env import RewardConfig, SafeACFEnv
    from sacf_rl.rl.network import load_network_profiles
    from sacf_rl.rl.scenarios import ScenarioSampler

    profiles = load_network_profiles(_network_profiles_path())
    if profile_name is not None and profile_name not in profiles:
        raise ValueError(f"unknown network profile: {profile_name}")
    environment = settings["environment"]
    reward = settings["reward"]
    if not isinstance(environment, dict) or not isinstance(reward, dict):
        raise ValueError("RL config requires environment and reward mappings")
    reward_config = RewardConfig(**{key: float(value) for key, value in reward.items()})
    if split not in {"training", "evaluation"}:
        raise ValueError("RL environment split must be training or evaluation")
    prefix = split
    configured_profiles = environment.get(f"{prefix}_profiles")
    file_sizes = environment.get(f"{prefix}_file_sizes_bytes")
    content_types = environment.get(f"{prefix}_content_types")
    transports = environment.get(f"{prefix}_transports")
    if not isinstance(configured_profiles, list) or not all(isinstance(value, str) for value in configured_profiles):
        raise ValueError(f"environment.{prefix}_profiles must be a string list")
    if not isinstance(file_sizes, list) or not all(isinstance(value, int) for value in file_sizes):
        raise ValueError(f"environment.{prefix}_file_sizes_bytes must be an integer list")
    if not isinstance(content_types, list) or not all(isinstance(value, str) for value in content_types):
        raise ValueError(f"environment.{prefix}_content_types must be a string list")
    if not isinstance(transports, list) or not all(isinstance(value, str) for value in transports):
        raise ValueError(f"environment.{prefix}_transports must be a string list")
    if profile_name is not None and profile_name not in configured_profiles:
        raise ValueError(f"profile override {profile_name!r} is outside the {split} split")
    profile_names = [profile_name] if profile_name is not None else configured_profiles
    sampler = ScenarioSampler(
        profiles,
        profile_names=profile_names,
        file_sizes_bytes=file_sizes,
        content_types=content_types,
        transports=transports,
        split=split,
    )

    def factory(episode_seed: int = seed) -> SafeACFEnv:
        initial = sampler.sample(episode_seed)
        return SafeACFEnv(
            network_profile=initial.network_profile,
            file_size_bytes=initial.file_size_bytes,
            superblock_size=int(environment["superblock_size"]),
            compressibility=initial.compressibility,
            entropy_bits=initial.entropy_bits,
            seed=episode_seed,
            reward_config=reward_config,
            scenario_sampler=sampler,
        )

    factory.scenario_manifest = sampler.manifest()  # type: ignore[attr-defined]
    return factory


def _train(args: argparse.Namespace) -> int:
    require_optional("sb3_contrib", feature="RL training", extra="rl")
    from sacf_rl.control_plane.baselines import ACFETeacherPolicy
    from sacf_rl.rl.behavior_cloning import train_behavior_cloning
    from sacf_rl.rl.dataset import collect_teacher_dataset
    from sacf_rl.rl.training import calibrate_state_builder, train_maskable_ppo

    settings = _load_rl_settings(args.config)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    seeded_factory = _make_env_factory(args.profile, settings, args.seed, split="training")
    result: dict[str, object] = {
        "mode": args.mode,
        "output": str(output),
        "scenario_manifest": seeded_factory.scenario_manifest,  # type: ignore[attr-defined]
    }
    ppo_raw = settings["ppo"]
    if not isinstance(ppo_raw, dict):
        raise ValueError("RL config requires ppo mapping")
    calibration = calibrate_state_builder(
        lambda: seeded_factory(),
        seed=args.seed,
        episodes=int(ppo_raw["normalization_episodes"]),
    )

    def normalized_teacher_factory(episode_seed: int):
        env = seeded_factory(episode_seed)
        env.state_builder = calibration.builder.clone(frozen=True)
        return env

    if args.mode in {"all", "bc"}:
        dataset = collect_teacher_dataset(
            normalized_teacher_factory,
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
            state_stats_hash=calibration.builder.stats_hash,
            state_builder=calibration.builder,
        )
        result["behavior_cloning"] = {
            field: getattr(bc, field)
            for field in bc.__dataclass_fields__
        }
    if args.mode in {"all", "ppo"}:
        training = train_maskable_ppo(
            lambda: seeded_factory(),
            output / "ppo",
            total_timesteps=args.timesteps,
            seed=args.seed,
            learning_rate=float(ppo_raw["learning_rate"]),
            n_steps=int(args.n_steps or ppo_raw["n_steps"]),
            batch_size=int(args.batch_size or ppo_raw["batch_size"]),
            gamma=float(ppo_raw["gamma"]),
            gae_lambda=float(ppo_raw["gae_lambda"]),
            policy_layers=tuple(int(value) for value in ppo_raw["policy_layers"]),
            n_envs=int(args.n_envs or ppo_raw["n_envs"]),
            normalization_episodes=int(ppo_raw["normalization_episodes"]),
            normalization_calibration=calibration,
        )
        result["ppo"] = {
            field: getattr(training, field)
            for field in training.__dataclass_fields__
        }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    require_optional("sb3_contrib", feature="RL evaluation", extra="rl")
    from sacf_rl.rl.training import evaluate_maskable_ppo, load_maskable_ppo

    settings = _load_rl_settings(args.config)
    seeded_factory = _make_env_factory(args.profile, settings, args.seed, split="evaluation")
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
    require_optional("sb3_contrib", feature="experiment runner", extra="rl")
    from sacf_rl.experiments.runner import ExperimentRunner

    if getattr(args, "cql_model_dir", None) is not None:
        raise ValueError(
            "direct --cql-model-dir execution is disabled; register, gate, and activate the candidate first"
        )
    if args.candidate_id is not None and args.candidate_registry_root is None:
        raise ValueError("--candidate-id requires --candidate-registry-root")
    candidate_id = None
    if args.candidate_registry_root is not None:
        from sacf_rl.online.registry import CandidateRegistry

        registry = CandidateRegistry(args.candidate_registry_root)
        candidate_id = registry.active_id if args.candidate_id is None else args.candidate_id
        if candidate_id is None:
            raise ValueError("candidate registry has no active candidate")
        registry.model_directory(candidate_id, require_active=True)

    result = ExperimentRunner(
        args.config,
        artifact_root=args.artifact_root,
        ppo_model_dir=args.ppo_model_dir,
        bc_model_path=args.bc_model_path,
        candidate_registry_root=args.candidate_registry_root,
        candidate_id=candidate_id,
        ood_detector_path=args.ood_detector_path,
        project_config_path=args.project_config,
    ).run()
    print(json.dumps(
        {field: getattr(result, field) for field in result.__dataclass_fields__},
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ))
    return 0


def _offline_learn(args: argparse.Namespace) -> int:
    """Train and register one conservative offline-RL candidate asynchronously."""

    from sacf_rl.online.buffer import TrajectoryBuffer

    records = TrajectoryBuffer.load_jsonl(args.trajectories)
    if len(records) < 2:
        raise ValueError("offline RL candidate training requires at least two transitions")
    buffer = TrajectoryBuffer(capacity=max(len(records), 1))
    for record in records:
        buffer.append(record)
    minimum_records = args.minimum_records or len(records)
    if len(records) < minimum_records:
        raise ValueError(
            f"trajectory file has {len(records)} records; minimum_records={minimum_records}"
        )
    require_optional("torch", feature="offline RL candidate training", extra="rl")
    from sacf_rl.control_plane.state import StateBuilder
    from sacf_rl.online.learner import AsyncOfflineRLLearner, train_conservative_offline_q
    from sacf_rl.online.registry import CandidateRegistry
    from sacf_rl.online.trajectory_lineage import load_formal_export_manifest

    trajectory_manifest = None
    if args.trajectory_manifest is not None:
        trajectory_manifest = load_formal_export_manifest(
            args.trajectory_manifest,
            dataset_path=args.trajectories,
            records=records,
            require_source=True,
        )
    if args.require_formal_export and trajectory_manifest is None:
        raise ValueError(
            "--require-formal-export requires a validated --trajectory-manifest"
        )
    registry = CandidateRegistry(args.registry_root)
    state_builder = None if args.state_schema is None else StateBuilder.load(args.state_schema)
    trainer = partial(
        train_conservative_offline_q,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        conservative_weight=args.conservative_weight,
        seed=args.seed,
        validation_fraction=args.validation_fraction,
        state_builder=state_builder,
        trajectory_manifest=trajectory_manifest,
    )
    learner = AsyncOfflineRLLearner(
        buffer,
        registry,
        minimum_records=max(minimum_records, 2),
        trainer=trainer,
    )
    learner.start()
    try:
        candidate_id = learner.submit(parent_id=args.parent_id)
        if candidate_id is None:
            raise RuntimeError("offline learner did not accept the candidate request")
        completed = learner.wait_completed(timeout_s=args.timeout_s)
        if completed != candidate_id:
            detail = learner.last_error or "training timed out"
            raise RuntimeError(f"offline candidate training failed: {detail}")
    finally:
        learner.stop()
    record = registry.get(candidate_id)
    print(json.dumps({
        "candidate_id": record.candidate_id,
        "status": record.status.value,
        "model_dir": record.model_dir,
        "records": len(records),
        "reward_action_field": record.metadata.get("reward_action_field"),
        "uses_reward": record.metadata.get("uses_reward"),
        "uses_next_state": record.metadata.get("uses_next_state"),
        "reward_schema_hash": record.reward_schema_hash,
        "state_stats_hash": record.state_stats_hash,
        "split_manifest_hash": record.metadata.get("split_manifest_hash"),
        "formal_trajectory_export": record.metadata.get("formal_trajectory_export"),
        "trajectory_manifest_hash": record.metadata.get("trajectory_manifest_hash"),
        "manual_gate_required": True,
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _offline_gate(args: argparse.Namespace) -> int:
    """Import paired raw evidence and run the standard gate."""

    from sacf_rl.online.lifecycle import ShadowLifecycle
    from sacf_rl.online.registry import CandidateRegistry

    registry = CandidateRegistry(args.registry_root)
    lifecycle = ShadowLifecycle(registry)
    evidence = lifecycle.import_evaluation_bundle(args.candidate_id, args.evaluation_bundle)
    decision = lifecycle.evaluate_candidate(args.candidate_id, evidence)
    record = registry.get(args.candidate_id)
    print(json.dumps({
        "candidate_id": args.candidate_id,
        "evidence_hash": evidence.evidence_hash,
        "evidence_path": evidence.relative_path,
        "gate": decision.to_dict(),
        "status": record.status.value,
        "active_id": registry.active_id,
        "model_dir": str(registry.model_directory(args.candidate_id)),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _offline_authorize_evaluation(args: argparse.Namespace) -> int:
    """Issue one explicit, transport-scoped capability for an inactive candidate."""

    from sacf_rl.online.registry import CandidateRegistry

    registry = CandidateRegistry(args.registry_root)
    authorization = registry.authorize_candidate_evaluation(
        args.candidate_id,
        execution_scope="linux_three_namespace_netem",
        domain_label="held_out",
        transport=args.transport,
        explicit_authorization=bool(args.explicit_authorization),
    )
    print(json.dumps(authorization.to_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _offline_build_bundle(args: argparse.Namespace) -> int:
    """Build one canonical gate bundle from one or more verified run roots."""

    from sacf_rl.online.evaluation_builder import (
        build_evaluation_bundle_from_runs,
        write_evaluation_bundle,
    )
    from sacf_rl.online.registry import CandidateRegistry

    if len(args.run_root) != len(args.authorization_hash):
        raise ValueError(
            "--run-root and --authorization-hash must be supplied the same number of times"
        )
    registry = CandidateRegistry(args.registry_root)
    bundle = build_evaluation_bundle_from_runs(
        registry,
        tuple(zip(args.run_root, args.authorization_hash, strict=True)),
        candidate_id=args.candidate_id,
    )
    write_evaluation_bundle(args.output, bundle)
    print(json.dumps({
        "candidate_id": bundle.candidate_id,
        "candidate_model_hash": bundle.candidate_model_hash,
        "paired_rows": len(bundle.candidate_rows),
        "run_roots": [str(path.resolve()) for path in args.run_root],
        "run_manifest_hash": bundle.run_manifest_hash,
        "evidence_hash": bundle.evidence_hash,
        "output": str(args.output.resolve()),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _offline_promote(args: argparse.Namespace) -> int:
    """Activate one approved candidate after evidence-specific human approval."""

    from sacf_rl.online.evidence import is_sha256
    from sacf_rl.online.lifecycle import ShadowLifecycle
    from sacf_rl.online.registry import CandidateRegistry

    evidence_hash = args.evidence_hash
    if not is_sha256(evidence_hash):
        raise ValueError("--evidence-hash must be a lowercase SHA-256 digest")
    registry = CandidateRegistry(args.registry_root)
    record = registry.get(args.candidate_id)
    if record.evidence_hash != evidence_hash:
        raise ValueError("manual approval evidence hash differs from the candidate gate record")
    promoted = ShadowLifecycle(registry).promote(
        args.candidate_id,
        manual_approval=True,
    )
    print(json.dumps({
        "candidate_id": promoted.candidate_id,
        "evidence_hash": promoted.evidence_hash,
        "status": promoted.status.value,
        "active_id": registry.active_id,
        "model_dir": str(registry.model_directory(promoted.candidate_id, require_active=True)),
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def _linux_netem(args: argparse.Namespace) -> int:
    from sacf_rl.experiments.linux_netem_runner import run

    if getattr(args, "cql_model_dir", None) is not None:
        raise ValueError(
            "direct --cql-model-dir execution is disabled; register, gate, and activate the candidate first"
        )
    if args.candidate_registry_root is not None:
        from sacf_rl.online.registry import CandidateRegistry

        registry = CandidateRegistry(args.candidate_registry_root)
        evaluation_authorization = getattr(
            args, "candidate_evaluation_authorization_hash", None
        )
        if evaluation_authorization is not None:
            if args.candidate_id is None:
                raise ValueError(
                    "candidate evaluation requires an explicit --candidate-id"
                )
            # The Linux runner validates this scoped capability against the
            # candidate, held-out domain and selected transport. Evaluation is
            # deliberately allowed before promotion, so ACTIVE is not required
            # at this outer dispatch layer.
        else:
            args.candidate_id = (
                registry.active_id if args.candidate_id is None else args.candidate_id
            )
            if args.candidate_id is None:
                raise ValueError("candidate registry has no active candidate")
            registry.model_directory(args.candidate_id, require_active=True)
    payload = run(args)
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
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
    train.add_argument("--profile", default=None, help="optional single-profile override")
    train.add_argument("--mode", choices=("all", "bc", "ppo"), default="all")
    train.add_argument("--seed", type=int, default=20260729)
    train.add_argument("--teacher-episodes", type=int, default=8)
    train.add_argument("--bc-epochs", type=int, default=20)
    train.add_argument("--timesteps", type=int, default=4096)
    train.add_argument("--n-steps", type=int, default=None)
    train.add_argument("--batch-size", type=int, default=None)
    train.add_argument("--n-envs", type=int, default=None)
    train.set_defaults(handler=_train)

    evaluate = subparsers.add_parser("evaluate", help="evaluate a schema-validated MaskablePPO model")
    evaluate.add_argument("--model-dir", type=Path, required=True)
    evaluate.add_argument("--config", type=Path)
    evaluate.add_argument("--profile", default=None, help="optional single-profile override")
    evaluate.add_argument("--episodes", type=int, default=5)
    evaluate.add_argument("--seed", type=int, default=20260829)
    evaluate.set_defaults(handler=_evaluate)

    experiment = subparsers.add_parser("experiment", help="run the source-backed surrogate and real-protocol matrix")
    experiment.add_argument("--config", type=Path, required=True)
    experiment.add_argument("--project-config", type=Path)
    experiment.add_argument("--artifact-root", type=Path, default=Path("artifacts/experiments"))
    experiment.add_argument("--ppo-model-dir", type=Path)
    experiment.add_argument("--bc-model-path", type=Path)
    experiment.add_argument("--candidate-registry-root", type=Path)
    experiment.add_argument("--candidate-id", default=None, help="defaults to the active registry candidate")
    experiment.add_argument("--ood-detector-path", type=Path)
    experiment.set_defaults(handler=_experiment)

    offline = subparsers.add_parser(
        "offline-learn",
        help="train and register a reward-driven conservative offline-RL candidate",
    )
    offline.add_argument("--trajectories", type=Path, required=True)
    offline.add_argument(
        "--trajectory-manifest",
        type=Path,
        help="canonical manifest emitted by the formal complete-matrix exporter",
    )
    offline.add_argument(
        "--require-formal-export",
        action="store_true",
        help="refuse training unless trajectory bytes have complete formal lineage",
    )
    offline.add_argument("--registry-root", type=Path, required=True)
    offline.add_argument("--minimum-records", type=int, default=None)
    offline.add_argument("--epochs", type=int, default=40)
    offline.add_argument("--learning-rate", type=float, default=0.001)
    offline.add_argument("--gamma", type=float, default=0.99)
    offline.add_argument("--conservative-weight", type=float, default=1.0)
    offline.add_argument("--validation-fraction", type=float, default=0.2)
    offline.add_argument("--state-schema", type=Path, help="frozen StateBuilder JSON used to create observations")
    offline.add_argument("--seed", type=int, default=20260729)
    offline.add_argument("--timeout-s", type=float, default=300.0)
    offline.add_argument("--parent-id", default=None)
    offline.set_defaults(handler=_offline_learn)

    authorize = subparsers.add_parser(
        "offline-authorize-evaluation",
        help="issue an explicit held-out TLS or QUIC evaluation capability",
    )
    authorize.add_argument("--registry-root", type=Path, required=True)
    authorize.add_argument("--candidate-id", required=True)
    authorize.add_argument("--transport", choices=("tls", "quic"), required=True)
    authorize.add_argument(
        "--explicit-authorization",
        action="store_true",
        help="required acknowledgement that an inactive candidate will execute in the isolated evaluator",
    )
    authorize.set_defaults(handler=_offline_authorize_evaluation)

    bundle = subparsers.add_parser(
        "offline-build-bundle",
        help="verify one or more real held-out run roots and build a canonical gate bundle",
    )
    bundle.add_argument("--registry-root", type=Path, required=True)
    bundle.add_argument("--candidate-id", required=True)
    bundle.add_argument("--run-root", type=Path, action="append", required=True)
    bundle.add_argument("--authorization-hash", action="append", required=True)
    bundle.add_argument("--output", type=Path, required=True)
    bundle.set_defaults(handler=_offline_build_bundle)

    gate = subparsers.add_parser(
        "offline-gate",
        help="verify paired raw evaluation evidence and record an approval decision",
    )
    gate.add_argument("--registry-root", type=Path, required=True)
    gate.add_argument("--candidate-id", required=True)
    gate.add_argument(
        "--evaluation-bundle",
        type=Path,
        required=True,
        help="single paired raw candidate/baseline EvaluationBundle JSON",
    )
    gate.set_defaults(handler=_offline_gate)

    promote = subparsers.add_parser(
        "offline-promote",
        help="manually activate an approved candidate bound to a reviewed evidence hash",
    )
    promote.add_argument("--registry-root", type=Path, required=True)
    promote.add_argument("--candidate-id", required=True)
    promote.add_argument(
        "--evidence-hash",
        required=True,
        help="evidence_hash emitted by the successful offline-gate command",
    )
    promote.set_defaults(handler=_offline_promote)

    netem = subparsers.add_parser(
        "linux-netem",
        help="dry-run or execute the privileged three-namespace TLS/QUIC matrix",
    )
    netem.add_argument("--config", type=Path, required=True)
    netem.add_argument("--project-config", type=Path)
    netem.add_argument("--output", type=Path, required=True)
    netem.add_argument("--apply", action="store_true")
    netem.add_argument("--topology-prefix", default="sacf")
    netem.add_argument("--profiles", nargs="*")
    netem.add_argument("--resume", action="store_true")
    netem.add_argument("--retry-failed", action="store_true")
    netem.add_argument("--start-index", type=int, default=0)
    netem.add_argument("--only-profile", nargs="+")
    netem.add_argument("--only-transport", nargs="+")
    netem.add_argument("--only-method", nargs="+")
    netem.add_argument("--only-size", nargs="+", type=int)
    netem.add_argument("--only-content", nargs="+")
    netem.add_argument("--only-repetition", nargs="+", type=int)
    netem.add_argument("--ppo-model-dir", type=Path)
    netem.add_argument("--bc-model-path", type=Path)
    netem.add_argument("--candidate-registry-root", type=Path)
    netem.add_argument(
        "--candidate-id",
        default=None,
        help="registry candidate ID; must be active unless an evaluation authorization is supplied",
    )
    netem.add_argument("--candidate-evaluation-authorization-hash")
    netem.add_argument("--ood-detector-path", type=Path)
    netem.add_argument(
        "--auto-rollback-active-candidate",
        action="store_true",
        help="allow Guarded risk triggers to CAS-rollback the selected active candidate",
    )
    netem.add_argument("--timeout-s", type=float, default=300.0)
    netem.add_argument("--minimum-free-gib", type=float, default=0.0)
    netem.add_argument("--qlog-reserve-ratio", type=float)
    netem.add_argument("--structured-bytes-per-block", type=int)
    netem.add_argument("--disk-safety-factor", type=float)
    netem.add_argument("--bootstrap-replicates", type=int, default=2000)
    netem.set_defaults(handler=_linux_netem)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute one CLI command and convert validation errors to useful exits."""

    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.handler(args))
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"error: {exc}\n")
