from __future__ import annotations

from pathlib import Path

from sacf_rl.rl.env import SafeACFEnv
from sacf_rl.rl.network import load_network_profiles
from sacf_rl.rl.scenarios import ScenarioSampler
from sacf_rl.cli import _load_rl_settings, _make_env_factory


def profiles():
    path = Path(__file__).resolve().parents[1] / "configs" / "network_profiles.yaml"
    return load_network_profiles(path)


def sampler(split: str = "training") -> ScenarioSampler:
    return ScenarioSampler(
        profiles(),
        profile_names=("stable_good", "bandwidth_drop") if split == "training" else ("burst_loss",),
        file_sizes_bytes=(1048576, 2097152, 4194304),
        content_types=("compressible", "mixed", "incompressible"),
        split=split,
    )


def test_same_episode_seed_replays_the_complete_randomized_scenario() -> None:
    source = sampler()
    first = source.sample(91)
    second = source.sample(91)
    assert first == second
    assert first.scenario_id == second.scenario_id
    assert first.network_profile.segments == second.network_profile.segments


def test_seedless_resets_advance_reproducibly_instead_of_replaying_one_episode() -> None:
    source = sampler()
    initial = source.sample(123)
    env = SafeACFEnv(
        network_profile=initial.network_profile,
        file_size_bytes=initial.file_size_bytes,
        superblock_size=1048576,
        compressibility=initial.compressibility,
        entropy_bits=initial.entropy_bits,
        seed=123,
        scenario_sampler=source,
    )
    _observation, first = env.reset()
    _observation, second = env.reset()
    assert first["seed"] == 123
    assert second["seed"] == 124
    assert first["scenario"]["scenario_id"] != second["scenario"]["scenario_id"]
    env.close()


def test_vector_environment_seed_streams_are_disjoint() -> None:
    source = sampler()
    observed: set[int] = set()
    for rank in range(4):
        initial = source.sample(100 + rank)
        env = SafeACFEnv(
            network_profile=initial.network_profile,
            file_size_bytes=initial.file_size_bytes,
            superblock_size=1048576,
            seed=100 + rank,
            episode_seed_stride=4,
            scenario_sampler=source,
        )
        for episode in range(3):
            _observation, info = env.reset(seed=100 + rank if episode == 0 else None)
            assert info["seed"] == 100 + rank + episode * 4
            assert info["seed"] not in observed
            observed.add(info["seed"])
        env.close()
    assert len(observed) == 12


def test_training_and_evaluation_partitions_have_distinct_profiles() -> None:
    training = sampler("training").manifest()
    evaluation = sampler("evaluation").manifest()
    assert set(training["profile_names"]).isdisjoint(evaluation["profile_names"])


def test_transport_capability_is_balanced_and_bound_to_scenario_identity() -> None:
    source = sampler()
    scenarios = [source.sample(seed) for seed in range(8)]
    assert [scenario.transport for scenario in scenarios] == [
        "tcp_tls13", "quic_v1_tls13",
        "tcp_tls13", "quic_v1_tls13",
        "tcp_tls13", "quic_v1_tls13",
        "tcp_tls13", "quic_v1_tls13",
    ]
    assert all(scenario.to_dict()["transport"] == scenario.transport for scenario in scenarios)
    assert source.manifest()["transports"] == ["tcp_tls13", "quic_v1_tls13"]
    assert len({scenario.scenario_id for scenario in scenarios}) == len(scenarios)


def test_surrogate_initial_and_outcome_use_sampled_transport_capability() -> None:
    source = sampler()
    initial = source.sample(1)
    env = SafeACFEnv(
        network_profile=initial.network_profile,
        file_size_bytes=initial.file_size_bytes,
        superblock_size=1048576,
        compressibility=initial.compressibility,
        entropy_bits=initial.entropy_bits,
        seed=1,
        scenario_sampler=source,
    )
    _observation, info = env.reset(seed=1)
    assert info["scenario"]["transport"] == "quic_v1_tls13"
    assert env.latest_snapshot.transport == "quic_v1_tls13"
    assert env.latest_snapshot.goodput_bps is None
    assert env.latest_snapshot.srtt_ms is None
    action = int(next(index for index, legal in enumerate(env.action_masks()) if legal))
    _observation, _reward, _terminated, _truncated, step_info = env.step(action)
    assert step_info["snapshot"]["transport"] == "quic_v1_tls13"
    assert step_info["snapshot"]["block_id"] == 1
    env.close()


def test_profile_override_cannot_cross_split() -> None:
    settings = _load_rl_settings(None)
    try:
        _make_env_factory("stable_good", settings, 1, split="evaluation")
    except ValueError as exc:
        assert "outside the evaluation split" in str(exc)
    else:
        raise AssertionError("evaluation accepted a training-only profile override")


def test_rl_config_rejects_overlapping_train_evaluation_file_sizes(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1] / "configs" / "rl.yaml"
    payload = source.read_text(encoding="utf-8").replace(
        "evaluation_file_sizes_bytes: [2097152, 8388608, 12582912]",
        "evaluation_file_sizes_bytes: [1048576, 8388608]",
    )
    config = tmp_path / "overlap.yaml"
    config.write_text(payload, encoding="utf-8")
    try:
        _load_rl_settings(config)
    except ValueError as exc:
        assert "file sizes must be disjoint" in str(exc)
    else:
        raise AssertionError("RL config accepted overlapping file-size domains")
