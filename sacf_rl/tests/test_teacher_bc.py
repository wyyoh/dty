from __future__ import annotations

from pathlib import Path

from sacf_rl.control_plane.actions import ActionCodec
from sacf_rl.control_plane.baselines import ACFETeacherPolicy
from sacf_rl.rl.behavior_cloning import load_behavior_cloning, train_behavior_cloning
from sacf_rl.rl.dataset import collect_teacher_dataset, load_teacher_dataset
from sacf_rl.rl.env import SafeACFEnv
from sacf_rl.rl.network import load_network_profiles


def profiles_path() -> Path:
    return Path(__file__).resolve().parents[1] / "configs" / "network_profiles.yaml"


def test_teacher_dataset_and_masked_behavior_cloning(tmp_path: Path) -> None:
    profile = load_network_profiles(profiles_path())["mixed_mobile"]

    def factory(seed: int) -> SafeACFEnv:
        return SafeACFEnv(
            network_profile=profile,
            file_size_bytes=3 * 1048576,
            superblock_size=1048576,
            seed=seed,
        )

    dataset_path = tmp_path / "teacher.jsonl"
    summary = collect_teacher_dataset(factory, ACFETeacherPolicy(), episodes=3, seed=100, output_path=dataset_path)
    assert summary.records == 9
    assert summary.security_violations == 0
    records = load_teacher_dataset(dataset_path)
    assert all(record.action_mask[record.teacher_action_id] for record in records)
    assert all(record.action_costs[record.teacher_action_id] is not None for record in records)

    metrics = train_behavior_cloning(dataset_path, tmp_path / "bc", epochs=3, batch_size=4, seed=100)
    assert metrics.validation_legal_rate == 1.0
    assert 0.0 <= metrics.validation_accuracy <= 1.0
    assert metrics.validation_mean_predicted_cost is not None
    network = load_behavior_cloning(
        tmp_path / "bc" / "bc_model.pt",
        codec=ActionCodec(),
        state_schema_hash=records[0].state_schema_hash,
    )
    assert network.training is False

