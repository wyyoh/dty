from __future__ import annotations

from collections import Counter

from sacf_rl.experiments.matrix_plan import (
    ConditionSpec,
    build_matrix_plan,
    select_plan_tasks,
)


METHODS = (
    "FCST",
    "TTT",
    "Sequential",
    "ACFE",
    "BDP",
    "BC",
    "OfflinePPO",
    "OfflineQ",
    "Shadow",
    "Guarded",
)


def _condition(repetition: int, *, profile: str = "mixed_mobile") -> ConditionSpec:
    suffix = f"{profile}-{repetition}"
    return ConditionSpec(
        scenario_id=f"scenario-{suffix}",
        condition_hash=(f"{repetition + 1:064x}"[-64:]),
        network_profile=profile,
        transport="quic",
        file_size_mib=100,
        data_type="mixed",
        repetition=repetition,
        comparison_seed=1000 + repetition,
        domain_label="held_out",
    )


def test_full_plan_has_exact_deployable_and_analysis_only_counts() -> None:
    conditions = []
    index = 1
    for profile in (
        "stable_good",
        "stable_weak",
        "bandwidth_drop",
        "rtt_spike",
        "burst_loss",
        "recovery",
        "mixed_mobile",
    ):
        for transport in ("tls", "quic"):
            for size in (1, 10, 100):
                for data_type in ("compressible", "mixed", "incompressible"):
                    for repetition in range(8):
                        conditions.append(
                            ConditionSpec(
                                scenario_id=f"scenario-{index}",
                                condition_hash=f"{index:064x}"[-64:],
                                network_profile=profile,
                                transport=transport,
                                file_size_mib=size,
                                data_type=data_type,
                                repetition=repetition,
                                comparison_seed=index,
                                domain_label="mixed",
                            )
                        )
                        index += 1
    plan = build_matrix_plan(
        conditions,
        methods=METHODS,
        base_seed=20260729,
        git_commit="a" * 40,
        config_hash="b" * 64,
        model_binding_hashes={method: "c" * 64 for method in METHODS},
        action_schema_hash="d" * 64,
        state_schema_hash="e" * 64,
        state_stats_hash="f" * 64,
    )
    assert plan["scenario_count"] == 1008
    assert plan["deployable_transfer_count"] == 10080
    assert plan["analysis_only_count"] == 1008
    assert len(plan["tasks"]) == 10080
    assert len(plan["analysis_only"]) == 1008
    assert {item["method"] for item in plan["analysis_only"]} == {"Oracle"}
    assert {item["execution"] for item in plan["analysis_only"]} == {"analysis_only"}


def test_balanced_order_is_deterministic_and_rotates_positions() -> None:
    conditions = [_condition(repetition) for repetition in range(8)]
    kwargs = dict(
        methods=METHODS,
        base_seed=17,
        git_commit="a" * 40,
        config_hash="b" * 64,
        model_binding_hashes={method: "c" * 64 for method in METHODS},
        action_schema_hash="d" * 64,
        state_schema_hash="e" * 64,
        state_stats_hash="f" * 64,
    )
    first = build_matrix_plan(conditions, **kwargs)
    second = build_matrix_plan(conditions, **kwargs)
    assert first == second
    first_positions = Counter()
    for task in first["tasks"]:
        if task["method"] == "FCST":
            first_positions[int(task["method_order_index"])] += 1
    assert len(first_positions) == 8
    assert max(first_positions.values()) == 1


def test_filters_and_start_index_preserve_global_task_identity() -> None:
    plan = build_matrix_plan(
        [_condition(0), _condition(1, profile="burst_loss")],
        methods=METHODS,
        base_seed=9,
        git_commit="a" * 40,
        config_hash="b" * 64,
        model_binding_hashes={method: "c" * 64 for method in METHODS},
        action_schema_hash="d" * 64,
        state_schema_hash="e" * 64,
        state_stats_hash="f" * 64,
    )
    selected = select_plan_tasks(
        plan["tasks"],
        only_profiles={"burst_loss"},
        only_transports={"quic"},
        only_methods={"FCST", "Guarded"},
        only_sizes={100},
        only_contents={"mixed"},
        only_repetitions={1},
        start_index=10,
    )
    assert len(selected) == 2
    assert all(task["global_index"] >= 10 for task in selected)
    original = {task["task_key"] for task in plan["tasks"]}
    assert {task["task_key"] for task in selected} <= original


def test_candidate_evaluation_authorization_is_explicitly_task_bound() -> None:
    kwargs = dict(
        methods=METHODS,
        base_seed=9,
        git_commit="a" * 40,
        config_hash="b" * 64,
        model_binding_hashes={method: "c" * 64 for method in METHODS},
        action_schema_hash="d" * 64,
        state_schema_hash="e" * 64,
        state_stats_hash="f" * 64,
    )
    plain = build_matrix_plan([_condition(0)], **kwargs)
    authorizations = {method: None for method in METHODS}
    authorizations["OfflineQ"] = "1" * 64
    authorized = build_matrix_plan(
        [_condition(0)],
        method_authorization_hashes=authorizations,
        **kwargs,
    )
    plain_q = next(task for task in plain["tasks"] if task["method"] == "OfflineQ")
    authorized_q = next(task for task in authorized["tasks"] if task["method"] == "OfflineQ")
    assert plain_q["task_key"] != authorized_q["task_key"]
    assert authorized_q["candidate_evaluation_authorization_hash"] == "1" * 64


def test_timeout_is_frozen_into_plan_and_every_deployable_task_identity() -> None:
    kwargs = dict(
        methods=METHODS,
        base_seed=9,
        git_commit="a" * 40,
        config_hash="b" * 64,
        model_binding_hashes={method: "c" * 64 for method in METHODS},
        action_schema_hash="d" * 64,
        state_schema_hash="e" * 64,
        state_stats_hash="f" * 64,
    )
    plan_300 = build_matrix_plan([_condition(0)], timeout_s=300.0, **kwargs)
    plan_600 = build_matrix_plan([_condition(0)], timeout_s=600.0, **kwargs)

    assert plan_300["timeout_s"] == 300.0
    assert {task["timeout_s"] for task in plan_300["tasks"]} == {300.0}
    assert plan_300["plan_hash"] != plan_600["plan_hash"]
    assert {
        task["task_key"] for task in plan_300["tasks"]
    }.isdisjoint(task["task_key"] for task in plan_600["tasks"])
