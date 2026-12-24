"""Stage 5 tests: Stage 2 RL protocol, held-out env isolation, robomimic bridge fallback, and verdict."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks.preregistration import PreregistrationConfig
from rl import (
    HeldoutReferenceEnv,
    OfflineHeuristicPlaceholderPolicy,
    OfflineLinearBCPolicy,
    Stage2TrainingProtocol,
    assert_protocols_compatible,
    bootstrap_confidence_interval,
    collect_world_trajectories,
    compare_stage2_groups,
    evaluate_policy_on_heldout,
    export_trajectories_robomimic,
    load_exported_trajectories,
    render_stage2_markdown,
)
from sim.templates import build_push_ewr


def test_stage2_protocol_compatibility_and_obs_anti_leakage() -> None:
    with pytest.raises(ValueError, match="forbidden leakage"):
        Stage2TrainingProtocol(
            group="group_a_generated_world",
            task_name="push",
            robot_type="cartesian_pusher",
            obs_fields=["ee_pos", "is_success"],
            train_seeds=[0],
            eval_seeds=[10],
        )

    proto_a = Stage2TrainingProtocol(
        group="group_a_generated_world",
        task_name="push",
        robot_type="cartesian_pusher",
        obs_fields=["ee_pos", "target_pos", "goal_delta"],
        demo_budget=20,
        train_env_steps=2000,
        train_seeds=[0, 1],
        eval_seeds=[100, 101],
    )
    proto_b_ok = proto_a.model_copy(update={"group": "group_b_reference_world"})
    assert_protocols_compatible(proto_a, proto_b_ok)

    proto_b_bad = proto_b_ok.model_copy(update={"demo_budget": 40})
    with pytest.raises(ValueError, match="demo_budget"):
        assert_protocols_compatible(proto_a, proto_b_bad)


def test_heldout_reference_env_seed_isolation_and_unseen_sampling() -> None:
    env = HeldoutReferenceEnv.from_yaml("benchmarks/stage2_tasks/push.yaml")
    # Reusing a train seed MUST raise ValueError.
    train_seed = env.contract.train_seeds[0]
    with pytest.raises(ValueError, match="FORBIDDEN"):
        env.reset(train_seed)

    eval_seed_1 = env.contract.eval_seeds[0]
    eval_seed_2 = env.contract.eval_seeds[1]
    obs1, info1 = env.reset(eval_seed_1)
    _, info2 = env.reset(eval_seed_2)

    assert set(obs1.keys()) == set(env.contract.obs_whitelist)
    assert info1["sampled_params"]["object_xy"] != info2["sampled_params"]["object_xy"]

    obs_next, rew, term, trunc, step_info = env.step(np.zeros(4, dtype=np.float64))
    assert set(obs_next.keys()) == set(env.contract.obs_whitelist)
    assert np.isfinite(rew)
    assert isinstance(term, bool) and isinstance(trunc, bool)
    assert "is_success" in step_info


def test_robomimic_bridge_fallback_and_offline_bc(tmp_path: Path) -> None:
    ewr = build_push_ewr(task_id="bc_push")
    collector = OfflineHeuristicPlaceholderPolicy(ewr, policy_id="collector", noise_std=0.0)
    trajs = collect_world_trajectories(ewr, collector, seeds=[0, 1], max_steps=25)
    assert len(trajs) == 2

    export_res = export_trajectories_robomimic(
        trajs,
        tmp_path / "demos" / "push_demos.hdf5",
        env_meta={"task": "push"},
    )
    assert export_res["demo_count"] == 2
    assert export_res["format"] in ("robomimic_hdf5", "npz_jsonl_fallback")
    if export_res["fallback"]:
        assert Path(export_res["path"]).suffix == ".npz"
        assert Path(export_res["jsonl_path"]).is_file()

    reloaded = load_exported_trajectories(export_res["path"])
    assert len(reloaded) == 2
    assert reloaded[0]["actions"].shape[1] == 4

    bc = OfflineLinearBCPolicy(list(ewr.observation.fields))
    bc.fit(reloaded)
    from sim.world import MuJoCoWorld

    w = MuJoCoWorld(ewr)
    w.reset(99)
    act = bc.act(w.get_policy_observation())
    assert act.shape == (4,)
    assert np.all(np.abs(act) <= 1.0 + 1e-9)


def test_benchmark_runner_bootstrap_ci_and_both_primary_metrics() -> None:
    mean_v, lo, hi = bootstrap_confidence_interval([1, 1, 0, 1, 0], n_resamples=500, seed=42)
    assert 0.0 <= lo <= mean_v <= hi <= 1.0

    env = HeldoutReferenceEnv.from_yaml("benchmarks/stage2_tasks/push.yaml")
    ref_ewr = build_push_ewr(task_id="eval_push", max_steps=env.contract.max_steps)
    proto_a = Stage2TrainingProtocol(
        group="group_a_generated_world",
        task_name=env.contract.task_name,
        robot_type=env.contract.robot_type,
        obs_fields=list(env.contract.obs_whitelist),
        demo_budget=env.contract.demo_budget,
        train_env_steps=env.contract.train_env_steps,
        train_seeds=list(env.contract.train_seeds),
        eval_seeds=list(env.contract.eval_seeds),
    )
    proto_b = proto_a.model_copy(update={"group": "group_b_reference_world"})

    pol_a = OfflineHeuristicPlaceholderPolicy(ref_ewr, policy_id="A", training_group="group_a_generated_world", noise_std=0.0, seed=1)
    pol_b = OfflineHeuristicPlaceholderPolicy(ref_ewr, policy_id="B", training_group="group_b_reference_world", noise_std=0.8, seed=2)

    rep_a = evaluate_policy_on_heldout(env, pol_a, eval_seeds=env.contract.eval_seeds[:3], demo_budget=20, train_env_steps=2000, bootstrap_resamples=300)
    rep_b = evaluate_policy_on_heldout(env, pol_b, eval_seeds=env.contract.eval_seeds[:3], demo_budget=20, train_env_steps=2000, bootstrap_resamples=300)
    assert rep_a.success_rate >= rep_b.success_rate

    # Metric branch 1: success_gain_at_fixed_budget
    p1 = PreregistrationConfig(stage2_primary_metric="success_gain_at_fixed_budget", stage2_min_success_gain=0.05)
    v1 = compare_stage2_groups(rep_a, rep_b, prereg=p1, protocol_a=proto_a, protocol_b=proto_b)
    md = render_stage2_markdown(v1)
    assert "success_gain_at_fixed_budget" in md
    assert "95% Bootstrap CI" in md

    # Metric branch 2: data_reduction_at_target_success
    p2 = PreregistrationConfig(
        stage2_primary_metric="data_reduction_at_target_success",
        stage2_target_success_rate=0.5,
        stage2_min_data_reduction_ratio=0.20,
    )
    v2 = compare_stage2_groups(
        rep_a,
        rep_b,
        prereg=p2,
        protocol_a=proto_a,
        protocol_b=proto_b,
        group_a_demos_for_target=12,
        group_b_demos_for_target=20,
    )
    assert v2.data_reduction_ratio == pytest.approx(0.40)
    assert v2.improved is (rep_a.success_rate >= 0.5)
