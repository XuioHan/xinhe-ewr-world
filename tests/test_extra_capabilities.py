"""Tests for additional production capabilities: lazy rl CLI, MLP-BC, sweeps, video proxy, Meta-Harness."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from benchmarks.dataset_schema import CameraCalibration, VideoBenchmarkSample
from benchmarks.preregistration import PreregistrationConfig
from evaluation.stage1_eval import (
    evaluate_batch,
    evaluate_sample,
    extract_video_motion_proxy,
    summarize_by_dataset_source,
)
from harness import (
    HarnessRunArchive,
    PlaybookStore,
    aggregate_harness_runs,
    render_meta_brief_markdown,
)
from rl import (
    HeldoutReferenceEnv,
    OfflineHeuristicPlaceholderPolicy,
    OfflineMLPBehaviorCloningPolicy,
    collect_world_trajectories,
    load_robomimic_hdf5_demos,
    run_demo_budget_sweep,
)
from sim.execution_modes import DualEngineExecutor, ExecutionCondition
from sim.templates import build_push_ewr
from trajectory_harness.media import mp4_writer


def test_rl_benchmark_runner_cli_has_zero_runpy_warning() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "rl.benchmark_runner", "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "RuntimeWarning" not in proc.stderr


def test_mlp_bc_training_convergence_and_save_load(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    X = rng.uniform(-1.0, 1.0, size=(120, 6))
    # Smooth nonlinear target actions in [-1, 1]^4
    Y = np.tanh(
        np.column_stack(
            [
                1.5 * X[:, 0] - 0.8 * X[:, 1],
                0.7 * X[:, 2] + 0.5 * X[:, 0] * X[:, 3],
                -1.2 * X[:, 4],
                0.9 * X[:, 5] - 0.4 * X[:, 1],
            ]
        )
    )
    trajs = [{"obs": X, "actions": Y}]

    pol = OfflineMLPBehaviorCloningPolicy(
        obs_fields=["ee_pos", "target_pos"],
        hidden_dim=32,
        seed=42,
    )
    hist = pol.fit(trajs, epochs=80, lr=8e-3, batch_size=32)
    assert hist["final_val_mse"] < hist["initial_val_mse"] * 0.35

    saved = pol.save(tmp_path / "mlp_ckpt")
    reloaded = OfflineMLPBehaviorCloningPolicy.load(saved)
    probe = {"ee_pos": X[0, :3], "target_pos": X[0, 3:]}
    assert np.allclose(pol.act(probe), reloaded.act(probe), atol=1e-9)


def test_load_robomimic_hdf5_demos_and_anti_leakage(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    h5_file = tmp_path / "mini_lift.hdf5"
    with h5py.File(h5_file, "w") as hf:
        d0 = hf.create_group("data/demo_0")
        d0.create_dataset("obs/robot0_eef_pos", data=np.zeros((10, 3), dtype=np.float32))
        d0.create_dataset("obs/object", data=np.ones((10, 4), dtype=np.float32))
        d0.create_dataset("obs/is_success", data=np.zeros((10, 1), dtype=np.float32))
        d0.create_dataset("actions", data=np.zeros((10, 7), dtype=np.float32))
        d0.create_dataset("rewards", data=np.ones((10,), dtype=np.float32))

    loaded = load_robomimic_hdf5_demos(h5_file, max_demos=5)
    assert loaded["num_demos"] == 1
    assert loaded["obs_dim"] == 7
    assert loaded["action_dim"] == 7
    assert "is_success" not in loaded["obs_keys"]

    with pytest.raises(ValueError, match="Forbidden leakage"):
        load_robomimic_hdf5_demos(h5_file, obs_keys=["robot0_eef_pos", "is_success"])


def test_demo_budget_sweep_automates_both_metrics() -> None:
    env = HeldoutReferenceEnv.from_yaml("benchmarks/stage2_tasks/push.yaml")
    ref_ewr = build_push_ewr(task_id="sweep_test", max_steps=env.contract.max_steps)
    prereg = PreregistrationConfig(stage2_target_success_rate=0.75, stage2_min_data_reduction_ratio=0.20)

    res = run_demo_budget_sweep(
        env=env,
        prereg=prereg,
        group_a_policy_fn=lambda b: OfflineHeuristicPlaceholderPolicy(ref_ewr, policy_id=f"a_{b}", noise_std=0.0),
        group_b_policy_fn=lambda b: OfflineHeuristicPlaceholderPolicy(ref_ewr, policy_id=f"b_{b}", noise_std=0.0 if b >= 6 else 0.9),
        demo_budgets=[2, 6],
        eval_seeds=env.contract.eval_seeds[:2],
    )
    assert res.group_a_min_demos_for_target == 2
    assert "improved" in res.verdict_fixed_budget
    assert "improved" in res.verdict_data_reduction


def test_video_only_motion_proxy_and_dataset_breakdown(tmp_path: Path) -> None:
    clip = tmp_path / "future_gt.mp4"
    with mp4_writer(clip, 64, 64, 10.0) as stream:
        for i in range(6):
            frame = np.full((64, 64, 3), 30, dtype=np.uint8)
            x = min(52, 8 + i * 7)
            frame[24:36, x : x + 10] = (230, 90, 60)
            stream.write(frame.tobytes())

    proxy = extract_video_motion_proxy(clip, fps=10.0, max_frames=6)
    assert proxy.is_3d is False
    assert len(proxy.ee_positions) == 6

    sample_a = VideoBenchmarkSample(
        sample_id="vid_only_a",
        dataset_source="droid",
        split="test",
        source_episode_group="g_a",
        robot_type="franka_droid",
        task_family="push",
        prefix_video_path=str(clip),
        camera_calibration=CameraCalibration(calibrated=False),
        hidden_gt_video_path=str(clip),
        hidden_gt_states_path=None,
        prefix_frames=3,
        horizon_frames=6,
    )
    sample_b = sample_a.model_copy(update={"sample_id": "vid_only_b", "dataset_source": "oxe", "source_episode_group": "g_b"})
    ewr = build_push_ewr(task_id="vid_only")
    rollout = DualEngineExecutor(ewr).run(ExecutionCondition(mode="physics_engine", horizon_steps=6))

    prereg = PreregistrationConfig()
    ev = evaluate_sample(sample_a, rollout, prereg)
    assert ev.position_space == "normalized_2d"
    assert ev.aligned_steps == 6

    batch = evaluate_batch([sample_a, sample_b], {"vid_only_a": rollout, "vid_only_b": rollout}, prereg, label="phys")
    breakdown = summarize_by_dataset_source(batch)
    assert set(breakdown.keys()) == {"droid", "oxe"}


def test_meta_harness_aggregator_ranks_and_merges_skills(tmp_path: Path) -> None:
    runs_root = tmp_path / "harness_runs"
    for rid, vrate, cost in (("run_weak", 0.5, 0.2), ("run_strong", 1.0, 0.05)):
        arch = HarnessRunArchive(runs_root / rid)
        arch.write_candidate_config({"adapter": "mock", "playbook_mode": "cross_task", "strategy": "iterative-repair"})
        arch.write_budget_usage({"calls": 2, "total_tokens": 100, "total_cost_usd": cost})
        arch.write_final_scores(
            {
                "adapter": "mock",
                "playbook_mode": "cross_task",
                "strategy": "iterative-repair",
                "valid_world_rate": vrate,
                "pass_at_1": vrate,
                "avg_rounds": 1.0,
                "total_cost_usd": cost,
                "results": [{"error_categories": ["geometry"] if vrate < 1.0 else []}],
            }
        )
        pb = PlaybookStore(runs_root / rid / "playbook.json")
        pb.record_experience("geometry", "push", f"clip_{rid}", "raise z")

    brief = aggregate_harness_runs(runs_root, output_dir=runs_root / "meta_out")
    assert brief.runs_scanned == 2
    assert brief.best_run_id == "run_strong"
    assert brief.failure_category_counts == {"geometry": 1}
    assert (runs_root / "meta_out" / "meta_proposal_brief.md").is_file()
    assert len(brief.consolidated_skill_files) >= 1
    md = render_meta_brief_markdown(brief)
    assert "run_strong" in md
