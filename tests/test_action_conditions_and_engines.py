"""Stage 2 tests: action condition injection, dual execution engines, and prompt anti-leakage."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.dataset_schema import ActionConditionSequence, CameraCalibration, VideoBenchmarkSample
from benchmarks.video_tasks import VideoTaskSpec, video_task_from_benchmark_sample
from ewr.schema import ObservationConfig
from harness.video_pipeline import build_video_initial_messages, run_video_harness
from sim.execution_modes import DualEngineExecutor, ExecutionCondition, load_action_condition
from sim.policies import make_expert_policy
from sim.templates import build_push_ewr
from sim.world import MuJoCoWorld


def _expert_action_seq(ewr, steps: int = 25) -> list[list[float]]:
    world = MuJoCoWorld(ewr)
    world.reset(0)
    expert = make_expert_policy(ewr)
    expert.reset()
    acts: list[list[float]] = []
    for _ in range(steps):
        obs = world.get_policy_observation()
        act = expert.act(obs)
        acts.append([float(x) for x in act])
        world.step(act)
    return acts


def test_dual_engine_unified_rollout_and_contacts(tmp_path: Path) -> None:
    ewr = build_push_ewr(task_id="dual_push")
    actions = _expert_action_seq(ewr, steps=25)
    action_file = tmp_path / "action_condition.json"
    seq = ActionConditionSequence(
        fps=10.0,
        action_dim=4,
        timestamps=[i / 10.0 for i in range(len(actions))],
        actions=actions,
    )
    action_file.write_text(seq.model_dump_json(indent=2), encoding="utf-8")

    loaded = load_action_condition(action_file)
    assert len(loaded.actions) == 25

    calib = CameraCalibration(
        calibrated=True,
        fovy=45.0,
        azimuth=90.0,
        elevation=-45.0,
        distance=0.8,
        target=(0.0, 0.0, 0.05),
    )
    executor = DualEngineExecutor(ewr)

    phys = executor.run(
        ExecutionCondition(
            mode="physics_engine",
            seed=0,
            fps=10.0,
            action_condition_path=str(action_file),
            camera_calibration=calib,
            render_frames=True,
        ),
        render_output_dir=tmp_path / "frames_phys",
    )
    anim = executor.run(
        ExecutionCondition(
            mode="animation_engine",
            seed=0,
            fps=10.0,
            action_condition_path=str(action_file),
            camera_calibration=calib,
            render_frames=True,
        ),
        render_output_dir=tmp_path / "frames_anim",
    )

    assert phys.mode == "physics_engine"
    assert anim.mode == "animation_engine"
    # Identical initial state & timeline
    assert phys.timestamps == anim.timestamps
    assert np.allclose(phys.ee_positions[0], anim.ee_positions[0], atol=1e-9)
    assert np.allclose(
        phys.object_positions["block_a"][0], anim.object_positions["block_a"][0], atol=1e-9
    )
    assert phys.rendered_frame_count == len(phys.timestamps)
    assert anim.rendered_frame_count == len(anim.timestamps)
    assert phys.camera_calibrated is True
    assert anim.camera_calibrated is True
    # Physics engine moves the target block via contact dynamics; animation engine does not.
    assert np.linalg.norm(
        np.asarray(phys.object_positions["block_a"][-1])
        - np.asarray(phys.object_positions["block_a"][0])
    ) > 1e-3
    assert len(phys.contact_events) >= 1
    ev = phys.contact_events[0]
    assert ev.normal_force >= 0.0
    assert ev.body_a and ev.body_b


def test_action_condition_prompt_passthrough_and_anti_leakage(tmp_path: Path) -> None:
    action_file = tmp_path / "inputs" / "action_condition.json"
    action_file.parent.mkdir(parents=True)
    seq = ActionConditionSequence(
        fps=10.0,
        action_dim=4,
        timestamps=[0.0, 0.1, 0.2],
        actions=[[0.5, 0.0, 0.0, 0.0], [0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
    )
    action_file.write_text(seq.model_dump_json(indent=2), encoding="utf-8")

    spec = VideoTaskSpec(
        task_id="ac_demo",
        intent_prompt="Push the block right.",
        template="push",
        action_condition_path=str(action_file),
    )
    msgs, meta = build_video_initial_messages(spec, "None.")
    user_text = " ".join(
        b.get("text", "") for b in msgs[1]["content"] if isinstance(b, dict)
    )
    assert "ACTION_CONDITION_SUMMARY" in user_text
    assert meta["has_action_condition"] is True
    assert meta["action_condition_steps"] == 3

    # Reject hidden_gt path inside action_condition_path.
    bad_spec = VideoTaskSpec(
        task_id="bad_gt",
        intent_prompt="Push",
        template="push",
        action_condition_path=str(tmp_path / "hidden_gt" / "secret_actions.json"),
    )
    with pytest.raises(ValueError, match="hidden_gt"):
        build_video_initial_messages(bad_spec, "None.")

    # Reject action_condition / hidden_gt inside policy observation.
    for forbidden in ("action_condition", "hidden_gt", "is_success", "source_video"):
        with pytest.raises(ValueError):
            ObservationConfig(fields=["ee_pos", forbidden])

    # Run full video harness with action_condition_path in mock mode (both direct-ewr & sol-bridge fallback).
    res = run_video_harness(
        video_tasks=[spec],
        adapter_name="mock",
        video_pipeline="direct-ewr",
        world_bank_dir=tmp_path / "wb",
        playbook_path=tmp_path / "pb.json",
        replay_seeds=2,
        verbose=False,
    )
    assert res.passed_tasks == 1
    saved_ewr = json.loads((tmp_path / "wb" / "ac_demo" / "ewr.json").read_text(encoding="utf-8"))
    assert "action_condition" not in saved_ewr["observation"]["fields"]
    assert "hidden_gt" not in saved_ewr["observation"]["fields"]


def test_video_task_from_benchmark_sample_strips_hidden_gt() -> None:
    sample = VideoBenchmarkSample(
        sample_id="bench_01",
        dataset_source="droid",
        split="test",
        source_episode_group="g1",
        robot_type="franka_droid",
        task_family="push",
        prefix_video_path="data_prepared/stage1/inputs/droid/bench_01/prefix.mp4",
        intent_text="push left",
        action_condition_path="data_prepared/stage1/inputs/droid/bench_01/action_condition.json",
        hidden_gt_video_path="data_prepared/stage1/hidden_gt/droid/bench_01/future_gt.mp4",
        hidden_gt_states_path="data_prepared/stage1/hidden_gt/droid/bench_01/gt_states.json",
    )
    spec = video_task_from_benchmark_sample(sample)
    assert spec.task_id == "bench_01"
    assert spec.action_condition_path == sample.action_condition_path
    assert "hidden_gt" not in json.dumps(spec.model_dump(mode="json"))
