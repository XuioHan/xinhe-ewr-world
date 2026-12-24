"""Offline unit tests for H10_HF: Fixed-Base 5-DOF Articulated Arm, Hardened FutureWorldJudge,
and Model-Resilient Harness (fault-tolerant parsing, physics auto-healing, prefix calibration).
"""

from __future__ import annotations

import json
import numpy as np
import pytest

from evaluation.future_world_judge import (
    evaluate_dynamic_visual_future,
    judge_future_world,
    verify_perturbed_robustness,
)
from harness.hf_resilience import (
    DegradedModelWrapper,
    auto_calibrate_spec_on_prefix,
    auto_repair_physical_solvability,
    extract_prefix_visual_blueprint,
    resilient_parse_and_repair_spec,
)
from harness.high_fidelity_loop import analyze_prefix_kinematics
from sim.high_fidelity import (
    BinEnclosureSpec,
    HighFidelitySceneSpec,
    HighFidelityWorld,
    HollowContainerSpec,
    MultiPartObjectSpec,
    ObjectPartSpec,
    RobotArmSpec,
    TaskProgramSpec,
)


def _make_clean_marker_pot_spec() -> HighFidelitySceneSpec:
    return HighFidelitySceneSpec(
        world_id="h10_fixed_base_marker_pot",
        robot=RobotArmSpec(
            robot_style="franka",
            arm_mount_side="back_right",
            kinematics_mode="articulated_fixed_base",
            init_ee_pos=(0.04, 0.08, 0.18),
            workspace_min=(-0.45, -0.45, 0.018),
            workspace_max=(0.45, 0.45, 0.44),
        ),
        enclosure=BinEnclosureSpec(
            scene_style="open_tabletop",
            surface_style="wood_grain",
            table_yaw_deg=-25.0,
            mat_rgba=(0.56, 0.36, 0.20, 1.0),
        ),
        containers=[
            HollowContainerSpec(
                name="silver_pot",
                init_pos=(0.11, 0.05, 0.0),
                outer_radius=0.064,
                wall_thickness=0.006,
                height=0.078,
                segments=16,
            )
        ],
        objects=[
            MultiPartObjectSpec(
                name="marker",
                init_pos=(-0.08, -0.02, 0.012),
                init_euler_deg=(0.0, 0.0, 28.0),
                mass=0.10,
                parts=[
                    ObjectPartSpec(name="body", shape="capsule", size=[0.0085, 0.040], euler=[0.0, 90.0, 0.0], rgba=[0.92, 0.92, 0.94, 1.0]),
                    ObjectPartSpec(name="cap", shape="cylinder", size=[0.009, 0.014], pos=[0.044, 0.0, 0.0], euler=[0.0, 90.0, 0.0], rgba=[0.12, 0.12, 0.14, 1.0]),
                    ObjectPartSpec(name="label", shape="box", size=[0.014, 0.009, 0.009], pos=[-0.006, 0.0, 0.0], rgba=[0.18, 0.45, 0.80, 1.0]),
                ],
            )
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="marker",
            destination_object="silver_pot",
            lift_z=0.22,
            goal_tolerance=0.056,
            horizon_sec=4.0,
        ),
    )


def test_fixed_base_5dof_arm_anchor_immobility_joint_rl_and_dr_robustness() -> None:
    spec = _make_clean_marker_pot_spec()
    world = HighFidelityWorld(spec)
    world.reset(0)

    # 1. Fixed base pedestal is permanently bolted immobile in worldbody (ZERO floating!)
    base_id = world.model.body("arm_base_pedestal").id
    base_pos_0 = world.data.xpos[base_id].copy()
    ee_0 = world.data.site_xpos[world._ee_site_id].copy()
    assert np.allclose(ee_0, np.asarray(spec.robot.init_ee_pos), atol=1e-4)

    # 2. 27D leak-free proprioceptive observation includes 5D joint_qpos + 5D joint_qvel
    obs0 = world.get_rl_observation()
    assert len(obs0["joint_qpos"]) == 5
    assert len(obs0["joint_qvel"]) == 5
    assert sum(len(v) for v in obs0.values()) == 27

    # 3. Direct 6D joint-space embodied RL control steps cleanly & deterministically while base stays bolted
    for _ in range(8):
        obs, _rew, _succ, info = world.step_joint_rl_action([0.2, -0.1, 0.15, -0.05, 0.25, -0.5])
        assert info["control_space"] == "joint_6d"
    base_pos_after = world.data.xpos[base_id].copy()
    assert np.allclose(base_pos_0, base_pos_after, atol=1e-12)
    assert np.linalg.norm(np.asarray(obs["ee_pos"]) - ee_0) > 0.01

    # 4. 5-trial perturbed-init DR robustness passes cleanly on the fixed-base 5-DOF arm!
    rob = verify_perturbed_robustness(spec, future_duration_sec=4.0, n_trials=5, seed=101)
    assert rob["success_rate"] >= 0.80, f"Fixed-base arm DR robustness too low: {rob}"


def test_hardened_future_world_judge_penalizes_static_cheating_and_grades_clean_world() -> None:
    spec = _make_clean_marker_pot_spec()
    world = HighFidelityWorld(spec)
    out = world.rollout_autonomous_task([], future_duration_sec=3.6, future_fps=10.0, render=True, width=160, height=120, check_replay=True)
    rl = world.verify_rl_training_readiness(n_seeds=3)
    sim_frames = out["frames"]

    # 1. Self-consistent dynamic rollout passes strict judge with Grade S/A
    j_good = judge_future_world(
        label="good_self_eval",
        spec=spec,
        real_future_frames=sim_frames[1:],
        sim_future_frames=sim_frames[1:],
        auto_out=out,
        rl_readiness=rl,
        real_anchor_frame=sim_frames[0],
        sim_anchor_frame=sim_frames[0],
        expected_robot="franka",
        expected_skill="pick_and_place",
        n_robustness_trials=3,
    )
    assert j_good.passed_strict_gate is True
    assert j_good.grade in ("S", "A")
    assert j_good.dynamic_visual.swept_activity_iou > 0.95
    assert j_good.dynamic_visual.motion_direction_cosine > 0.95

    # 2. Static frozen fake prediction gets crushed on swept_activity_iou & direction cosine
    frozen = [sim_frames[0].copy() for _ in sim_frames[1:]]
    dyn_frozen = evaluate_dynamic_visual_future(
        sim_frames[1:], frozen, real_anchor_frame=sim_frames[0], sim_anchor_frame=sim_frames[0]
    )
    assert dyn_frozen.swept_activity_iou < 0.05

    # 3. Anti-cheat rejects inflated goal_tolerance > 0.068m
    cheat_spec = spec.model_copy(
        update={"task_program": spec.task_program.model_copy(update={"goal_tolerance": 0.12})}
    )
    j_cheat = judge_future_world(
        label="inflated_tol_cheat",
        spec=cheat_spec,
        real_future_frames=sim_frames[1:],
        sim_future_frames=sim_frames[1:],
        auto_out=out,
        rl_readiness=rl,
        real_anchor_frame=sim_frames[0],
        sim_anchor_frame=sim_frames[0],
        n_robustness_trials=2,
    )
    assert j_cheat.passed_strict_gate is False
    assert j_cheat.grade == "FAIL"
    assert any("inflated_goal_tolerance" in r for r in j_cheat.hard_gate_failures)


def test_h10_resilience_recovers_severely_degraded_weak_model_output() -> None:
    clean = _make_clean_marker_pot_spec()
    # Simulate a weak downgraded VLM emitting severely broken JSON + unsolvable physics + bad exposure
    wrapper = DegradedModelWrapper.__new__(DegradedModelWrapper)
    wrapper._severity = "severe"
    broken_text = wrapper._corrupt_json(clean.model_dump_json())

    # Naive validation would crash immediately; resilient parser recovers 100% deterministically!
    with pytest.raises(Exception):
        HighFidelitySceneSpec.model_validate_json(broken_text)

    spec_rec, _hyp, parse_fixes, err = resilient_parse_and_repair_spec(broken_text, fallback_world_id="recovered_weak")
    assert err is None and spec_rec is not None
    assert len(parse_fixes) >= 3
    assert spec_rec.robot.robot_style == "franka"
    assert spec_rec.task_program is not None
    assert spec_rec.task_program.target_object == "marker"  # fuzzy-bound from "the_marker"!
    assert spec_rec.task_program.goal_tolerance <= 0.065  # anti-cheat clamped!

    # Zero-token deterministic physics healer fixes movable=False & heavy mass=3.5 back to solvable!
    healed_spec, phys_fixes = auto_repair_physical_solvability(spec_rec, [], future_duration_sec=3.8)
    assert len(phys_fixes) >= 2
    w_healed = HighFidelityWorld(healed_spec)
    out_healed = w_healed.rollout_autonomous_task([], future_duration_sec=3.8, future_fps=10.0, render=False, check_replay=True)
    assert out_healed["task_success"] is True
    assert out_healed["replay_max_diff"] < 1e-12

    # Prefix visual blueprint + zero-token prefix calibrator improve exposure on dark weak-model output
    w_ref = HighFidelityWorld(clean)
    w_ref.reset(0)
    ref_pref = np.stack([w_ref.render(width=160, height=120) for _ in range(4)], axis=0)
    bp = extract_prefix_visual_blueprint(ref_pref, [[0.0] * 7] * 4, analyze_prefix_kinematics(ref_pref, [[0.0] * 7] * 4))
    assert "recommended_ambient_strength" in bp["photometrics"]
    cal_spec, cal_info = auto_calibrate_spec_on_prefix(healed_spec, ref_pref, max_evals=10)
    assert cal_info["prefix0_score_after"] >= cal_info["prefix0_score_before"]
    assert cal_spec.enclosure.ambient_strength >= healed_spec.enclosure.ambient_strength
