"""Offline unit tests for high-fidelity multi-part world compiler, fidelity gate, and anti-leakage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from evaluation.video_fidelity_eval import (
    evaluate_hf_fidelity_gate,
    evaluate_relative_xy_trajectory,
    evaluate_video_pair,
)
from harness.high_fidelity_loop import _assert_not_hidden_gt
from sim.high_fidelity import (
    BinEnclosureSpec,
    CameraSpec,
    HighFidelitySceneSpec,
    HighFidelityWorld,
    MultiPartObjectSpec,
    ObjectPartSpec,
    RobotArmSpec,
    scene_complexity_metrics,
)


def _sample_hf_spec() -> HighFidelitySceneSpec:
    return HighFidelitySceneSpec(
        world_id="hf_sawyer_unit_test",
        robot=RobotArmSpec(
            robot_style="sawyer",
            init_ee_pos=(-0.03, 0.0, 0.09),
            action_axis_map=(1, 2, 3),
        ),
        enclosure=BinEnclosureSpec(),
        camera=CameraSpec(width=192, height=144),
        objects=[
            MultiPartObjectSpec(
                name="blue_spatula",
                init_pos=(-0.13, -0.04, 0.015),
                init_euler_deg=(0.0, 0.0, 35.0),
                mass=0.14,
                parts=[
                    ObjectPartSpec(name="blade", shape="box", size=[0.034, 0.024, 0.004], pos=[0.045, 0.0, 0.0], rgba=[0.14, 0.56, 0.78, 1.0]),
                    ObjectPartSpec(name="neck", shape="box", size=[0.025, 0.008, 0.004], pos=[0.0, 0.0, 0.0], rgba=[0.14, 0.56, 0.78, 1.0]),
                    ObjectPartSpec(name="handle", shape="capsule", size=[0.007, 0.048], pos=[-0.055, 0.0, 0.0], euler=[0.0, 90.0, 0.0], rgba=[0.12, 0.50, 0.72, 1.0]),
                ],
            ),
            MultiPartObjectSpec(
                name="yellow_scrubber",
                init_pos=(0.02, 0.06, 0.020),
                mass=0.12,
                parts=[
                    ObjectPartSpec(name="core", shape="ellipsoid", size=[0.030, 0.028, 0.016], pos=[0.0, 0.0, 0.0], rgba=[0.88, 0.86, 0.24, 1.0]),
                    ObjectPartSpec(name="tuft_l", shape="capsule", size=[0.009, 0.020], pos=[-0.018, 0.008, 0.004], euler=[40.0, 70.0, 0.0], rgba=[0.82, 0.82, 0.22, 1.0]),
                    ObjectPartSpec(name="tuft_r", shape="capsule", size=[0.009, 0.020], pos=[0.018, -0.008, 0.004], euler=[-40.0, 70.0, 0.0], rgba=[0.90, 0.88, 0.28, 1.0]),
                ],
            ),
        ],
    )


def test_hf_world_compiles_deterministically_and_passes_complexity() -> None:
    spec = _sample_hf_spec()
    world = HighFidelityWorld(spec)
    actions = [[0.01, -0.01, -0.005, 0.05, 1.0] for _ in range(6)]
    out = world.rollout_action_condition(actions, render=True, width=192, height=144, check_replay=True)

    assert len(out["frames"]) == 6
    assert out["frames"][0].shape == (144, 192, 3)
    assert out["initial_max_penetration"] <= 0.002
    assert out["constraint_violation_rate"] == 0.0
    assert out["replay_max_diff"] < 1e-12

    comp = scene_complexity_metrics(spec, world.mjcf_xml)
    assert comp["robot_geom_count"] >= 18
    assert comp["enclosure_geom_count"] >= 8
    assert comp["mean_parts_per_object"] == 3.0
    assert comp["total_scene_geoms"] >= 32


def test_video_fidelity_evaluator_and_anti_toy_gate() -> None:
    # Identical clip -> SSIM ~ 1.0, MAE = 0.0, color corr = 1.0
    f0 = np.full((144, 192, 3), 120, dtype=np.uint8)
    f0[40:80, 60:110] = (200, 50, 40)
    f1 = np.full((144, 192, 3), 120, dtype=np.uint8)
    f1[40:80, 70:120] = (200, 50, 40)
    m_same = evaluate_video_pair([f0, f1], [f0, f1])
    assert m_same.mean_ssim > 0.99
    assert m_same.mean_rgb_mae < 1e-4
    assert m_same.quadrant_color_corr > 0.999

    # Relative XY alignment strips constant origin offset
    gt = [[10.0, 20.0, 0.0], [10.1, 20.2, 1.0], [10.2, 20.4, 0.0]]
    sim = [[0.0, 0.0, 0.1], [0.1, 0.2, 0.1], [0.2, 0.4, 0.1]]
    assert evaluate_relative_xy_trajectory(gt, sim) == pytest.approx(0.0, abs=1e-9)

    # Anti-toy gate rejects 4-box toy world
    toy_rep = evaluate_hf_fidelity_gate(
        label="toy",
        prefix_metrics=m_same,
        suffix_metrics=m_same,
        relative_ee_xy_rmse=0.0,
        complexity={
            "robot_geom_count": 2,
            "enclosure_geom_count": 1,
            "num_objects": 4,
            "total_object_parts": 4,
            "mean_parts_per_object": 1.0,
            "total_scene_geoms": 7,
        },
        initial_max_penetration=0.0,
        max_penetration=0.0,
        constraint_violation_rate=0.0,
        replay_max_diff=0.0,
    )
    assert toy_rep.passed is False
    assert len(toy_rep.reasons) >= 4

    # High-fidelity world passes anti-toy gate
    hf_rep = evaluate_hf_fidelity_gate(
        label="hf",
        prefix_metrics=m_same,
        suffix_metrics=m_same,
        relative_ee_xy_rmse=0.0,
        complexity={
            "robot_geom_count": 21,
            "enclosure_geom_count": 13,
            "num_objects": 5,
            "total_object_parts": 19,
            "mean_parts_per_object": 3.8,
            "total_scene_geoms": 53,
        },
        initial_max_penetration=0.0,
        max_penetration=0.0,
        constraint_violation_rate=0.0,
        replay_max_diff=0.0,
    )
    assert hf_rep.passed is True


def test_h6_hf_refuses_hidden_gt_paths() -> None:
    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        _assert_not_hidden_gt(Path("data_prepared/stage1_real/hidden_gt/robonet/ep/future_gt.mp4"))
    with pytest.raises(ValueError, match="ANTI-LEAKAGE"):
        _assert_not_hidden_gt("gt_states.json")


def test_h7_archetypes_4_robots_7d_actions_and_alias_normalizer() -> None:
    import json
    from harness.high_fidelity_loop import _normalize_hf_spec_json
    from sim.high_fidelity import DrawerCabinetSpec

    # 1. Alias normalizer fixes Round-1 schema mistakes with 0 LLM tokens
    raw = json.dumps(
        {
            "world_id": "norm_hf",
            "robot": {"style": "franka", "init_gripper_open": 0.95, "init_ee_pos": [0.0, 0.0, 0.12]},
            "enclosure": {"scene_style": "open_tabletop", "extra_bad": 123},
            "objects": [
                {
                    "name": "spatula",
                    "pos": [0.0, 0.0, 0.02],
                    "yaw_deg": 30.0,
                    "mass": 0.03,
                    "parts": [
                        {"name": "p1", "type": "box", "size": [0.03, 0.02, 0.0007], "euler_deg": [0, 0, 10]},
                    ],
                }
            ],
        }
    )
    cleaned = json.loads(_normalize_hf_spec_json(raw))
    assert cleaned["robot"]["robot_style"] == "franka"
    assert 0.004 <= cleaned["robot"]["init_gripper_open"] <= 0.048
    assert cleaned["objects"][0]["init_pos"] == [0.0, 0.0, 0.02]
    assert cleaned["objects"][0]["init_euler_deg"] == [0.0, 0.0, 30.0]
    assert cleaned["objects"][0]["parts"][0]["shape"] == "box"
    assert cleaned["objects"][0]["parts"][0]["size"][2] >= 0.0025
    assert "extra_bad" not in cleaned["enclosure"]

    # 2. All 4 robot styles & drawer_cabinet + open_tabletop compile cleanly with 7D actions
    actions_7d = [[0.005, -0.005, -0.003, 0.0, 0.0, 0.02, 0.8] for _ in range(4)]
    for style, sstyle in (
        ("sawyer", "enclosed_bin"),
        ("franka", "open_tabletop"),
        ("widowx", "open_tabletop"),
        ("google_robot", "drawer_cabinet"),
    ):
        cab = DrawerCabinetSpec(active_tier="middle", init_qpos=0.14) if sstyle == "drawer_cabinet" else None
        spec = HighFidelitySceneSpec(
            world_id=f"test_{style}",
            robot=RobotArmSpec(robot_style=style, init_ee_pos=(0.0, -0.06, 0.14)),
            enclosure=BinEnclosureSpec(scene_style=sstyle, use_checker_floor=False),
            drawer_cabinet=cab,
            objects=[
                MultiPartObjectSpec(
                    name="prop",
                    init_pos=(0.0, 0.12, 0.02),
                    parts=[
                        ObjectPartSpec(name="a", shape="cylinder", size=[0.02, 0.03]),
                        ObjectPartSpec(name="b", shape="cylinder", size=[0.015, 0.01], pos=[0.0, 0.0, 0.035]),
                        ObjectPartSpec(name="c", shape="sphere", size=[0.01], pos=[0.0, 0.0, 0.048]),
                    ],
                )
            ],
        )
        world = HighFidelityWorld(spec)
        out = world.rollout_action_condition(actions_7d, render=True, width=128, height=96, check_replay=True)
        assert out["frames"][0].shape == (96, 128, 3)
        assert out["replay_max_diff"] < 1e-12
        assert out["complexity"]["robot_geom_count"] >= 16


def test_h7_autonomous_future_motion_plan_forecast_rollout() -> None:
    import json
    from harness.high_fidelity_loop import _normalize_hf_spec_json
    from sim.high_fidelity import FutureWaypointSpec

    raw_wp = json.dumps(
        {
            "world_id": "fc_norm",
            "robot": {"robot_style": "sawyer", "init_ee_pos": [0.0, 0.0, 0.09]},
            "objects": [{"name": "a", "init_pos": [0.0, 0.08, 0.02], "parts": [{"name": "p", "shape": "box", "size": [0.02, 0.02, 0.02]}]}],
            "future_motion_plan": [
                {"t_sec": 0.4, "pos": [0.05, 0.08, 0.06], "yaw_deg": 15.0, "gripper_open": 0.9},
                {"t_sec": 1.0, "ee_pos": [0.10, 0.12, 0.09], "ee_yaw_deg": 25.0, "gripper_open": 0.02},
            ],
        }
    )
    cleaned = json.loads(_normalize_hf_spec_json(raw_wp))
    assert cleaned["future_motion_plan"][0]["ee_pos"] == [0.05, 0.08, 0.06]
    assert 0.004 <= cleaned["future_motion_plan"][0]["gripper_open"] <= 0.048

    spec = _sample_hf_spec().model_copy(
        update={
            "future_motion_plan": [
                FutureWaypointSpec(t_sec=0.5, ee_pos=(0.06, 0.05, 0.08), ee_yaw_deg=10.0, gripper_open=0.015, phase_label="sweep"),
                FutureWaypointSpec(t_sec=1.0, ee_pos=(0.12, 0.09, 0.10), ee_yaw_deg=20.0, gripper_open=0.032, phase_label="lift"),
            ]
        }
    )
    world = HighFidelityWorld(spec)
    prefix_acts = [[0.005, 0.0, 0.0, 0.0, 1.0] for _ in range(6)]
    out = world.rollout_prefix_then_forecast(prefix_acts, horizon_steps=10, dt_frame=0.1, render=True, width=128, height=96, check_replay=True)
    assert len(out["frames"]) == 16
    assert out["used_forecast_waypoints"] == 2
    assert out["replay_max_diff"] < 1e-12
    # EE moved meaningfully toward the forecasted +X/+Y waypoint
    assert out["ee_positions"][-1][0] > out["ee_positions"][5][0] + 0.05
    assert out["ee_positions"][-1][1] > out["ee_positions"][5][1] + 0.04


def test_h8_pick_and_place_marker_into_hollow_pot_and_rl_readiness() -> None:
    from sim.high_fidelity import HollowContainerSpec, TaskProgramSpec

    spec = HighFidelitySceneSpec(
        world_id="h8_marker_into_pot_unit",
        robot=RobotArmSpec(
            robot_style="franka",
            arm_mount_side="back_right",
            init_ee_pos=(0.04, 0.08, 0.18),
            workspace_min=(-0.45, -0.45, 0.018),
            workspace_max=(0.45, 0.45, 0.44),
        ),
        enclosure=BinEnclosureSpec(
            scene_style="open_tabletop",
            surface_style="wood_grain",
            table_yaw_deg=-28.0,
            mat_rgba=(0.56, 0.36, 0.20, 1.0),
        ),
        containers=[
            HollowContainerSpec(
                name="silver_pot",
                init_pos=(0.11, 0.05, 0.0),
                outer_radius=0.062,
                wall_thickness=0.006,
                height=0.080,
                segments=16,
            )
        ],
        objects=[
            MultiPartObjectSpec(
                name="marker",
                init_pos=(-0.08, -0.02, 0.012),
                init_euler_deg=(0.0, 0.0, 32.0),
                mass=0.10,
                parts=[
                    ObjectPartSpec(name="body", shape="capsule", size=[0.0085, 0.042], euler=[0.0, 90.0, 0.0], rgba=[0.92, 0.92, 0.94, 1.0]),
                    ObjectPartSpec(name="cap", shape="cylinder", size=[0.009, 0.016], pos=[0.048, 0.0, 0.0], euler=[0.0, 90.0, 0.0], rgba=[0.12, 0.12, 0.14, 1.0]),
                    ObjectPartSpec(name="label", shape="box", size=[0.016, 0.009, 0.009], pos=[-0.008, 0.0, 0.0], rgba=[0.18, 0.45, 0.80, 1.0]),
                ],
            )
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="marker",
            destination_object="silver_pot",
            lift_z=0.22,
            goal_tolerance=0.058,
            horizon_sec=4.0,
        ),
    )
    world = HighFidelityWorld(spec)
    out = world.rollout_autonomous_task([], future_duration_sec=4.0, future_fps=10.0, render=True, width=128, height=96, check_replay=True)
    assert out["task_success"] is True, f"Expected marker dropped inside hollow pot, got dist={out['final_target_to_goal_xy_m']}, disp={out['target_displacement_m']}"
    assert out["target_displacement_m"] > 0.14
    assert out["final_target_to_goal_xy_m"] <= 0.058
    assert out["replay_max_diff"] < 1e-12

    rl = world.verify_rl_training_readiness(n_seeds=3)
    assert rl["ready_for_rl"] is True, f"RL readiness failed: {rl}"
    assert rl["obs_leakage_clean"] is True
    assert rl["expert_success"] is True
    assert rl["random_success"] is False


def test_h8_close_drawer_and_push_object_autonomous_physics() -> None:
    from sim.high_fidelity import DrawerCabinetSpec, TaskProgramSpec

    # 1. Close articulated middle drawer + bottom drawer (verifying zero shell penetration on bottom tier!)
    for tier in ("middle", "bottom"):
        cab_spec = HighFidelitySceneSpec(
            world_id=f"h8_close_drawer_{tier}_unit",
            robot=RobotArmSpec(
                robot_style="google_robot",
                arm_mount_side="right_front",
                init_ee_pos=(0.24, -0.10, 0.18),
                workspace_min=(-0.45, -0.45, 0.018),
                workspace_max=(0.45, 0.45, 0.44),
            ),
            enclosure=BinEnclosureSpec(scene_style="drawer_cabinet", surface_style="matte"),
            drawer_cabinet=DrawerCabinetSpec(base_pos=(0.0, 0.14, 0.15), size=(0.19, 0.14, 0.15), drawer_yaw_deg=-8.0, active_tier=tier, init_qpos=0.15),
            objects=[
                MultiPartObjectSpec(
                    name="water_bottle",
                    init_pos=(0.0, 0.14, 0.305),
                    movable=False,
                    parts=[
                        ObjectPartSpec(name="body", shape="cylinder", size=[0.022, 0.055], rgba=[0.8, 0.85, 0.9, 0.9]),
                        ObjectPartSpec(name="neck", shape="cylinder", size=[0.012, 0.015], pos=[0.0, 0.0, 0.062], rgba=[0.85, 0.88, 0.92, 0.9]),
                        ObjectPartSpec(name="cap", shape="cylinder", size=[0.013, 0.008], pos=[0.0, 0.0, 0.080], rgba=[0.92, 0.92, 0.95, 1.0]),
                    ],
                )
            ],
            task_program=TaskProgramSpec(skill_type="close_drawer", horizon_sec=3.5),
        )
        w_cab = HighFidelityWorld(cab_spec)
        out_cab = w_cab.rollout_autonomous_task([], future_duration_sec=3.5, future_fps=10.0, render=False, check_replay=True)
        assert out_cab["initial_max_penetration"] <= 0.001, f"{tier} drawer clipped cabinet shell: {out_cab['initial_max_penetration']}"
        assert out_cab["task_success"] is True, f"{tier} drawer failed to close: qpos_hist_end={out_cab['drawer_qpos_history'][-1]}"
        assert out_cab["drawer_displacement_m"] > 0.11
        assert out_cab["replay_max_diff"] < 1e-12
        assert w_cab.verify_rl_training_readiness(n_seeds=2)["ready_for_rl"] is True

    # 2. Push red soda can across tabletop beside water bottle
    push_spec = HighFidelitySceneSpec(
        world_id="h8_push_can_unit",
        robot=RobotArmSpec(
            robot_style="google_robot",
            arm_mount_side="right_front",
            init_ee_pos=(0.16, -0.14, 0.12),
            workspace_min=(-0.45, -0.45, 0.018),
            workspace_max=(0.45, 0.45, 0.44),
        ),
        enclosure=BinEnclosureSpec(scene_style="open_tabletop", surface_style="matte", mat_rgba=(0.24, 0.24, 0.25, 1.0)),
        objects=[
            MultiPartObjectSpec(
                name="red_can",
                init_pos=(0.08, -0.08, 0.042),
                mass=0.12,
                parts=[
                    ObjectPartSpec(name="cyl", shape="cylinder", size=[0.024, 0.040], rgba=[0.78, 0.12, 0.10, 1.0]),
                    ObjectPartSpec(name="top", shape="cylinder", size=[0.022, 0.004], pos=[0.0, 0.0, 0.042], rgba=[0.78, 0.78, 0.80, 1.0]),
                    ObjectPartSpec(name="bot", shape="cylinder", size=[0.022, 0.004], pos=[0.0, 0.0, -0.042], rgba=[0.72, 0.72, 0.75, 1.0]),
                ],
            ),
            MultiPartObjectSpec(
                name="water_bottle",
                init_pos=(-0.03, 0.12, 0.055),
                movable=False,
                parts=[
                    ObjectPartSpec(name="body", shape="cylinder", size=[0.022, 0.050], rgba=[0.75, 0.80, 0.85, 0.9]),
                    ObjectPartSpec(name="cap", shape="cylinder", size=[0.012, 0.010], pos=[0.0, 0.0, 0.055], rgba=[0.9, 0.9, 0.92, 1.0]),
                    ObjectPartSpec(name="base", shape="cylinder", size=[0.023, 0.006], pos=[0.0, 0.0, -0.048], rgba=[0.7, 0.76, 0.82, 0.9]),
                ],
            ),
        ],
        task_program=TaskProgramSpec(
            skill_type="push_object",
            target_object="red_can",
            goal_pos=(0.03, 0.08, 0.042),
            goal_tolerance=0.058,
            horizon_sec=2.5,
        ),
    )
    w_push = HighFidelityWorld(push_spec)
    out_push = w_push.rollout_autonomous_task([], future_duration_sec=2.5, future_fps=10.0, render=False, check_replay=True)
    assert out_push["task_success"] is True, f"Push failed: dist={out_push['final_target_to_goal_xy_m']}, disp={out_push['target_displacement_m']}"
    assert out_push["target_displacement_m"] > 0.10
    assert out_push["replay_max_diff"] < 1e-12
    assert w_push.verify_rl_training_readiness(n_seeds=2)["ready_for_rl"] is True


def test_h9_round_table_pick_out_of_bowl_and_pick_up_and_kinematics() -> None:
    import json
    from harness.high_fidelity_loop import _extract_h9_hypothesis_and_normalize, analyze_prefix_kinematics
    from sim.high_fidelity import HollowContainerSpec, TaskProgramSpec

    # 1. Pick blue pen OUT OF hollow metallic bowl onto round white table (models droid_real_0006!)
    spec_out = HighFidelitySceneSpec(
        world_id="h9_pen_out_of_bowl_round_table",
        robot=RobotArmSpec(
            robot_style="franka",
            arm_mount_side="back_left",
            init_ee_pos=(-0.05, 0.14, 0.22),
            workspace_min=(-0.45, -0.45, 0.018),
            workspace_max=(0.45, 0.45, 0.44),
        ),
        enclosure=BinEnclosureSpec(
            scene_style="open_tabletop",
            table_shape="round",
            surface_style="matte",
            mat_size=(0.30, 0.30, 0.02),
            mat_rgba=(0.94, 0.94, 0.94, 1.0),
        ),
        containers=[
            HollowContainerSpec(
                name="metal_bowl",
                init_pos=(0.0, 0.12, 0.0),
                outer_radius=0.068,
                wall_thickness=0.006,
                height=0.062,
                segments=16,
            )
        ],
        objects=[
            MultiPartObjectSpec(
                name="blue_pen",
                init_pos=(0.0, 0.12, 0.015),  # intentionally inside bowl!
                init_euler_deg=(0.0, 0.0, 20.0),
                mass=0.09,
                parts=[
                    ObjectPartSpec(name="barrel", shape="capsule", size=[0.007, 0.036], euler=[0.0, 90.0, 0.0], rgba=[0.12, 0.35, 0.82, 1.0]),
                    ObjectPartSpec(name="cap", shape="cylinder", size=[0.008, 0.014], pos=[0.040, 0.0, 0.0], euler=[0.0, 90.0, 0.0], rgba=[0.10, 0.25, 0.65, 1.0]),
                    ObjectPartSpec(name="tip", shape="sphere", size=[0.007], pos=[-0.040, 0.0, 0.0], rgba=[0.85, 0.85, 0.88, 1.0]),
                ],
            )
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="blue_pen",
            destination_object=None,
            goal_pos=(0.11, -0.05, 0.015),
            lift_z=0.22,
            goal_tolerance=0.055,
            horizon_sec=4.0,
        ),
    )
    w_out = HighFidelityWorld(spec_out)
    out_pen = w_out.rollout_autonomous_task([], future_duration_sec=4.0, future_fps=10.0, render=True, width=128, height=96, check_replay=True)
    assert out_pen["initial_max_penetration"] <= 0.003
    assert out_pen["task_success"] is True, f"Pick-out-of-bowl failed: dist={out_pen['final_target_to_goal_xy_m']}, disp={out_pen['target_displacement_m']}"
    assert out_pen["target_displacement_m"] > 0.15
    assert out_pen["replay_max_diff"] < 1e-12
    assert w_out.verify_rl_training_readiness(n_seeds=2)["ready_for_rl"] is True

    # 2. Pick red apple UP out of hollow white bowl (models oxe_fractal_0002!)
    spec_up = HighFidelitySceneSpec(
        world_id="h9_pick_apple_up",
        robot=RobotArmSpec(
            robot_style="google_robot",
            arm_mount_side="right_front",
            init_ee_pos=(0.14, -0.08, 0.18),
            workspace_min=(-0.45, -0.45, 0.018),
            workspace_max=(0.45, 0.45, 0.44),
        ),
        enclosure=BinEnclosureSpec(scene_style="open_tabletop", surface_style="matte"),
        containers=[
            HollowContainerSpec(
                name="white_bowl",
                init_pos=(-0.03, 0.02, 0.0),
                outer_radius=0.085,
                wall_thickness=0.006,
                height=0.060,
                rgba=(0.90, 0.89, 0.86, 1.0),
            )
        ],
        objects=[
            MultiPartObjectSpec(
                name="red_apple",
                init_pos=(-0.03, 0.02, 0.022),  # inside white bowl!
                mass=0.12,
                parts=[
                    ObjectPartSpec(name="body", shape="sphere", size=[0.019], rgba=[0.76, 0.16, 0.14, 1.0]),
                    ObjectPartSpec(name="stem", shape="cylinder", size=[0.004, 0.009], pos=[0.0, 0.0, 0.020], rgba=[0.35, 0.22, 0.12, 1.0]),
                    ObjectPartSpec(name="top", shape="sphere", size=[0.016], pos=[0.0, 0.0, 0.004], rgba=[0.82, 0.22, 0.16, 1.0]),
                ],
            )
        ],
        task_program=TaskProgramSpec(skill_type="pick_up", target_object="red_apple", lift_z=0.22, horizon_sec=2.5),
    )
    w_up = HighFidelityWorld(spec_up)
    out_up = w_up.rollout_autonomous_task([], future_duration_sec=2.5, future_fps=10.0, render=False, check_replay=True)
    assert out_up["task_success"] is True, f"pick_up failed: disp={out_up['target_displacement_m']}"
    assert out_up["replay_max_diff"] < 1e-12
    assert w_up.verify_rl_training_readiness(n_seeds=2)["ready_for_rl"] is True

    # 3. Deterministic prefix kinematics + H9 hypothesis extraction & stripping
    f_seq = np.full((6, 64, 80, 3), 80, dtype=np.uint8)
    for k in range(6):
        f_seq[k, 10 + k * 4 : 26 + k * 4, 48 - k * 5 : 66 - k * 5] = (230, 220, 210)
    cues = analyze_prefix_kinematics(f_seq, [[0.0, 0.0, -0.01, 0.0, 0.0, 0.0, 1.0] for _ in range(6)])
    assert cues["prefix_motion_delta_uv"][0] < 0.0  # moved left
    assert cues["prefix_motion_delta_uv"][1] > 0.0  # moved down
    assert cues["prefix_gripper_trend"] == "open"

    raw_h9 = json.dumps(
        {
            "prefix_analysis": {
                "inferred_robot_and_mount": "franka from back_left",
                "autonomous_future_hypothesis": {"inferred_skill": "pick_up", "inferred_target": "apple"},
            },
            "world_id": "h9_hyp_test",
            "robot": {"robot_style": "franka", "arm_mount_side": "back_left", "init_ee_pos": [0.0, 0.0, 0.15]},
            "enclosure": {"scene_style": "open_tabletop", "table_shape": "round"},
            "objects": [{"name": "apple", "init_pos": [0.0, 0.0, 0.02], "parts": [{"name": "b", "shape": "sphere", "size": [0.02]}]}],
            "task_program": {"skill_type": "pick_up", "target_object": "apple"},
        }
    )
    hyp, norm_str = _extract_h9_hypothesis_and_normalize(raw_h9)
    assert hyp is not None and hyp["inferred_robot_and_mount"] == "franka from back_left"
    validated = HighFidelitySceneSpec.model_validate_json(norm_str)
    assert validated.enclosure.table_shape == "round"
    assert validated.robot.arm_mount_side == "back_left"
    assert validated.task_program is not None and validated.task_program.skill_type == "pick_up"
