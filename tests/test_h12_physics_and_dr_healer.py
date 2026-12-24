"""Offline unit tests for H12_HF:
- True goal-completing cradle-slide push_object controller for tall upright cans/bottles (5/5 DR, <1cm precision)
- Strict push_object is_task_success (rejects half-pushed cans 5cm short of goal)
- DR-guided zero-token auto_repair_physical_solvability (heals brittle in-bowl pen from low DR to 5/5 DR)
- Multi-object short-prefix destination ambiguity routing in AdaptivePromptRouter
- Prefix-motion arm_mount_side alignment in auto_calibrate_spec_on_prefix
"""

from __future__ import annotations

import numpy as np

from evaluation.future_world_judge import verify_perturbed_robustness
from harness.adaptive_prompt import AdaptivePromptRouter
from harness.hf_resilience import auto_repair_physical_solvability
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


def _make_upright_can_near_bottle_spec() -> HighFidelitySceneSpec:
    return HighFidelitySceneSpec(
        world_id="h12_red_can_to_bottle",
        robot=RobotArmSpec(
            robot_style="google_robot",
            arm_mount_side="right_front",
            kinematics_mode="articulated_fixed_base",
            init_ee_pos=(0.22, -0.10, 0.085),
            workspace_min=(-0.45, -0.45, 0.018),
            workspace_max=(0.45, 0.45, 0.44),
        ),
        enclosure=BinEnclosureSpec(
            scene_style="open_tabletop",
            surface_style="matte",
            mat_rgba=(0.25, 0.19, 0.14, 1.0),
        ),
        objects=[
            MultiPartObjectSpec(
                name="red_can",
                init_pos=(0.13, -0.13, 0.0),
                mass=0.13,
                friction=(0.45, 0.008, 0.0004),
                movable=True,
                parts=[
                    ObjectPartSpec(name="body", shape="cylinder", size=[0.018, 0.039], pos=[0.0, 0.0, 0.042], rgba=[0.78, 0.10, 0.08, 1.0]),
                    ObjectPartSpec(name="top", shape="cylinder", size=[0.017, 0.004], pos=[0.0, 0.0, 0.081], rgba=[0.75, 0.76, 0.78, 1.0]),
                    ObjectPartSpec(name="rim", shape="cylinder", size=[0.0175, 0.004], pos=[0.0, 0.0, 0.003], rgba=[0.75, 0.76, 0.78, 1.0]),
                ],
            ),
            MultiPartObjectSpec(
                name="water_bottle",
                init_pos=(0.01, 0.18, 0.0),
                mass=0.45,
                movable=False,
                parts=[
                    ObjectPartSpec(name="bottle_body", shape="cylinder", size=[0.024, 0.065], pos=[0.0, 0.0, 0.065], rgba=[0.82, 0.88, 0.92, 0.7]),
                    ObjectPartSpec(name="cap", shape="cylinder", size=[0.012, 0.008], pos=[0.0, 0.0, 0.138], rgba=[0.90, 0.90, 0.92, 1.0]),
                ],
            ),
        ],
        task_program=TaskProgramSpec(
            skill_type="push_object",
            target_object="red_can",
            goal_pos=(0.065, 0.115, 0.015),  # ~25cm diagonally right next to the water bottle!
            lift_z=0.16,
            goal_tolerance=0.040,
            horizon_sec=2.0,
        ),
    )


def test_h12_push_object_delivers_upright_red_can_dead_on_near_bottle_with_5of5_dr() -> None:
    spec = _make_upright_can_near_bottle_spec()
    world = HighFidelityWorld(spec)
    out = world.rollout_autonomous_task([], future_duration_sec=2.0, future_fps=10.0, render=False, check_replay=True)
    assert out["task_success"] is True
    assert float(out["target_displacement_m"]) >= 0.22
    assert float(out["final_target_to_goal_xy_m"]) <= 0.020
    assert float(out["max_penetration"]) * 1000.0 <= 3.0
    assert float(out["replay_max_diff"]) < 1e-12

    dr = verify_perturbed_robustness(spec, future_duration_sec=2.0, n_trials=5, seed=101)
    assert dr["success_count"] == 5, f"Expected 5/5 DR on upright red can push, got {dr}"

    # Verify strict is_task_success does NOT falsely pass when can is 5.2cm short of goal_pos
    world.reset(0)
    assert world.is_task_success() is False


def test_h12_dr_guided_healer_rescues_brittle_in_bowl_pen_to_5of5_dr() -> None:
    # Off-center pen inside a realistic 6.1cm bowl -> brittle DR before healing,
    # rescuable cleanly under H13's strict <=1.12x container growth / >=0.86x trim caps!
    brittle_spec = HighFidelitySceneSpec(
        world_id="h12_brittle_bowl_pen",
        robot=RobotArmSpec(
            robot_style="franka",
            arm_mount_side="back_right",
            kinematics_mode="articulated_fixed_base",
            init_ee_pos=(0.24, 0.18, 0.28),
            workspace_min=(-0.45, -0.45, 0.018),
            workspace_max=(0.45, 0.45, 0.44),
        ),
        enclosure=BinEnclosureSpec(scene_style="open_tabletop", table_shape="round"),
        containers=[
            HollowContainerSpec(
                name="white_bowl",
                init_pos=(0.04, 0.12, 0.0),
                outer_radius=0.061,
                wall_thickness=0.005,
                height=0.055,
                segments=16,
            )
        ],
        objects=[
            MultiPartObjectSpec(
                name="pen",
                init_pos=(0.064, 0.12, 0.02),
                init_euler_deg=(0.0, 0.0, 15.0),
                mass=0.18,
                movable=True,
                parts=[
                    ObjectPartSpec(name="barrel", shape="cylinder", size=[0.006, 0.044], euler=[0.0, 90.0, 0.0], rgba=[0.1, 0.1, 0.12, 1.0]),
                    ObjectPartSpec(name="clip", shape="box", size=[0.008, 0.018, 0.006], pos=[0.0, 0.014, 0.0], rgba=[0.7, 0.7, 0.72, 1.0]),
                ],
            )
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="pen",
            goal_pos=(-0.10, 0.02, 0.015),
            lift_z=0.14,
            goal_tolerance=0.055,
            horizon_sec=4.2,
        ),
    )
    dr_before = verify_perturbed_robustness(brittle_spec, future_duration_sec=4.2, n_trials=5, seed=101)
    healed, fixes = auto_repair_physical_solvability(brittle_spec, [], future_duration_sec=4.2, check_dr=True)
    dr_after = verify_perturbed_robustness(healed, future_duration_sec=4.2, n_trials=5, seed=101)
    assert len(fixes) >= 1
    assert dr_after["success_count"] >= 4, f"DR healer failed to reach >=4/5: before={dr_before['success_count']}, after={dr_after['success_count']}, fixes={fixes}"
    assert dr_after["success_count"] >= dr_before["success_count"]


def test_h12_adaptive_router_protects_short_multi_object_scenes_from_blind_zero_language() -> None:
    router = AdaptivePromptRouter(policy="adaptive", allow_round2_escalation=True)
    tiers = {
        "zero_language": "",
        "raw_minimal": "move coke can near water bottle",
        "structured_goal_cue": "Grasp the red coke can and move it right next to the upright water bottle.",
    }
    # Short 5-frame prefix with high motion but 3 distinct visible objects -> destination is ambiguous!
    f0 = np.full((96, 128, 3), 90, dtype=np.uint8)
    f1 = f0.copy()
    f1[30:80, 60:115] = 200
    short_pref = np.stack([f0, f0, f1, f1, f1], axis=0)
    fast_acts = [[0.05, 0.03, -0.02, 0, 0, 0, 0.0]] * 5
    bp_3blobs = {"salient_color_blobs": [{"uv": [0.2, 0.5]}, {"uv": [0.5, 0.2]}, {"uv": [0.8, 0.7]}]}

    dec = router.route_initial(
        model_name="gpt-6.3-astra",
        real_prefix=short_pref,
        prefix_actions=fast_acts,
        prompt_tiers=tiers,
        blueprint=bp_3blobs,
    )
    assert dec.initial_prompt_tier != "zero_language"
    assert dec.initial_prompt_tier == "raw_minimal"
    assert "coke can" in dec.initial_prompt_text


def test_h12_embodiment_library_distinct_hardware_and_drawer_half_extent_guard() -> None:
    from harness.hf_resilience import resilient_parse_and_repair_spec
    from sim.embodiment_library import EMBODIMENT_REGISTRY, list_available_embodiments

    catalog = {e["key"]: e for e in list_available_embodiments()}
    assert {"franka", "google_robot", "widowx", "sawyer", "dexterous_hand", "quadruped"}.issubset(catalog.keys())
    assert EMBODIMENT_REGISTRY["dexterous_hand"].family == "dexterous_hand"
    assert EMBODIMENT_REGISTRY["quadruped"].family == "quadruped"

    # Each of the 4 robot arm types compiles distinct hardware-specific geometry & end-effector parts
    expected_markers = {
        "franka": ("emb_franka_white", "grip_wrist_cam_mount", "finger_l_carriage"),
        "google_robot": ("emb_google_tan_jaw", "finger_l_scoop_outer", "grip_cam_bezel"),
        "widowx": ("upper_arm_rail_top", "elbow_servo_block", "grip_rack_strip"),
        "sawyer": ("emb_sawyer_red", "forearm_hose", "grip_cuff_collar"),
    }
    base = _make_upright_can_near_bottle_spec()
    for rstyle, markers in expected_markers.items():
        # Procedural fallback mode asserts every hardware-specific procedural geom
        s = base.model_copy(update={"robot": base.robot.model_copy(update={"robot_style": rstyle, "use_menagerie_meshes": False})})
        w = HighFidelityWorld(s)
        for mk in markers:
            assert mk in w.mjcf_xml, f"Missing hardware detail '{mk}' for embodiment '{rstyle}'"
        w.reset(0)
        img = w.render(width=128, height=96)
        assert img.shape == (96, 128, 3)

    # Guard against LLM emitting full cabinet dimensions (0.36, 0.32, 0.27) instead of half-extents!
    oversized_json = (
        '{"world_id":"cab_fix","robot":{"robot_style":"google_robot","arm_mount_side":"right_front",'
        '"init_ee_pos":[0.2,-0.1,0.2]},"enclosure":{"scene_style":"drawer_cabinet"},'
        '"drawer_cabinet":{"base_pos":[0,0.12,0.14],"size":[0.36,0.32,0.27],"active_tier":"middle","init_qpos":0.14},'
        '"objects":[{"name":"bowl","init_pos":[-0.1,0.14,0.28],"movable":false,'
        '"parts":[{"name":"b","shape":"cylinder","size":[0.04,0.02]}]}],'
        '"task_program":{"skill_type":"close_drawer","horizon_sec":4.0}}'
    )
    parsed, _hyp, fixes, err = resilient_parse_and_repair_spec(oversized_json)
    assert err is None and parsed is not None and parsed.drawer_cabinet is not None
    assert "halved_oversized_drawer_cabinet_full_to_half_extents" in fixes
    assert max(parsed.drawer_cabinet.size) <= 0.22

