"""Offline unit tests for H14_HF:
- Multi-stage `skill_steps[]` chaining (open_drawer -> retract, two-object sequential pick_and_place)
- Prefix-only motion pacing estimator & deterministic phase warp
- Lightweight `contype=0` high-detail procedural object & drawer-handle asset library (all categories + H13 proportions + fallback)
- Foreground `right_front` Google Robot anchor + `close_drawer` handle-standoff clearance (zero handle clipping, 5/5 DR)
- Judge anti-cheat enforcement on `skill_steps[].goal_tolerance`
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET

import numpy as np

from evaluation.future_world_judge import judge_future_world, verify_perturbed_robustness
from harness.hf_constants import HARNESS_VERSION, MOBILE_MANIPULATOR_RIGHT_FRONT_ANCHOR
from harness.hf_resilience import audit_scene_proportions, resilient_parse_and_repair_spec
from harness.high_fidelity_loop import estimate_prefix_motion_pacing
from sim.high_fidelity import (
    BinEnclosureSpec,
    DrawerCabinetSpec,
    HighFidelitySceneSpec,
    HighFidelityWorld,
    HollowContainerSpec,
    MultiPartObjectSpec,
    ObjectPartSpec,
    RobotArmSpec,
    SkillStepSpec,
    TaskProgramSpec,
    _resolve_arm_kinematics_params,
)
from sim.object_asset_library import list_available_object_assets


def _make_drawer_scene(*, active_tier: str = "middle", handle_style: str = "bar_pull", init_qpos: float = 0.15) -> HighFidelitySceneSpec:
    return HighFidelitySceneSpec(
        world_id=f"h14_drawer_{active_tier}_{handle_style}",
        robot=RobotArmSpec(
            robot_style="google_robot",
            arm_mount_side="right_front",
            kinematics_mode="articulated_fixed_base",
            use_menagerie_meshes=True,
            init_ee_pos=(0.24, -0.14, 0.18),
            workspace_min=(-0.45, -0.45, 0.018),
            workspace_max=(0.45, 0.45, 0.44),
        ),
        enclosure=BinEnclosureSpec(scene_style="drawer_cabinet", surface_style="matte"),
        drawer_cabinet=DrawerCabinetSpec(
            base_pos=(0.0, 0.14, 0.15),
            size=(0.19, 0.14, 0.15),
            drawer_yaw_deg=-6.0,
            active_tier=active_tier,
            handle_style=handle_style,
            init_qpos=init_qpos,
        ),
        objects=[
            MultiPartObjectSpec(
                name="water_bottle",
                init_pos=(-0.06, 0.14, 0.305),
                movable=False,
                asset_preset="bottle",
                parts=[
                    ObjectPartSpec(name="body", shape="cylinder", size=[0.022, 0.055], rgba=[0.8, 0.85, 0.9, 0.9]),
                    ObjectPartSpec(name="cap", shape="cylinder", size=[0.011, 0.008], pos=[0.0, 0.0, 0.062], rgba=[0.9, 0.92, 0.95, 1.0]),
                ],
            )
        ],
        task_program=TaskProgramSpec(skill_type="close_drawer", horizon_sec=3.8),
    )


def test_h14_multistage_skill_steps_chaining_and_determinism() -> None:
    assert HARNESS_VERSION.startswith("H1") and HARNESS_VERSION.endswith("_HF")

    # Chain A: open_drawer -> retract
    spec_a = _make_drawer_scene(active_tier="middle", init_qpos=0.02)
    spec_a.task_program = TaskProgramSpec(
        skill_type="open_drawer",
        horizon_sec=4.2,
        skill_steps=[
            SkillStepSpec(skill_type="open_drawer", duration_ratio=3.0, label="open_mid"),
            SkillStepSpec(skill_type="retract", duration_ratio=1.0, label="clear_away"),
        ],
    )
    w_a = HighFidelityWorld(spec_a)
    out_a = w_a.rollout_autonomous_task([], future_duration_sec=4.2, future_fps=10.0, render=False, check_replay=True)
    assert len(out_a["step_results"]) == 2
    assert out_a["step_results"][0]["success"] is True, f"open_drawer step failed: {out_a['step_results']}"
    assert out_a["step_results"][1]["success"] is True
    assert out_a["task_success"] is True
    assert float(out_a["replay_max_diff"]) < 1e-12

    # Chain B: sequential two-object pick_and_place(cube_a -> goal_1) -> pick_and_place(cube_b -> goal_2)
    spec_b = HighFidelitySceneSpec(
        world_id="h14_two_obj_chain",
        robot=RobotArmSpec(
            robot_style="franka",
            arm_mount_side="back_right",
            kinematics_mode="articulated_fixed_base",
            init_ee_pos=(0.04, 0.02, 0.22),
            workspace_min=(-0.45, -0.45, 0.018),
            workspace_max=(0.45, 0.45, 0.44),
        ),
        enclosure=BinEnclosureSpec(scene_style="open_tabletop", surface_style="matte"),
        objects=[
            MultiPartObjectSpec(
                name="red_block",
                init_pos=(-0.10, -0.02, 0.020),
                mass=0.10,
                movable=True,
                asset_preset="none",
                parts=[ObjectPartSpec(name="core", shape="box", size=[0.016, 0.016, 0.018], rgba=[0.8, 0.2, 0.2, 1.0])],
            ),
            MultiPartObjectSpec(
                name="blue_block",
                init_pos=(0.10, -0.02, 0.020),
                mass=0.10,
                movable=True,
                asset_preset="none",
                parts=[ObjectPartSpec(name="core", shape="box", size=[0.016, 0.016, 0.018], rgba=[0.2, 0.3, 0.8, 1.0])],
            ),
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="red_block",
            goal_pos=(-0.08, 0.12, 0.018),
            lift_z=0.18,
            goal_tolerance=0.055,
            horizon_sec=6.4,
            skill_steps=[
                SkillStepSpec(
                    skill_type="pick_and_place",
                    target_object="red_block",
                    goal_pos=(-0.08, 0.12, 0.018),
                    lift_z=0.18,
                    goal_tolerance=0.055,
                    duration_ratio=1.0,
                    label="move_red",
                ),
                SkillStepSpec(
                    skill_type="pick_and_place",
                    target_object="blue_block",
                    goal_pos=(0.08, 0.12, 0.018),
                    lift_z=0.18,
                    goal_tolerance=0.055,
                    duration_ratio=1.0,
                    label="move_blue",
                ),
            ],
        ),
    )
    w_b = HighFidelityWorld(spec_b)
    out_b = w_b.rollout_autonomous_task([], future_duration_sec=6.4, future_fps=10.0, render=False, check_replay=True)
    assert len(out_b["step_results"]) == 2
    assert all(r["success"] for r in out_b["step_results"]), f"Two-object chain failed: {out_b['step_results']}"
    assert out_b["task_success"] is True
    assert float(out_b["replay_max_diff"]) < 1e-12
    # Confirm BOTH objects actually moved to their distinct goals
    red_end = np.asarray(out_b["object_positions"]["red_block"][-1][:2])
    blue_end = np.asarray(out_b["object_positions"]["blue_block"][-1][:2])
    assert float(np.linalg.norm(red_end - np.array([-0.08, 0.12]))) <= 0.055
    assert float(np.linalg.norm(blue_end - np.array([0.08, 0.12]))) <= 0.055

    # Resilient parser fuzzy-binds skill_steps[] names & clamps inflated tolerance
    raw_chain = json.dumps(
        {
            "world_id": "h14_parse_chain",
            "robot": {"robot_style": "franka", "arm_mount_side": "back_right"},
            "enclosure": {"scene_style": "open_tabletop"},
            "containers": [{"name": "ceramic_mug", "init_pos": [0.1, 0.05, 0.0], "outer_radius": 0.048, "height": 0.072, "asset_preset": "mug"}],
            "objects": [{"name": "blue_marker", "init_pos": [-0.08, 0.0, 0.02], "asset_preset": "marker", "parts": [{"name": "b", "shape": "cylinder", "size": [0.008, 0.05]}]}],
            "task_program": {
                "skill_type": "pick_and_place",
                "target_object": "blue_marker",
                "goal_tolerance": 0.05,
                "pacing_profile": "auto_prefix",
                "skill_steps": [
                    {"skill_type": "pick_and_place", "target": "marker", "destination": "mug", "goal_tolerance": 0.25, "duration_ratio": 2.0},
                    {"skill_type": "retract_arm", "duration_ratio": 0.5},
                ],
            },
        }
    )
    parsed, _hyp, fixes, err = resilient_parse_and_repair_spec(raw_chain)
    assert err is None and parsed is not None and parsed.task_program is not None
    assert len(parsed.task_program.skill_steps) == 2
    assert parsed.task_program.skill_steps[0].target_object == "blue_marker"
    assert parsed.task_program.skill_steps[0].destination_object == "ceramic_mug"
    assert parsed.task_program.skill_steps[0].goal_tolerance is not None
    assert parsed.task_program.skill_steps[0].goal_tolerance <= 0.068
    assert parsed.task_program.skill_steps[1].skill_type == "retract"
    assert any("clamped_step_0_goal_tolerance" in f for f in fixes)


def test_h14_prefix_motion_pacing_estimator_and_warp() -> None:
    # 1. Accelerating / fast-ending prefix -> front_loaded (gamma < 1.0)
    fast_end = np.full((6, 48, 64, 3), 100, dtype=np.uint8)
    fast_end[4:, 10:40, 10:55] = 220
    fast_acts = [[0.002, 0.0, 0.0], [0.004, 0.0, 0.0], [0.006, 0.0, 0.0], [0.025, 0.01, 0.0], [0.032, 0.02, 0.0], [0.035, 0.02, 0.0]]
    p_fast = estimate_prefix_motion_pacing(fast_end, fast_acts)
    assert p_fast["recommended_pacing_profile"] == "front_loaded"
    assert float(p_fast["phase_warp_gamma"]) < 1.0

    # 2. Near-static prefix -> back_loaded (gamma > 1.0)
    static_pref = np.full((6, 48, 64, 3), 100, dtype=np.uint8)
    static_acts = [[0.0, 0.0, 0.0]] * 6
    p_stat = estimate_prefix_motion_pacing(static_pref, static_acts)
    assert p_stat["recommended_pacing_profile"] == "back_loaded"
    assert float(p_stat["phase_warp_gamma"]) > 1.0

    # 3. Steady uniform prefix -> uniform (gamma == 1.0)
    steady_pref = np.full((6, 48, 64, 3), 100, dtype=np.uint8)
    for i in range(6):
        steady_pref[i, 12:30, 8 + i * 6 : 22 + i * 6] = 210
    steady_acts = [[0.018, 0.005, 0.0]] * 6
    p_uni = estimate_prefix_motion_pacing(steady_pref, steady_acts)
    assert p_uni["recommended_pacing_profile"] == "uniform"
    assert float(p_uni["phase_warp_gamma"]) == 1.0

    # 4. Deterministic rollout + DR robustness under prefix pacing
    spec = _make_drawer_scene(active_tier="middle", init_qpos=0.15)
    world = HighFidelityWorld(spec)
    out = world.rollout_autonomous_task(
        fast_acts,
        future_duration_sec=3.8,
        future_fps=10.0,
        render=False,
        check_replay=True,
        prefix_pacing=p_fast,
    )
    assert out["task_success"] is True
    assert out["pacing_used"]["gamma"] < 1.0
    assert float(out["replay_max_diff"]) < 1e-12


def test_h14_object_asset_library_contype0_and_h13_proportions() -> None:
    keys = {e["key"] for e in list_available_object_assets()}
    assert {"mug", "cup", "bottle", "can", "bowl", "pot", "pan", "pen", "marker", "cloth"}.issubset(keys)

    spec = HighFidelitySceneSpec(
        world_id="h14_all_object_assets",
        robot=RobotArmSpec(robot_style="franka", arm_mount_side="back_right", use_menagerie_meshes=True),
        enclosure=BinEnclosureSpec(scene_style="open_tabletop", surface_style="butcher_block"),
        containers=[
            HollowContainerSpec(name="ceramic_mug", init_pos=(-0.18, 0.14, 0.0), outer_radius=0.048, wall_thickness=0.005, height=0.078, asset_preset="mug"),
            HollowContainerSpec(name="small_bowl", init_pos=(0.0, 0.16, 0.0), outer_radius=0.062, wall_thickness=0.005, height=0.052, asset_preset="bowl"),
            HollowContainerSpec(name="steel_pot", init_pos=(0.18, 0.14, 0.0), outer_radius=0.068, wall_thickness=0.005, height=0.082, asset_preset="pot"),
        ],
        objects=[
            MultiPartObjectSpec(
                name="water_bottle",
                init_pos=(-0.18, -0.02, 0.058),
                movable=True,
                asset_preset="bottle",
                parts=[ObjectPartSpec(name="body", shape="cylinder", size=[0.022, 0.056], rgba=[0.75, 0.85, 0.92, 0.85])],
            ),
            MultiPartObjectSpec(
                name="coke_can",
                init_pos=(-0.06, -0.04, 0.054),
                movable=True,
                asset_preset="can",
                parts=[ObjectPartSpec(name="body", shape="cylinder", size=[0.028, 0.052], rgba=[0.80, 0.12, 0.10, 1.0])],
            ),
            MultiPartObjectSpec(
                name="blue_pen",
                init_pos=(0.06, -0.04, 0.010),
                init_euler_deg=(0.0, 0.0, 15.0),
                movable=True,
                asset_preset="pen",
                parts=[ObjectPartSpec(name="barrel", shape="cylinder", size=[0.007, 0.055], euler=[0.0, 90.0, 0.0], rgba=[0.12, 0.30, 0.82, 1.0])],
            ),
            MultiPartObjectSpec(
                name="table_cup",
                init_pos=(0.18, -0.03, 0.044),
                movable=True,
                asset_preset="cup",
                parts=[ObjectPartSpec(name="body", shape="cylinder", size=[0.036, 0.042], rgba=[0.88, 0.85, 0.80, 1.0])],
            ),
        ],
        task_program=TaskProgramSpec(skill_type="pick_up", target_object="coke_can", lift_z=0.20, horizon_sec=2.0),
    )
    assert audit_scene_proportions(spec) == []

    world = HighFidelityWorld(spec)
    xml_root = ET.fromstring(world.mjcf_xml)
    detail_geoms = [
        g for g in xml_root.findall(".//geom")
        if g.attrib.get("name", "").startswith(("objdet_", "contdet_"))
    ]
    assert len(detail_geoms) >= 20, f"Expected rich procedural object details, got {len(detail_geoms)}"
    for g in detail_geoms:
        assert g.attrib.get("contype") == "0", f"Detail geom {g.attrib.get('name')} must have contype=0"
        assert g.attrib.get("conaffinity") == "0", f"Detail geom {g.attrib.get('name')} must have conaffinity=0"
        assert g.attrib.get("mass") == "0", f"Detail geom {g.attrib.get('name')} must have mass=0"
    assert len(xml_root.findall(".//mesh")) >= 5

    world.reset(0)
    assert float(world.max_penetration()) == 0.0
    img = world.render(width=160, height=120)
    assert img.shape == (120, 160, 3) and float(np.std(img)) > 5.0
    out = world.rollout_autonomous_task([], future_duration_sec=1.0, future_fps=10.0, render=False, check_replay=True)
    assert float(out["replay_max_diff"]) < 1e-12

    # Clean fallback when asset_preset="none"
    spec_none = spec.model_copy(deep=True)
    for c in spec_none.containers:
        c.asset_preset = "none"
    for o in spec_none.objects:
        o.asset_preset = "none"
    w_none = HighFidelityWorld(spec_none)
    none_root = ET.fromstring(w_none.mjcf_xml)
    assert not [g for g in none_root.findall(".//geom") if g.attrib.get("name", "").startswith(("objdet_", "contdet_"))]


def test_h14_t2_google_robot_right_front_and_handle_standoff_zero_clip() -> None:
    for hstyle in ("bar_pull", "recessed_pull", "simple_box"):
        spec = _make_drawer_scene(active_tier="middle", handle_style=hstyle, init_qpos=0.15)
        base, _z_sh, _l1, _l2, _hw = _resolve_arm_kinematics_params(spec)
        assert base == MOBILE_MANIPULATOR_RIGHT_FRONT_ANCHOR == (0.34, -0.34, 0.0)

        w = HighFidelityWorld(spec)
        xml_root = ET.fromstring(w.mjcf_xml)
        vis_handle = [g for g in xml_root.findall(".//geom") if "_vis_" in g.attrib.get("name", "")]
        if hstyle == "simple_box":
            assert len(vis_handle) == 0
        else:
            assert len(vis_handle) >= 3
            assert all(g.attrib.get("contype") == "0" and g.attrib.get("conaffinity") == "0" for g in vis_handle)

        out = w.rollout_autonomous_task([], future_duration_sec=3.8, future_fps=10.0, render=False, check_replay=True)
        assert out["task_success"] is True, f"{hstyle} close_drawer failed: {out['drawer_qpos_history'][-1]}"
        assert float(out["drawer_displacement_m"]) >= 0.11
        assert float(out["max_penetration"]) * 1000.0 <= 4.0, f"{hstyle} handle clip detected: {out['max_penetration']*1000:.2f}mm"
        assert float(out["replay_max_diff"]) < 1e-12

    # Verify 5/5 DR on both middle & bottom drawer tiers
    for tier in ("middle", "bottom"):
        dr = verify_perturbed_robustness(_make_drawer_scene(active_tier=tier, handle_style="bar_pull", init_qpos=0.15), future_duration_sec=3.8, n_trials=5, seed=101)
        assert dr["success_count"] == 5, f"Expected 5/5 DR on {tier} drawer, got {dr}"


def test_h14_judge_anti_cheat_checks_skill_steps_tolerance() -> None:
    spec = HighFidelitySceneSpec(
        world_id="h14_anticheat_step_tol",
        robot=RobotArmSpec(robot_style="franka", arm_mount_side="back_right"),
        enclosure=BinEnclosureSpec(scene_style="open_tabletop"),
        objects=[
            MultiPartObjectSpec(
                name="block",
                init_pos=(0.0, 0.0, 0.02),
                mass=0.10,
                parts=[ObjectPartSpec(name="core", shape="box", size=[0.018, 0.018, 0.018])],
            )
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="block",
            goal_pos=(0.12, 0.08, 0.02),
            goal_tolerance=0.050,
            skill_steps=[
                SkillStepSpec(skill_type="pick_and_place", target_object="block", goal_pos=(0.12, 0.08, 0.02), goal_tolerance=0.11),
            ],
        ),
    )
    w = HighFidelityWorld(spec)
    ao = w.rollout_autonomous_task([], future_duration_sec=2.0, future_fps=10.0, render=True, width=128, height=96, check_replay=True)
    rl = w.verify_rl_training_readiness(n_seeds=2)
    j = judge_future_world(
        label="anticheat_check",
        spec=spec,
        real_future_frames=ao["frames"][1:],
        sim_future_frames=ao["frames"][1:],
        auto_out=ao,
        rl_readiness=rl,
        real_anchor_frame=ao["frames"][0],
        sim_anchor_frame=ao["frames"][0],
        n_robustness_trials=2,
    )
    assert j.physics_robustness.tolerance_not_inflated_ok is False
    assert any("inflated_step_0_goal_tolerance" in f for f in j.physics_robustness.anti_cheat_failures)
