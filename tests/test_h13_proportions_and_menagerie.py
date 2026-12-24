"""Offline unit tests for H13_HF:
- Realistic relative object-to-container proportions (compact mug + full-size pen achieves >=4/5 DR without cup bloat)
- Strict proportion-preservation caps in auto_repair_physical_solvability (<=1.12x container growth, >=0.86x trim)
- audit_scene_proportions flags oversized containers, tiny stubs, and extreme diameter distortion
- Hybrid official google-deepmind/mujoco_menagerie CAD meshes + clean procedural fallback
- Single-source-of-truth hf_constants consistency & deduplicated _normalize_hf_spec_json delegation
"""

from __future__ import annotations

import json

from evaluation.future_world_judge import verify_perturbed_robustness
from harness.hf_constants import (
    HARNESS_VERSION,
    HEALER_MAX_CONTAINER_GROWTH_RATIO,
    HEALER_MIN_OBJECT_SHRINK_RATIO,
    MIN_TARGET_MAX_SPAN_M,
)
from harness.hf_resilience import audit_scene_proportions, auto_repair_physical_solvability
from harness.high_fidelity_loop import _normalize_hf_spec_json, build_hf_system_prompt
from sim.embodiment_library import has_local_menagerie_meshes, list_available_embodiments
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


def _make_realistic_mug_pen_spec(*, use_menagerie_meshes: bool = True, robot_style: str = "franka") -> HighFidelitySceneSpec:
    return HighFidelitySceneSpec(
        world_id="h13_realistic_mug_pen",
        robot=RobotArmSpec(
            robot_style=robot_style,
            arm_mount_side="back_right",
            kinematics_mode="articulated_fixed_base",
            use_menagerie_meshes=use_menagerie_meshes,
            init_ee_pos=(0.24, 0.16, 0.28),
            workspace_min=(-0.45, -0.45, 0.018),
            workspace_max=(0.45, 0.45, 0.44),
        ),
        enclosure=BinEnclosureSpec(scene_style="open_tabletop", table_shape="round"),
        containers=[
            HollowContainerSpec(
                name="ceramic_mug",
                init_pos=(0.04, 0.10, 0.0),
                outer_radius=0.048,
                wall_thickness=0.005,
                height=0.072,
                segments=16,
            )
        ],
        objects=[
            MultiPartObjectSpec(
                name="blue_marker",
                init_pos=(0.04, 0.10, 0.062),
                init_euler_deg=(0.0, 0.0, 0.0),
                mass=0.09,
                movable=True,
                parts=[
                    ObjectPartSpec(name="barrel", shape="cylinder", size=[0.009, 0.056], pos=[0.0, 0.0, 0.0], rgba=[0.12, 0.30, 0.78, 1.0]),
                    ObjectPartSpec(name="cap", shape="cylinder", size=[0.010, 0.012], pos=[0.0, 0.0, 0.056], rgba=[0.08, 0.18, 0.55, 1.0]),
                ],
            )
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="blue_marker",
            goal_pos=(-0.10, 0.02, 0.015),
            lift_z=0.22,
            goal_tolerance=0.055,
            horizon_sec=4.2,
        ),
    )


def test_h13_compact_realistic_mug_and_pen_passes_dr_without_bloating_cup() -> None:
    spec = _make_realistic_mug_pen_spec()
    # Realistic upright marker (diam 2cm, height 12.4cm) inside compact 4.8cm-radius ceramic mug!
    dr = verify_perturbed_robustness(spec, future_duration_sec=4.2, n_trials=5, seed=101)
    assert dr["success_count"] >= 4, f"Compact realistic mug (r=0.048m) + upright marker should hit >=4/5 DR, got {dr}"
    assert float(spec.containers[0].outer_radius) <= 0.052


def test_h13_audit_scene_proportions_catches_bloat_and_tiny_stubs() -> None:
    bad_spec = HighFidelitySceneSpec(
        world_id="h13_bad_proportions",
        robot=RobotArmSpec(robot_style="franka", arm_mount_side="back_right"),
        enclosure=BinEnclosureSpec(scene_style="open_tabletop", mat_size=(0.30, 0.25, 0.01)),
        containers=[
            HollowContainerSpec(
                name="giant_pot",
                init_pos=(0.05, 0.05, 0.0),
                outer_radius=0.11,
                wall_thickness=0.008,
                height=0.075,
            )
        ],
        objects=[
            MultiPartObjectSpec(
                name="tiny_stub",
                init_pos=(0.05, 0.05, 0.02),
                movable=True,
                parts=[ObjectPartSpec(name="core", shape="box", size=[0.0075, 0.0075, 0.0075])],
            )
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="tiny_stub",
            destination_object="giant_pot",
            goal_pos=(-0.08, 0.02, 0.015),
        ),
    )
    warns = audit_scene_proportions(bad_spec)
    assert any("oversized_container:giant_pot" in w for w in warns), f"Expected oversized_container warning, got {warns}"
    assert any("tiny_target_object:tiny_stub" in w for w in warns), f"Expected tiny_target_object warning, got {warns}"
    assert any("bloated_container_vs_target:giant_pot" in w for w in warns), f"Expected bloated_container_vs_target warning, got {warns}"
    assert MIN_TARGET_MAX_SPAN_M == 0.024


def test_h13_healer_respects_strict_proportion_caps() -> None:
    # Tight 0.052m container + slightly wide 0.092m pen -> even if healer nudges geometry,
    # it MUST obey <=1.12x container growth and >=0.86x object shrink caps.
    spec = _make_realistic_mug_pen_spec()
    spec.containers[0].outer_radius = 0.052
    spec.objects[0].init_pos = (0.056, 0.10, 0.062)
    spec.objects[0].parts[0].size = [0.009, 0.056]
    spec.task_program.lift_z = 0.13

    orig_r = float(spec.containers[0].outer_radius)
    orig_hl = float(spec.objects[0].parts[0].size[1])
    healed, _fixes = auto_repair_physical_solvability(spec, [], future_duration_sec=4.2, check_dr=True)
    new_r = float(healed.containers[0].outer_radius)
    new_hl = float(healed.objects[0].parts[0].size[1])
    assert new_r <= orig_r * HEALER_MAX_CONTAINER_GROWTH_RATIO + 1e-4
    assert new_hl >= orig_hl * HEALER_MIN_OBJECT_SHRINK_RATIO - 1e-4


def test_h13_hybrid_menagerie_cad_and_procedural_fallback() -> None:
    catalog = {e["key"]: e for e in list_available_embodiments()}
    for style, marker in (
        ("franka", "mng_franka_hand_0"),
        ("google_robot", "mng_google_link_gripper_v"),
        ("widowx", "mng_wx_wx250s_7_gripper"),
        ("sawyer", "mng_sawyer_l6_3"),
    ):
        assert catalog[style]["menagerie_local_available"] == has_local_menagerie_meshes(style)
        # CAD mode (when local meshes exist)
        s_cad = _make_realistic_mug_pen_spec(use_menagerie_meshes=True, robot_style=style)
        w_cad = HighFidelityWorld(s_cad)
        if has_local_menagerie_meshes(style):
            assert marker in w_cad.mjcf_xml, f"Expected Menagerie mesh '{marker}' in XML for {style}"
        w_cad.reset(0)
        assert float(w_cad.max_penetration()) == 0.0
        img_cad = w_cad.render(width=128, height=96)
        assert img_cad.shape == (96, 128, 3)

        # Deterministic replay check on CAD mode
        out_cad = w_cad.rollout_autonomous_task([], future_duration_sec=1.0, future_fps=10.0, render=False, check_replay=True)
        assert float(out_cad["replay_max_diff"]) < 1e-12

        # Clean procedural fallback mode
        s_proc = _make_realistic_mug_pen_spec(use_menagerie_meshes=False, robot_style=style)
        w_proc = HighFidelityWorld(s_proc)
        assert marker not in w_proc.mjcf_xml, f"Procedural fallback must NOT reference '{marker}'"
        w_proc.reset(0)
        img_proc = w_proc.render(width=128, height=96)
        assert img_proc.shape == (96, 128, 3)


def test_h13_single_source_of_truth_and_deduplicated_normalizer() -> None:
    prompt = build_hf_system_prompt(autonomous_mode=True)
    assert HARNESS_VERSION.startswith("H1") and HARNESS_VERSION.endswith("_HF")
    assert "0.038" in prompt and "0.052" in prompt  # canonical realistic cup/mug radii

    raw = json.dumps(
        {
            "world_id": "h13_norm_check",
            "robot": {"robot_style": "franka", "arm_mount_side": "back_right", "use_menagerie_meshes": False},
            "enclosure": {"scene_style": "open_tabletop"},
            "objects": [{"name": "block", "init_pos": [0.0, 0.0, 0.02], "parts": [{"name": "b", "shape": "box", "size": [0.02, 0.02, 0.02]}]}],
            "task_program": {"skill_type": "pick_up", "target_object": "block", "goal_tolerance": 0.25},
        }
    )
    norm_json = _normalize_hf_spec_json(raw)
    spec = HighFidelitySceneSpec.model_validate_json(norm_json)
    assert spec.robot.use_menagerie_meshes is False
    assert spec.task_program is not None and spec.task_program.goal_tolerance <= 0.068
