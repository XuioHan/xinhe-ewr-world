"""Offline unit tests for H11_HF:
- StaticStructureSpec & butcher_block texture & slim 5-DOF articulated arm
- Hardened Real-Video Grounding FutureWorldJudge gates (blocks hallucinated scene archetypes & visual mismatch)
- Selective / Adaptive Language Prompting Router (model tier x prefix ambiguity + Round-2 escalation)
- Structure-aware prefix-0 camera-orbit + table-yaw + photometric calibrator
"""

from __future__ import annotations

import copy
import numpy as np

from evaluation.future_world_judge import (
    compute_color_hist_similarity,
    compute_edge_structure_corr,
    judge_future_world,
)
from harness.adaptive_prompt import (
    AdaptivePromptRouter,
    assess_prefix_ambiguity,
    classify_model_tier,
)
from harness.hf_resilience import (
    auto_calibrate_spec_on_prefix,
    resilient_parse_and_repair_spec,
)
from sim.high_fidelity import (
    BinEnclosureSpec,
    HighFidelitySceneSpec,
    HighFidelityWorld,
    HollowContainerSpec,
    MultiPartObjectSpec,
    ObjectPartSpec,
    RobotArmSpec,
    StaticStructureSpec,
    TaskProgramSpec,
    scene_complexity_metrics,
)


def _make_h11_scene() -> HighFidelitySceneSpec:
    return HighFidelitySceneSpec(
        world_id="h11_butcher_structures_world",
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
            surface_style="butcher_block",
            table_yaw_deg=-22.0,
            mat_rgba=(0.58, 0.40, 0.24, 1.0),
            wall_rgba=(0.52, 0.48, 0.42, 1.0),
            ambient_strength=0.44,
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
        structures=[
            StaticStructureSpec(
                name="cardboard_divider",
                shape="box",
                pos=(-0.30, 0.24, 0.18),
                euler=(0.0, 0.0, -22.0),
                size=[0.22, 0.015, 0.18],
                rgba=(0.56, 0.44, 0.30, 1.0),
            ),
            StaticStructureSpec(
                name="side_pillar",
                shape="cylinder",
                pos=(0.50, 0.24, 0.20),
                size=[0.04, 0.20],
                rgba=(0.25, 0.26, 0.28, 1.0),
            ),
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


def test_static_structures_butcher_block_and_slim_5dof_arm() -> None:
    spec = _make_h11_scene()
    world = HighFidelityWorld(spec)
    assert "tex_butcher" in world.mjcf_xml
    assert 'name="struct_cardboard_divider"' in world.mjcf_xml
    assert 'name="struct_side_pillar"' in world.mjcf_xml
    assert 'name="grip_wrist_cam_mount"' in world.mjcf_xml  # detailed Franka wrist stereo cam!

    comp = scene_complexity_metrics(spec, world.mjcf_xml)
    assert comp["enclosure_geom_count"] >= 5

    out = world.rollout_autonomous_task([], future_duration_sec=3.6, future_fps=10.0, render=False, check_replay=True)
    assert out["task_success"] is True
    assert float(out["initial_max_penetration"]) == 0.0
    assert float(out["replay_max_diff"]) < 1e-12

    # Resilient parser preserves structures[] & butcher_block cleanly
    parsed, _hyp, _fixes, err = resilient_parse_and_repair_spec(spec.model_dump_json(), fallback_world_id="check")
    assert err is None and parsed is not None
    assert parsed.enclosure.surface_style == "butcher_block"
    assert len(parsed.structures) == 2
    assert parsed.structures[0].name == "cardboard_divider"


def test_real_video_grounding_judge_blocks_hallucinated_scene_and_visual_mismatch() -> None:
    spec = _make_h11_scene()
    world = HighFidelityWorld(spec)
    out = world.rollout_autonomous_task([], future_duration_sec=3.6, future_fps=10.0, render=True, width=160, height=120, check_replay=True)
    rl = world.verify_rl_training_readiness(n_seeds=3)
    sim_frames = out["frames"]

    # 1. Grounded match passes with high real_video_grounding_score & Grade S/A
    j_ok = judge_future_world(
        label="grounded_ok",
        spec=spec,
        real_future_frames=sim_frames[1:],
        sim_future_frames=sim_frames[1:],
        auto_out=out,
        rl_readiness=rl,
        real_anchor_frame=sim_frames[0],
        sim_anchor_frame=sim_frames[0],
        expected_robot="franka",
        expected_skill="pick_and_place",
        expected_scene_style="open_tabletop",
        n_robustness_trials=3,
    )
    assert j_ok.passed_strict_gate is True
    assert j_ok.grade in ("S", "A")
    assert j_ok.scene_archetype_match is True
    assert j_ok.real_video_grounding_score >= 85.0
    assert j_ok.dynamic_visual.edge_structure_corr > 0.90
    assert j_ok.dynamic_visual.color_hist_similarity > 0.95
    assert j_ok.dynamic_visual.end_state_color_corr > 0.95

    # 2. Hallucinated scene archetype (e.g. drawer_cabinet expected vs open_tabletop built) = INSTANT FAIL!
    j_arch = judge_future_world(
        label="hallucinated_archetype",
        spec=spec,
        real_future_frames=sim_frames[1:],
        sim_future_frames=sim_frames[1:],
        auto_out=out,
        rl_readiness=rl,
        real_anchor_frame=sim_frames[0],
        sim_anchor_frame=sim_frames[0],
        expected_scene_style="drawer_cabinet",
        n_robustness_trials=2,
    )
    assert j_arch.passed_strict_gate is False
    assert j_arch.grade == "FAIL"
    assert j_arch.scene_archetype_match is False
    assert any("hallucinated_scene_archetype" in r for r in j_arch.grounding_gate_failures)

    # 3. Visually mismatched video (inverted + flipped frames) = INSTANT FAIL even when physics=100%!
    bad_real = [255 - np.flipud(f) for f in sim_frames[1:]]
    j_vis = judge_future_world(
        label="visual_mismatch",
        spec=spec,
        real_future_frames=bad_real,
        sim_future_frames=sim_frames[1:],
        auto_out=out,
        rl_readiness=rl,
        real_anchor_frame=255 - np.flipud(sim_frames[0]),
        sim_anchor_frame=sim_frames[0],
        expected_scene_style="open_tabletop",
        n_robustness_trials=2,
    )
    assert j_vis.passed_strict_gate is False
    assert j_vis.grade == "FAIL"
    assert len(j_vis.grounding_gate_failures) >= 2


def test_adaptive_prompt_router_selective_routing_and_round2_escalation() -> None:
    assert classify_model_tier("gpt-6.3-astra") == "frontier"
    assert classify_model_tier("gpt-6.2-astra") == "frontier"
    assert classify_model_tier("gpt-6.2-sol") == "mid_tier"
    assert classify_model_tier("gpt-6-sol") == "mid_tier"
    assert classify_model_tier("gpt-5.6-terra") == "lightweight"

    tiers = {
        "zero_language": "",
        "raw_minimal": "put marker in pot",
        "structured_goal_cue": "Pick up the marker from the tabletop and place it inside the open silver pot.",
    }
    router = AdaptivePromptRouter(policy="adaptive", allow_round2_escalation=True)

    # Clean, high-motion prefix (low ambiguity)
    clean_f0 = np.full((96, 128, 3), 130, dtype=np.uint8)
    clean_f1 = clean_f0.copy()
    clean_f1[20:70, 30:90] = 220
    clean_pref = np.stack([clean_f0, clean_f1, clean_f1], axis=0)
    clean_acts = [[0.04, 0.04, 0.0, 0, 0, 0, 1.0]] * 3
    clean_bp = {"salient_color_blobs": [{"uv": [0.5, 0.5], "rgb": [0.8, 0.2, 0.2], "salience": 0.6}], "spatial_3x3_rgb": {"r0c0": [0.5, 0.5, 0.5]}}

    d_astra_easy = router.route_initial(
        model_name="gpt-6.3-astra",
        real_prefix=clean_pref,
        prefix_actions=clean_acts,
        prompt_tiers=tiers,
        blueprint=clean_bp,
    )
    assert d_astra_easy.ambiguity.difficulty_level == "easy"
    assert d_astra_easy.initial_prompt_tier == "zero_language"
    assert d_astra_easy.initial_word_count == 0

    # Cluttered, near-static prefix (high ambiguity)
    rng = np.random.default_rng(7)
    noisy_f0 = rng.integers(0, 255, size=(96, 128, 3), dtype=np.uint8)
    clutter_pref = np.stack([noisy_f0, noisy_f0, noisy_f0], axis=0)
    static_acts = [[0.0, 0.0, 0.0, 0, 0, 0, 1.0]] * 3
    clutter_bp = {
        "salient_color_blobs": [{"uv": [0.2, 0.3]}, {"uv": [0.5, 0.6]}, {"uv": [0.8, 0.4]}],
        "spatial_3x3_rgb": {f"r{r}c{c}": [0.1 * r, 0.4 * c, 0.9 - 0.3 * r] for r in range(3) for c in range(3)},
    }

    d_astra_hard = router.route_initial(
        model_name="gpt-6.3-astra",
        real_prefix=clutter_pref,
        prefix_actions=static_acts,
        prompt_tiers=tiers,
        blueprint=clutter_bp,
    )
    assert d_astra_hard.ambiguity.difficulty_level == "hard"
    assert d_astra_hard.initial_prompt_tier == "structured_goal_cue"
    assert d_astra_hard.initial_word_count > 5

    # Mid-tier 6.2-sol receives raw_minimal on easy and structured_goal_cue on hard (NOT one-size-fits-all!)
    d_62sol_easy = router.route_initial(
        model_name="gpt-6.2-sol",
        real_prefix=clean_pref,
        prefix_actions=clean_acts,
        prompt_tiers=tiers,
        blueprint=clean_bp,
    )
    assert d_62sol_easy.initial_prompt_tier == "raw_minimal"

    # Round-2 closed-loop escalation: silent on good Round 1, escalates on weak Round 1!
    d_same, msg_none = router.maybe_escalate_round2(
        d_astra_easy,
        round1_rec={"autonomous_task_success": True, "rl_ready": True, "dr_robustness_rate": 1.0, "prefix_edge_corr": 0.32, "prefix_color_corr": 0.95},
        prompt_tiers=tiers,
    )
    assert msg_none is None and d_same.escalated_round2 is False

    d_esc, msg_esc = router.maybe_escalate_round2(
        d_astra_easy,
        round1_rec={"autonomous_task_success": False, "rl_ready": False, "dr_robustness_rate": 0.33, "prefix_edge_corr": 0.08, "prefix_color_corr": 0.82},
        prompt_tiers=tiers,
    )
    assert msg_esc is not None and d_esc.escalated_round2 is True
    assert d_esc.escalated_prompt_tier == "raw_minimal"
    assert "put marker in pot" in msg_esc


def test_structure_aware_prefix_calibrator_aligns_camera_and_yaw() -> None:
    ref_spec = _make_h11_scene()
    w_ref = HighFidelityWorld(ref_spec)
    w_ref.reset(0)
    ref_img = w_ref.render(width=160, height=120)
    ref_pref = np.stack([ref_img, ref_img, ref_img], axis=0)

    # Misalign camera azimuth, fovy, and ambient exposure
    misaligned = copy.deepcopy(ref_spec)
    misaligned.camera.pos = (0.14, -0.54, 0.38)
    misaligned.camera.fovy = 56.0
    misaligned.enclosure.ambient_strength = 0.24

    cal_spec, info = auto_calibrate_spec_on_prefix(misaligned, ref_pref, max_evals=22)
    assert info["prefix0_score_after"] > info["prefix0_score_before"] + 0.03
    assert len(info["applied_calibrations"]) >= 2
    # Sobel edge corr + color hist helpers return bounded values
    rf = ref_img.astype(np.float32) / 255.0
    assert compute_edge_structure_corr(rf, rf) > 0.99
    assert compute_color_hist_similarity(rf, rf) > 0.99
