"""Offline unit tests for H15_HF:
- Visual interpenetration (穿模) OBB auditor catches `contype=0` structures slicing into `table_mat` and healer fixes it
- Semantic end-state auditor catches unstable stacking on tall/narrow landmarks (water_bottle) while allowing flat supports (purple_cloth)
- Surgical critique surfaces visual clipping & stacking anomalies + self-inspection checklist for autonomous VLM repair
- Automated RSI log miner -> SHA-256-sealed RSIEvolutionPatch -> frozen iso-budget EWR A/B -> harness/promote.py gate
"""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.preregistration import PreregistrationConfig, save_preregistration
from evaluation.future_world_judge import judge_future_world
from harness.hf_constants import HARNESS_VERSION
from harness.hf_resilience import auto_repair_visual_clipping_and_semantics, build_surgical_critique
from harness.promote import compute_validator_hash
from harness.rsi_evolution import (
    mine_failure_logs_for_rsi,
    propose_rsi_patch,
    run_h15_ewr_frozen_ab_and_promote,
)
from scripts.data.generate_offline_fixtures import generate_offline_fixtures
from sim.high_fidelity import (
    BinEnclosureSpec,
    HighFidelitySceneSpec,
    HighFidelityWorld,
    MultiPartObjectSpec,
    ObjectPartSpec,
    RobotArmSpec,
    StaticStructureSpec,
    TaskProgramSpec,
)
import numpy as np


def _make_clipping_table_spec() -> HighFidelitySceneSpec:
    return HighFidelitySceneSpec(
        world_id="h15_clip_test",
        robot=RobotArmSpec(robot_style="franka", arm_mount_side="back_right", init_ee_pos=(0.12, 0.14, 0.24)),
        enclosure=BinEnclosureSpec(scene_style="open_tabletop", mat_size=(0.24, 0.20, 0.02)),
        structures=[
            StaticStructureSpec(
                name="cardboard_divider",
                shape="box",
                pos=(0.0, 0.16, 0.10),  # slices 35mm deep into table_mat (y<=0.20)!
                size=[0.22, 0.015, 0.12],
                rgba=[0.56, 0.44, 0.30, 1.0],
            )
        ],
        objects=[
            MultiPartObjectSpec(
                name="block",
                init_pos=(-0.05, -0.02, 0.02),
                mass=0.10,
                movable=True,
                asset_preset="none",
                parts=[ObjectPartSpec(name="core", shape="box", size=[0.018, 0.018, 0.018])],
            )
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="block",
            goal_pos=(0.08, -0.02, 0.02),
            lift_z=0.16,
            goal_tolerance=0.050,
            horizon_sec=2.5,
        ),
    )


def test_h15_visual_clipping_auditor_catches_t1_style_clip_and_healer_fixes_it() -> None:
    assert HARNESS_VERSION == "H15_HF"
    spec = _make_clipping_table_spec()
    w_bad = HighFidelityWorld(spec)
    w_bad.reset(0)
    aud_bad = w_bad.audit_visual_interpenetration()
    assert aud_bad["passed"] is False
    assert aud_bad["max_table_clip_mm"] >= 20.0
    assert any("cardboard_divider" in p["geom_a"] for p in aud_bad["clip_pairs"])

    ao_bad = w_bad.rollout_autonomous_task([], future_duration_sec=2.5, future_fps=10.0, render=True, width=128, height=96, check_replay=True)
    rl_bad = w_bad.verify_rl_training_readiness(n_seeds=2)
    j_bad = judge_future_world(
        label="clip_bad",
        spec=spec,
        real_future_frames=ao_bad["frames"][1:],
        sim_future_frames=ao_bad["frames"][1:],
        auto_out=ao_bad,
        rl_readiness=rl_bad,
        real_anchor_frame=ao_bad["frames"][0],
        sim_anchor_frame=ao_bad["frames"][0],
        n_robustness_trials=2,
    )
    assert j_bad.passed_strict_gate is False
    assert j_bad.physics_robustness.visual_clip_passed is False
    assert any("visual_interpenetration" in f for f in j_bad.hard_gate_failures)

    # Zero-token healer shifts the structure strictly outside table_mat
    healed, fixes = auto_repair_visual_clipping_and_semantics(spec)
    assert any("cardboard_divider" in fx for fx in fixes)
    w_ok = HighFidelityWorld(healed)
    w_ok.reset(0)
    aud_ok = w_ok.audit_visual_interpenetration()
    assert aud_ok["passed"] is True
    assert aud_ok["max_table_clip_mm"] <= 2.0


def test_h15_semantic_auditor_catches_narrow_landmark_stacking_but_allows_flat_cloth() -> None:
    # 1. Tall narrow water bottle + explicit tabletop goal_pos beside bottle
    can_spec = HighFidelitySceneSpec(
        world_id="h15_can_near_bottle",
        robot=RobotArmSpec(robot_style="google_robot", arm_mount_side="right_front", init_ee_pos=(0.24, -0.06, 0.24)),
        enclosure=BinEnclosureSpec(scene_style="open_tabletop", mat_size=(0.34, 0.28, 0.02)),
        objects=[
            MultiPartObjectSpec(
                name="coke_can",
                init_pos=(0.10, -0.08, 0.042),
                mass=0.12,
                movable=True,
                asset_preset="can",
                parts=[ObjectPartSpec(name="body", shape="cylinder", size=[0.024, 0.040], rgba=[0.8, 0.1, 0.1, 1.0])],
            ),
            MultiPartObjectSpec(
                name="water_bottle",
                init_pos=(0.06, 0.16, 0.075),
                movable=False,
                asset_preset="bottle",
                parts=[
                    ObjectPartSpec(name="body", shape="cylinder", size=[0.025, 0.070], rgba=[0.7, 0.85, 0.9, 0.8]),
                    ObjectPartSpec(name="cap", shape="cylinder", size=[0.012, 0.012], pos=[0.0, 0.0, 0.082], rgba=[0.9, 0.9, 0.9, 1.0]),
                ],
            ),
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="coke_can",
            destination_object="water_bottle",  # contradictory landmark name emitted by VLM!
            goal_pos=(-0.01, 0.16, 0.015),      # explicit tabletop goal beside bottle!
            lift_z=0.22,
            goal_tolerance=0.045,
            horizon_sec=2.6,
        ),
    )

    # Fixed H15 runtime respects tabletop goal_pos instead of stacking on bottle cap!
    w_ok = HighFidelityWorld(can_spec, allow_legacy_stacking=False)
    w_ok.reset(0)
    assert w_ok._is_flat_support_object("water_bottle") is False
    assert float(w_ok._resolve_goal_pos()[2]) <= 0.03
    ao_ok = w_ok.rollout_autonomous_task([], future_duration_sec=2.6, future_fps=10.0, render=False, check_replay=True)
    assert ao_ok["object_positions"]["coke_can"][-1][2] < 0.09
    assert ao_ok["end_state_audit"]["passed"] is True
    assert float(ao_ok["replay_max_diff"]) < 1e-12

    # Legacy stacking mode triggers BOTH unstable_landmark_stacking and end_state_height_mismatch -> FAIL!
    w_legacy = HighFidelityWorld(can_spec, allow_legacy_stacking=True)
    ao_leg = w_legacy.rollout_autonomous_task([], future_duration_sec=2.6, future_fps=10.0, render=True, width=128, height=96, check_replay=False)
    assert ao_leg["end_state_audit"]["passed"] is False
    assert any("unstable_landmark_stacking" in a for a in ao_leg["end_state_audit"]["anomalies"])
    rl_leg = w_legacy.verify_rl_training_readiness(n_seeds=2)
    j_leg = judge_future_world(
        label="legacy_stacking_bad",
        spec=can_spec,
        real_future_frames=ao_leg["frames"][1:],
        sim_future_frames=ao_leg["frames"][1:],
        auto_out=ao_leg,
        rl_readiness=rl_leg,
        real_anchor_frame=ao_leg["frames"][0],
        sim_anchor_frame=ao_leg["frames"][0],
        n_robustness_trials=2,
    )
    assert j_leg.passed_strict_gate is False
    assert j_leg.grade == "FAIL"
    assert j_leg.physics_robustness.end_state_semantics_ok is False

    # 2. Flat wide cloth IS a valid support surface -> placing cheese on it passes with 0 anomalies!
    cloth_spec = HighFidelitySceneSpec(
        world_id="h15_cheese_on_cloth",
        robot=RobotArmSpec(robot_style="widowx", arm_mount_side="top_center", init_ee_pos=(-0.08, 0.04, 0.16)),
        enclosure=BinEnclosureSpec(scene_style="open_tabletop"),
        objects=[
            MultiPartObjectSpec(
                name="cheese",
                init_pos=(-0.08, 0.02, 0.02),
                mass=0.10,
                movable=True,
                asset_preset="none",
                parts=[ObjectPartSpec(name="b", shape="box", size=[0.020, 0.020, 0.016])],
            ),
            MultiPartObjectSpec(
                name="purple_cloth",
                init_pos=(0.08, 0.02, 0.006),
                movable=False,
                asset_preset="cloth",
                parts=[ObjectPartSpec(name="c", shape="box", size=[0.075, 0.065, 0.005])],
            ),
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="cheese",
            destination_object="purple_cloth",
            lift_z=0.14,
            goal_tolerance=0.055,
            horizon_sec=2.8,
        ),
    )
    w_cl = HighFidelityWorld(cloth_spec)
    assert w_cl._is_flat_support_object("purple_cloth") is True
    ao_cl = w_cl.rollout_autonomous_task([], future_duration_sec=2.8, future_fps=10.0, render=False, check_replay=False)
    assert ao_cl["task_success"] is True
    assert ao_cl["end_state_audit"]["passed"] is True


def test_h15_surgical_critique_surfaces_visual_clip_and_stacking_for_autonomous_vlm_repair() -> None:
    from evaluation.video_fidelity_eval import evaluate_video_pair

    f0 = np.full((64, 64, 3), 120, dtype=np.uint8)
    pm = evaluate_video_pair([f0, f0], [f0, f0])
    critique = build_surgical_critique(
        round_idx=1,
        future_duration_sec=2.5,
        p_metrics=pm,
        auto_out={"task_success": True, "max_penetration": 0.001},
        rl_ready={"ready_for_rl": True, "reasons": []},
        rob_out={"success_count": 5, "n_trials": 5, "success_rate": 1.0},
        real_prefix=np.stack([f0, f0], axis=0),
        sim_prefix=[f0, f0],
        auto_fixes=[],
        cal_info={},
        visual_clip_audit={
            "passed": False,
            "clip_pairs": [{"geom_a": "struct_cardboard_divider", "geom_b": "table_mat", "overlap_mm": 33.0}],
        },
        end_state_audit={
            "passed": False,
            "anomalies": ["unstable_landmark_stacking:coke_can_on_water_bottle(z=0.277m)"],
        },
    )
    assert "CRITICAL TRAJECTORY-WIDE VISUAL CLIPPING FIX" in critique
    assert "struct_cardboard_divider<->table_mat(33.0mm@t=0.0s)" in critique
    assert "CRITICAL END-STATE SEMANTIC FIX" in critique
    assert "unstable_landmark_stacking" in critique
    assert "AUTONOMOUS VISUAL SELF-INSPECTION CHECKLIST" in critique


def test_h15_automated_rsi_miner_patch_proposer_and_frozen_ab_promotion(tmp_path: Path) -> None:
    fake_judgments = [
        {
            "slug": "t1_clip",
            "judgment": {"hard_gate_failures": ["visual_interpenetration:struct_cardboard_divider_vs_table_mat(33.0mm)"]},
        },
        {
            "slug": "t5_stack",
            "judgment": {"hard_gate_failures": ["unstable_landmark_stacking:coke_can_on_water_bottle(z=0.277m)"]},
        },
    ]
    mined = mine_failure_logs_for_rsi(tmp_path / "empty_runs", hf_baseline_judgments=fake_judgments)
    assert mined["hf_failure_counts"]["visual_interpenetration"] == 1
    assert mined["hf_failure_counts"]["unstable_landmark_stacking"] == 1

    patch_dir = tmp_path / "patch"
    patch = propose_rsi_patch(mined, out_dir=patch_dir, patch_id="test_patch")
    assert patch.patch_sha256 is not None and len(patch.patch_sha256) == 64
    assert (patch_dir / "evolved_playbook.json").is_file()
    assert (patch_dir / "rsi_evolution_patch.json").is_file()
    assert (patch_dir / "skills").is_dir()

    # Standard EWR frozen iso-budget A/B + harness/promote.py SHA-256 gate
    prereg_path = tmp_path / "prereg.yaml"
    save_preregistration(PreregistrationConfig(), prereg_path)
    fx = generate_offline_fixtures(
        raw_root=tmp_path / "raw",
        prepared_root=tmp_path / "prepared",
        manifests_dir=tmp_path / "manifests",
        stage2_tasks_dir=tmp_path / "stage2",
        prereg_path=prereg_path,
        dataset_name="h15_ut",
        update_preregistration=True,
    )
    vhash = compute_validator_hash()
    res = run_h15_ewr_frozen_ab_and_promote(
        test_manifest_path=fx["splits"]["test"],
        evolved_playbook_path=patch_dir / "evolved_playbook.json",
        runs_root=tmp_path / "ewr_ab",
        run_id="ut_ab",
        adapter_name="mock",
        max_calls=20,
        max_total_tokens=50_000,
        max_cost_usd=1.0,
        preregistration_path=prereg_path,
        expected_validator_sha256=vhash,
        base_dir=None,
    )
    assert res["promotion_decision"]["validator_hash_candidate"] == vhash
    assert res["promotion_decision"]["decision"] in ("PROMOTE", "REJECT")
    assert (Path(res["promotion_dir"]) / "promotion_decision.json").is_file()

    # Tampered validator hash MUST raise ValueError
    with pytest.raises(ValueError, match="tamper"):
        run_h15_ewr_frozen_ab_and_promote(
            test_manifest_path=fx["splits"]["test"],
            evolved_playbook_path=patch_dir / "evolved_playbook.json",
            runs_root=tmp_path / "ewr_ab_bad",
            run_id="ut_ab_bad",
            adapter_name="mock",
            preregistration_path=prereg_path,
            expected_validator_sha256="f" * 64,
            base_dir=None,
        )


def test_h15_trajectory_auditor_catches_arm_wall_and_arm_struct_clipping_and_fixes_both() -> None:
    """Verify full-trajectory visual-clipping audit catches arm<->wall_back & arm<->struct clipping
    and that default compiler + zero-token healer resolve both to <=2.0mm across t=0..T_end.
    """
    spec = HighFidelitySceneSpec(
        world_id="h15_arm_wall_struct_clip",
        robot=RobotArmSpec(robot_style="franka", arm_mount_side="back_left", init_ee_pos=(0.04, 0.14, 0.24)),
        enclosure=BinEnclosureSpec(scene_style="open_tabletop", mat_size=(0.24, 0.19, 0.02)),
        structures=[
            StaticStructureSpec(
                name="rear_workshop_bench",
                shape="box",
                pos=(-0.32, 0.36, 0.08),  # directly overlaps back_left arm pedestal at (-0.34, 0.34)!
                size=[0.18, 0.10, 0.08],
                rgba=[0.28, 0.24, 0.22, 1.0],
            )
        ],
        objects=[
            MultiPartObjectSpec(
                name="marker",
                init_pos=(-0.02, 0.08, 0.015),
                mass=0.10,
                movable=True,
                asset_preset="none",
                parts=[ObjectPartSpec(name="body", shape="box", size=[0.015, 0.015, 0.015])],
            )
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="marker",
            goal_pos=(0.12, 0.10, 0.015),
            lift_z=0.18,
            goal_tolerance=0.050,
            horizon_sec=2.6,
        ),
    )

    # Legacy open_tabletop wall_back + overlapping pedestal struct MUST FAIL trajectory-wide judge!
    w_bad = HighFidelityWorld(spec, legacy_open_wall_back=True)
    ao_bad = w_bad.rollout_autonomous_task(
        [], future_duration_sec=2.6, future_fps=10.0, render=True, width=128, height=96, check_replay=False
    )
    vclip_bad = ao_bad["visual_clip_audit"]
    assert vclip_bad["passed"] is False
    assert vclip_bad["max_arm_clip_mm"] > 15.0
    assert vclip_bad["peak_rollout_visual_clip_mm"] > 15.0
    kinds_bad = {str(p["kind"]) for p in vclip_bad["clip_pairs"]}
    assert "arm_struct_clip" in kinds_bad
    assert "arm_wall_clip" in kinds_bad
    rl_bad = w_bad.verify_rl_training_readiness(n_seeds=2)
    j_bad = judge_future_world(
        label="arm_wall_struct_bad",
        spec=spec,
        real_future_frames=ao_bad["frames"][1:],
        sim_future_frames=ao_bad["frames"][1:],
        auto_out=ao_bad,
        rl_readiness=rl_bad,
        real_anchor_frame=ao_bad["frames"][0],
        sim_anchor_frame=ao_bad["frames"][0],
        n_robustness_trials=2,
    )
    assert j_bad.passed_strict_gate is False
    assert j_bad.grade == "FAIL"
    assert j_bad.physics_robustness.peak_rollout_visual_clip_mm > 15.0
    assert any("visual_interpenetration" in f for f in j_bad.hard_gate_failures)

    # Default compiler omits fake wall_back when structures[] exist + healer shifts struct clear of arm pedestal!
    healed, fixes = auto_repair_visual_clipping_and_semantics(spec)
    assert any("rear_workshop_bench" in fx and "arm_" in fx for fx in fixes)
    w_ok = HighFidelityWorld(healed, legacy_open_wall_back=False)
    ao_ok = w_ok.rollout_autonomous_task(
        [], future_duration_sec=2.6, future_fps=10.0, render=False, check_replay=True
    )
    vclip_ok = ao_ok["visual_clip_audit"]
    assert vclip_ok["passed"] is True
    assert vclip_ok["max_arm_clip_mm"] <= 2.0
    assert vclip_ok["peak_rollout_visual_clip_mm"] <= 2.0
    assert float(ao_ok["replay_max_diff"]) < 1e-12
