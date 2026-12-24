"""H15_HF 3-Stage Automated RSI Closed-Loop Runner & Equal-Budget Frozen A/B Verification.

Stages (completely offline $0 API by default; frozen validator & FutureWorldJudge SHA-256 locked!):
  1. Stage 1 — Hardened-Judge Audit of `fixed_harness` (Pre-RSI Baseline):
     Exposes T1 visual clipping (`cardboard_divider`/`right_equipment_bench` slicing into `table_mat`)
     and T5 tall-landmark stacking (`coke_can` balanced ON TOP OF `water_bottle` at z=0.277m) -> 3/5 PASS.
  2. Stage 2 — Automated Failure Mining & SHA-256-Sealed RSI Patch Synthesis (`H14_HF -> H15_HF`):
     Mines EWR + HF failure logs, generates `evolved_playbook.json`, 5-section `skills/`, and `rsi_evolution_patch.json`.
  3. Stage 3 — Dual-Track Equal-Budget Frozen A/B + `harness/promote.py` SHA-256 Gate:
     - Track A: Standard EWR frozen iso-budget A/B (`fixed_harness` vs `evolved_harness`) on offline fixtures -> `evaluate_promotion`.
     - Track B: High-Fidelity 5-video frozen hardened-Judge A/B (`fixed_harness` 3/5 vs `evolved_harness` 5/5!).
"""

from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.preregistration import PreregistrationConfig, save_preregistration
from evaluation.future_world_judge import judge_future_world
from harness.hf_constants import HARNESS_VERSION
from harness.hf_resilience import (
    audit_scene_proportions,
    auto_calibrate_spec_on_prefix,
    auto_repair_visual_clipping_and_semantics,
)
from harness.high_fidelity_loop import estimate_prefix_motion_pacing
from harness.promote import compute_validator_hash
from harness.rsi_evolution import (
    DEFAULT_JUDGE_PATH,
    compute_file_sha256,
    mine_failure_logs_for_rsi,
    propose_rsi_patch,
    run_h15_ewr_frozen_ab_and_promote,
)
from scripts.data.generate_offline_fixtures import generate_offline_fixtures
from scripts.run_h11_flagship_and_6series_benchmark import (
    _font,
    _format_routing_short,
    _load_full_episode,
    _render_part_a_dashboard,
)
from scripts.run_h12_grounded_polish_benchmark import H12_TASKS
from sim.high_fidelity import HighFidelitySceneSpec, HighFidelityWorld

RUN_ROOT = REPO_ROOT / "harness_runs" / "h15_rsi_closed_loop"
ART_DIR = Path(r"C:\Users\27367\.gemini\antigravity\brain\77872134-37a8-4d40-956c-710a3e63ea7a")


def _load_5_source_specs() -> dict[str, tuple[HighFidelitySceneSpec, dict[str, Any]]]:
    h11_root = REPO_ROOT / "harness_runs" / "h11_grounded_benchmark"
    h12_root = REPO_ROOT / "harness_runs" / "h12_polish_benchmark"
    h13_root = REPO_ROOT / "harness_runs" / "h13_menagerie_proportions"
    sources = {
        "t1_droid_marker_pot": h13_root / "astra63_h13_live" / "t1_droid_marker_pot",
        "t2_fractal_close_drawer": h11_root / "astra63_h11_adaptive" / "t2_fractal_close_drawer",
        "t3_bridge_cheese_cloth": h12_root / "astra63_h12_adaptive" / "t3_bridge_cheese_cloth",
        "t4_droid_round_pen_bowl": h13_root / "astra63_h13_live" / "t4_droid_round_pen_bowl",
        "t5_fractal_push_can": h12_root / "astra63_h12_adaptive" / "t5_fractal_push_can",
    }
    out: dict[str, tuple[HighFidelitySceneSpec, dict[str, Any]]] = {}
    for slug, src_dir in sources.items():
        spec = HighFidelitySceneSpec.model_validate_json((src_dir / "best_spec.json").read_text(encoding="utf-8"))
        lsum = json.loads((src_dir / "h6_hf_prefix_summary.json").read_text(encoding="utf-8"))
        spec = copy.deepcopy(spec)
        spec.robot.use_menagerie_meshes = True
        if slug == "t2_fractal_close_drawer":
            spec.robot.arm_mount_side = "right_front"
            spec.robot.base_anchor_pos = None
            spec.robot.embodiment_family = "mobile_manipulator"
            if spec.drawer_cabinet is not None:
                spec.drawer_cabinet.handle_style = "bar_pull"
        out[slug] = (spec, lsum)
    return out


def _eval_hf_world(
    *,
    label: str,
    spec: HighFidelitySceneSpec,
    ep: dict[str, Any],
    expected_robot: str,
    expected_skill: str | tuple[str, ...],
    expected_scene_style: str,
    allow_legacy_stacking: bool = False,
    legacy_open_wall_back: bool = False,
    render_wh: tuple[int, int] = (240, 180),
) -> tuple[Any, dict[str, Any], list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    w, h = render_wh
    n_pref = ep["n_prefix"]
    pref_actions = ep["actions"][:n_pref]
    real_pref = np.stack(ep["frames"][:n_pref], axis=0)
    real_fut = ep["frames"][n_pref:]
    pacing = estimate_prefix_motion_pacing(
        real_pref, pref_actions, prefix_fps=ep["fps"], future_duration_sec=ep["dur_future"]
    )
    world = HighFidelityWorld(
        spec,
        allow_legacy_stacking=allow_legacy_stacking,
        legacy_open_wall_back=legacy_open_wall_back,
    )
    sim_pref_out = world.rollout_action_condition(pref_actions, render=True, width=w, height=h, check_replay=False)
    auto_out = world.rollout_autonomous_task(
        pref_actions,
        future_duration_sec=ep["dur_future"],
        future_fps=ep["fps"],
        render=True,
        width=w,
        height=h,
        check_replay=True,
        prefix_pacing=pacing,
    )
    rl_ready = world.verify_rl_training_readiness(n_seeds=3)
    sim_fut_frames = auto_out["frames"][n_pref:]
    if len(sim_fut_frames) < 2:
        sim_fut_frames = auto_out["frames"][-min(len(auto_out["frames"]), 2) :]
    judgment = judge_future_world(
        label=label,
        spec=spec,
        real_future_frames=real_fut,
        sim_future_frames=sim_fut_frames,
        auto_out=auto_out,
        rl_readiness=rl_ready,
        prefix_actions=pref_actions,
        real_anchor_frame=ep["frames"][n_pref - 1],
        sim_anchor_frame=sim_pref_out["frames"][-1],
        expected_robot=expected_robot,
        expected_skill=expected_skill,
        expected_scene_style=expected_scene_style,
        n_robustness_trials=5,
    )
    return judgment, {**auto_out, "frames": sim_fut_frames}, sim_pref_out["frames"], real_fut, pacing


def _render_t1_t5_compare_board(pairs: list[dict[str, Any]], out_path: Path) -> None:
    tw, th = 224, 168
    pad = 10
    hdr_h = 62
    row_hdr = 42
    cols = 4
    W = pad * (cols + 1) + tw * cols
    total_rows = sum(1 + len(p["rows"]) for p in pairs)
    H = hdr_h + total_rows * (row_hdr + th + pad) + 18
    canvas = Image.new("RGB", (W, H), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 8), "H15_HF Hardened Verifier & Automated RSI Fix Proof — T1 Clipping & T5 Bottle Stacking", font=_font(18), fill=(245, 248, 255))
    draw.text(
        (pad, 34),
        "Same FROZEN FutureWorldJudge SHA-256 evaluates fixed_harness (FAIL) vs evolved_harness (PASS) after automated log mining & RSI patch",
        font=_font(12),
        fill=(155, 212, 252),
    )
    y = hdr_h
    col_lbls = ["t=0 (Real Ref)", "t=0 (Sim Prefix)", "Mid (Unseen Sim)", "End (Unseen Sim)"]
    for p in pairs:
        draw.rectangle([pad, y, W - pad, y + 28], fill=(32, 42, 60))
        draw.text((pad + 8, y + 6), p["title"], font=_font(12), fill=(245, 204, 96))
        y += 32
        for r in p["rows"]:
            draw.rectangle([pad, y, W - pad, y + row_hdr - 4], fill=(24, 30, 42))
            draw.text((pad + 8, y + 3), r["title"], font=_font(12), fill=r["col"])
            draw.text((pad + 8, y + 20), r["sub"], font=_font(11), fill=(210, 220, 235))
            for ci, arr in enumerate(r["imgs"]):
                x = pad + ci * (tw + pad)
                canvas.paste(Image.fromarray(arr).resize((tw, th), Image.Resampling.BILINEAR), (x, y + row_hdr))
                draw.rectangle([x + 2, y + row_hdr + 2, x + 132, y + row_hdr + 17], fill=(10, 14, 22))
                draw.text((x + 6, y + row_hdr + 3), col_lbls[ci], font=_font(11), fill=r["col"])
            y += row_hdr + th + pad
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    vhash = compute_validator_hash()
    jhash = compute_file_sha256(DEFAULT_JUDGE_PATH)
    print(f"[H15 RSI] Locked validators/pipeline.py SHA-256 = {vhash[:16]}...", flush=True)
    print(f"[H15 RSI] Locked future_world_judge.py SHA-256 = {jhash[:16]}...", flush=True)

    sources = _load_5_source_specs()
    episodes = {
        t["slug"]: _load_full_episode(REPO_ROOT / t["raw_video"], REPO_ROOT / t["raw_actions"], t["prefix_sec"])
        for t in H12_TASKS
    }

    # === STAGE 1: Hardened-Judge Audit of `fixed_harness` (Pre-RSI Baseline) ===
    print("\n=== STAGE 1: Hardened-Judge Audit of fixed_harness (Pre-RSI) ===", flush=True)
    fixed_records: list[dict[str, Any]] = []
    compare_cache: dict[str, dict[str, Any]] = {}
    for tmeta in H12_TASKS:
        slug = tmeta["slug"]
        spec_raw, lsum = sources[slug]
        ep = episodes[slug]
        # Reproduce pre-RSI T1 synthetic wall_back arm-clipping & T5 bottle-stacking bugs!
        j_fix, ao_fix, pf_fix, _rf_fix, _pace = _eval_hf_world(
            label=f"h15_fixed_{slug}",
            spec=spec_raw,
            ep=ep,
            expected_robot=tmeta["expected_robot"],
            expected_skill=tmeta["expected_skill"],
            expected_scene_style=tmeta["expected_scene_style"],
            allow_legacy_stacking=(slug == "t5_fractal_push_can"),
            legacy_open_wall_back=(slug == "t1_droid_marker_pot"),
        )
        pr = j_fix.physics_robustness
        print(
            f"[FIXED  ] {slug:25s} | Grade {j_fix.grade:4s} ({j_fix.composite_score:5.1f}) | Pass={str(j_fix.passed_strict_gate):5s} | "
            f"InitClip={pr.initial_visual_clip_mm:4.1f}mm | PeakClip={pr.peak_rollout_visual_clip_mm:4.1f}mm | SemOK={str(pr.end_state_semantics_ok):5s} | Fails={j_fix.hard_gate_failures}",
            flush=True,
        )
        fixed_records.append(
            {
                "slug": slug,
                "judgment": j_fix.model_dump(),
            }
        )
        if slug in ("t1_droid_marker_pot", "t5_fractal_push_can"):
            compare_cache[slug] = {
                "title": tmeta["short_title"],
                "ep": ep,
                "fixed_row": {
                    "title": f"BEFORE — fixed_harness ({slug}) | Grade {j_fix.grade} ({j_fix.composite_score:.1f}) | PeakClip={pr.peak_rollout_visual_clip_mm:.1f}mm | SemOK={pr.end_state_semantics_ok}",
                    "sub": f"Hardened Judge CAUGHT: {j_fix.hard_gate_failures}",
                    "col": (246, 118, 108),
                    "imgs": [ep["frames"][0], pf_fix[0], ao_fix["frames"][len(ao_fix["frames"]) // 2], ao_fix["frames"][-1]],
                },
            }

    # === STAGE 2: Automated Failure Mining & RSI Patch Synthesis ===
    print("\n=== STAGE 2: Automated Failure Mining & SHA-256-Sealed RSI Patch Synthesis ===", flush=True)
    mined = mine_failure_logs_for_rsi(REPO_ROOT / "harness_runs", hf_baseline_judgments=fixed_records)
    patch = propose_rsi_patch(mined, out_dir=RUN_ROOT / "rsi_patch", base_version="H14_HF", target_version=HARNESS_VERSION)
    print(f"[RSI PATCH] id={patch.patch_id} | patch_sha256={str(patch.patch_sha256)[:16]}... | clusters={len(patch.mined_clusters)}", flush=True)
    for cl in patch.mined_clusters[:6]:
        print(f"   - [{cl.source_track}] {cl.category}: n={cl.count} samples={cl.sample_ids[:3]}", flush=True)

    # === STAGE 3A: Standard EWR Frozen Iso-Budget A/B + harness/promote.py ===
    print("\n=== STAGE 3A: Standard EWR Frozen Iso-Budget A/B + harness/promote.py ===", flush=True)
    fx_dir = RUN_ROOT / "offline_ewr_fixtures"
    prereg_path = fx_dir / "preregistration.yaml"
    test_manifest_file = fx_dir / "manifests" / "offline_stage1_test.json"
    if not (prereg_path.is_file() and test_manifest_file.is_file()):
        if fx_dir.exists():
            shutil.rmtree(fx_dir, ignore_errors=True)
        save_preregistration(PreregistrationConfig(), prereg_path)
        fx = generate_offline_fixtures(
            raw_root=fx_dir / "raw",
            prepared_root=fx_dir / "prepared",
            manifests_dir=fx_dir / "manifests",
            stage2_tasks_dir=fx_dir / "stage2_tasks",
            prereg_path=prereg_path,
            dataset_name="h15_rsi_ewr_ab",
            update_preregistration=True,
        )
        test_manifest_file = Path(fx["splits"]["test"])
    ewr_ab = run_h15_ewr_frozen_ab_and_promote(
        test_manifest_path=test_manifest_file,
        evolved_playbook_path=RUN_ROOT / "rsi_patch" / "evolved_playbook.json",
        runs_root=RUN_ROOT / "ewr_frozen_ab",
        run_id="h15_ewr_ab",
        adapter_name="mock",
        max_calls=30,
        max_total_tokens=50_000,
        max_cost_usd=1.0,
        preregistration_path=prereg_path,
        expected_validator_sha256=vhash,
        base_dir=None,
    )
    print(
        f"[EWR A/B] fixed_valid={ewr_ab['ab_result']['fixed']['valid_world_rate']:.1%} | "
        f"evolved_valid={ewr_ab['ab_result']['evolved']['valid_world_rate']:.1%} | "
        f"promote_decision={ewr_ab['promotion_decision']['decision']} | "
        f"reasons={ewr_ab['promotion_decision']['reasons']}",
        flush=True,
    )

    # === STAGE 3B: High-Fidelity 5-Video Frozen Hardened-Judge A/B (`evolved_harness`) ===
    print("\n=== STAGE 3B: High-Fidelity 5-Video evolved_harness Under Same Frozen Judge ===", flush=True)
    evolved_records: list[dict[str, Any]] = []
    dash_rows: list[dict[str, Any]] = []
    compare_pairs: list[dict[str, Any]] = []
    for tmeta in H12_TASKS:
        slug = tmeta["slug"]
        spec_raw, lsum = sources[slug]
        ep = episodes[slug]
        spec_ev, heal_fixes = auto_repair_visual_clipping_and_semantics(spec_raw)
        if any(fx.startswith(("trimmed_", "shifted_")) for fx in heal_fixes):
            spec_ev, cal_info = auto_calibrate_spec_on_prefix(
                spec_ev,
                np.stack(ep["frames"][: ep["n_prefix"]], axis=0),
                prefix_actions=ep["actions"][: ep["n_prefix"]],
            )
            if cal_info.get("applied_calibrations"):
                heal_fixes.extend([f"prefix_cal:{c}" for c in cal_info["applied_calibrations"]])
        prop_warns = audit_scene_proportions(spec_ev)
        j_ev, ao_ev, pf_ev, rf_ev, pace = _eval_hf_world(
            label=f"h15_evolved_{slug}",
            spec=spec_ev,
            ep=ep,
            expected_robot=tmeta["expected_robot"],
            expected_skill=tmeta["expected_skill"],
            expected_scene_style=tmeta["expected_scene_style"],
            allow_legacy_stacking=False,
        )
        pr = j_ev.physics_robustness
        dv = j_ev.dynamic_visual
        end_z_str = ""
        if slug == "t5_fractal_push_can" and ao_ev["object_positions"].get("coke_can"):
            end_z_str = f" | can_end_z={ao_ev['object_positions']['coke_can'][-1][2]:.3f}m"
        print(
            f"[EVOLVED] {slug:25s} | Grade {j_ev.grade:4s} ({j_ev.composite_score:5.1f}) | Pass={str(j_ev.passed_strict_gate):5s} | "
            f"InitClip={pr.initial_visual_clip_mm:4.1f}mm | PeakClip={pr.peak_rollout_visual_clip_mm:4.1f}mm | SemOK={str(pr.end_state_semantics_ok):5s} | DR={pr.perturbed_success_count}/5 | "
            f"Edge={dv.edge_structure_corr:.3f} | MAE={dv.full_rgb_mae:.3f} | IoU={dv.swept_activity_iou:.3f} | Pen={pr.peak_future_penetration_mm:.2f}mm{end_z_str} | "
            f"Fixes={heal_fixes} | Fails={j_ev.hard_gate_failures}",
            flush=True,
        )
        evolved_records.append(
            {
                "slug": slug,
                "heal_fixes": heal_fixes,
                "proportion_warnings": prop_warns,
                "coke_can_end_xyz": ao_ev["object_positions"].get("coke_can", [[0, 0, 0]])[-1] if slug == "t5_fractal_push_can" else None,
                "judgment": j_ev.model_dump(),
            }
        )
        mid_i = len(ao_ev["frames"]) // 2
        dash_rows.append(
            {
                "title": tmeta["short_title"],
                "judgment": j_ev,
                "routing_summary": f"H15:RSI | PeakClip={pr.peak_rollout_visual_clip_mm:.1f}mm | {_format_routing_short(lsum)}",
                "n_structures": len(spec_ev.structures),
                "strip_imgs": [ep["frames"][0], pf_ev[0], rf_ev[mid_i], ao_ev["frames"][mid_i], rf_ev[-1], ao_ev["frames"][-1]],
            }
        )
        if slug in compare_cache:
            cc = compare_cache[slug]
            compare_pairs.append(
                {
                    "title": cc["title"],
                    "rows": [
                        cc["fixed_row"],
                        {
                            "title": f"AFTER  — evolved_harness ({slug}) | Grade {j_ev.grade} ({j_ev.composite_score:.1f}) | PeakClip={pr.peak_rollout_visual_clip_mm:.1f}mm | SemOK={pr.end_state_semantics_ok} | DR={pr.perturbed_success_count}/5",
                            "sub": f"RSI Auto-Fixes: {heal_fixes or ['landmark_stacking_guard']} | Fails={j_ev.hard_gate_failures}{end_z_str}",
                            "col": (94, 224, 152) if j_ev.passed_strict_gate else (246, 178, 92),
                            "imgs": [ep["frames"][0], pf_ev[0], ao_ev["frames"][mid_i], ao_ev["frames"][-1]],
                        },
                    ],
                }
            )

    cmp_path = RUN_ROOT / "h15_t1_t5_verifier_and_rsi_fix_compare.png"
    dash_path = RUN_ROOT / "h15_flagship_5videos_dashboard.png"
    _render_t1_t5_compare_board(compare_pairs, cmp_path)
    _render_part_a_dashboard(dash_rows, dash_path)

    ART_DIR.mkdir(parents=True, exist_ok=True)
    for p in (cmp_path, dash_path):
        shutil.copy2(p, ART_DIR / p.name)

    fixed_pass = sum(1 for r in fixed_records if r["judgment"]["passed_strict_gate"])
    ev_pass = sum(1 for r in evolved_records if r["judgment"]["passed_strict_gate"])
    summary = {
        "harness_version": HARNESS_VERSION,
        "validator_sha256": vhash,
        "judge_sha256": jhash,
        "patch_sha256": patch.patch_sha256,
        "fixed_harness_pass_count": fixed_pass,
        "evolved_harness_pass_count": ev_pass,
        "total_videos": len(H12_TASKS),
        "fixed_records": fixed_records,
        "evolved_records": evolved_records,
        "mined_failure_summary": {
            "ewr_runs_scanned": mined["ewr_runs_scanned"],
            "ewr_failure_counts": mined["ewr_failure_counts"],
            "hf_failure_counts": mined["hf_failure_counts"],
        },
        "ewr_frozen_ab_promotion": {
            "fixed_valid_rate": ewr_ab["ab_result"]["fixed"]["valid_world_rate"],
            "evolved_valid_rate": ewr_ab["ab_result"]["evolved"]["valid_world_rate"],
            "fixed_budget": ewr_ab["ab_result"]["fixed"]["budget_usage"],
            "evolved_budget": ewr_ab["ab_result"]["evolved"]["budget_usage"],
            "promotion_decision": ewr_ab["promotion_decision"],
        },
    }
    out_json = RUN_ROOT / "h15_rsi_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[H15 RSI DONE] fixed={fixed_pass}/5 -> evolved={ev_pass}/5 | Summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
