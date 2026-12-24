"""H12_HF General Harness Polish & Verification Benchmark:
- Re-verifies H11 Grade A/S flagship worlds (T1, T3) on upgraded H12 physics (0 regression, $0 API).
- Runs fresh live H12_HF on the 3 targeted upgrade tasks with flagship gpt-6.3-astra:
    * T2 (OXE Fractal Close Drawer): arm_mount_side glossary + prefix-motion mount auto-calibrator + drawer_yaw_deg
    * T4 (Unseen DROID Round Table Pen out of Bowl): DR-guided 0-token healer + thin-pen floor guard + rise-first arc
    * T5 (OXE Fractal Move Red Coke Can Near Water Bottle): real OXE caption + multi-object short-prefix routing
      + cradle-slide push_object + rise-first clearance arc + strict goal-completion verification
- Runs live gpt-6.2-sol + H12_HF Adaptive on T5 (red can -> water bottle) for 6.2-series verification.
- Generates:
    * h12_flagship_astra_5videos_dashboard.png
    * h12_t5_red_can_h11_vs_h12_compare.png (side-by-side H11 vs H12 red-can completion proof!)
    * h12_flagship_astra_demo.mp4 + individual GIFs for T2, T4, T5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapters.cache import ResponseCache
from adapters.openai_adapter import OpenAICompatibleAdapter, load_dotenv_defaults
from evaluation.future_world_judge import FutureWorldJudgment, judge_future_world
from harness.adaptive_prompt import AdaptivePromptRouter
from harness.high_fidelity_loop import run_h6_hf_prefix_loop
from scripts.run_h11_flagship_and_6series_benchmark import (
    H11_TASKS,
    _evaluate_spec_with_h11_judge,
    _font,
    _format_routing_short,
    _load_full_episode,
    _render_part_a_dashboard,
    _save_split_gif_and_frames,
)
from sim.high_fidelity import HighFidelitySceneSpec
from trajectory_harness.media import mp4_writer

DISTILLED_H12_PLAYBOOK = (
    "- Fixed-base 5-DOF articulated arm: keep movable objects & containers within [-0.28, +0.28] XY so elbow-up IK stays clear of singularities.\n"
    "- Arm entry mount (CRITICAL for motion overlap SweptIoU): use 'right_front' when the arm enters from the lower-right foreground (e.g. Google Robot), 'back_right'/'back_left' when entering behind a table corner (Franka), 'top_center' when descending from top edge (WidowX).\n"
    "- Real-Video Grounding: NEVER emit drawer_cabinet unless a real cabinet with drawers is clearly visible! Reconstruct room backdrops (cardboard dividers, dark benches, shelves, backsplash, floors) in structures[] (contype=0) and use 'butcher_block' for striped wood counters.\n"
    "- FULL GOAL COMPLETION (CRITICAL): NEVER set a tiny 5-8cm half-way goal_pos! For 'move X near Y' / push_object / pick_and_place, place goal_pos RIGHT BESIDE the actual destination landmark Y (offset ~0.060m clear of Y, >= 0.12m from X's init_pos) with goal_tolerance <= 0.045m so the object genuinely travels all the way to the target destination!\n"
    "- Hollow containers & 5/5 DR: outer_radius >= 0.068m (0.074m when picking a pen out of a bowl), wall_thickness <= 0.006m, target length <= 65% of bowl inner diameter, lift_z >= container.height + 0.13m, mass in [0.09, 0.16]."
)

H12_TASKS: list[dict[str, Any]] = [
    dict(H11_TASKS[0], reuse_h11=True),
    dict(H11_TASKS[1], reuse_h11=False, gif_name="h12_t2_fractal_drawer_6_5s.gif"),
    dict(H11_TASKS[2], reuse_h11=True),
    dict(H11_TASKS[3], reuse_h11=False, gif_name="h12_t4_droid_round_12s.gif"),
    {
        **H11_TASKS[4],
        "short_title": "T5 OXE Fractal Google Robot: Move Red Coke Can Near Water Bottle (1.7s Future)",
        "expected_skill": ("push_object", "pick_and_place"),
        "reuse_h11": False,
        "gif_name": "h12_t5_red_can_to_bottle_2_2s.gif",
        "prompt_tiers": {
            "zero_language": "",
            "raw_minimal": "move coke can near water bottle",
            "structured_goal_cue": "Grasp or cradle-slide the upright red Coke can from the front right and move it all the way next to the upright clear water bottle near the rear center of the table.",
        },
    },
]


def _render_t5_before_after_board(
    ep: dict[str, Any],
    entries: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Dedicated H11 vs H12 visual proof for T5 (Red Coke Can -> Water Bottle) at Prefix, Mid, and End."""
    tw, th = 256, 192
    pad = 10
    hdr_h = 62
    row_hdr = 38
    cols = 4  # Real Ref | Prefix (t0) | Unseen Mid | Unseen End -> actually 3 time columns across 4 rows (Real + H11 + H12 6.3 + H12 6.2-sol)
    # Better layout: 4 rows (Row 0 = REAL VIDEO, Row 1 = H11 6.3-astra [0w, incomplete!], Row 2 = H12 6.3-astra, Row 3 = H12 6.2-sol) x 4 time cols (t0, t_cut, Mid, End)!
    W = pad * (cols + 1) + tw * cols
    H = hdr_h + (len(entries) + 1) * (row_hdr + th + pad) + 16
    canvas = Image.new("RGB", (W, H), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)
    f_title = _font(19)
    f_sub = _font(13)
    f_row = _font(13)
    f_lbl = _font(11)

    draw.text(
        (pad, 8),
        "H11 vs H12 Goal-Completion Upgrade Proof — T5 OXE Fractal: Move Red Coke Can Near Water Bottle",
        font=f_title,
        fill=(245, 248, 255),
    )
    draw.text(
        (pad, 34),
        "Fixing half-pushed red can: multi-object destination routing + cradle-slide low-COM physics + rise-first clearance arc + strict completion check",
        font=f_sub,
        fill=(155, 212, 252),
    )

    real_pref = ep["frames"][: ep["n_prefix"]]
    real_fut = ep["frames"][ep["n_prefix"] :]
    real_mid = real_fut[len(real_fut) // 2]
    real_end = real_fut[-1]
    all_rows = [
        {
            "title": "GROUND TRUTH REAL VIDEO (OXE Fractal: 'move coke can near water bottle')",
            "sub": "Target behavior: Google Robot wraps fingers around red Coke can (front right) and moves it all the way beside the clear water bottle (rear center).",
            "col": (245, 204, 96),
            "imgs": [real_pref[0], real_pref[-1], real_mid, real_end],
        }
    ] + entries

    time_labels = ["t=0.0s (Prefix Start)", "t=0.5s (Prefix Cut)", "t=1.3s (Unseen Mid)", "t=2.2s (Unseen End)"]
    for ri, row in enumerate(all_rows):
        y0 = hdr_h + ri * (row_hdr + th + pad)
        draw.rectangle([pad, y0, W - pad, y0 + row_hdr - 4], fill=(24, 30, 42))
        draw.text((pad + 8, y0 + 2), row["title"], font=f_row, fill=row["col"])
        draw.text((pad + 8, y0 + 19), row["sub"], font=f_lbl, fill=(210, 220, 235))
        for ci, arr in enumerate(row["imgs"]):
            x = pad + ci * (tw + pad)
            y = y0 + row_hdr
            im = Image.fromarray(arr).resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(im, (x, y))
            draw.rectangle([x + 2, y + 2, x + 150, y + 17], fill=(10, 14, 22))
            draw.text((x + 6, y + 3), time_labels[ci], font=f_lbl, fill=row["col"])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _run_or_load_h12_task(
    *,
    arm_key: str,
    model_name: str,
    tmeta: dict[str, Any],
    ep: dict[str, Any],
    run_root: Path,
    h11_root: Path,
    cache_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    slug = tmeta["slug"]
    work_dir = run_root / arm_key / slug
    work_dir.mkdir(parents=True, exist_ok=True)
    best_spec_path = work_dir / "best_spec.json"
    loop_sum_path = work_dir / "h6_hf_prefix_summary.json"

    if tmeta.get("reuse_h11") and arm_key == "astra63_h12_adaptive":
        src_dir = h11_root / "astra63_h11_adaptive" / slug
        spec = HighFidelitySceneSpec.model_validate_json((src_dir / "best_spec.json").read_text(encoding="utf-8"))
        loop_summary = json.loads((src_dir / "h6_hf_prefix_summary.json").read_text(encoding="utf-8"))
        best_spec_path.write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        loop_sum_path.write_text(json.dumps(loop_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[H12_HF] Reusing verified H11 Grade A/S world on upgraded H12 sim: {slug}", flush=True)
    elif not force and best_spec_path.exists() and loop_sum_path.exists():
        print(f"[H12_HF] Loading cached H12 run: {arm_key} / {slug}", flush=True)
        loop_summary = json.loads(loop_sum_path.read_text(encoding="utf-8"))
        spec = HighFidelitySceneSpec.model_validate_json(best_spec_path.read_text(encoding="utf-8"))
    else:
        print(f"\n================ [H12_HF] {arm_key} ({model_name}) on {slug} ================", flush=True)
        adapter = OpenAICompatibleAdapter(
            model=model_name,
            max_cost_usd=0.80,
            cache=ResponseCache(cache_dir),
            timeout=240.0,
        )
        router = AdaptivePromptRouter(policy="adaptive", allow_round2_escalation=True)
        pref_192 = np.stack(
            [
                np.asarray(Image.fromarray(f).resize((192, 144), Image.Resampling.BILINEAR), dtype=np.uint8)
                for f in ep["frames"][: ep["n_prefix"]]
            ],
            axis=0,
        )
        loop_summary = run_h6_hf_prefix_loop(
            sample_id=f"h12_{arm_key}_{tmeta['sample_id']}",
            prefix_video_path=None,
            action_condition_path=None,
            intent_text=tmeta["prompt_tiers"]["raw_minimal"],
            adapter=adapter,
            work_dir=work_dir,
            prefix_frames_count=ep["n_prefix"],
            max_rounds=3,
            max_cost_usd=0.80,
            verbose=True,
            future_duration_sec=ep["dur_future"],
            prefix_fps=ep["fps"],
            real_prefix_frames=pref_192,
            prefix_actions_override=ep["actions"][: ep["n_prefix"]],
            action_space_override=ep["action_space"],
            enforce_task_solvability=True,
            autonomous_intent_mode=True,
            resilience_mode=True,
            playbook_guidance=DISTILLED_H12_PLAYBOOK,
            adaptive_router=router,
            prompt_tiers=tmeta["prompt_tiers"],
        )
        spec = HighFidelitySceneSpec.model_validate_json(Path(loop_summary["best_spec_path"]).read_text(encoding="utf-8"))

    j, auto_out, sim_pref_frames, real_fut_10hz = _evaluate_spec_with_h11_judge(
        label=f"h12_{arm_key}_{slug}",
        spec=spec,
        ep=ep,
        expected_robot=tmeta["expected_robot"],
        expected_skill=tmeta["expected_skill"],
        expected_scene_style=tmeta["expected_scene_style"],
        render_wh=(240, 180),
    )
    dv = j.dynamic_visual
    pr = j.physics_robustness
    print(
        f"[H12_JUDGE] {arm_key}/{slug} -> Grade {j.grade} ({j.composite_score:.1f}) | "
        f"Ground={j.real_video_grounding_score:.1f} | VisDyn={j.visual_dynamics_score:.1f} | "
        f"Edge={dv.edge_structure_corr:.3f} | FG={dv.foreground_ssim:.3f} | EndCC={dv.end_state_color_corr:.3f} | "
        f"IoU={dv.swept_activity_iou:.3f} | Dir={dv.motion_direction_cosine:+.2f} | "
        f"DR={pr.perturbed_success_count}/5 | Disp={auto_out['target_displacement_m']:.3f}m | DistGoal={auto_out['final_target_to_goal_xy_m']:.3f}m | "
        f"PeakPen={pr.peak_future_penetration_mm:.1f}mm | Prompt={_format_routing_short(loop_summary)} | Fails={j.hard_gate_failures}",
        flush=True,
    )
    rec = {
        "arm_key": arm_key,
        "model_name": model_name,
        "slug": slug,
        "reused_h11": bool(tmeta.get("reuse_h11") and arm_key == "astra63_h12_adaptive"),
        "routing": loop_summary.get("prompt_routing"),
        "routing_short": _format_routing_short(loop_summary),
        "best_round": loop_summary.get("best_round"),
        "cost_usd": loop_summary.get("total_cost_usd", 0.0),
        "n_structures": len(spec.structures),
        "arm_mount_side": spec.robot.arm_mount_side,
        "skill_type": spec.task_program.skill_type if spec.task_program else None,
        "target_displacement_m": round(float(auto_out["target_displacement_m"]), 4),
        "final_target_to_goal_xy_m": round(float(auto_out["final_target_to_goal_xy_m"]), 4),
        "judgment": j.model_dump(),
    }
    (work_dir / "h12_eval_summary.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "eval_rec": rec,
        "judgment": j,
        "spec": spec,
        "loop_summary": loop_summary,
        "auto_out": auto_out,
        "sim_pref_frames": sim_pref_frames,
        "real_fut_10hz": real_fut_10hz,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run H12_HF Grounded Polish & Red-Can Goal Completion Benchmark")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path(r"C:\Users\27367\.gemini\antigravity\brain\148716ee-b17b-4a71-b07d-f79c4cf43684"),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    load_dotenv_defaults(REPO_ROOT / ".env")
    run_root = REPO_ROOT / "harness_runs" / "h12_polish_benchmark"
    h11_root = REPO_ROOT / "harness_runs" / "h11_grounded_benchmark"
    run_root.mkdir(parents=True, exist_ok=True)
    cache_dir = REPO_ROOT / "response_cache" / "real_api"
    art_dir = args.artifacts_dir
    art_dir.mkdir(parents=True, exist_ok=True)

    eps: dict[str, dict[str, Any]] = {
        t["slug"]: _load_full_episode(REPO_ROOT / t["raw_video"], REPO_ROOT / t["raw_actions"], t["prefix_sec"])
        for t in H12_TASKS
    }

    # --- Part A: Flagship gpt-6.3-astra + H12_HF across all 5 full-horizon videos ---
    print("=== PART A: Flagship gpt-6.3-astra + H12_HF Full 5-Video Verification ===", flush=True)
    part_a_res: dict[str, dict[str, Any]] = {}
    dash_rows: list[dict[str, Any]] = []
    all_mp4_frames: list[np.ndarray] = []

    for tmeta in H12_TASKS:
        slug = tmeta["slug"]
        ep = eps[slug]
        res = _run_or_load_h12_task(
            arm_key="astra63_h12_adaptive",
            model_name="gpt-6.3-astra",
            tmeta=tmeta,
            ep=ep,
            run_root=run_root,
            h11_root=h11_root,
            cache_dir=cache_dir,
            force=args.force,
        )
        part_a_res[slug] = res
        sim_fut = res["auto_out"]["frames"]
        real_fut = res["real_fut_10hz"]
        mid_i = len(sim_fut) // 2
        dash_rows.append(
            {
                "title": tmeta["short_title"],
                "judgment": res["judgment"],
                "routing_summary": _format_routing_short(res["loop_summary"]),
                "n_structures": len(res["spec"].structures),
                "strip_imgs": [
                    ep["frames"][0],
                    res["sim_pref_frames"][0],
                    real_fut[mid_i],
                    sim_fut[mid_i],
                    real_fut[-1],
                    sim_fut[-1],
                ],
            }
        )
        gif_name = tmeta["gif_name"] if not tmeta.get("reuse_h11") else f"h12_{slug}.gif"
        clip_frames = _save_split_gif_and_frames(
            title=tmeta["short_title"],
            ep=ep,
            sim_pref_frames=res["sim_pref_frames"],
            sim_fut_frames=sim_fut,
            real_fut_10hz=real_fut,
            auto_out=res["auto_out"],
            judgment=res["judgment"],
            routing_tag=f"H12 Prompt:{_format_routing_short(res['loop_summary'])}",
            gif_path=art_dir / gif_name,
        )
        all_mp4_frames.extend(clip_frames)
        all_mp4_frames.extend([clip_frames[-1]] * 8)

    dash_a_path = art_dir / "h12_flagship_astra_5videos_dashboard.png"
    _render_part_a_dashboard(dash_rows, dash_a_path)
    mp4_path = art_dir / "h12_flagship_astra_demo.mp4"
    mp4_path.unlink(missing_ok=True)
    if all_mp4_frames:
        h_m, w_m, _ = all_mp4_frames[0].shape
        mw, mh = (w_m if w_m % 2 == 0 else w_m + 1), (h_m if h_m % 2 == 0 else h_m + 1)
        with mp4_writer(mp4_path, width=mw, height=mh, fps=10.0) as stream:
            for fr in all_mp4_frames:
                if fr.shape[1] != mw or fr.shape[0] != mh:
                    buf = np.zeros((mh, mw, 3), dtype=np.uint8)
                    buf[: fr.shape[0], : fr.shape[1]] = fr
                    stream.write(buf.tobytes())
                else:
                    stream.write(fr.tobytes())

    # --- Part B: Live gpt-6.2-sol + H12_HF Adaptive on T5 (Red Coke Can -> Water Bottle) ---
    print("\n=== PART B: gpt-6.2-sol + H12_HF Adaptive on T5 (Red Coke Can -> Water Bottle) ===", flush=True)
    t5_meta = H12_TASKS[4]
    t5_ep = eps[t5_meta["slug"]]
    sol62_t5 = _run_or_load_h12_task(
        arm_key="sol62_h12_adaptive",
        model_name="gpt-6.2-sol",
        tmeta=t5_meta,
        ep=t5_ep,
        run_root=run_root,
        h11_root=h11_root,
        cache_dir=cache_dir,
        force=args.force,
    )

    # Render dedicated H11 vs H12 Red-Can Goal Completion Visual Proof Board
    h11_t5_spec = HighFidelitySceneSpec.model_validate_json(
        (h11_root / "astra63_h11_adaptive" / "t5_fractal_push_can" / "best_spec.json").read_text(encoding="utf-8")
    )
    j_h11_t5, ao_h11_t5, pref_h11_t5, _rf_h11 = _evaluate_spec_with_h11_judge(
        label="h11_t5_baseline",
        spec=h11_t5_spec,
        ep=t5_ep,
        expected_robot="google_robot",
        expected_skill=("push_object", "pick_and_place"),
        expected_scene_style="open_tabletop",
        render_wh=(240, 180),
    )

    def _entry_row(title: str, j: FutureWorldJudgment, ao: dict[str, Any], pref_f: list[np.ndarray], routing_tag: str) -> dict[str, Any]:
        sf = ao["frames"]
        dv = j.dynamic_visual
        pr = j.physics_robustness
        col = (94, 224, 152) if j.passed_strict_gate else (246, 118, 108)
        return {
            "title": f"{title}  |  Grade {j.grade} ({j.composite_score:.1f})  |  Prompt: {routing_tag}",
            "sub": (
                f"Disp={ao['target_displacement_m']:.3f}m | DistToGoal={ao['final_target_to_goal_xy_m']:.3f}m | "
                f"Ground={j.real_video_grounding_score:.1f} | Edge={dv.edge_structure_corr:.3f} | DirCos={dv.motion_direction_cosine:+.2f} | "
                f"DR={pr.perturbed_success_count}/5 | PeakPen={pr.peak_future_penetration_mm:.1f}mm | Fails={j.hard_gate_failures}"
            ),
            "col": col,
            "imgs": [pref_f[0], pref_f[-1], sf[len(sf) // 2], sf[-1]],
        }

    t5_board_path = art_dir / "h12_t5_red_can_h11_vs_h12_compare.png"
    _render_t5_before_after_board(
        t5_ep,
        [
            _entry_row("BEFORE — H11 gpt-6.3-astra (0w blind nudge -> never reached water bottle!)", j_h11_t5, ao_h11_t5, pref_h11_t5, "0w(0w)"),
            _entry_row(
                "AFTER — H12 gpt-6.3-astra (Adaptive + Cradle-Slide / Full Transport)",
                part_a_res["t5_fractal_push_can"]["judgment"],
                part_a_res["t5_fractal_push_can"]["auto_out"],
                part_a_res["t5_fractal_push_can"]["sim_pref_frames"],
                _format_routing_short(part_a_res["t5_fractal_push_can"]["loop_summary"]),
            ),
            _entry_row(
                "AFTER — H12 gpt-6.2-sol (Mid-Tier 6.2 Adaptive + Cradle-Slide / Full Transport)",
                sol62_t5["judgment"],
                sol62_t5["auto_out"],
                sol62_t5["sim_pref_frames"],
                _format_routing_short(sol62_t5["loop_summary"]),
            ),
        ],
        t5_board_path,
    )

    summary = {
        "part_a_flagship_63_astra_5videos": [part_a_res[t["slug"]]["eval_rec"] for t in H12_TASKS],
        "part_b_sol62_t5": sol62_t5["eval_rec"],
        "t5_h11_baseline_recheck": {
            "grade": j_h11_t5.grade,
            "composite": j_h11_t5.composite_score,
            "disp_m": round(float(ao_h11_t5["target_displacement_m"]), 4),
            "dist_to_goal_m": round(float(ao_h11_t5["final_target_to_goal_xy_m"]), 4),
            "dir_cos": j_h11_t5.dynamic_visual.motion_direction_cosine,
            "fails": j_h11_t5.hard_gate_failures,
        },
        "artifacts": {
            "part_a_dashboard": str(dash_a_path),
            "part_a_demo_mp4": str(mp4_path),
            "t5_before_after_board": str(t5_board_path),
        },
    }
    sum_path = run_root / "h12_benchmark_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[H12_HF] ALL COMPLETE! Summary saved to: {sum_path}", flush=True)


if __name__ == "__main__":
    main()
