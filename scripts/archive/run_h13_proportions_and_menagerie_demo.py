"""H13_HF Flagship Re-Render (Official Menagerie CAD Meshes) + Focused Proportion Verification (T1 & T4).

NO new videos are introduced — strictly stays on the 5 existing curated episodes (T1..T5):
  - Part A ($0 API): Re-evaluates and re-renders all 5 flagship worlds with official
    `google-deepmind/mujoco_menagerie` CAD meshes (Franka Hand + wrist cam, textured Google Robot
    tan scoop paddles, WidowX-250s matte-black STL pincers, Sawyer wrist ring/base).
    Outputs:
      * h13_menagerie_flagship_5videos_dashboard.png
      * h13_menagerie_flagship_demo.mp4
  - Part B (Live `gpt-6.3-astra` with graceful relay-error fallback):
    Runs focused `H13_HF` proportion-aware generation on existing T1 (marker & pot) and
    T4 (round table pen in bowl) using `CANONICAL_H13_PLAYBOOK`, comparing H12 vs H13
    container outer_radius, target span, diameter ratios, audit warnings, DR, and Grade.
    Outputs:
      * h13_proportion_before_after_compare.png
      * harness_runs/h13_menagerie_proportions/h13_summary.json
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapters.cache import ResponseCache
from adapters.openai_adapter import OpenAICompatibleAdapter, load_dotenv_defaults
from harness.adaptive_prompt import AdaptivePromptRouter
from harness.hf_constants import CANONICAL_H13_PLAYBOOK, HARNESS_VERSION
from harness.hf_resilience import _estimate_obj_horiz_spans, audit_scene_proportions
from harness.high_fidelity_loop import run_h6_hf_prefix_loop
from scripts.run_h11_flagship_and_6series_benchmark import (
    _evaluate_spec_with_h11_judge,
    _font,
    _format_routing_short,
    _load_full_episode,
    _render_part_a_dashboard,
    _save_split_gif_and_frames,
)
from scripts.run_h12_grounded_polish_benchmark import H12_TASKS
from sim.high_fidelity import HighFidelitySceneSpec
from trajectory_harness.media import mp4_writer

ART_DIR = Path(r"C:\Users\27367\.gemini\antigravity\brain\148716ee-b17b-4a71-b07d-f79c4cf43684")
RUN_ROOT = REPO_ROOT / "harness_runs" / "h13_menagerie_proportions"


def _proportion_metrics(spec: HighFidelitySceneSpec) -> dict[str, Any]:
    warns = audit_scene_proportions(spec)
    cont_info = [
        {
            "name": c.name,
            "outer_radius_m": round(float(c.outer_radius), 4),
            "inner_diam_m": round(2.0 * max(0.005, float(c.outer_radius) - float(c.wall_thickness)), 4),
            "height_m": round(float(c.height), 4),
        }
        for c in spec.containers
    ]
    tname = spec.task_program.target_object if spec.task_program else None
    tobj = next((o for o in spec.objects if o.name == tname), None)
    tspan_m = None
    if tobj is not None:
        hx, hy = _estimate_obj_horiz_spans(tobj)
        tspan_m = round(2.0 * max(hx, hy), 4)
    return {
        "containers": cont_info,
        "target_name": tname,
        "target_max_span_m": tspan_m,
        "proportion_warnings": warns,
    }


def _fmt_prop_line(pm: dict[str, Any]) -> str:
    c_str = ", ".join(f"{c['name']}:R={c['outer_radius_m']*100:.1f}cm(H={c['height_m']*100:.1f}cm)" for c in pm["containers"]) or "no container"
    t_str = f"{pm['target_name']} span={pm['target_max_span_m']*100:.1f}cm" if pm["target_max_span_m"] is not None else "no target"
    w_str = f"warns={len(pm['proportion_warnings'])}" + (f" [{pm['proportion_warnings'][0][:44]}]" if pm["proportion_warnings"] else " [CLEAN]")
    return f"{c_str} | {t_str} | {w_str}"


def _render_proportion_compare_board(pairs: list[dict[str, Any]], out_path: Path) -> None:
    """Render side-by-side H12 (Before) vs H13 (After) proportion comparison for T1 & T4."""
    tw, th = 224, 168
    pad = 10
    hdr_h = 62
    row_hdr = 42
    cols = 4  # Real t0 | Sim t0 | Real End | Sim End
    W = pad * (cols + 1) + tw * cols
    total_rows = sum(1 + len(p["rows"]) for p in pairs)
    H = hdr_h + total_rows * (row_hdr + th + pad) + 16
    canvas = Image.new("RGB", (W, H), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)
    f_title = _font(18)
    f_sub = _font(12)
    f_row = _font(12)
    f_lbl = _font(11)

    draw.text(
        (pad, 8),
        "H12 vs H13_HF Relative Proportions & Menagerie CAD Comparison (Existing T1 & T4 Only)",
        font=f_title,
        fill=(245, 248, 255),
    )
    draw.text(
        (pad, 34),
        "Single-source bounds (hf_constants.py) + realistic mug/bowl radii + proportion-preserving DR healer (<=1.12x growth / >=0.86x trim) + official CAD meshes",
        font=f_sub,
        fill=(155, 212, 252),
    )

    y_cursor = hdr_h
    col_lbls = ["t=0 (Real Ref)", "t=0 (Sim Prefix)", "Mid (Unseen Sim)", "End (Unseen Sim)"]
    for p in pairs:
        # Task header banner
        draw.rectangle([pad, y_cursor, W - pad, y_cursor + 28], fill=(32, 42, 60))
        draw.text((pad + 8, y_cursor + 6), p["task_title"], font=f_row, fill=(245, 204, 96))
        y_cursor += 32
        for r in p["rows"]:
            draw.rectangle([pad, y_cursor, W - pad, y_cursor + row_hdr - 4], fill=(24, 30, 42))
            draw.text((pad + 8, y_cursor + 3), r["title"], font=f_row, fill=r["col"])
            draw.text((pad + 8, y_cursor + 20), r["sub"], font=f_lbl, fill=(210, 220, 235))
            for ci, arr in enumerate(r["imgs"]):
                x = pad + ci * (tw + pad)
                y = y_cursor + row_hdr
                im = Image.fromarray(arr).resize((tw, th), Image.Resampling.BILINEAR)
                canvas.paste(im, (x, y))
                draw.rectangle([x + 2, y + 2, x + 132, y + 17], fill=(10, 14, 22))
                draw.text((x + 6, y + 3), col_lbls[ci], font=f_lbl, fill=r["col"])
            y_cursor += row_hdr + th + pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[H13] Saved proportion comparison board -> {out_path}", flush=True)


def run_part_a_menagerie_rerender() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """$0 API re-render of all 5 flagship worlds with official Menagerie CAD meshes."""
    h11_root = REPO_ROOT / "harness_runs" / "h11_grounded_benchmark"
    h12_root = REPO_ROOT / "harness_runs" / "h12_polish_benchmark"
    sources = {
        "t1_droid_marker_pot": (h12_root / "astra63_h12_adaptive" / "t1_droid_marker_pot", False),
        "t2_fractal_close_drawer": (h11_root / "astra63_h11_adaptive" / "t2_fractal_close_drawer", True),
        "t3_bridge_cheese_cloth": (h12_root / "astra63_h12_adaptive" / "t3_bridge_cheese_cloth", False),
        "t4_droid_round_pen_bowl": (h12_root / "astra63_h12_adaptive" / "t4_droid_round_pen_bowl", False),
        "t5_fractal_push_can": (h12_root / "astra63_h12_adaptive" / "t5_fractal_push_can", False),
    }

    dash_rows: list[dict[str, Any]] = []
    all_mp4_frames: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    h12_baseline_cache: dict[str, dict[str, Any]] = {}

    for tmeta in H12_TASKS:
        slug = tmeta["slug"]
        ep = _load_full_episode(REPO_ROOT / tmeta["raw_video"], REPO_ROOT / tmeta["raw_actions"], tmeta["prefix_sec"])
        src_dir, snap_right_front = sources[slug]
        spec = HighFidelitySceneSpec.model_validate_json((src_dir / "best_spec.json").read_text(encoding="utf-8"))
        lsum = json.loads((src_dir / "h6_hf_prefix_summary.json").read_text(encoding="utf-8"))
        spec = copy.deepcopy(spec)
        spec.robot.use_menagerie_meshes = True
        if snap_right_front:
            spec.robot.arm_mount_side = "right_front"
            spec.robot.embodiment_family = "mobile_manipulator"

        pm = _proportion_metrics(spec)
        j, auto_out, sim_pref, real_fut = _evaluate_spec_with_h11_judge(
            label=f"h13_mng_{slug}",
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
            f"[H13+MNG] {slug:25s} | Grade {j.grade:4s} ({j.composite_score:5.1f}) | Ground={j.real_video_grounding_score:5.1f} | "
            f"DR={pr.perturbed_success_count}/5 | Edge={dv.edge_structure_corr:.3f} | IoU={dv.swept_activity_iou:.3f} | "
            f"Pen={pr.peak_future_penetration_mm:.1f}mm | {_fmt_prop_line(pm)} | Fails={j.hard_gate_failures}",
            flush=True,
        )
        sim_fut = auto_out["frames"]
        mid_i = len(sim_fut) // 2
        dash_rows.append(
            {
                "title": tmeta["short_title"],
                "judgment": j,
                "routing_summary": f"MNG:{spec.robot.robot_style} | {_format_routing_short(lsum)}",
                "n_structures": len(spec.structures),
                "strip_imgs": [ep["frames"][0], sim_pref[0], real_fut[mid_i], sim_fut[mid_i], real_fut[-1], sim_fut[-1]],
            }
        )
        clip_frames = _save_split_gif_and_frames(
            title=tmeta["short_title"],
            ep=ep,
            sim_pref_frames=sim_pref,
            sim_fut_frames=sim_fut,
            real_fut_10hz=real_fut,
            auto_out=auto_out,
            judgment=j,
            routing_tag=f"H13+MNG:{spec.robot.robot_style}",
            gif_path=RUN_ROOT / f"{slug}_mng.gif",
        )
        all_mp4_frames.extend(clip_frames)
        all_mp4_frames.extend([clip_frames[-1]] * 8)

        rec = {
            "slug": slug,
            "robot_style": spec.robot.robot_style,
            "proportions": pm,
            "disp_m": round(float(auto_out["target_displacement_m"]), 4),
            "dist_goal_m": round(float(auto_out["final_target_to_goal_xy_m"]), 4),
            "judgment": j.model_dump(),
        }
        records.append(rec)
        if slug in ("t1_droid_marker_pot", "t4_droid_round_pen_bowl"):
            h12_baseline_cache[slug] = {
                "ep": ep,
                "tmeta": tmeta,
                "spec": spec,
                "judgment": j,
                "auto_out": auto_out,
                "sim_pref": sim_pref,
                "pm": pm,
            }

    dash_path = ART_DIR / "h13_menagerie_flagship_5videos_dashboard.png"
    _render_part_a_dashboard(dash_rows, dash_path)
    mp4_path = ART_DIR / "h13_menagerie_flagship_demo.mp4"
    mp4_path.unlink(missing_ok=True)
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
    print(f"[H13+MNG] Saved {dash_path.name} and {mp4_path.name}", flush=True)
    return records, h12_baseline_cache


def run_part_b_live_proportions(
    h12_cache: dict[str, dict[str, Any]],
    *,
    model_name: str = "gpt-6.3-astra",
    force: bool = False,
) -> dict[str, Any]:
    """Focused live H13_HF proportion re-run on existing T1 & T4 with graceful relay error fallback."""
    load_dotenv_defaults(REPO_ROOT / ".env")
    cache_dir = REPO_ROOT / "response_cache" / "real_api"
    pairs: list[dict[str, Any]] = []
    live_records: list[dict[str, Any]] = []
    errors: list[str] = []

    for slug in ("t1_droid_marker_pot", "t4_droid_round_pen_bowl"):
        base = h12_cache[slug]
        ep = base["ep"]
        tmeta = base["tmeta"]
        work_dir = RUN_ROOT / "astra63_h13_live" / slug
        work_dir.mkdir(parents=True, exist_ok=True)
        best_spec_path = work_dir / "best_spec.json"
        loop_sum_path = work_dir / "h6_hf_prefix_summary.json"

        try:
            if not force and best_spec_path.exists() and loop_sum_path.exists():
                spec_h13 = HighFidelitySceneSpec.model_validate_json(best_spec_path.read_text(encoding="utf-8"))
                lsum_h13 = json.loads(loop_sum_path.read_text(encoding="utf-8"))
            else:
                print(f"\n================ [H13_HF LIVE] {model_name} on {slug} ================", flush=True)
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
                lsum_h13 = run_h6_hf_prefix_loop(
                    sample_id=f"h13_astra63_{tmeta['sample_id']}",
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
                    playbook_guidance=CANONICAL_H13_PLAYBOOK,
                    adaptive_router=router,
                    prompt_tiers=tmeta["prompt_tiers"],
                )
                spec_h13 = HighFidelitySceneSpec.model_validate_json(Path(lsum_h13["best_spec_path"]).read_text(encoding="utf-8"))

            spec_h13 = copy.deepcopy(spec_h13)
            spec_h13.robot.use_menagerie_meshes = True
            pm_h13 = _proportion_metrics(spec_h13)
            j_h13, ao_h13, pref_h13, _ = _evaluate_spec_with_h11_judge(
                label=f"h13_live_{slug}",
                spec=spec_h13,
                ep=ep,
                expected_robot=tmeta["expected_robot"],
                expected_skill=tmeta["expected_skill"],
                expected_scene_style=tmeta["expected_scene_style"],
                render_wh=(240, 180),
            )
            print(
                f"[H13 LIVE] {slug:25s} | Grade {j_h13.grade:4s} ({j_h13.composite_score:5.1f}) | "
                f"DR={j_h13.physics_robustness.perturbed_success_count}/5 | {_fmt_prop_line(pm_h13)} | Fails={j_h13.hard_gate_failures}",
                flush=True,
            )
            live_records.append(
                {
                    "slug": slug,
                    "harness_version": HARNESS_VERSION,
                    "model": model_name,
                    "routing_short": _format_routing_short(lsum_h13),
                    "cost_usd": lsum_h13.get("total_cost_usd", 0.0),
                    "proportions": pm_h13,
                    "judgment": j_h13.model_dump(),
                }
            )
            jb, aob, pfb, pmb = base["judgment"], base["auto_out"], base["sim_pref"], base["pm"]
            pairs.append(
                {
                    "task_title": tmeta["short_title"],
                    "rows": [
                        {
                            "title": f"BEFORE — H12 ({slug}) | Grade {jb.grade} ({jb.composite_score:.1f}) | DR={jb.physics_robustness.perturbed_success_count}/5 | Ground={jb.real_video_grounding_score:.1f}",
                            "sub": _fmt_prop_line(pmb),
                            "col": (210, 218, 232),
                            "imgs": [ep["frames"][0], pfb[0], aob["frames"][len(aob["frames"]) // 2], aob["frames"][-1]],
                        },
                        {
                            "title": f"AFTER  — H13_HF ({slug}) | Grade {j_h13.grade} ({j_h13.composite_score:.1f}) | DR={j_h13.physics_robustness.perturbed_success_count}/5 | Ground={j_h13.real_video_grounding_score:.1f}",
                            "sub": _fmt_prop_line(pm_h13),
                            "col": (94, 224, 152) if j_h13.passed_strict_gate else (246, 178, 92),
                            "imgs": [ep["frames"][0], pref_h13[0], ao_h13["frames"][len(ao_h13["frames"]) // 2], ao_h13["frames"][-1]],
                        },
                    ],
                }
            )
        except Exception as exc:
            msg = f"{slug}: {type(exc).__name__}: {exc}"
            print(f"[H13 LIVE] GRACEFUL SKIP due to relay/runtime error -> {msg}", flush=True)
            errors.append(msg)

    if pairs:
        _render_proportion_compare_board(pairs, ART_DIR / "h13_proportion_before_after_compare.png")

    return {
        "status": "ok" if len(live_records) == 2 else ("partial" if live_records else "skipped_relay_error"),
        "live_records": live_records,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-live", action="store_true", help="Only run $0 Menagerie CAD re-render (Part A).")
    parser.add_argument("--model", default="gpt-6.3-astra")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    part_a, h12_cache = run_part_a_menagerie_rerender()
    if args.skip_live:
        part_b = {"status": "skipped_flag", "live_records": [], "errors": []}
    else:
        part_b = run_part_b_live_proportions(h12_cache, model_name=args.model, force=args.force)

    summary = {
        "harness_version": HARNESS_VERSION,
        "part_a_menagerie_flagship_5videos": part_a,
        "part_b_live_proportions_t1_t4": part_b,
    }
    out_json = RUN_ROOT / "h13_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[H13] Saved summary -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
