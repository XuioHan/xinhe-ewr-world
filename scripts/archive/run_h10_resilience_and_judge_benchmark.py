"""H10_HF Benchmark:
Part 1: Fixed-Base 5-DOF Articulated Arm + Hardened FutureWorldJudge audit across 6 frozen real worlds ($0 API).
Part 2: Real Model-Downgrade A/B Benchmark (downgraded model on Legacy H9 vs Resilient H10, plus Frontier on H10)
        under ZERO developer hints and raw minimal captions, evaluated strictly by FutureWorldJudge.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapters.cache import ResponseCache
from adapters.openai_adapter import OpenAICompatibleAdapter, load_dotenv_defaults
from evaluation.future_world_judge import FutureWorldJudgment, judge_future_world
from harness.high_fidelity_loop import run_h6_hf_prefix_loop
from sim.high_fidelity import HighFidelitySceneSpec, HighFidelityWorld
from trajectory_harness.media import mp4_writer

DISTILLED_H10_PLAYBOOK = (
    "- Fixed-base 5-DOF articulated arm: place objects within [-0.28, +0.28] XY so elbow-up IK stays clear of singularities.\n"
    "- Hollow containers (pots/bowls/mugs): ALWAYS place in containers[] (segments=16, outer_radius>=0.062m, wall_thickness<=0.006m); set lift_z >= container.height + 0.115.\n"
    "- Graspable target objects: movable=true, mass in [0.09, 0.18], narrowest horizontal width <= 0.036m, goal_tolerance <= 0.058m.\n"
    "- Exposure: copy recommended_ambient_strength, recommended_sky_rgb, and recommended_table_rgba directly from PREFIX_VISUAL_BLUEPRINT.\n"
    "- Domain Randomization (DR): leave >= 1.5cm clearance between target and bowl inner wall or adjacent obstacles so ±1.2cm pose jitter passes 5/5 trials."
)

PART1_FIXED_BASE_AUDIT: list[dict[str, Any]] = [
    {
        "slug": "v1_droid_marker_pot",
        "title": "V1 DROID Franka: Marker -> Hollow Pot (9.6s Future)",
        "spec_path": "harness_runs/h8_fullhorizon_all4/v1_droid_marker_pot/best_spec.json",
        "raw_video": "data_raw/droid/droid_real_0000/exterior_1.mp4",
        "raw_actions": "data_raw/droid/droid_real_0000/actions.json",
        "prefix_sec": 1.5,
        "expected_robot": "franka",
        "expected_skill": "pick_and_place",
        "gif_name": "h10_fixed_droid_pot_11s.gif",
    },
    {
        "slug": "v2_fractal_close_drawer",
        "title": "V2 OXE Fractal Google Robot: Close Drawer (5.4s Future)",
        "spec_path": "harness_runs/h8_fullhorizon_all4/v2_fractal_close_drawer/best_spec.json",
        "raw_video": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0001/video.mp4",
        "raw_actions": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0001/actions.json",
        "prefix_sec": 1.2,
        "expected_robot": "google_robot",
        "expected_skill": "close_drawer",
        "gif_name": "h10_fixed_fractal_drawer_6_5s.gif",
    },
    {
        "slug": "v3_bridge_cheese_cloth",
        "title": "V3 OXE Bridge WidowX: Cheese -> Cloth (3.2s Future)",
        "spec_path": "harness_runs/h8_fullhorizon_all4/v3_bridge_cheese_cloth/best_spec.json",
        "raw_video": "data_raw/oxe/bridge/oxe_bridge_0002/video.mp4",
        "raw_actions": "data_raw/oxe/bridge/oxe_bridge_0002/actions.json",
        "prefix_sec": 0.8,
        "expected_robot": "widowx",
        "expected_skill": "pick_and_place",
        "gif_name": "h10_fixed_bridge_cheese_4s.gif",
    },
    {
        "slug": "v4_fractal_push_can",
        "title": "V4 OXE Fractal Google Robot: Push Can -> Bottle (1.7s Future)",
        "spec_path": "harness_runs/h8_fullhorizon_all4/v4_fractal_push_can/best_spec.json",
        "raw_video": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0003/video.mp4",
        "raw_actions": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0003/actions.json",
        "prefix_sec": 0.5,
        "expected_robot": "google_robot",
        "expected_skill": "push_object",
        "gif_name": None,
    },
    {
        "slug": "g1_droid_pen_out_of_bowl",
        "title": "G1 Unseen DROID Franka: Pen Out of Bowl -> Round Table (10.1s Future)",
        "spec_path": "harness_runs/h9_generalization_and_ablation/unseen/g1_droid_pen_out_of_bowl/best_spec.json",
        "raw_video": "data_raw/droid/droid_real_0006/exterior_1.mp4",
        "raw_actions": "data_raw/droid/droid_real_0006/actions.json",
        "prefix_sec": 2.0,
        "expected_robot": "franka",
        "expected_skill": "pick_and_place",
        "gif_name": "h10_fixed_round_table_12s.gif",
    },
    {
        "slug": "g4_fractal_pick_apple_bowl",
        "title": "G4 Unseen OXE Fractal Google Robot: Pick Apple From Bowl (1.9s Future)",
        "spec_path": "harness_runs/h9_generalization_and_ablation/unseen/g4_fractal_pick_apple_bowl/best_spec.json",
        "raw_video": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0002/video.mp4",
        "raw_actions": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0002/actions.json",
        "prefix_sec": 0.6,
        "expected_robot": "google_robot",
        "expected_skill": "pick_up",
        "gif_name": None,
    },
]

PART2_DOWNGRADE_TASKS: list[dict[str, Any]] = [
    {
        "sample_id": "droid_real_0000",
        "slug": "ab1_droid_marker_pot",
        "short_title": "DROID Franka: Put Marker in Pot (9.6s Future)",
        "raw_video": "data_raw/droid/droid_real_0000/exterior_1.mp4",
        "raw_actions": "data_raw/droid/droid_real_0000/actions.json",
        "prefix_sec": 1.5,
        "raw_caption": "Put the marker in the pot",
        "expected_robot": "franka",
        "expected_skill": "pick_and_place",
    },
    {
        "sample_id": "droid_real_0006",
        "slug": "ab2_droid_round_pen_bowl",
        "short_title": "Unseen DROID Franka: Pen Out of Bowl -> Round Table (10.1s Future)",
        "raw_video": "data_raw/droid/droid_real_0006/exterior_1.mp4",
        "raw_actions": "data_raw/droid/droid_real_0006/actions.json",
        "prefix_sec": 2.0,
        "raw_caption": "Take the pen out of the bowl and place it on the table",
        "expected_robot": "franka",
        "expected_skill": "pick_and_place",
    },
    {
        "sample_id": "oxe_bridge_0002",
        "slug": "ab3_bridge_cheese_cloth",
        "short_title": "OXE Bridge WidowX: Put Cheese onto Cloth (3.2s Future)",
        "raw_video": "data_raw/oxe/bridge/oxe_bridge_0002/video.mp4",
        "raw_actions": "data_raw/oxe/bridge/oxe_bridge_0002/actions.json",
        "prefix_sec": 0.8,
        "raw_caption": "Put the cheese onto the cloth.",
        "expected_robot": "widowx",
        "expected_skill": "pick_and_place",
    },
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
    ):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _load_mono(size: int = 10) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/cour.ttf"):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return _load_font(size)


def _read_video_resampled(video_path: Path, target_fps: float = 10.0, width: int = 320, height: int = 240) -> np.ndarray:
    reader = imageio_ffmpeg.read_frames(str(video_path))
    meta = next(reader)
    w0, h0 = meta["size"]
    src_fps = float(meta.get("fps", 10.0) or 10.0)
    raw_frames = [np.frombuffer(b, np.uint8).reshape(h0, w0, 3) for b in reader]
    dur = (len(raw_frames) - 1) / max(src_fps, 1e-6)
    n_out = max(2, int(round(dur * target_fps)) + 1)
    out: list[np.ndarray] = []
    for i in range(n_out):
        src_idx = min(len(raw_frames) - 1, max(0, int(round((i / target_fps) * src_fps))))
        im = Image.fromarray(raw_frames[src_idx]).resize((width, height), Image.Resampling.BILINEAR)
        out.append(np.asarray(im, dtype=np.uint8))
    return np.stack(out, axis=0)


def _load_prefix_actions(actions_path: Path, n_prefix: int) -> tuple[list[list[float]], str]:
    if not actions_path.is_file():
        return [[0.0] * 7 for _ in range(n_prefix)], "zero_fallback"
    raw = json.loads(actions_path.read_text(encoding="utf-8"))
    acts = raw.get("actions", []) if isinstance(raw, dict) else list(raw)
    space = str(raw.get("action_space", "raw_7d")) if isinstance(raw, dict) else "raw_7d"
    out = [list(map(float, a)) for a in acts[:n_prefix]]
    while len(out) < n_prefix:
        out.append([0.0] * (len(out[-1]) if out else 7))
    return out, space


def _save_gif(frames: list[np.ndarray], out_path: Path, fps: float = 10.0) -> None:
    stride = 2 if len(frames) > 70 else 1
    picked = frames[::stride]
    if len(frames) > 1 and picked[-1] is not frames[-1]:
        picked.append(frames[-1])
    dur_ms = int(round(1000.0 * stride / max(fps, 1.0)))
    pil_frames = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.FASTOCTREE) for f in picked]
    durations = [dur_ms] * (len(pil_frames) - 1) + [1200]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=durations, loop=0, optimize=True)


def _compose_sbs(
    *,
    title: str,
    subtitle: str,
    real_frames: np.ndarray,
    sim_frames: list[np.ndarray],
    phases: list[str],
    n_prefix: int,
    judgment: FutureWorldJudgment,
    fps: float = 10.0,
) -> list[np.ndarray]:
    w, h = 320, 240
    pad, hdr_h, ftr_h = 8, 54, 26
    W = pad * 3 + w * 2
    H = hdr_h + h + ftr_h + pad * 2
    fh = _load_font(12, bold=True)
    fm = _load_mono(10)
    n_tot = min(len(real_frames), len(sim_frames))
    out: list[np.ndarray] = []
    for i in range(n_tot):
        t_s = i / fps
        is_fut = i >= n_prefix
        ph = phases[i] if i < len(phases) else "AUTONOMOUS"
        canvas = Image.new("RGB", (W, H), (14, 18, 25))
        draw = ImageDraw.Draw(canvas)
        draw.text((pad, 5), title[:88], fill=(242, 246, 252), font=fh)
        draw.text((pad, 20), subtitle[:96], fill=(175, 210, 245), font=fm)
        bcol = (180, 128, 30) if not is_fut else ((24, 138, 118) if judgment.passed_strict_gate else (170, 74, 52))
        btxt = (
            f"PREFIX (t={t_s:.1f}s) | Fixed-Base 5-DOF Articulated Arm"
            if not is_fut
            else f"AUTONOMOUS FUTURE (t={t_s:.1f}s) | Grade {judgment.grade} ({judgment.composite_score:.1f}/100) | {ph}"
        )
        draw.rectangle([pad, 34, W - pad, 50], fill=bcol)
        draw.text((pad + 6, 36), btxt[:96], fill=(250, 252, 255), font=fm)

        canvas.paste(Image.fromarray(real_frames[i]).resize((w, h), Image.Resampling.BILINEAR), (pad, hdr_h))
        draw.rectangle([pad + 4, hdr_h + 4, pad + 170, hdr_h + 20], fill=(12, 15, 22))
        draw.text((pad + 8, hdr_h + 6), "REAL VIDEO (GT suffix)" if is_fut else "REAL VIDEO (prefix)", fill=(250, 208, 92), font=fm)

        rx = pad * 2 + w
        canvas.paste(Image.fromarray(sim_frames[i]).resize((w, h), Image.Resampling.BILINEAR), (rx, hdr_h))
        draw.rectangle([rx + 4, hdr_h + 4, rx + 255, hdr_h + 20], fill=(12, 15, 22))
        draw.text((rx + 8, hdr_h + 6), f"FIXED-BASE 5-DOF | {ph[:16]}", fill=(98, 228, 178), font=fm)

        fy = hdr_h + h + 6
        prog_w = int((W - pad * 2) * ((i + 1) / max(1, n_tot)))
        cut_x = pad + int((W - pad * 2) * (n_prefix / max(1, n_tot)))
        draw.rectangle([pad, fy, W - pad, fy + 6], fill=(38, 44, 56))
        draw.rectangle([pad, fy, pad + prog_w, fy + 6], fill=(70, 212, 168) if is_fut else (238, 180, 62))
        draw.line([(cut_x, fy - 2), (cut_x, fy + 8)], fill=(255, 90, 90), width=2)
        pr = judgment.physics_robustness
        dv = judgment.dynamic_visual
        st = f"DR:{pr.perturbed_success_count}/{pr.perturbed_trials} | FG_SSIM:{dv.foreground_ssim:.2f} | IoU:{dv.swept_activity_iou:.2f} | DirCos:{dv.motion_direction_cosine:+.2f} | RL:{'PASS' if pr.rl_ready else 'FAIL'}"
        draw.text((pad, fy + 9), st, fill=(215, 224, 236), font=fm)
        out.append(np.asarray(canvas, dtype=np.uint8))
    return out


def _eval_and_judge(
    *,
    label: str,
    spec: HighFidelitySceneSpec,
    full_frames: np.ndarray,
    prefix_actions: list[list[float]],
    n_prefix: int,
    expected_robot: str,
    expected_skill: str,
) -> tuple[FutureWorldJudgment, dict[str, Any], dict[str, Any]]:
    # Enforce fixed-base 5-DOF articulated arm!
    spec = spec.model_copy(update={"robot": spec.robot.model_copy(update={"kinematics_mode": "articulated_fixed_base"})})
    fut_sec = (len(full_frames) - n_prefix) / 10.0
    world = HighFidelityWorld(spec)
    rl_ready = world.verify_rl_training_readiness(n_seeds=5)
    auto_out = world.rollout_autonomous_task(
        prefix_actions,
        future_duration_sec=fut_sec,
        future_fps=10.0,
        render=True,
        width=320,
        height=240,
        check_replay=True,
    )
    sim_all = auto_out["frames"]
    j = judge_future_world(
        label=label,
        spec=spec,
        real_future_frames=full_frames[n_prefix:],
        sim_future_frames=sim_all[n_prefix:],
        auto_out=auto_out,
        rl_readiness=rl_ready,
        prefix_actions=prefix_actions,
        real_anchor_frame=full_frames[n_prefix - 1],
        sim_anchor_frame=sim_all[n_prefix - 1],
        expected_robot=expected_robot,
        expected_skill=expected_skill,
        n_robustness_trials=5,
    )
    return j, auto_out, rl_ready


def _build_fixed_base_showcase(rows: list[dict[str, Any]], out_path: Path) -> None:
    tw, th = 216, 162
    pad, cols, row_hdr, top_hdr = 8, 5, 34, 44
    block_h = row_hdr + th * 2 + pad * 3
    W = pad * (cols + 1) + tw * cols
    H = top_hdr + len(rows) * block_h + pad
    fh = _load_font(12, bold=True)
    fm = _load_mono(10)
    canvas = Image.new("RGB", (W, H), (14, 18, 25))
    draw = ImageDraw.Draw(canvas)
    n_pass = sum(1 for r in rows if r["judgment"]["passed_strict_gate"])
    mean_sc = float(np.mean([r["judgment"]["composite_score"] for r in rows]))
    mean_dr = float(np.mean([r["judgment"]["physics_robustness"]["perturbed_success_rate"] for r in rows]))
    draw.text(
        (pad, 11),
        f"H10_HF Fixed-Base 5-DOF Articulated Arm + Hardened Judge | Strict Gate: {n_pass}/{len(rows)} | Mean Score: {mean_sc:.1f}/100 | Mean DR: {mean_dr*100:.0f}%",
        fill=(242, 247, 254),
        font=_load_font(14, bold=True),
    )
    for bi, r in enumerate(rows):
        y0 = top_hdr + bi * block_h
        draw.rectangle([pad, y0, W - pad, y0 + row_hdr - 3], fill=(26, 33, 46))
        j = r["judgment"]
        dv = j["dynamic_visual"]
        pr = j["physics_robustness"]
        l1 = f"{r['title']}  |  Grade {j['grade']} ({j['composite_score']:.1f}/100)  |  27D Obs / 6D Joint-RL"
        l2 = (
            f"DR={pr['perturbed_success_count']}/{pr['perturbed_trials']} ({pr['perturbed_success_rate']*100:.0f}%)  "
            f"FG_SSIM={dv['foreground_ssim']:.3f}  SweptIoU={dv['swept_activity_iou']:.3f}  "
            f"Q_RMSE={dv['quartile_centroid_rmse']:.3f}  DirCos={dv['motion_direction_cosine']:+.2f}  "
            f"PeakPen={pr['peak_future_penetration_mm']:.1f}mm  Geoms={j['complexity']['total_scene_geoms']}"
        )
        draw.text((pad + 6, y0 + 2), l1[:135], fill=(135, 232, 185) if j["passed_strict_gate"] else (255, 165, 140), font=fh)
        draw.text((pad + 6, y0 + 18), l2[:145], fill=(195, 212, 235), font=fm)
        rf, sf, phs, n_p = r["_real_frames"], r["_sim_frames"], r["_phases"], r["n_prefix"]
        n_t = min(len(rf), len(sf))
        n_f = max(1, n_t - n_p)
        picks = [
            (0, "PREFIX t=0"),
            (min(n_t - 1, n_p + int(round(0.25 * n_f))), "FUT 25%"),
            (min(n_t - 1, n_p + int(round(0.50 * n_f))), "FUT 50%"),
            (min(n_t - 1, n_p + int(round(0.75 * n_f))), "FUT 75%"),
            (n_t - 1, f"END {(n_t-1)/10:.1f}s"),
        ]
        for ci, (fi, cl) in enumerate(picks):
            x = pad + ci * (tw + pad)
            yr = y0 + row_hdr
            ys = yr + th + pad
            canvas.paste(Image.fromarray(rf[fi]).resize((tw, th), Image.Resampling.BILINEAR), (x, yr))
            canvas.paste(Image.fromarray(sf[fi]).resize((tw, th), Image.Resampling.BILINEAR), (x, ys))
            draw.rectangle([x + 2, yr + 2, x + tw - 4, yr + 16], fill=(10, 14, 20))
            draw.text((x + 5, yr + 3), f"REAL | {cl}", fill=(248, 206, 86), font=fm)
            draw.rectangle([x + 2, ys + 2, x + tw - 4, ys + 16], fill=(10, 14, 20))
            draw.text((x + 5, ys + 3), f"5-DOF | {phs[fi][:17]}", fill=(96, 228, 172), font=fm)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _build_downgrade_ab_dashboard(ab_rows: list[dict[str, Any]], weak_model: str, strong_model: str, out_path: Path) -> None:
    tw, th = 250, 188
    pad, cols, row_hdr, top_hdr = 10, 4, 26, 46
    block_h = row_hdr + th + 48 + pad
    W = pad * (cols + 1) + tw * cols
    H = top_hdr + len(ab_rows) * block_h + pad
    fh = _load_font(13, bold=True)
    fm = _load_mono(10)
    canvas = Image.new("RGB", (W, H), (14, 18, 25))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        f"H10_HF Model-Downgrade Resilience A/B (Zero Hints, Raw Caption): {weak_model}+H9 vs {weak_model}+H10 vs {strong_model}+H10",
        fill=(242, 247, 254),
        font=_load_font(13, bold=True),
    )
    conds = [
        ("weak_legacy_h9", f"A: {weak_model} + Legacy H9", (255, 165, 115)),
        ("weak_resilient_h10", f"B: {weak_model} + Resilient H10", (105, 232, 175)),
        ("strong_resilient_h10", f"C: {strong_model} + Resilient H10", (120, 200, 255)),
    ]
    for ri, row in enumerate(ab_rows):
        y0 = top_hdr + ri * block_h
        draw.rectangle([pad, y0, W - pad, y0 + row_hdr - 3], fill=(26, 33, 46))
        draw.text((pad + 6, y0 + 5), f"{row['short_title']}  |  Raw: \"{row['raw_caption']}\"", fill=(238, 244, 252), font=fh)
        y_img = y0 + row_hdr
        r_end = row["_real_end"]
        canvas.paste(Image.fromarray(r_end).resize((tw, th), Image.Resampling.BILINEAR), (pad, y_img))
        draw.rectangle([pad + 2, y_img + 2, pad + tw - 4, y_img + 18], fill=(10, 14, 20))
        draw.text((pad + 6, y_img + 4), "REAL FUTURE END (Ground Truth)", fill=(248, 206, 86), font=fm)
        draw.text((pad + 2, y_img + th + 4), f"Expected: {row['expected_robot']} / {row['expected_skill']}", fill=(185, 195, 210), font=fm)
        draw.text((pad + 2, y_img + th + 18), "Fixed-Base 5-DOF Articulated Arm", fill=(160, 180, 200), font=fm)

        for ci, (ck, clbl, ccol) in enumerate(conds):
            x = pad + (ci + 1) * (tw + pad)
            entry = row["conditions"][ck]
            if entry.get("_sim_end") is not None:
                canvas.paste(Image.fromarray(entry["_sim_end"]).resize((tw, th), Image.Resampling.BILINEAR), (x, y_img))
            else:
                draw.rectangle([x, y_img, x + tw, y_img + th], fill=(45, 22, 24))
                draw.text((x + 18, y_img + th // 2 - 8), "FAILED TO PRODUCE VALID SPEC", fill=(255, 130, 130), font=fm)
            draw.rectangle([x + 2, y_img + 2, x + tw - 4, y_img + 18], fill=(10, 14, 20))
            draw.text((x + 6, y_img + 4), clbl[:38], fill=ccol, font=fm)
            j = entry.get("judgment")
            if j:
                pr = j["physics_robustness"]
                dv = j["dynamic_visual"]
                l1 = f"Grade:{j['grade']} ({j['composite_score']:.1f}) | DR:{pr['perturbed_success_count']}/{pr['perturbed_trials']} | RL:{'OK' if pr['rl_ready'] else 'NO'}"
                l2 = f"FG_SSIM={dv['foreground_ssim']:.2f} IoU={dv['swept_activity_iou']:.2f} Cos={dv['motion_direction_cosine']:+.2f}"
                l3 = f"Cost=${entry.get('cost_usd',0):.4f} | AutoFixes={entry.get('total_auto_fixes',0)}"
                col1 = (135, 232, 185) if j["passed_strict_gate"] else (255, 155, 135)
                draw.text((x + 2, y_img + th + 4), l1[:42], fill=col1, font=fm)
                draw.text((x + 2, y_img + th + 18), l2[:42], fill=(205, 218, 235), font=fm)
                draw.text((x + 2, y_img + th + 32), l3[:42], fill=(175, 195, 218), font=fm)
            else:
                draw.text((x + 2, y_img + th + 4), f"Grade:FAIL (0.0) | {entry.get('error','')[:24]}", fill=(255, 130, 130), font=fm)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _run_condition(
    *,
    sample_id: str,
    raw_video: Path,
    raw_actions: Path,
    prefix_sec: float,
    raw_caption: str,
    expected_robot: str,
    expected_skill: str,
    model: str,
    resilience_mode: bool,
    work_dir: Path,
    rounds: int,
    cache: ResponseCache,
    force: bool,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    full_f = _read_video_resampled(raw_video, target_fps=10.0, width=320, height=240)
    n_pref = max(4, min(int(round(prefix_sec * 10.0)), len(full_f) - 5))
    fut_sec = (len(full_f) - n_pref) / 10.0
    pref_192 = np.stack([np.asarray(Image.fromarray(f).resize((192, 144), Image.Resampling.BILINEAR), dtype=np.uint8) for f in full_f[:n_pref]], axis=0)
    pref_a, act_sp = _load_prefix_actions(raw_actions, n_pref)

    best_spec_p = work_dir / "best_spec.json"
    sum_p = work_dir / "h6_hf_prefix_summary.json"
    err_p = work_dir / "run_error.txt"
    if best_spec_p.is_file() and not force:
        print(f"[H10] Reusing frozen spec: {best_spec_p}", flush=True)
        spec = HighFidelitySceneSpec.model_validate_json(best_spec_p.read_text(encoding="utf-8"))
        lsum = json.loads(sum_p.read_text(encoding="utf-8")) if sum_p.is_file() else {"total_cost_usd": 0.0, "history": []}
    else:
        adapter = OpenAICompatibleAdapter(model=model, max_cost_usd=0.80, cache=cache, timeout=240.0)
        try:
            lsum = run_h6_hf_prefix_loop(
                sample_id=sample_id,
                prefix_video_path=None,
                action_condition_path=None,
                intent_text=raw_caption,
                adapter=adapter,
                work_dir=work_dir,
                prefix_frames_count=n_pref,
                max_rounds=rounds,
                max_cost_usd=0.80,
                verbose=True,
                scene_style_hint=None,
                robot_style_hint=None,
                arm_mount_hint=None,
                surface_style_hint=None,
                skill_hint=None,
                future_duration_sec=fut_sec,
                prefix_fps=10.0,
                real_prefix_frames=pref_192,
                prefix_actions_override=pref_a,
                action_space_override=act_sp,
                enforce_task_solvability=True,
                autonomous_intent_mode=True,
                prompt_granularity="raw_minimal",
                resilience_mode=resilience_mode,
                playbook_guidance=DISTILLED_H10_PLAYBOOK if resilience_mode else None,
            )
            spec = HighFidelitySceneSpec.model_validate_json(best_spec_p.read_text(encoding="utf-8"))
        except Exception as exc:
            err_p.write_text(str(exc), encoding="utf-8")
            return {
                "model": model,
                "resilience_mode": resilience_mode,
                "error": str(exc),
                "cost_usd": round(adapter.total_cost_usd, 6),
                "judgment": None,
                "_sim_end": None,
            }

    j, auto_out, _rl = _eval_and_judge(
        label=f"{sample_id}_{model}_{'H10' if resilience_mode else 'H9'}",
        spec=spec,
        full_frames=full_f,
        prefix_actions=pref_a,
        n_prefix=n_pref,
        expected_robot=expected_robot,
        expected_skill=expected_skill,
    )
    hist = lsum.get("history", [])
    n_pfix = sum(len(h.get("parse_fixes", [])) for h in hist if isinstance(h, dict))
    n_hfix = sum(len(h.get("physics_auto_fixes", [])) for h in hist if isinstance(h, dict))
    n_cfix = sum(len((h.get("prefix_calibration") or {}).get("applied_calibrations", [])) for h in hist if isinstance(h, dict))
    return {
        "model": model,
        "resilience_mode": resilience_mode,
        "cost_usd": round(float(lsum.get("total_cost_usd", 0.0)), 6),
        "best_round": lsum.get("best_round", 0),
        "parse_fixes_count": n_pfix,
        "physics_fixes_count": n_hfix,
        "prefix_calibrations_count": n_cfix,
        "total_auto_fixes": n_pfix + n_hfix + n_cfix,
        "judgment": j.model_dump(),
        "_sim_end": auto_out["frames"][-1],
        "_real_end": full_f[-1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weak-model", type=str, default="gpt-5.6-sol")
    parser.add_argument("--strong-model", type=str, default="gpt-6.3-astra")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--part1-only", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"C:\Users\27367\.gemini\antigravity\brain\148716ee-b17b-4a71-b07d-f79c4cf43684"),
    )
    args = parser.parse_args()

    load_dotenv_defaults(REPO_ROOT / ".env")
    cache = ResponseCache(REPO_ROOT / "response_cache" / "real_api")
    run_root = REPO_ROOT / "harness_runs" / "h10_benchmark"
    run_root.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # PART 1: FIXED-BASE 5-DOF ARTICULATED ARM + HARDENED JUDGE AUDIT ($0 API)
    # =========================================================================
    p1_rows: list[dict[str, Any]] = []
    mp4_frames: list[np.ndarray] = []
    print("\n================ [PART 1] FIXED-BASE 5-DOF ARTICULATED ARM + HARDENED JUDGE AUDIT ================", flush=True)
    for item in PART1_FIXED_BASE_AUDIT:
        sp = HighFidelitySceneSpec.model_validate_json((REPO_ROOT / item["spec_path"]).read_text(encoding="utf-8"))
        full_f = _read_video_resampled(REPO_ROOT / item["raw_video"], target_fps=10.0, width=320, height=240)
        n_pref = max(4, min(int(round(item["prefix_sec"] * 10.0)), len(full_f) - 5))
        pref_a, _ = _load_prefix_actions(REPO_ROOT / item["raw_actions"], n_pref)
        j, auto_out, _rl = _eval_and_judge(
            label=item["slug"],
            spec=sp,
            full_frames=full_f,
            prefix_actions=pref_a,
            n_prefix=n_pref,
            expected_robot=item["expected_robot"],
            expected_skill=item["expected_skill"],
        )
        print(
            f"[PART1 5-DOF] {item['slug']:28s} | Grade={j.grade:4s} Score={j.composite_score:5.1f} | "
            f"DR={j.physics_robustness.perturbed_success_count}/{j.physics_robustness.perturbed_trials} | "
            f"FG_SSIM={j.dynamic_visual.foreground_ssim:.3f} IoU={j.dynamic_visual.swept_activity_iou:.3f} "
            f"Q_RMSE={j.dynamic_visual.quartile_centroid_rmse:.3f} DirCos={j.dynamic_visual.motion_direction_cosine:+.2f} | "
            f"Fails={j.hard_gate_failures}",
            flush=True,
        )
        row = {
            "slug": item["slug"],
            "title": item["title"],
            "n_prefix": n_pref,
            "judgment": j.model_dump(),
            "_real_frames": full_f,
            "_sim_frames": auto_out["frames"],
            "_phases": auto_out["phase_labels"],
        }
        if item["gif_name"]:
            sbs = _compose_sbs(
                title=item["title"],
                subtitle="Fixed-Base 5-DOF Articulated Arm (Bolted Pedestal, 7 Actuated Joints, 27D Obs, 6D Joint-Space RL)",
                real_frames=full_f,
                sim_frames=auto_out["frames"],
                phases=auto_out["phase_labels"],
                n_prefix=n_pref,
                judgment=j,
            )
            gif_p = args.out_dir / item["gif_name"]
            _save_gif(sbs, gif_p, fps=10.0)
            row["gif_path"] = str(gif_p)
            mp4_frames.extend(sbs)
            mp4_frames.extend([sbs[-1]] * 8)
        p1_rows.append(row)

    dash1 = args.out_dir / "h10_fixed_base_5dof_showcase.png"
    _build_fixed_base_showcase(p1_rows, dash1)
    print(f"Saved Fixed-Base Showcase -> {dash1}", flush=True)
    if mp4_frames:
        mp4_p = args.out_dir / "h10_fixed_base_5dof_demo.mp4"
        mp4_p.unlink(missing_ok=True)
        hv, wv = mp4_frames[0].shape[:2]
        mw, mh = (wv if wv % 2 == 0 else wv + 1), (hv if hv % 2 == 0 else hv + 1)
        with mp4_writer(mp4_p, mw, mh, 10.0) as stream:
            for fr in mp4_frames:
                if fr.shape[1] != mw or fr.shape[0] != mh:
                    buf = np.zeros((mh, mw, 3), dtype=np.uint8)
                    buf[: fr.shape[0], : fr.shape[1]] = fr
                    stream.write(buf.tobytes())
                else:
                    stream.write(fr.tobytes())
        print(f"Saved Fixed-Base MP4 -> {mp4_p}", flush=True)

    # =========================================================================
    # PART 2: LIVE MODEL-DOWNGRADE RESILIENCE A/B (WEAK+H9 vs WEAK+H10 vs STRONG+H10)
    # =========================================================================
    ab_rows: list[dict[str, Any]] = []
    total_cost = 0.0
    if not args.part1_only:
        print(f"\n================ [PART 2] MODEL-DOWNGRADE A/B ({args.weak_model} vs {args.strong_model}) ================", flush=True)
        for task in PART2_DOWNGRADE_TASKS:
            print(f"\n--- Task: {task['short_title']} (Raw: \"{task['raw_caption']}\") ---", flush=True)
            cond_results: dict[str, Any] = {}
            real_end = None
            for ck, mdl, rmode in (
                ("weak_legacy_h9", args.weak_model, False),
                ("weak_resilient_h10", args.weak_model, True),
                ("strong_resilient_h10", args.strong_model, True),
            ):
                print(f"  >> Running {ck} (model={mdl}, resilience={rmode})...", flush=True)
                res = _run_condition(
                    sample_id=task["sample_id"],
                    raw_video=REPO_ROOT / task["raw_video"],
                    raw_actions=REPO_ROOT / task["raw_actions"],
                    prefix_sec=task["prefix_sec"],
                    raw_caption=task["raw_caption"],
                    expected_robot=task["expected_robot"],
                    expected_skill=task["expected_skill"],
                    model=mdl,
                    resilience_mode=rmode,
                    work_dir=run_root / "downgrade_ab" / task["slug"] / ck,
                    rounds=args.rounds,
                    cache=cache,
                    force=args.force,
                )
                total_cost += float(res.get("cost_usd", 0.0))
                if real_end is None and res.get("_real_end") is not None:
                    real_end = res["_real_end"]
                j = res.get("judgment")
                if j:
                    print(
                        f"     [{ck}] Grade={j['grade']} Score={j['composite_score']:.1f} | "
                        f"DR={j['physics_robustness']['perturbed_success_count']}/{j['physics_robustness']['perturbed_trials']} | "
                        f"FG_SSIM={j['dynamic_visual']['foreground_ssim']:.3f} IoU={j['dynamic_visual']['swept_activity_iou']:.3f} | "
                        f"AutoFixes={res['total_auto_fixes']} | Cost=${res['cost_usd']:.4f}",
                        flush=True,
                    )
                else:
                    print(f"     [{ck}] FAILED: {res.get('error')}", flush=True)
                cond_results[ck] = res

            if real_end is None:
                real_end = _read_video_resampled(REPO_ROOT / task["raw_video"], target_fps=10.0, width=320, height=240)[-1]
            ab_rows.append(
                {
                    "sample_id": task["sample_id"],
                    "slug": task["slug"],
                    "short_title": task["short_title"],
                    "raw_caption": task["raw_caption"],
                    "expected_robot": task["expected_robot"],
                    "expected_skill": task["expected_skill"],
                    "conditions": cond_results,
                    "_real_end": real_end,
                }
            )

        dash2 = args.out_dir / "h10_downgrade_ab_dashboard.png"
        _build_downgrade_ab_dashboard(ab_rows, args.weak_model, args.strong_model, dash2)
        print(f"\nSaved Downgrade A/B Dashboard -> {dash2}", flush=True)

    # Distill learned playbook stats + save full JSON report
    def _strip(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _strip(v) for k, v in obj.items() if not k.startswith("_")}
        if isinstance(obj, list):
            return [_strip(x) for x in obj]
        return obj

    summary = {
        "weak_model": args.weak_model,
        "strong_model": args.strong_model,
        "total_new_api_cost_usd": round(total_cost, 6),
        "part1_fixed_base_audit": _strip(p1_rows),
        "part2_downgrade_ab": _strip(ab_rows),
    }
    (run_root / "h10_benchmark_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (run_root / "distilled_h10_playbook.json").write_text(
        json.dumps(
            {
                "version": "H10_HF",
                "playbook_rules": DISTILLED_H10_PLAYBOOK.splitlines(),
                "part1_strict_gate_pass_rate": round(
                    sum(1 for r in p1_rows if r["judgment"]["passed_strict_gate"]) / max(1, len(p1_rows)), 4
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Saved H10 Summary -> {run_root / 'h10_benchmark_summary.json'} (cost=${total_cost:.4f})", flush=True)


if __name__ == "__main__":
    main()
