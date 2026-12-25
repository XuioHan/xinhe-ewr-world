"""H9_HF Evaluation: (A) Zero-Hint Unseen Video Generalization + (B) 3-Tier Prompt-Granularity Ablation.

Strict anti-leakage guarantee:
- Every run receives ONLY prefix frames (0..t_cut), prefix actions, deterministic prefix kinematic cues,
  and its assigned prompt granularity level (raw_minimal 3-11 words OR ultra_coarse 0 words).
- ZERO developer scene/robot/mount/skill hints are passed to H9_HF!
- Held-out full-horizon real future frames (up to 12.0s unseen future!) are evaluated strictly AFTER
  best_spec.json is written and frozen on disk.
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
from evaluation.video_fidelity_eval import evaluate_video_pair
from harness.high_fidelity_loop import run_h6_hf_prefix_loop
from sim.high_fidelity import HighFidelitySceneSpec, HighFidelityWorld
from trajectory_harness.media import mp4_writer

UNSEEN_GEN_TASKS: list[dict[str, Any]] = [
    {
        "sample_id": "droid_real_0006",
        "slug": "g1_droid_pen_out_of_bowl",
        "raw_video": "data_raw/droid/droid_real_0006/exterior_1.mp4",
        "raw_actions": "data_raw/droid/droid_real_0006/actions.json",
        "short_title": "G1 Unseen DROID: Pen Out of Bowl -> Round Table (10.0s Future)",
        "prefix_sec": 2.0,
        "raw_caption": "Take the pen out of the bowl and place it on the table",
        "expected_robot": "franka",
        "expected_skill": "pick_and_place",
        "gif_name": "h9_g1_droid_pen_bowl_12s.gif",
    },
    {
        "sample_id": "droid_real_0004",
        "slug": "g2_droid_sharpie_to_table",
        "raw_video": "data_raw/droid/droid_real_0004/exterior_1.mp4",
        "raw_actions": "data_raw/droid/droid_real_0004/actions.json",
        "short_title": "G2 Unseen DROID: Move Sharpie Out of Mug -> Table (12.0s Future)",
        "prefix_sec": 2.2,
        "raw_caption": "Move the sharpie to the table",
        "expected_robot": "franka",
        "expected_skill": "pick_and_place",
        "gif_name": "h9_g2_droid_sharpie_14s.gif",
    },
    {
        "sample_id": "oxe_bridge_0003",
        "slug": "g3_bridge_mushroom_microwave",
        "raw_video": "data_raw/oxe/bridge/oxe_bridge_0003/video.mp4",
        "raw_actions": "data_raw/oxe/bridge/oxe_bridge_0003/actions.json",
        "short_title": "G3 Unseen OXE Bridge: Mushroom Out of Bowl -> Back (2.7s Future)",
        "prefix_sec": 0.7,
        "raw_caption": "Place the mushroom in front of the microwave",
        "expected_robot": "widowx",
        "expected_skill": "pick_and_place",
        "gif_name": "h9_g3_bridge_mushroom_3_4s.gif",
    },
    {
        "sample_id": "oxe_fractal20220817_data_0002",
        "slug": "g4_fractal_pick_apple_bowl",
        "raw_video": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0002/video.mp4",
        "raw_actions": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0002/actions.json",
        "short_title": "G4 Unseen OXE Fractal: Pick Apple From White Bowl (1.9s Future)",
        "prefix_sec": 0.6,
        "raw_caption": "pick apple from white bowl",
        "expected_robot": "google_robot",
        "expected_skill": "pick_up",
        "gif_name": "h9_g4_fractal_apple_2_5s.gif",
    },
]

ABLATION_BASE_TASKS: list[dict[str, Any]] = [
    {
        "sample_id": "droid_real_0000",
        "base_slug": "v1_droid_marker_pot",
        "h8_spec": "harness_runs/h8_fullhorizon_all4/v1_droid_marker_pot/best_spec.json",
        "raw_video": "data_raw/droid/droid_real_0000/exterior_1.mp4",
        "raw_actions": "data_raw/droid/droid_real_0000/actions.json",
        "short_title": "DROID Franka: Marker -> Hollow Pot (9.6s Future)",
        "prefix_sec": 1.5,
        "raw_minimal_prompt": "Put the marker in the pot",
        "ultra_coarse_prompt": "",  # 0 words — pure visual-prefix autonomous prediction!
        "expected_robot": "franka",
        "expected_skill": "pick_and_place",
        "zero_gif_name": "h9_ablation_zero_prompt_droid.gif",
    },
    {
        "sample_id": "oxe_fractal20220817_data_0001",
        "base_slug": "v2_fractal_close_drawer",
        "h8_spec": "harness_runs/h8_fullhorizon_all4/v2_fractal_close_drawer/best_spec.json",
        "raw_video": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0001/video.mp4",
        "raw_actions": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0001/actions.json",
        "short_title": "OXE Fractal Google Robot: Close Middle Drawer (5.4s Future)",
        "prefix_sec": 1.2,
        "raw_minimal_prompt": "close middle drawer",
        "ultra_coarse_prompt": "",  # 0 words — pure visual-prefix autonomous prediction!
        "expected_robot": "google_robot",
        "expected_skill": "close_drawer",
        "zero_gif_name": "h9_ablation_zero_prompt_drawer.gif",
    },
    {
        "sample_id": "oxe_bridge_0002",
        "base_slug": "v3_bridge_cheese_cloth",
        "h8_spec": "harness_runs/h8_fullhorizon_all4/v3_bridge_cheese_cloth/best_spec.json",
        "raw_video": "data_raw/oxe/bridge/oxe_bridge_0002/video.mp4",
        "raw_actions": "data_raw/oxe/bridge/oxe_bridge_0002/actions.json",
        "short_title": "OXE Bridge WidowX: Cheese -> Purple Cloth (3.2s Future)",
        "prefix_sec": 0.8,
        "raw_minimal_prompt": "Put the cheese onto the cloth.",
        "ultra_coarse_prompt": "",  # 0 words — pure visual-prefix autonomous prediction!
        "expected_robot": "widowx",
        "expected_skill": "pick_and_place",
        "zero_gif_name": "h9_ablation_zero_prompt_bridge.gif",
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


def _load_mono(size: int = 11) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/cour.ttf"):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return _load_font(size)


def _read_video_resampled(video_path: Path, target_fps: float = 10.0, width: int = 320, height: int = 240) -> tuple[np.ndarray, float]:
    reader = imageio_ffmpeg.read_frames(str(video_path))
    meta = next(reader)
    w0, h0 = meta["size"]
    src_fps = float(meta.get("fps", 10.0) or 10.0)
    raw_frames = [np.frombuffer(b, np.uint8).reshape(h0, w0, 3) for b in reader]
    if not raw_frames:
        raise RuntimeError(f"Empty video: {video_path}")
    dur = (len(raw_frames) - 1) / max(src_fps, 1e-6)
    n_out = max(2, int(round(dur * target_fps)) + 1)
    out: list[np.ndarray] = []
    for i in range(n_out):
        t = i / target_fps
        src_idx = min(len(raw_frames) - 1, max(0, int(round(t * src_fps))))
        im = Image.fromarray(raw_frames[src_idx]).resize((width, height), Image.Resampling.BILINEAR)
        out.append(np.asarray(im, dtype=np.uint8))
    return np.stack(out, axis=0), dur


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


def _compose_side_by_side_frames(
    *,
    title: str,
    cue_banner: str,
    real_frames: np.ndarray,
    sim_frames: list[np.ndarray],
    phase_labels: list[str],
    n_prefix: int,
    fps: float,
    task_success: bool,
    rl_ready: bool,
    inferred_tag: str,
    width: int = 320,
    height: int = 240,
) -> list[np.ndarray]:
    font_hdr = _load_font(12, bold=True)
    font_sub = _load_mono(10)
    n_tot = min(len(real_frames), len(sim_frames))
    pad = 8
    hdr_h = 54
    ftr_h = 26
    W = pad * 3 + width * 2
    H = hdr_h + height + ftr_h + pad * 2
    out_frames: list[np.ndarray] = []

    for i in range(n_tot):
        t_sec = i / max(fps, 1e-6)
        is_future = i >= n_prefix
        ph = phase_labels[i] if i < len(phase_labels) else ("AUTONOMOUS" if is_future else "PREFIX")
        canvas = Image.new("RGB", (W, H), (14, 18, 25))
        draw = ImageDraw.Draw(canvas)

        draw.text((pad, 5), title[:88], fill=(242, 246, 252), font=font_hdr)
        draw.text((pad, 20), cue_banner[:96], fill=(175, 210, 245), font=font_sub)
        if not is_future:
            bar_col = (180, 128, 30)
            bar_txt = f"PREFIX INPUT (t={t_sec:.1f}s / {n_prefix/fps:.1f}s) | ZERO developer hints"
        else:
            bar_col = (24, 138, 118) if task_success else (170, 74, 52)
            bar_txt = f"AUTONOMOUS FUTURE (t={t_sec:.1f}s, NO future video/actions) | {inferred_tag} | {ph}"
        draw.rectangle([pad, 34, W - pad, 50], fill=bar_col)
        draw.text((pad + 6, 36), bar_txt[:96], fill=(250, 252, 255), font=font_sub)

        r_im = Image.fromarray(np.asarray(real_frames[i], dtype=np.uint8)).resize((width, height), Image.Resampling.BILINEAR)
        canvas.paste(r_im, (pad, hdr_h))
        draw.rectangle([pad + 4, hdr_h + 4, pad + 185, hdr_h + 20], fill=(12, 15, 22))
        draw.text((pad + 8, hdr_h + 6), "REAL VIDEO (GT suffix)" if is_future else "REAL VIDEO (prefix)", fill=(250, 208, 92), font=font_sub)

        rx = pad * 2 + width
        s_im = Image.fromarray(np.asarray(sim_frames[i], dtype=np.uint8)).resize((width, height), Image.Resampling.BILINEAR)
        canvas.paste(s_im, (rx, hdr_h))
        draw.rectangle([rx + 4, hdr_h + 4, rx + 245, hdr_h + 20], fill=(12, 15, 22))
        draw.text((rx + 8, hdr_h + 6), f"H9_HF AUTONOMOUS | {ph[:18]}", fill=(98, 228, 178), font=font_sub)

        fy = hdr_h + height + 6
        prog_w = int((W - pad * 2) * ((i + 1) / max(1, n_tot)))
        cut_x = pad + int((W - pad * 2) * (n_prefix / max(1, n_tot)))
        draw.rectangle([pad, fy, W - pad, fy + 6], fill=(38, 44, 56))
        draw.rectangle([pad, fy, pad + prog_w, fy + 6], fill=(70, 212, 168) if is_future else (238, 180, 62))
        draw.line([(cut_x, fy - 2), (cut_x, fy + 8)], fill=(255, 90, 90), width=2)
        status_str = (
            f"t={t_sec:4.1f}s / {(n_tot-1)/fps:4.1f}s  |  "
            f"Autonomous Task: {'SUCCESS' if task_success else 'FAILED'}  |  "
            f"RL-Ready: {'PASS' if rl_ready else 'FAIL'}"
        )
        draw.text((pad, fy + 9), status_str, fill=(215, 224, 236), font=font_sub)
        out_frames.append(np.asarray(canvas, dtype=np.uint8))
    return out_frames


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


def _eval_one_spec(
    *,
    spec: HighFidelitySceneSpec,
    full_frames: np.ndarray,
    prefix_actions: list[list[float]],
    n_prefix: int,
    expected_robot: str,
    expected_skill: str,
    h9_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    future_sec_actual = (len(full_frames) - n_prefix) / 10.0
    world = HighFidelityWorld(spec)
    rl_ready = world.verify_rl_training_readiness(n_seeds=5)
    auto_out = world.rollout_autonomous_task(
        prefix_actions,
        future_duration_sec=future_sec_actual,
        future_fps=10.0,
        render=True,
        width=320,
        height=240,
        check_replay=True,
    )
    sim_frames_all = auto_out["frames"]
    pref_m = evaluate_video_pair(full_frames[:n_prefix], sim_frames_all[:n_prefix])
    fut_m = evaluate_video_pair(full_frames[n_prefix:], sim_frames_all[n_prefix:])

    inf_robot = spec.robot.robot_style
    inf_skill = spec.task_program.skill_type if spec.task_program else "none"
    robot_match = inf_robot == expected_robot
    # Allow pick_up / pick_and_place partial credit tracking separately from exact match
    skill_match = inf_skill == expected_skill

    return {
        "inferred_robot": inf_robot,
        "expected_robot": expected_robot,
        "robot_match": robot_match,
        "inferred_arm_mount": spec.robot.arm_mount_side,
        "inferred_scene_style": spec.enclosure.scene_style,
        "inferred_table_shape": spec.enclosure.table_shape,
        "inferred_surface_style": spec.enclosure.surface_style,
        "inferred_skill": inf_skill,
        "expected_skill": expected_skill,
        "skill_match": skill_match,
        "inferred_target": spec.task_program.target_object if spec.task_program else None,
        "inferred_destination": spec.task_program.destination_object if spec.task_program else None,
        "num_containers": len(spec.containers),
        "total_duration_sec": round((len(full_frames) - 1) / 10.0, 2),
        "prefix_sec": round(n_prefix / 10.0, 2),
        "future_sec": round(future_sec_actual, 2),
        "n_prefix": n_prefix,
        "task_success": bool(auto_out["task_success"]),
        "final_reward": float(auto_out["final_reward"]),
        "target_displacement_m": float(auto_out["target_displacement_m"]),
        "final_target_to_goal_xy_m": float(auto_out["final_target_to_goal_xy_m"]),
        "drawer_displacement_m": float(auto_out["drawer_displacement_m"]),
        "initial_max_penetration_mm": round(float(auto_out["initial_max_penetration"]) * 1000.0, 2),
        "constraint_violation_rate": round(float(auto_out["constraint_violation_rate"]), 4),
        "replay_max_diff": float(auto_out["replay_max_diff"]),
        "rl_readiness": rl_ready,
        "complexity": auto_out["complexity"],
        "prefix_metrics": {
            "mean_ssim": round(pref_m.mean_ssim, 4),
            "quadrant_color_corr": round(pref_m.quadrant_color_corr, 4),
            "mean_rgb_mae": round(pref_m.mean_rgb_mae, 4),
            "motion_centroid_err_norm": round(pref_m.motion_centroid_err_norm, 4),
        },
        "future_metrics": {
            "mean_ssim": round(fut_m.mean_ssim, 4),
            "quadrant_color_corr": round(fut_m.quadrant_color_corr, 4),
            "mean_rgb_mae": round(fut_m.mean_rgb_mae, 4),
            "motion_centroid_err_norm": round(fut_m.motion_centroid_err_norm, 4),
            "motion_region_iou": round(fut_m.motion_region_iou, 4),
        },
        "best_round": (h9_summary or {}).get("best_round", 0),
        "cost_usd": (h9_summary or {}).get("total_cost_usd", 0.0),
        "best_hypothesis": (h9_summary or {}).get("best_hypothesis"),
        "_real_frames": full_frames,
        "_sim_frames": sim_frames_all,
        "_phase_labels": auto_out["phase_labels"],
    }


def _build_unseen4_dashboard(records: list[dict[str, Any]], out_path: Path) -> None:
    tw, th = 216, 162
    pad = 8
    cols = 5
    row_hdr = 34
    top_hdr = 44
    block_h = row_hdr + th * 2 + pad * 3
    W = pad * (cols + 1) + tw * cols
    H = top_hdr + len(records) * block_h + pad

    font_hdr = _load_font(12, bold=True)
    font_sm = _load_mono(10)

    canvas = Image.new("RGB", (W, H), (14, 18, 25))
    draw = ImageDraw.Draw(canvas)
    n_succ = sum(1 for r in records if r["task_success"])
    n_rl = sum(1 for r in records if r["rl_readiness"]["ready_for_rl"])
    n_rob = sum(1 for r in records if r["robot_match"])
    n_sk = sum(1 for r in records if r["skill_match"])
    mean_ssim = float(np.mean([r["future_metrics"]["mean_ssim"] for r in records]))
    mean_cc = float(np.mean([r["future_metrics"]["quadrant_color_corr"] for r in records]))
    draw.text(
        (pad, 11),
        f"H9_HF Zero-Hint Unseen Generalization (4 New Videos) | Robot:{n_rob}/4 Skill:{n_sk}/4 | "
        f"Task:{n_succ}/4 RL:{n_rl}/4 | Fut SSIM={mean_ssim:.3f} CC={mean_cc:.3f}",
        fill=(242, 247, 254),
        font=_load_font(14, bold=True),
    )

    for bi, rec in enumerate(records):
        y0 = top_hdr + bi * block_h
        draw.rectangle([pad, y0, W - pad, y0 + row_hdr - 3], fill=(26, 33, 46))
        fm = rec["future_metrics"]
        comp = rec["complexity"]
        line1 = (
            f"{rec['short_title']}  |  "
            f"Auto-Inferred: {rec['inferred_robot']}/{rec['inferred_arm_mount']}/{rec['inferred_table_shape']}/{rec['inferred_skill']}"
        )
        line2 = (
            f"Raw Prompt: \"{rec['raw_caption']}\"  |  Task={'PASS' if rec['task_success'] else 'FAIL'} "
            f"RL={'PASS' if rec['rl_readiness']['ready_for_rl'] else 'FAIL'}  |  "
            f"disp={rec['target_displacement_m']:.2f}m  Fut SSIM={fm['mean_ssim']:.3f} CC={fm['quadrant_color_corr']:.3f} Geoms={comp['total_scene_geoms']}"
        )
        draw.text((pad + 6, y0 + 2), line1[:135], fill=(135, 232, 185) if rec["task_success"] else (255, 160, 140), font=font_hdr)
        draw.text((pad + 6, y0 + 18), line2[:145], fill=(195, 212, 235), font=font_sm)

        real_f = rec["_real_frames"]
        sim_f = rec["_sim_frames"]
        phases = rec["_phase_labels"]
        n_pref = int(rec["n_prefix"])
        n_tot = min(len(real_f), len(sim_f))
        n_fut = max(1, n_tot - n_pref)
        col_specs = [
            (0, "PREFIX t=0.0s"),
            (min(n_tot - 1, n_pref + int(round(0.25 * n_fut))), "FUTURE 25%"),
            (min(n_tot - 1, n_pref + int(round(0.50 * n_fut))), "FUTURE 50%"),
            (min(n_tot - 1, n_pref + int(round(0.75 * n_fut))), "FUTURE 75%"),
            (n_tot - 1, f"FUTURE END ({(n_tot-1)/10.0:.1f}s)"),
        ]
        for ci, (fidx, clbl) in enumerate(col_specs):
            x = pad + ci * (tw + pad)
            y_real = y0 + row_hdr
            y_sim = y_real + th + pad
            r_im = Image.fromarray(np.asarray(real_f[fidx], dtype=np.uint8)).resize((tw, th), Image.Resampling.BILINEAR)
            s_im = Image.fromarray(np.asarray(sim_f[fidx], dtype=np.uint8)).resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(r_im, (x, y_real))
            canvas.paste(s_im, (x, y_sim))
            draw.rectangle([x + 2, y_real + 2, x + tw - 4, y_real + 16], fill=(10, 14, 20))
            draw.text((x + 5, y_real + 3), f"REAL | {clbl}", fill=(248, 206, 86), font=font_sm)
            ph = phases[fidx] if fidx < len(phases) else ""
            draw.rectangle([x + 2, y_sim + 2, x + tw - 4, y_sim + 16], fill=(10, 14, 20))
            draw.text((x + 5, y_sim + 3), f"H9_HF | {ph[:18]}", fill=(96, 228, 172), font=font_sm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _build_ablation_dashboard(ablation_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Compare Tier 1 Detailed (H8) vs Tier 2 Raw Minimal (H9, 3-6w) vs Tier 3 Zero-Prompt Visual-Only (H9, 0w)."""
    tw, th = 250, 188
    pad = 10
    cols = 4  # Real End, Tier 1 Detailed, Tier 2 Raw Minimal, Tier 3 Zero-Prompt (0w)
    row_hdr = 26
    top_hdr = 44
    block_h = row_hdr + th + 34 + pad
    W = pad * (cols + 1) + tw * cols
    H = top_hdr + len(ablation_rows) * block_h + pad

    font_hdr = _load_font(13, bold=True)
    font_sm = _load_mono(10)

    canvas = Image.new("RGB", (W, H), (14, 18, 25))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 12),
        "H9_HF Prompt-Granularity Ablation: Detailed (H8, ~40w+hints) vs Raw Minimal (3-6w, 0 hints) vs Zero-Language Visual-Only (0w, 0 hints)",
        fill=(242, 247, 254),
        font=_load_font(14, bold=True),
    )

    tier_defs = [
        ("detailed", "T1 Detailed (H8, ~40w+hints)", (120, 200, 255)),
        ("raw_minimal", "T2 Raw Minimal (H9, 3-6w)", (110, 232, 175)),
        ("ultra_coarse", "T3 Zero-Prompt (H9, 0 words!)", (255, 195, 95)),
    ]

    for ri, row in enumerate(ablation_rows):
        y0 = top_hdr + ri * block_h
        draw.rectangle([pad, y0, W - pad, y0 + row_hdr - 3], fill=(26, 33, 46))
        draw.text((pad + 6, y0 + 5), f"{row['short_title']}  |  Raw Caption: \"{row['raw_minimal_prompt']}\"", fill=(238, 244, 252), font=font_hdr)

        # Col 0: Real Future End frame
        x0 = pad
        y_img = y0 + row_hdr
        r_end = row["tiers"]["detailed"]["_real_frames"][-1]
        canvas.paste(Image.fromarray(r_end).resize((tw, th), Image.Resampling.BILINEAR), (x0, y_img))
        draw.rectangle([x0 + 2, y_img + 2, x0 + tw - 4, y_img + 18], fill=(10, 14, 20))
        draw.text((x0 + 6, y_img + 4), f"REAL FUTURE END ({row['tiers']['detailed']['total_duration_sec']:.1f}s)", fill=(248, 206, 86), font=font_sm)
        draw.text((x0 + 2, y_img + th + 4), "Ground-Truth End State", fill=(180, 190, 205), font=font_sm)
        draw.text((x0 + 2, y_img + th + 18), f"Expected: {row['expected_robot']} / {row['expected_skill']}", fill=(160, 175, 195), font=font_sm)

        for ti, (tkey, tlbl, tcol) in enumerate(tier_defs):
            x = pad + (ti + 1) * (tw + pad)
            rec = row["tiers"][tkey]
            s_end = rec["_sim_frames"][-1]
            canvas.paste(Image.fromarray(s_end).resize((tw, th), Image.Resampling.BILINEAR), (x, y_img))
            draw.rectangle([x + 2, y_img + 2, x + tw - 4, y_img + 18], fill=(10, 14, 20))
            draw.text((x + 6, y_img + 4), tlbl, fill=tcol, font=font_sm)
            fm = rec["future_metrics"]
            m1 = f"{rec['inferred_skill']}({'OK' if rec['skill_match'] else 'X'}) | Task:{'PASS' if rec['task_success'] else 'FAIL'} | RL:{'PASS' if rec['rl_readiness']['ready_for_rl'] else 'FAIL'}"
            m2 = f"SSIM={fm['mean_ssim']:.3f} CC={fm['quadrant_color_corr']:.3f} MotErr={fm['motion_centroid_err_norm']:.3f}"
            draw.text((x + 2, y_img + th + 4), m1[:44], fill=(135, 232, 185) if rec["task_success"] else (255, 155, 135), font=font_sm)
            draw.text((x + 2, y_img + th + 18), m2[:44], fill=(205, 218, 235), font=font_sm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _run_or_load_h9(
    *,
    sample_id: str,
    raw_video: Path,
    raw_actions: Path,
    prefix_sec: float,
    intent_text: str,
    prompt_granularity: str,
    work_dir: Path,
    model: str,
    rounds: int,
    cache: ResponseCache,
    force: bool,
) -> tuple[HighFidelitySceneSpec, dict[str, Any], np.ndarray, list[list[float]], int]:
    work_dir.mkdir(parents=True, exist_ok=True)
    full_frames, _dur = _read_video_resampled(raw_video, target_fps=10.0, width=320, height=240)
    n_prefix = max(4, min(int(round(prefix_sec * 10.0)), len(full_frames) - 5))
    future_sec_actual = (len(full_frames) - n_prefix) / 10.0
    real_prefix_192 = np.stack(
        [np.asarray(Image.fromarray(f).resize((192, 144), Image.Resampling.BILINEAR), dtype=np.uint8) for f in full_frames[:n_prefix]],
        axis=0,
    )
    prefix_actions, action_space = _load_prefix_actions(raw_actions, n_prefix)

    best_spec_path = work_dir / "best_spec.json"
    summary_path = work_dir / "h6_hf_prefix_summary.json"
    if best_spec_path.is_file() and not force:
        print(f"[H9_HF] Reusing frozen spec: {best_spec_path}", flush=True)
        spec = HighFidelitySceneSpec.model_validate_json(best_spec_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {"best_round": 0, "total_cost_usd": 0.0}
        return spec, summary, full_frames, prefix_actions, n_prefix

    adapter = OpenAICompatibleAdapter(model=model, max_cost_usd=0.80, cache=cache, timeout=240.0)
    summary = run_h6_hf_prefix_loop(
        sample_id=sample_id,
        prefix_video_path=None,
        action_condition_path=None,
        intent_text=intent_text,
        adapter=adapter,
        work_dir=work_dir,
        prefix_frames_count=n_prefix,
        max_rounds=rounds,
        max_cost_usd=0.80,
        verbose=True,
        # STRICTLY ZERO DEVELOPER HINTS IN H9_HF!
        scene_style_hint=None,
        robot_style_hint=None,
        arm_mount_hint=None,
        surface_style_hint=None,
        skill_hint=None,
        future_duration_sec=future_sec_actual,
        prefix_fps=10.0,
        real_prefix_frames=real_prefix_192,
        prefix_actions_override=prefix_actions,
        action_space_override=action_space,
        enforce_task_solvability=True,
        autonomous_intent_mode=True,
        prompt_granularity=prompt_granularity,
    )
    spec = HighFidelitySceneSpec.model_validate_json(best_spec_path.read_text(encoding="utf-8"))
    return spec, summary, full_frames, prefix_actions, n_prefix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--model", type=str, default="gpt-6.3-astra")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-unseen", action="store_true")
    parser.add_argument("--skip-ablation", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"C:\Users\27367\.gemini\antigravity\brain\148716ee-b17b-4a71-b07d-f79c4cf43684"),
    )
    args = parser.parse_args()

    load_dotenv_defaults(REPO_ROOT / ".env")
    cache = ResponseCache(REPO_ROOT / "response_cache" / "real_api")
    run_root = REPO_ROOT / "harness_runs" / "h9_generalization_and_ablation"
    run_root.mkdir(parents=True, exist_ok=True)
    total_cost = 0.0

    # =========================================================================
    # PART A: 4 BRAND-NEW UNSEEN GENERALIZATION VIDEOS (ZERO HINTS, RAW CAPTION)
    # =========================================================================
    unseen_records: list[dict[str, Any]] = []
    unseen_mp4_frames: list[np.ndarray] = []
    if not args.skip_unseen:
        for task in UNSEEN_GEN_TASKS:
            print(f"\n==================== [PART A UNSEEN] {task['short_title']} ====================", flush=True)
            wdir = run_root / "unseen" / task["slug"]
            spec, h9_sum, full_f, pref_a, n_pref = _run_or_load_h9(
                sample_id=task["sample_id"],
                raw_video=REPO_ROOT / task["raw_video"],
                raw_actions=REPO_ROOT / task["raw_actions"],
                prefix_sec=task["prefix_sec"],
                intent_text=task["raw_caption"],
                prompt_granularity="raw_minimal",
                work_dir=wdir,
                model=args.model,
                rounds=args.rounds,
                cache=cache,
                force=args.force,
            )
            total_cost += float(h9_sum.get("total_cost_usd", 0.0))
            ev = _eval_one_spec(
                spec=spec,
                full_frames=full_f,
                prefix_actions=pref_a,
                n_prefix=n_pref,
                expected_robot=task["expected_robot"],
                expected_skill=task["expected_skill"],
                h9_summary=h9_sum,
            )
            ev["sample_id"] = task["sample_id"]
            ev["slug"] = task["slug"]
            ev["short_title"] = task["short_title"]
            ev["raw_caption"] = task["raw_caption"]
            print(
                f"[H9_UNSEEN] {task['slug']} | inf={ev['inferred_robot']}/{ev['inferred_arm_mount']}/{ev['inferred_table_shape']}/{ev['inferred_skill']} "
                f"(rob_ok={ev['robot_match']}, sk_ok={ev['skill_match']}) | task={ev['task_success']} rl={ev['rl_readiness']['ready_for_rl']} | "
                f"disp={ev['target_displacement_m']:.3f}m | Fut_SSIM={ev['future_metrics']['mean_ssim']:.3f} | "
                f"Fut_CC={ev['future_metrics']['quadrant_color_corr']:.3f} | Fut_MotErr={ev['future_metrics']['motion_centroid_err_norm']:.3f} | "
                f"pen={ev['initial_max_penetration_mm']}mm | geoms={ev['complexity']['total_scene_geoms']}",
                flush=True,
            )
            sbs = _compose_side_by_side_frames(
                title=task["short_title"],
                cue_banner=f"RAW MINIMAL PROMPT (ZERO HINTS): \"{task['raw_caption']}\"",
                real_frames=ev["_real_frames"],
                sim_frames=ev["_sim_frames"],
                phase_labels=ev["_phase_labels"],
                n_prefix=n_pref,
                fps=10.0,
                task_success=ev["task_success"],
                rl_ready=ev["rl_readiness"]["ready_for_rl"],
                inferred_tag=f"{ev['inferred_robot']}/{ev['inferred_skill']}",
            )
            gif_out = args.out_dir / task["gif_name"]
            _save_gif(sbs, gif_out, fps=10.0)
            ev["gif_path"] = str(gif_out)
            unseen_mp4_frames.extend(sbs)
            unseen_mp4_frames.extend([sbs[-1]] * 8)
            (wdir / "h9_eval_report.json").write_text(
                json.dumps({k: v for k, v in ev.items() if not k.startswith("_")}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            unseen_records.append(ev)

        if unseen_records:
            dash_u = args.out_dir / "h9_unseen4_generalization_dashboard.png"
            _build_unseen4_dashboard(unseen_records, dash_u)
            print(f"\nSaved Unseen Dashboard -> {dash_u}", flush=True)
            mp4_u = args.out_dir / "h9_unseen4_generalization_demo.mp4"
            mp4_u.unlink(missing_ok=True)
            h_v, w_v = unseen_mp4_frames[0].shape[:2]
            mw = w_v if w_v % 2 == 0 else w_v + 1
            mh = h_v if h_v % 2 == 0 else h_v + 1
            with mp4_writer(mp4_u, mw, mh, 10.0) as stream:
                for fr in unseen_mp4_frames:
                    if fr.shape[1] != mw or fr.shape[0] != mh:
                        buf = np.zeros((mh, mw, 3), dtype=np.uint8)
                        buf[: fr.shape[0], : fr.shape[1]] = fr
                        stream.write(buf.tobytes())
                    else:
                        stream.write(fr.tobytes())
            print(f"Saved Unseen MP4 -> {mp4_u}", flush=True)

    # =========================================================================
    # PART B: 3-TIER PROMPT-GRANULARITY ABLATION (DETAILED vs RAW vs ZERO WORDS)
    # =========================================================================
    ablation_rows: list[dict[str, Any]] = []
    if not args.skip_ablation:
        for base in ABLATION_BASE_TASKS:
            print(f"\n==================== [PART B ABLATION] {base['short_title']} ====================", flush=True)
            full_f, _dur = _read_video_resampled(REPO_ROOT / base["raw_video"], target_fps=10.0, width=320, height=240)
            n_pref = max(4, min(int(round(base["prefix_sec"] * 10.0)), len(full_f) - 5))
            pref_a, _sp = _load_prefix_actions(REPO_ROOT / base["raw_actions"], n_pref)

            # Tier 1: H8 Detailed baseline (reused from disk, $0)
            h8_spec = HighFidelitySceneSpec.model_validate_json((REPO_ROOT / base["h8_spec"]).read_text(encoding="utf-8"))
            h8_sum_p = (REPO_ROOT / base["h8_spec"]).parent / "h6_hf_prefix_summary.json"
            h8_sum = json.loads(h8_sum_p.read_text(encoding="utf-8")) if h8_sum_p.is_file() else {}
            ev_det = _eval_one_spec(
                spec=h8_spec,
                full_frames=full_f,
                prefix_actions=pref_a,
                n_prefix=n_pref,
                expected_robot=base["expected_robot"],
                expected_skill=base["expected_skill"],
                h9_summary=h8_sum,
            )

            # Tier 2: H9 Raw Minimal (3-6 words, ZERO developer hints!)
            print(f"--- Tier 2 (raw_minimal): \"{base['raw_minimal_prompt']}\" ---", flush=True)
            wdir_raw = run_root / "ablation" / f"{base['base_slug']}_raw_minimal"
            sp_raw, sum_raw, _, _, _ = _run_or_load_h9(
                sample_id=base["sample_id"],
                raw_video=REPO_ROOT / base["raw_video"],
                raw_actions=REPO_ROOT / base["raw_actions"],
                prefix_sec=base["prefix_sec"],
                intent_text=base["raw_minimal_prompt"],
                prompt_granularity="raw_minimal",
                work_dir=wdir_raw,
                model=args.model,
                rounds=args.rounds,
                cache=cache,
                force=args.force,
            )
            total_cost += float(sum_raw.get("total_cost_usd", 0.0))
            ev_raw = _eval_one_spec(
                spec=sp_raw,
                full_frames=full_f,
                prefix_actions=pref_a,
                n_prefix=n_pref,
                expected_robot=base["expected_robot"],
                expected_skill=base["expected_skill"],
                h9_summary=sum_raw,
            )
            print(
                f"[H9_ABL_RAW] {base['base_slug']} | inf={ev_raw['inferred_robot']}/{ev_raw['inferred_skill']} "
                f"| task={ev_raw['task_success']} rl={ev_raw['rl_readiness']['ready_for_rl']} "
                f"| Fut_SSIM={ev_raw['future_metrics']['mean_ssim']:.3f} CC={ev_raw['future_metrics']['quadrant_color_corr']:.3f} MotErr={ev_raw['future_metrics']['motion_centroid_err_norm']:.3f}",
                flush=True,
            )

            # Tier 3: H9 Ultra-Coarse / Zero-Language (0 words, pure visual-prefix autonomous prediction!)
            print(f"--- Tier 3 (ultra_coarse / ZERO-LANGUAGE): \"\" ---", flush=True)
            wdir_zero = run_root / "ablation" / f"{base['base_slug']}_ultra_coarse"
            sp_zero, sum_zero, _, _, _ = _run_or_load_h9(
                sample_id=base["sample_id"],
                raw_video=REPO_ROOT / base["raw_video"],
                raw_actions=REPO_ROOT / base["raw_actions"],
                prefix_sec=base["prefix_sec"],
                intent_text=base["ultra_coarse_prompt"],
                prompt_granularity="ultra_coarse_zero_language",
                work_dir=wdir_zero,
                model=args.model,
                rounds=args.rounds,
                cache=cache,
                force=args.force,
            )
            total_cost += float(sum_zero.get("total_cost_usd", 0.0))
            ev_zero = _eval_one_spec(
                spec=sp_zero,
                full_frames=full_f,
                prefix_actions=pref_a,
                n_prefix=n_pref,
                expected_robot=base["expected_robot"],
                expected_skill=base["expected_skill"],
                h9_summary=sum_zero,
            )
            print(
                f"[H9_ABL_ZERO] {base['base_slug']} | inf={ev_zero['inferred_robot']}/{ev_zero['inferred_skill']} "
                f"| task={ev_zero['task_success']} rl={ev_zero['rl_readiness']['ready_for_rl']} "
                f"| Fut_SSIM={ev_zero['future_metrics']['mean_ssim']:.3f} CC={ev_zero['future_metrics']['quadrant_color_corr']:.3f} MotErr={ev_zero['future_metrics']['motion_centroid_err_norm']:.3f}",
                flush=True,
            )

            # Render GIF of Tier 3 (ZERO-LANGUAGE autonomous future!)
            sbs_z = _compose_side_by_side_frames(
                title=f"[ZERO-LANGUAGE TEST] {base['short_title']}",
                cue_banner=f"PROMPT: [EMPTY — 0 WORDS, 0 HINTS] | Auto-Predicted: {ev_zero['inferred_robot']} / {ev_zero['inferred_skill']} ({ev_zero['inferred_target']} -> {ev_zero['inferred_destination']})",
                real_frames=ev_zero["_real_frames"],
                sim_frames=ev_zero["_sim_frames"],
                phase_labels=ev_zero["_phase_labels"],
                n_prefix=n_pref,
                fps=10.0,
                task_success=ev_zero["task_success"],
                rl_ready=ev_zero["rl_readiness"]["ready_for_rl"],
                inferred_tag=f"0-WORD -> {ev_zero['inferred_skill']}",
            )
            gif_z = args.out_dir / base["zero_gif_name"]
            _save_gif(sbs_z, gif_z, fps=10.0)
            ev_zero["gif_path"] = str(gif_z)

            ablation_rows.append(
                {
                    "sample_id": base["sample_id"],
                    "base_slug": base["base_slug"],
                    "short_title": base["short_title"],
                    "raw_minimal_prompt": base["raw_minimal_prompt"],
                    "expected_robot": base["expected_robot"],
                    "expected_skill": base["expected_skill"],
                    "tiers": {
                        "detailed": ev_det,
                        "raw_minimal": ev_raw,
                        "ultra_coarse": ev_zero,
                    },
                }
            )

        if ablation_rows:
            dash_a = args.out_dir / "h9_prompt_granularity_ablation_dashboard.png"
            _build_ablation_dashboard(ablation_rows, dash_a)
            print(f"\nSaved Ablation Dashboard -> {dash_a}", flush=True)

    # Save complete structured JSON summary (strip raw frame arrays)
    def _strip(obj: Any) -> Any:
        if isinstance(obj, dict):
            return {k: _strip(v) for k, v in obj.items() if not k.startswith("_")}
        if isinstance(obj, list):
            return [_strip(x) for x in obj]
        return obj

    final_summary = {
        "model": args.model,
        "new_api_cost_usd": round(total_cost, 6),
        "unseen_generalization": _strip(unseen_records),
        "prompt_granularity_ablation": _strip(ablation_rows),
    }
    sum_p = run_root / "h9_summary.json"
    sum_p.write_text(json.dumps(final_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved H9 Summary -> {sum_p} (new API cost=${total_cost:.4f})", flush=True)


if __name__ == "__main__":
    main()
