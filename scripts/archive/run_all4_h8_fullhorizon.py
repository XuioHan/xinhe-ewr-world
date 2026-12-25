"""Run H8_HF Full-Horizon Autonomous Purposeful World Generation & Evaluation across 4 curated real videos.

Key upgrades over H7_HF:
1. Full-horizon real videos (2.2s to 11.0s; autonomous future up to 9.5s — NO 1.0s truncation!).
2. Curated purposeful tasks across 3 robots & 3 manipulation skills (swapping out weak random RoboNet bin babbling):
   - V1: droid_real_0000 (11.0s = 1.5s prefix + 9.5s autonomous future) — Franka: pick marker -> drop inside hollow silver pot
   - V2: oxe_fractal20220817_data_0001 (6.5s = 1.2s prefix + 5.3s autonomous future) — Google Robot: close open middle drawer
   - V3: oxe_bridge_0002 (4.0s = 0.8s prefix + 3.2s autonomous future) — WidowX: pick yellow cheese -> place on purple cloth
   - V4: oxe_fractal20220817_data_0003 (2.2s = 0.5s prefix + 1.7s autonomous future) — Google Robot: push red Coke can near water bottle
3. Anti-distortion geometry (table_yaw_deg, wood_grain/matte/stovetop textures, arm_mount_side, 16-segment HollowContainerSpec).
4. Closed-loop autonomous physical execution (ZERO future video frames & ZERO future GT actions) + RL training-readiness verification.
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

TASKS_H8: list[dict[str, Any]] = [
    {
        "sample_id": "droid_real_0000",
        "slug": "v1_droid_marker_pot",
        "raw_video": "data_raw/droid/droid_real_0000/exterior_1.mp4",
        "raw_actions": "data_raw/droid/droid_real_0000/actions.json",
        "title": "V1: DROID / Franka — Put Marker Inside Silver Pot (11.0s: 1.5s prefix -> 9.5s autonomous future)",
        "short_title": "V1 DROID Franka: Marker -> Hollow Pot (9.5s Future)",
        "prefix_sec": 1.5,
        "future_sec": 9.5,
        "robot_style": "franka",
        "arm_mount_side": "back_right",
        "scene_style": "open_tabletop",
        "surface_style": "wood_grain",
        "skill_type": "pick_and_place",
        "intent": (
            "Pick up the white-and-black marker resting on the diagonal brown wooden desk, "
            "lift it cleanly above the open hollow silver metallic pot on the right, "
            "drop the marker inside the pot, and retract the Franka gripper upward."
        ),
        "gif_name": "h8_v1_droid_marker_pot_11s.gif",
    },
    {
        "sample_id": "oxe_fractal20220817_data_0001",
        "slug": "v2_fractal_close_drawer",
        "raw_video": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0001/video.mp4",
        "raw_actions": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0001/actions.json",
        "title": "V2: OXE Fractal / Google Robot — Close Open Middle Drawer (6.5s: 1.2s prefix -> 5.3s autonomous future)",
        "short_title": "V2 OXE Fractal Google Robot: Close Drawer (5.3s Future)",
        "prefix_sec": 1.2,
        "future_sec": 5.3,
        "robot_style": "google_robot",
        "arm_mount_side": "right_front",
        "scene_style": "drawer_cabinet",
        "surface_style": "matte",
        "skill_type": "close_drawer",
        "intent": (
            "Enter from the right-front with the white-gray Google Robot arm, align against the front panel "
            "of the pulled-open middle drawer of the 3-tier beige cabinet (with white bowl, clear water bottle, "
            "and red soda can on top), push the sliding middle drawer completely shut flush with the cabinet, and retract."
        ),
        "gif_name": "h8_v2_fractal_close_drawer_6_5s.gif",
    },
    {
        "sample_id": "oxe_bridge_0002",
        "slug": "v3_bridge_cheese_cloth",
        "raw_video": "data_raw/oxe/bridge/oxe_bridge_0002/video.mp4",
        "raw_actions": "data_raw/oxe/bridge/oxe_bridge_0002/actions.json",
        "title": "V3: OXE Bridge / WidowX — Pick Cheese Block onto Purple Cloth (4.0s: 0.8s prefix -> 3.2s autonomous future)",
        "short_title": "V3 OXE Bridge WidowX: Cheese -> Cloth (3.2s Future)",
        "prefix_sec": 0.8,
        "future_sec": 3.2,
        "robot_style": "widowx",
        "arm_mount_side": "top_center",
        "scene_style": "open_tabletop",
        "surface_style": "wood_grain",
        "skill_type": "pick_and_place",
        "intent": (
            "Grasp the bright yellow-orange cheese block resting beside the open hollow silver metal bowl "
            "on the left side of the warm butcher-block wooden table, lift it cleanly upward, carry it rightward "
            "onto the dark purple folded cloth on the right, release the cheese squarely onto the purple cloth, and retract."
        ),
        "gif_name": "h8_v3_bridge_cheese_cloth_4s.gif",
    },
    {
        "sample_id": "oxe_fractal20220817_data_0003",
        "slug": "v4_fractal_push_can",
        "raw_video": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0003/video.mp4",
        "raw_actions": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0003/actions.json",
        "title": "V4: OXE Fractal / Google Robot — Push Red Coke Can Near Water Bottle (2.2s: 0.5s prefix -> 1.7s autonomous future)",
        "short_title": "V4 OXE Fractal Google Robot: Push Can -> Bottle (1.7s Future)",
        "prefix_sec": 0.5,
        "future_sec": 1.7,
        "robot_style": "google_robot",
        "arm_mount_side": "right_front",
        "scene_style": "open_tabletop",
        "surface_style": "matte",
        "skill_type": "push_object",
        "intent": (
            "Enter from the right-front over the dark gray tabletop with the white-gray Google Robot arm, "
            "push the bright red soda can from front-right diagonally back-left across the table until it rests "
            "right next to the upright clear water bottle at back-center (with the brown snack bag on the left), and retract."
        ),
        "gif_name": "h8_v4_fractal_push_can_2_2s.gif",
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


def _load_mono(size: int = 12) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ("C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/cour.ttf"):
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                pass
    return _load_font(size)


def _read_video_resampled(video_path: Path, target_fps: float = 10.0, width: int = 320, height: int = 240) -> tuple[np.ndarray, float]:
    """Decode full raw video and resample uniformly to target_fps for exact wall-clock sync."""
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
    real_frames: np.ndarray,
    sim_frames: list[np.ndarray],
    phase_labels: list[str],
    n_prefix: int,
    fps: float,
    task_success: bool,
    rl_ready: bool,
    width: int = 320,
    height: int = 240,
) -> list[np.ndarray]:
    font_hdr = _load_font(13, bold=True)
    font_sub = _load_mono(11)
    n_tot = min(len(real_frames), len(sim_frames))
    pad = 8
    hdr_h = 46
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

        # Header banner
        draw.text((pad, 6), title[:88], fill=(242, 246, 252), font=font_hdr)
        if not is_future:
            bar_col = (180, 128, 30)
            bar_txt = f"PREFIX INPUT (t={t_sec:.1f}s / {n_prefix/fps:.1f}s) | Observed by H8_HF"
        else:
            bar_col = (24, 138, 118) if task_success else (170, 74, 52)
            bar_txt = f"AUTONOMOUS FUTURE (t={t_sec:.1f}s, NO future video/actions) | Phase: {ph}"
        draw.rectangle([pad, 25, W - pad, 42], fill=bar_col)
        draw.text((pad + 6, 27), bar_txt, fill=(250, 252, 255), font=font_sub)

        # Left: Real full video
        r_im = Image.fromarray(np.asarray(real_frames[i], dtype=np.uint8)).resize((width, height), Image.Resampling.BILINEAR)
        canvas.paste(r_im, (pad, hdr_h))
        draw.rectangle([pad + 4, hdr_h + 4, pad + 180, hdr_h + 21], fill=(12, 15, 22))
        draw.text((pad + 8, hdr_h + 6), "REAL VIDEO (GT suffix)" if is_future else "REAL VIDEO (prefix)", fill=(250, 208, 92), font=font_sub)

        # Right: H8_HF autonomous physics world
        rx = pad * 2 + width
        s_im = Image.fromarray(np.asarray(sim_frames[i], dtype=np.uint8)).resize((width, height), Image.Resampling.BILINEAR)
        canvas.paste(s_im, (rx, hdr_h))
        draw.rectangle([rx + 4, hdr_h + 4, rx + 240, hdr_h + 21], fill=(12, 15, 22))
        draw.text((rx + 8, hdr_h + 6), f"H8_HF PHYSICS | {ph[:18]}", fill=(98, 228, 178), font=font_sub)

        # Footer progress bar & status badges
        fy = hdr_h + height + 6
        prog_w = int((W - pad * 2) * ((i + 1) / max(1, n_tot)))
        cut_x = pad + int((W - pad * 2) * (n_prefix / max(1, n_tot)))
        draw.rectangle([pad, fy, W - pad, fy + 6], fill=(38, 44, 56))
        draw.rectangle([pad, fy, pad + prog_w, fy + 6], fill=(70, 212, 168) if is_future else (238, 180, 62))
        draw.line([(cut_x, fy - 2), (cut_x, fy + 8)], fill=(255, 90, 90), width=2)
        status_str = (
            f"t={t_sec:4.1f}s / {(n_tot-1)/fps:4.1f}s  |  "
            f"Autonomous Task: {'SUCCESS' if task_success else 'FAILED'}  |  "
            f"RL Training-Ready: {'PASS' if rl_ready else 'FAIL'}"
        )
        draw.text((pad, fy + 9), status_str, fill=(215, 224, 236), font=font_sub)
        out_frames.append(np.asarray(canvas, dtype=np.uint8))
    return out_frames


def _save_gif(frames: list[np.ndarray], out_path: Path, fps: float = 10.0) -> None:
    # Subsample long 11s clips gently to <= 65 frames so GIF stays snappy & crisp (<4 MB)
    stride = 2 if len(frames) > 70 else 1
    picked = frames[::stride]
    if len(frames) > 1 and picked[-1] is not frames[-1]:
        picked.append(frames[-1])
    dur_ms = int(round(1000.0 * stride / max(fps, 1.0)))
    pil_frames = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.FASTOCTREE) for f in picked]
    # Pause cleanly on final frame for 1.2s so viewer sees task completion
    durations = [dur_ms] * (len(pil_frames) - 1) + [1200]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )


def _build_dashboard(records: list[dict[str, Any]], out_path: Path) -> None:
    """5-column full-horizon progression dashboard: Prefix -> 25% -> 50% -> 75% -> 100% Autonomous Future."""
    tw, th = 216, 162
    pad = 8
    cols = 5
    row_hdr = 28
    top_hdr = 44
    block_h = row_hdr + th * 2 + pad * 3
    W = pad * (cols + 1) + tw * cols
    H = top_hdr + len(records) * block_h + pad

    font_big = _load_font(16, bold=True)
    font_hdr = _load_font(13, bold=True)
    font_sm = _load_mono(10)

    canvas = Image.new("RGB", (W, H), (14, 18, 25))
    draw = ImageDraw.Draw(canvas)
    n_succ = sum(1 for r in records if r["task_success"])
    n_rl = sum(1 for r in records if r["rl_readiness"]["ready_for_rl"])
    mean_ssim = float(np.mean([r["future_metrics"]["mean_ssim"] for r in records]))
    mean_cc = float(np.mean([r["future_metrics"]["quadrant_color_corr"] for r in records]))
    draw.text(
        (pad, 11),
        f"H8_HF Autonomous Physics Worlds (4 Real Videos, up to 9.5s Future) | "
        f"Task: {n_succ}/{len(records)} | RL-Ready: {n_rl}/{len(records)} | "
        f"Future SSIM={mean_ssim:.3f} | ColorCorr={mean_cc:.3f}",
        fill=(242, 247, 254),
        font=_load_font(15, bold=True),
    )

    for bi, rec in enumerate(records):
        y0 = top_hdr + bi * block_h
        draw.rectangle([pad, y0, W - pad, y0 + row_hdr - 3], fill=(26, 33, 46))
        fm = rec["future_metrics"]
        comp = rec["complexity"]
        disp_txt = (
            f"drawer_disp={rec['drawer_displacement_m']:.2f}m"
            if rec["skill_type"] == "close_drawer"
            else f"obj_disp={rec['target_displacement_m']:.2f}m, err={rec['final_target_to_goal_xy_m']:.2f}m"
        )
        line = (
            f"{rec['short_title']}  |  "
            f"Task={'PASS' if rec['task_success'] else 'FAIL'}  RL={'PASS' if rec['rl_readiness']['ready_for_rl'] else 'FAIL'}  |  "
            f"{disp_txt}  |  Future SSIM={fm['mean_ssim']:.3f}  ColorCorr={fm['quadrant_color_corr']:.3f}  Geoms={comp['total_scene_geoms']}"
        )
        draw.text((pad + 6, y0 + 5), line, fill=(135, 232, 185) if rec["task_success"] else (255, 160, 140), font=font_hdr)

        real_f = rec["_real_frames"]
        sim_f = rec["_sim_frames"]
        phases = rec["_phase_labels"]
        n_pref = int(rec["n_prefix"])
        n_tot = min(len(real_f), len(sim_f))
        n_fut = max(1, n_tot - n_pref)
        col_specs = [
            (0, f"PREFIX t=0.0s"),
            (min(n_tot - 1, n_pref + int(round(0.25 * n_fut))), f"FUTURE 25%"),
            (min(n_tot - 1, n_pref + int(round(0.50 * n_fut))), f"FUTURE 50%"),
            (min(n_tot - 1, n_pref + int(round(0.75 * n_fut))), f"FUTURE 75%"),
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
            draw.text((x + 5, y_sim + 3), f"H8_HF | {ph[:18]}", fill=(96, 228, 172), font=font_sm)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--model", type=str, default="gpt-6.3-astra")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--only", type=str, default="", help="Optional substring filter on sample_id or slug")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(r"C:\Users\27367\.gemini\antigravity\brain\148716ee-b17b-4a71-b07d-f79c4cf43684"),
    )
    args = parser.parse_args()

    load_dotenv_defaults(REPO_ROOT / ".env")
    cache = ResponseCache(REPO_ROOT / "response_cache" / "real_api")

    run_root = REPO_ROOT / "harness_runs" / "h8_fullhorizon_all4"
    run_root.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    combined_mp4_frames: list[np.ndarray] = []
    total_api_cost = 0.0

    for task in TASKS_H8:
        if args.only and args.only not in task["sample_id"] and args.only not in task["slug"]:
            continue
        print(f"\n==================== {task['short_title']} ====================", flush=True)
        work_dir = run_root / task["slug"]
        work_dir.mkdir(parents=True, exist_ok=True)

        full_frames, total_dur = _read_video_resampled(REPO_ROOT / task["raw_video"], target_fps=10.0, width=320, height=240)
        n_prefix = max(4, int(round(task["prefix_sec"] * 10.0)))
        n_prefix = min(n_prefix, len(full_frames) - 5)
        future_sec_actual = (len(full_frames) - n_prefix) / 10.0

        # STRICT ZERO-LEAKAGE BARRIER: slice prefix ONLY before calling H8_HF!
        real_prefix_192 = np.stack(
            [np.asarray(Image.fromarray(f).resize((192, 144), Image.Resampling.BILINEAR), dtype=np.uint8) for f in full_frames[:n_prefix]],
            axis=0,
        )
        prefix_actions, action_space = _load_prefix_actions(REPO_ROOT / task["raw_actions"], n_prefix)

        best_spec_path = work_dir / "best_spec.json"
        if best_spec_path.is_file() and not args.force:
            print(f"[H8_HF] Reusing frozen spec: {best_spec_path}", flush=True)
            spec = HighFidelitySceneSpec.model_validate_json(best_spec_path.read_text(encoding="utf-8"))
            summary_path = work_dir / "h6_hf_prefix_summary.json"
            h8_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {"best_round": 0, "total_cost_usd": 0.0}
        else:
            adapter = OpenAICompatibleAdapter(
                model=args.model,
                max_cost_usd=0.80,
                cache=cache,
                timeout=240.0,
            )
            h8_summary = run_h6_hf_prefix_loop(
                sample_id=task["sample_id"],
                prefix_video_path=None,
                action_condition_path=None,
                intent_text=task["intent"],
                adapter=adapter,
                work_dir=work_dir,
                prefix_frames_count=n_prefix,
                max_rounds=args.rounds,
                max_cost_usd=0.80,
                verbose=True,
                scene_style_hint=task["scene_style"],
                robot_style_hint=task["robot_style"],
                arm_mount_hint=task["arm_mount_side"],
                surface_style_hint=task["surface_style"],
                skill_hint=task["skill_type"],
                future_duration_sec=future_sec_actual,
                prefix_fps=10.0,
                real_prefix_frames=real_prefix_192,
                prefix_actions_override=prefix_actions,
                action_space_override=action_space,
                enforce_task_solvability=True,
            )
            spec = HighFidelitySceneSpec.model_validate_json(best_spec_path.read_text(encoding="utf-8"))
        total_api_cost += float(h8_summary.get("total_cost_usd", 0.0))

        # --- FROZEN POST-HOC FULL-HORIZON EVALUATION (ZERO future GT actions used!) ---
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

        # Evaluate prefix & held-out FULL FUTURE against real full video!
        real_pref_eval = full_frames[:n_prefix]
        real_fut_eval = full_frames[n_prefix:]
        sim_frames_all = auto_out["frames"]
        sim_pref_eval = sim_frames_all[:n_prefix]
        sim_fut_eval = sim_frames_all[n_prefix:]

        pref_m = evaluate_video_pair(real_pref_eval, sim_pref_eval)
        fut_m = evaluate_video_pair(real_fut_eval, sim_fut_eval)

        print(
            f"[H8_EVAL] {task['slug']} | dur={total_dur:.1f}s (fut={future_sec_actual:.1f}s) | "
            f"task_success={auto_out['task_success']} | rl_ready={rl_ready['ready_for_rl']} | "
            f"obj_disp={auto_out['target_displacement_m']:.3f}m | drw_disp={auto_out['drawer_displacement_m']:.3f}m | "
            f"Fut_SSIM={fut_m.mean_ssim:.3f} | Fut_ColorCorr={fut_m.quadrant_color_corr:.3f} | "
            f"Fut_MotErr={fut_m.motion_centroid_err_norm:.3f} | replay={auto_out['replay_max_diff']:.2e} | "
            f"geoms={auto_out['complexity']['total_scene_geoms']}",
            flush=True,
        )

        sbs_frames = _compose_side_by_side_frames(
            title=task["title"],
            real_frames=full_frames,
            sim_frames=sim_frames_all,
            phase_labels=auto_out["phase_labels"],
            n_prefix=n_prefix,
            fps=10.0,
            task_success=bool(auto_out["task_success"]),
            rl_ready=bool(rl_ready["ready_for_rl"]),
        )
        gif_out = args.out_dir / task["gif_name"]
        _save_gif(sbs_frames, gif_out, fps=10.0)
        print(f"  Saved GIF -> {gif_out}", flush=True)
        combined_mp4_frames.extend(sbs_frames)
        # Hold final frame 0.8s between clips in combined MP4
        combined_mp4_frames.extend([sbs_frames[-1]] * 8)

        rec = {
            "sample_id": task["sample_id"],
            "slug": task["slug"],
            "short_title": task["short_title"],
            "skill_type": task["skill_type"],
            "robot_style": spec.robot.robot_style,
            "arm_mount_side": spec.robot.arm_mount_side,
            "surface_style": spec.enclosure.surface_style,
            "table_yaw_deg": spec.enclosure.table_yaw_deg,
            "num_containers": len(spec.containers),
            "total_duration_sec": round(total_dur, 2),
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
            "best_round": h8_summary.get("best_round", 0),
            "cost_usd": h8_summary.get("total_cost_usd", 0.0),
            "gif_path": str(gif_out),
            "best_spec_path": str(best_spec_path),
            "_real_frames": full_frames,
            "_sim_frames": sim_frames_all,
            "_phase_labels": auto_out["phase_labels"],
        }
        (work_dir / "h8_eval_report.json").write_text(
            json.dumps({k: v for k, v in rec.items() if not k.startswith("_")}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        records.append(rec)

    if records:
        dash_path = args.out_dir / "h8_all4_fullhorizon_dashboard.png"
        _build_dashboard(records, dash_path)
        print(f"\nSaved Dashboard -> {dash_path}", flush=True)

        mp4_path = args.out_dir / "h8_all4_fullhorizon_demo.mp4"
        mp4_path.unlink(missing_ok=True)
        h_vid, w_vid = combined_mp4_frames[0].shape[:2]
        mw = w_vid if w_vid % 2 == 0 else w_vid + 1
        mh = h_vid if h_vid % 2 == 0 else h_vid + 1
        with mp4_writer(mp4_path, mw, mh, 10.0) as stream:
            for fr in combined_mp4_frames:
                if fr.shape[1] != mw or fr.shape[0] != mh:
                    buf = np.zeros((mh, mw, 3), dtype=np.uint8)
                    buf[: fr.shape[0], : fr.shape[1]] = fr
                    stream.write(buf.tobytes())
                else:
                    stream.write(fr.tobytes())
        print(f"Saved Combined MP4 -> {mp4_path}", flush=True)

        summary_json = {
            "model": args.model,
            "total_cost_usd": round(total_api_cost, 6),
            "task_success_count": sum(1 for r in records if r["task_success"]),
            "rl_ready_count": sum(1 for r in records if r["rl_readiness"]["ready_for_rl"]),
            "total_videos": len(records),
            "mean_future_ssim": round(float(np.mean([r["future_metrics"]["mean_ssim"] for r in records])), 4),
            "mean_future_color_corr": round(float(np.mean([r["future_metrics"]["quadrant_color_corr"] for r in records])), 4),
            "mean_future_motion_err": round(float(np.mean([r["future_metrics"]["motion_centroid_err_norm"] for r in records])), 4),
            "videos": [{k: v for k, v in r.items() if not k.startswith("_")} for r in records],
        }
        (run_root / "h8_all4_summary.json").write_text(json.dumps(summary_json, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved Summary -> {run_root / 'h8_all4_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
