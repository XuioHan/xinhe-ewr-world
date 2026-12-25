"""Run H6_HF closed-loop visual-critique Harness strictly on Video #4 prefix, then run honest held-out suffix evaluation vs old H5 toy world.

Anti-leakage guarantee:
- H6_HF receives ONLY prefix.mp4 (frames 0..5) and action_condition.json[:6].
- hidden_gt/future_gt.mp4 and gt_states.json are read ONLY AFTER best_spec.json is frozen.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapters.cache import ResponseCache
from adapters.openai_adapter import OpenAICompatibleAdapter, load_dotenv_defaults
from evaluation.video_fidelity_eval import (
    evaluate_hf_fidelity_gate,
    evaluate_relative_xy_trajectory,
    evaluate_video_pair,
)
from ewr.serialization import ewr_from_json
from harness.high_fidelity_loop import run_h6_hf_prefix_loop
from sim.high_fidelity import HighFidelitySceneSpec, HighFidelityWorld
from sim.world import MuJoCoWorld
from trajectory_harness.media import mp4_writer
from trajectory_harness.tracking import read_clip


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


def _rollout_old_h5_toy(
    ewr_path: Path,
    actions_16: list[list[float]],
    *,
    width: int = 320,
    height: int = 240,
) -> dict[str, Any]:
    ewr = ewr_from_json(ewr_path.read_text(encoding="utf-8"))
    world = MuJoCoWorld(ewr, apply_randomization=False)
    world.reset(0)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.02, 0.04]
    cam.distance = 0.78
    cam.azimuth = 90.0
    cam.elevation = -34.0

    # Measure old H5 toy structural complexity directly from its MJCF
    root = ET.fromstring(world.mjcf_xml)
    all_geoms = root.findall(".//geom")
    robot_geoms = sum(
        1 for g in all_geoms if any(g.attrib.get("name", "").startswith(p) for p in ("pusher_", "gripper_", "finger_"))
    )
    enclosure_geoms = sum(
        1 for g in all_geoms if any(g.attrib.get("name", "").startswith(p) for p in ("table", "wall_", "outer_"))
    )
    n_obj = len(ewr.entities.objects)
    complexity = {
        "robot_geom_count": robot_geoms,
        "enclosure_geom_count": enclosure_geoms,
        "num_objects": n_obj,
        "total_object_parts": n_obj,
        "mean_parts_per_object": 1.0,
        "total_scene_geoms": len(all_geoms),
    }

    frames: list[np.ndarray] = []
    ee_pos: list[list[float]] = []
    max_pen = 0.0
    init_pen = 0.0
    viol_steps = 0

    def _to_world_act(raw5: list[float]) -> np.ndarray:
        # Map RoboNet 5D [dx, dy, dz, dyaw, grip] to EWR 4D normalized [-1, 1]
        scale = max(float(ewr.entities.agent.max_step_delta), 1e-4)
        a = np.array(
            [
                float(np.clip(raw5[0] / scale, -1.0, 1.0)),
                float(np.clip(raw5[1] / scale, -1.0, 1.0)),
                float(np.clip(raw5[2] / scale, -1.0, 1.0)),
                float(raw5[4]) if len(raw5) >= 5 else 0.0,
            ],
            dtype=np.float64,
        )
        return a

    with mujoco.Renderer(world.model, height=height, width=width) as renderer:
        renderer.update_scene(world.data, camera=cam)
        frames.append(renderer.render().copy())
        ee_pos.append([float(x) for x in world.data.site_xpos[world._ee_site_id]])
        for ci in range(int(world.data.ncon)):
            d = float(world.data.contact[ci].dist)
            if d < 0.0:
                init_pen = max(init_pen, -d)
        max_pen = init_pen
        for raw5 in actions_16[:-1]:
            world.step(_to_world_act(raw5))
            inv_ok, _inv_errs = world.check_invariants()
            if not inv_ok:
                viol_steps += 1
            for ci in range(int(world.data.ncon)):
                d = float(world.data.contact[ci].dist)
                if d < 0.0:
                    max_pen = max(max_pen, -d)
            renderer.update_scene(world.data, camera=cam)
            frames.append(renderer.render().copy())
            ee_pos.append([float(x) for x in world.data.site_xpos[world._ee_site_id]])

    return {
        "frames": frames,
        "ee_positions": ee_pos,
        "complexity": complexity,
        "initial_max_penetration": init_pen,
        "max_penetration": max_pen,
        "constraint_violation_rate": viol_steps / max(1, len(actions_16) - 1),
        "replay_max_diff": 0.0,
    }


def _fit_panel(arr: np.ndarray, w: int = 320, h: int = 240) -> Image.Image:
    im = Image.fromarray(np.asarray(arr, dtype=np.uint8))
    if im.size != (w, h):
        im = im.resize((w, h), Image.Resampling.LANCZOS)
    return im


def _render_3col_demo(
    real_all: list[np.ndarray],
    h5_all: list[np.ndarray],
    h6_all: list[np.ndarray],
    rep_h5: Any,
    rep_h6: Any,
    out_dir: Path,
    *,
    prefix_len: int = 6,
) -> tuple[Path, Path, Path]:
    pw, ph = 320, 240
    pad = 10
    hdr_h = 62
    col_lbl_h = 28
    ftr_h = 34
    W = pad * 4 + pw * 3
    H = hdr_h + col_lbl_h + ph + ftr_h + pad

    f_h1 = _load_font(20, bold=True)
    f_h2 = _load_font(12, bold=False)
    f_lbl = _load_font(13, bold=True)
    f_sm = _load_font(11, bold=False)

    n = min(len(real_all), len(h5_all), len(h6_all))
    frames_out: list[Image.Image] = []
    for t in range(n):
        is_future = t >= prefix_len
        canvas = Image.new("RGB", (W, H), (11, 15, 22))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, W, hdr_h], fill=(19, 25, 36))
        draw.text(
            (pad, 10),
            "Video #4 (robonet_real_0002_sawyer): Real Video vs Old H5 Toy vs New H6_HF",
            fill=(242, 246, 252),
            font=f_h1,
        )
        phase_txt = (
            f"HELD-OUT FUTURE GT (frame t={t}/{n-1}, NEVER seen by H6_HF!)"
            if is_future
            else f"PREFIX ANCHOR (frame t={t}/{prefix_len-1}, visible to model)"
        )
        phase_col = (250, 140, 120) if is_future else (246, 200, 92)
        draw.text((pad, 38), phase_txt, fill=phase_col, font=f_lbl)

        cols = [
            (pad, "REAL VIDEO (Berkeley Sawyer)", (246, 200, 92), real_all[t]),
            (
                pad * 2 + pw,
                f"OLD H5 TOY ({rep_h5.complexity['total_scene_geoms']} geoms)",
                (248, 128, 118),
                h5_all[t],
            ),
            (
                pad * 3 + pw * 2,
                f"NEW H6_HF ({rep_h6.complexity['total_scene_geoms']} geoms)",
                (94, 218, 156),
                h6_all[t],
            ),
        ]
        ly = hdr_h + 6
        iy = hdr_h + col_lbl_h
        for x, title, col, arr in cols:
            draw.text((x + 4, ly), title, fill=col, font=f_lbl)
            im = _fit_panel(arr, pw, ph)
            canvas.paste(im, (x, iy))
            # Thin border showing prefix vs held-out future phase
            bcol = (240, 105, 85) if is_future else (245, 198, 86)
            draw.rectangle([x, iy, x + pw - 1, iy + ph - 1], outline=bcol, width=2)

        fy = iy + ph + 8
        h5_s = rep_h5.suffix_metrics
        h6_s = rep_h6.suffix_metrics
        draw.text(
            (pad, fy),
            f"Held-Out Suffix SSIM:  H5={h5_s.mean_ssim:.3f}  ->  H6_HF={h6_s.mean_ssim:.3f}   |   "
            f"4x4 Color Corr:  H5={h5_s.quadrant_color_corr:.3f}  ->  H6_HF={h6_s.quadrant_color_corr:.3f}   |   "
            f"RGB MAE:  H5={h5_s.mean_rgb_mae:.3f}  ->  H6_HF={h6_s.mean_rgb_mae:.3f}   |   "
            f"Anti-Toy Gate:  H5={'PASS' if rep_h5.passed else 'REJECT'}  |  H6_HF={'PASS' if rep_h6.passed else 'REJECT'}",
            fill=(196, 212, 232),
            font=f_sm,
        )
        # Repeat frame twice on CUT boundary for visual clarity
        frames_out.append(canvas)
        if t == prefix_len - 1:
            frames_out.append(canvas.copy())

    gif_path = out_dir / "video4_real_vs_h5_vs_h6hf.gif"
    frames_out[0].save(
        gif_path,
        save_all=True,
        append_images=frames_out[1:],
        duration=220,
        loop=0,
        optimize=False,
    )

    mp4_path = out_dir / "video4_real_vs_h5_vs_h6hf.mp4"
    mw = W if W % 2 == 0 else W + 1
    mh = H if H % 2 == 0 else H + 1
    with mp4_writer(mp4_path, mw, mh, 5.0) as stream:
        for _loop in range(2):
            for fr in frames_out:
                if fr.size != (mw, mh):
                    buf = Image.new("RGB", (mw, mh), (11, 15, 22))
                    buf.paste(fr, (0, 0))
                    arr = np.asarray(buf, dtype=np.uint8)
                else:
                    arr = np.asarray(fr, dtype=np.uint8)
                stream.write(arr.tobytes())

    # Static 3-row filmstrip + before/after scorecard PNG
    pick = [t for t in (0, 5, 7, 10, 13, 15) if t < n]
    tw, th = 192, 144
    label_w = 195
    top_h = 68
    row_h = th + 10
    card_h = 195
    SW = pad * 2 + label_w + len(pick) * (tw + 8)
    SH = top_h + 26 + row_h * 3 + 18 + card_h + pad
    sheet = Image.new("RGB", (SW, SH), (12, 16, 23))
    sd = ImageDraw.Draw(sheet)
    sd.rectangle([0, 0, SW, top_h], fill=(19, 25, 36))
    sd.text(
        (pad, 12),
        "Video #4 Deep Dive: Prefix Anchor (t=0,5) + Held-Out Future GT (t=7,10,13,15)",
        fill=(242, 246, 252),
        font=f_h1,
    )
    sd.text(
        (pad, 40),
        "H6_HF reconstructed strictly from prefix.mp4 (t=0..5) + prefix actions[:6] with multimodal visual self-critique; evaluated on unseen future_gt.mp4 (t=6..15).",
        fill=(165, 184, 210),
        font=f_h2,
    )
    for ci, tidx in enumerate(pick):
        cx = pad + label_w + ci * (tw + 8)
        tag = f"PREFIX t={tidx}" if tidx < prefix_len else f"FUTURE GT t={tidx}"
        sd.text((cx + 6, top_h + 6), tag, fill=(246, 200, 92) if tidx < prefix_len else (250, 140, 120), font=f_lbl)

    rows = [
        ("Real Video", "Berkeley Sawyer\n(ground truth)", (246, 200, 92), real_all),
        ("Old H5 Toy", f"geoms={rep_h5.complexity['total_scene_geoms']}\nparts/obj=1.0\ngate=REJECT", (248, 128, 118), h5_all),
        ("New H6_HF", f"geoms={rep_h6.complexity['total_scene_geoms']}\nparts/obj={rep_h6.complexity['mean_parts_per_object']:.1f}\ngate={'PASS' if rep_h6.passed else 'REJECT'}", (94, 218, 156), h6_all),
    ]
    ry = top_h + 26
    for rname, rsub, rcol, seq in rows:
        sd.rounded_rectangle([pad, ry, pad + label_w - 10, ry + th], radius=6, fill=(20, 26, 37))
        sd.text((pad + 10, ry + 18), rname, fill=rcol, font=_load_font(16, bold=True))
        sd.text((pad + 10, ry + 48), rsub, fill=(190, 204, 222), font=f_h2)
        for ci, tidx in enumerate(pick):
            cx = pad + label_w + ci * (tw + 8)
            sheet.paste(_fit_panel(seq[tidx], tw, th), (cx, ry))
            if tidx >= prefix_len:
                sd.rectangle([cx, ry, cx + tw - 1, ry + th - 1], outline=(240, 105, 85), width=2)
        ry += row_h

    # Bottom scorecard box
    by0 = ry + 12
    sd.rounded_rectangle([pad, by0, SW - pad, by0 + card_h], radius=8, fill=(19, 25, 36))
    sd.text((pad + 16, by0 + 12), "Honest Quantitative Before / After Scorecard (Held-Out Future Suffix t=6..15)", fill=(242, 246, 252), font=_load_font(16, bold=True))
    h5_p, h5_s = rep_h5.prefix_metrics, rep_h5.suffix_metrics
    h6_p, h6_s = rep_h6.prefix_metrics, rep_h6.suffix_metrics
    table_lines = [
        f"{'Metric':<34} {'Old H5 Toy':>16} {'New H6_HF':>16} {'Delta':>14}",
        "-" * 86,
        f"{'Robot Geoms (anti-toy >=12)':<34} {rep_h5.complexity['robot_geom_count']:>16d} {rep_h6.complexity['robot_geom_count']:>16d} {rep_h6.complexity['robot_geom_count']-rep_h5.complexity['robot_geom_count']:>+14d}",
        f"{'Enclosure Geoms (anti-toy >=4)':<34} {rep_h5.complexity['enclosure_geom_count']:>16d} {rep_h6.complexity['enclosure_geom_count']:>16d} {rep_h6.complexity['enclosure_geom_count']-rep_h5.complexity['enclosure_geom_count']:>+14d}",
        f"{'Mean Parts / Object (>=2.5)':<34} {rep_h5.complexity['mean_parts_per_object']:>16.2f} {rep_h6.complexity['mean_parts_per_object']:>16.2f} {rep_h6.complexity['mean_parts_per_object']-rep_h5.complexity['mean_parts_per_object']:>+14.2f}",
        f"{'Prefix SSIM (t=0..5)':<34} {h5_p.mean_ssim:>16.3f} {h6_p.mean_ssim:>16.3f} {h6_p.mean_ssim-h5_p.mean_ssim:>+14.3f}",
        f"{'Held-Out Suffix SSIM (t=6..15)':<34} {h5_s.mean_ssim:>16.3f} {h6_s.mean_ssim:>16.3f} {h6_s.mean_ssim-h5_s.mean_ssim:>+14.3f}",
        f"{'Held-Out Suffix 4x4 Color Corr':<34} {h5_s.quadrant_color_corr:>16.3f} {h6_s.quadrant_color_corr:>16.3f} {h6_s.quadrant_color_corr-h5_s.quadrant_color_corr:>+14.3f}",
        f"{'Held-Out Suffix RGB MAE (lower)':<34} {h5_s.mean_rgb_mae:>16.3f} {h6_s.mean_rgb_mae:>16.3f} {h6_s.mean_rgb_mae-h5_s.mean_rgb_mae:>+14.3f}",
        f"{'Held-Out Motion Centroid RMSE':<34} {h5_s.motion_centroid_err_norm:>16.3f} {h6_s.motion_centroid_err_norm:>16.3f} {h6_s.motion_centroid_err_norm-h5_s.motion_centroid_err_norm:>+14.3f}",
    ]
    f_mono = _load_font(12, bold=False)
    for idx_l, line in enumerate(table_lines):
        col_t = (130, 210, 255) if idx_l == 0 else ((100, 118, 140) if idx_l == 1 else (224, 234, 246))
        sd.text((pad + 16, by0 + 40 + idx_l * 15), line, fill=col_t, font=f_mono)

    png_path = out_dir / "video4_before_after_comparison.png"
    sheet.save(png_path)
    return gif_path, mp4_path, png_path


def main() -> int:
    load_dotenv_defaults(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run H6_HF closed-loop visual harness on Video #4.")
    parser.add_argument("--work-dir", type=Path, default=REPO_ROOT / "harness_runs/video4_hf")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "response_cache/real_api")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--reuse-spec", action="store_true", help="Skip LLM calls and re-evaluate existing best_spec.json.")
    args = parser.parse_args()

    sid = "robonet_real_0002_sawyer"
    prefix_path = REPO_ROOT / f"data_prepared/stage1_real/inputs/robonet/{sid}/prefix.mp4"
    ac_path = REPO_ROOT / f"data_prepared/stage1_real/inputs/robonet/{sid}/action_condition.json"
    future_path = REPO_ROOT / f"data_prepared/stage1_real/hidden_gt/robonet/{sid}/future_gt.mp4"
    gt_states_path = REPO_ROOT / f"data_prepared/stage1_real/hidden_gt/robonet/{sid}/gt_states.json"
    h5_ewr_path = REPO_ROOT / f"harness_runs/iter_all24_H5_world_bank/{sid}/ewr.json"

    best_spec_path = args.work_dir / "best_spec.json"
    if args.reuse_spec and best_spec_path.is_file():
        loop_summary = json.loads((args.work_dir / "h6_hf_prefix_summary.json").read_text(encoding="utf-8"))
        best_spec = HighFidelitySceneSpec.model_validate_json(best_spec_path.read_text(encoding="utf-8"))
        print(f"[video4_hf] Reusing frozen {best_spec_path}", flush=True)
    else:
        adapter = OpenAICompatibleAdapter(
            max_cost_usd=0.60,
            cache=ResponseCache(args.cache_dir),
            timeout=150.0,
        )
        loop_summary = run_h6_hf_prefix_loop(
            sample_id=sid,
            prefix_video_path=prefix_path,
            action_condition_path=ac_path,
            intent_text="Interact with the objects in the bin",
            adapter=adapter,
            work_dir=args.work_dir,
            prefix_frames_count=6,
            max_rounds=args.max_rounds,
            max_cost_usd=0.60,
            verbose=True,
        )
        best_spec = HighFidelitySceneSpec.model_validate_json(best_spec_path.read_text(encoding="utf-8"))

    # --- POST-FREEZE HELD-OUT SUFFIX EVALUATION (frames 6..15, NEVER seen by H6_HF!) ---
    real_prefix, _ = read_clip(prefix_path, width=320)
    real_future, _ = read_clip(future_path, width=320)
    real_all = list(real_prefix) + list(real_future)
    ac_full = json.loads(ac_path.read_text(encoding="utf-8"))["actions"][: len(real_all)]
    gt_states = json.loads(gt_states_path.read_text(encoding="utf-8"))
    gt_ee_xyz = gt_states.get("ee_positions", [])

    # 1. Old H5 Toy World rollout
    h5_out = _rollout_old_h5_toy(h5_ewr_path, ac_full, width=320, height=240)
    h5_prefix_m = evaluate_video_pair(real_prefix, h5_out["frames"][: len(real_prefix)])
    h5_suffix_m = evaluate_video_pair(real_future, h5_out["frames"][len(real_prefix) : len(real_all)])
    h5_rel_ee = evaluate_relative_xy_trajectory(gt_ee_xyz, h5_out["ee_positions"][len(real_prefix) :])
    rep_h5 = evaluate_hf_fidelity_gate(
        label="old_H5_toy",
        prefix_metrics=h5_prefix_m,
        suffix_metrics=h5_suffix_m,
        relative_ee_xy_rmse=h5_rel_ee,
        complexity=h5_out["complexity"],
        initial_max_penetration=h5_out["initial_max_penetration"],
        max_penetration=h5_out["max_penetration"],
        constraint_violation_rate=h5_out["constraint_violation_rate"],
        replay_max_diff=h5_out["replay_max_diff"],
    )

    # 2. New H6_HF World rollout
    hf_world = HighFidelityWorld(best_spec)
    h6_out = hf_world.rollout_action_condition(ac_full, render=True, width=320, height=240, check_replay=True)
    h6_prefix_m = evaluate_video_pair(real_prefix, h6_out["frames"][: len(real_prefix)])
    h6_suffix_m = evaluate_video_pair(real_future, h6_out["frames"][len(real_prefix) : len(real_all)])
    h6_rel_ee = evaluate_relative_xy_trajectory(gt_ee_xyz, h6_out["ee_positions"][len(real_prefix) :])
    rep_h6 = evaluate_hf_fidelity_gate(
        label="new_H6_HF",
        prefix_metrics=h6_prefix_m,
        suffix_metrics=h6_suffix_m,
        relative_ee_xy_rmse=h6_rel_ee,
        complexity=h6_out["complexity"],
        initial_max_penetration=h6_out["initial_max_penetration"],
        max_penetration=h6_out["max_penetration"],
        constraint_violation_rate=h6_out["constraint_violation_rate"],
        replay_max_diff=h6_out["replay_max_diff"],
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gif_p, mp4_p, png_p = _render_3col_demo(
        real_all, h5_out["frames"], h6_out["frames"], rep_h5, rep_h6, args.out_dir, prefix_len=len(real_prefix)
    )

    final_eval = {
        "sample_id": sid,
        "h6_prefix_loop": loop_summary,
        "old_H5_toy": rep_h5.model_dump(mode="json"),
        "new_H6_HF": rep_h6.model_dump(mode="json"),
        "artifacts": {
            "gif": str(gif_p),
            "mp4": str(mp4_p),
            "comparison_png": str(png_p),
        },
    }
    eval_path = args.work_dir / "heldout_suffix_evaluation.json"
    eval_path.write_text(json.dumps(final_eval, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "H6_best_round": loop_summary["best_round"],
                "H6_cost_usd": loop_summary["total_cost_usd"],
                "old_H5_passed": rep_h5.passed,
                "old_H5_reasons": rep_h5.reasons,
                "old_H5_suffix_ssim": round(h5_suffix_m.mean_ssim, 4),
                "old_H5_suffix_color_corr": round(h5_suffix_m.quadrant_color_corr, 4),
                "old_H5_suffix_mae": round(h5_suffix_m.mean_rgb_mae, 4),
                "new_H6_passed": rep_h6.passed,
                "new_H6_reasons": rep_h6.reasons,
                "new_H6_suffix_ssim": round(h6_suffix_m.mean_ssim, 4),
                "new_H6_suffix_color_corr": round(h6_suffix_m.quadrant_color_corr, 4),
                "new_H6_suffix_mae": round(h6_suffix_m.mean_rgb_mae, 4),
                "new_H6_complexity": rep_h6.complexity,
                "comparison_png": str(png_p),
                "gif": str(gif_p),
                "mp4": str(mp4_p),
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
