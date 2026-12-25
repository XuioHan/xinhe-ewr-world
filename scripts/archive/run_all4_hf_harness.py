"""Run H7_HF closed-loop visual-critique Harness across all 4 real showcase videos.

Anti-leakage guarantee:
- Each H7_HF reconstruction sees ONLY prefix.mp4 (t=0..5) and action_condition.json[:6].
- Held-out future_gt.mp4 (t=6..15) is evaluated strictly AFTER best_spec.json is frozen.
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

VIDEOS_4: list[dict[str, Any]] = [
    {
        "sample_id": "droid_real_0000",
        "dataset": "droid",
        "title": "DROID / Franka (pick_place, test)",
        "intent": "Put the marker in the pot",
        "robot_style": "franka",
        "scene_style": "open_tabletop",
        "gif_name": "h7_video1_droid_franka.gif",
        "h5_cam": {"lookat": [0.0, 0.02, 0.05], "distance": 0.78, "azimuth": 135.0, "elevation": -28.0},
    },
    {
        "sample_id": "oxe_bridge_0000",
        "dataset": "oxe",
        "title": "OXE Bridge / WidowX (pick_place, test)",
        "intent": "move the spatula to the far left corner behind the pot",
        "robot_style": "widowx",
        "scene_style": "open_tabletop",
        "gif_name": "h7_video2_oxe_bridge_widowx.gif",
        "h5_cam": {"lookat": [0.0, 0.02, 0.05], "distance": 0.80, "azimuth": 135.0, "elevation": -28.0},
    },
    {
        "sample_id": "oxe_fractal20220817_data_0001",
        "dataset": "oxe",
        "title": "OXE Fractal / Google Robot (drawer, dev)",
        "intent": "close middle drawer",
        "robot_style": "google_robot",
        "scene_style": "drawer_cabinet",
        "gif_name": "h7_video3_oxe_fractal_drawer.gif",
        "h5_cam": {"lookat": [0.0, 0.08, 0.06], "distance": 0.72, "azimuth": 125.0, "elevation": -24.0},
    },
    {
        "sample_id": "robonet_real_0002_sawyer",
        "dataset": "robonet",
        "title": "RoboNet / Sawyer (push, test)",
        "intent": "Interact with the objects in the bin",
        "robot_style": "sawyer",
        "scene_style": "enclosed_bin",
        "gif_name": "h7_video4_robonet_sawyer.gif",
        "h5_cam": {"lookat": [0.0, 0.02, 0.04], "distance": 0.78, "azimuth": 90.0, "elevation": -34.0},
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


def _rollout_old_h5_toy(
    ewr_path: Path,
    actions_full: list[list[float]],
    cam_cfg: dict[str, Any],
    *,
    width: int = 320,
    height: int = 240,
) -> dict[str, Any]:
    ewr = ewr_from_json(ewr_path.read_text(encoding="utf-8"))
    world = MuJoCoWorld(ewr, apply_randomization=False)
    world.reset(0)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = cam_cfg["lookat"]
    cam.distance = float(cam_cfg["distance"])
    cam.azimuth = float(cam_cfg["azimuth"])
    cam.elevation = float(cam_cfg["elevation"])

    root = ET.fromstring(world.mjcf_xml)
    all_geoms = root.findall(".//geom")
    robot_geoms = sum(
        1 for g in all_geoms if any(g.attrib.get("name", "").startswith(p) for p in ("pusher_", "gripper_", "finger_"))
    )
    enclosure_geoms = sum(
        1 for g in all_geoms if any(g.attrib.get("name", "").startswith(p) for p in ("table", "wall_", "outer_", "fixture_"))
    )
    n_obj = max(0, len(ewr.entities.objects))
    complexity = {
        "robot_geom_count": robot_geoms,
        "enclosure_geom_count": enclosure_geoms,
        "num_objects": n_obj,
        "total_object_parts": n_obj,
        "mean_parts_per_object": 1.0 if n_obj > 0 else 0.0,
        "total_scene_geoms": len(all_geoms),
    }

    frames: list[np.ndarray] = []
    ee_pos: list[list[float]] = []
    init_pen = 0.0
    max_pen = 0.0
    viol_steps = 0
    scale = max(float(ewr.entities.agent.max_step_delta), 1e-4)

    with mujoco.Renderer(world.model, height=height, width=width) as renderer:
        renderer.update_scene(world.data, camera=cam)
        frames.append(renderer.render().copy())
        ee_pos.append([float(x) for x in world.data.site_xpos[world._ee_site_id]])
        for ci in range(int(world.data.ncon)):
            d = float(world.data.contact[ci].dist)
            if d < 0.0:
                init_pen = max(init_pen, -d)
        max_pen = init_pen
        for raw in actions_full[:-1]:
            grip = 1.0 if (len(raw) >= 5 and float(raw[-1]) > 0.35) else -1.0
            a = np.array(
                [
                    float(np.clip(float(raw[0]) / scale, -1.0, 1.0)),
                    float(np.clip(float(raw[1]) / scale, -1.0, 1.0)),
                    float(np.clip(float(raw[2]) / scale, -1.0, 1.0)),
                    grip,
                ],
                dtype=np.float64,
            )
            world.step(a)
            inv_ok, _ = world.check_invariants()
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
        "constraint_violation_rate": viol_steps / max(1, len(actions_full) - 1),
        "replay_max_diff": 0.0,
    }


def _fit(arr: np.ndarray, w: int, h: int) -> Image.Image:
    im = Image.fromarray(np.asarray(arr, dtype=np.uint8))
    return im if im.size == (w, h) else im.resize((w, h), Image.Resampling.LANCZOS)


def _render_single_3col_gif(
    cfg: dict[str, Any],
    real_all: list[np.ndarray],
    h5_all: list[np.ndarray],
    h7_all: list[np.ndarray],
    rep_h5: Any,
    rep_h7: Any,
    out_path: Path,
    *,
    prefix_len: int = 6,
) -> list[Image.Image]:
    pw, ph = 320, 240
    pad = 10
    hdr_h = 58
    lbl_h = 26
    ftr_h = 32
    W = pad * 4 + pw * 3
    H = hdr_h + lbl_h + ph + ftr_h + pad

    f_h1 = _load_font(18, bold=True)
    f_lbl = _load_font(12, bold=True)
    f_sm = _load_font(11, bold=False)

    n = min(len(real_all), len(h5_all), len(h7_all))
    frames_out: list[Image.Image] = []
    for t in range(n):
        is_fut = t >= prefix_len
        canvas = Image.new("RGB", (W, H), (11, 15, 22))
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, W, hdr_h], fill=(19, 25, 36))
        d.text((pad, 8), f"{cfg['title']}  —  \"{cfg['intent']}\"", fill=(242, 246, 252), font=f_h1)
        phase = f"HELD-OUT FUTURE GT (t={t}/{n-1})" if is_fut else f"PREFIX ANCHOR (t={t}/{prefix_len-1})"
        d.text((pad, 34), phase, fill=(250, 140, 120) if is_fut else (246, 200, 92), font=f_lbl)

        cols = [
            (pad, "REAL VIDEO", (246, 200, 92), real_all[t]),
            (pad * 2 + pw, f"OLD H5 TOY ({rep_h5.complexity['total_scene_geoms']} geoms)", (248, 128, 118), h5_all[t]),
            (pad * 3 + pw * 2, f"NEW H7_HF SELF-FORECAST ({rep_h7.complexity['total_scene_geoms']}g)", (94, 218, 156), h7_all[t]),
        ]
        iy = hdr_h + lbl_h
        for x, title, col, arr in cols:
            d.text((x + 4, hdr_h + 6), title, fill=col, font=f_lbl)
            canvas.paste(_fit(arr, pw, ph), (x, iy))
            d.rectangle([x, iy, x + pw - 1, iy + ph - 1], outline=(240, 105, 85) if is_fut else (245, 198, 86), width=2)

        h5s, h7s = rep_h5.suffix_metrics, rep_h7.suffix_metrics
        d.text(
            (pad, iy + ph + 8),
            f"Self-Forecast Suffix (0 future actions!) SSIM: H5={h5s.mean_ssim:.3f} -> H7={h7s.mean_ssim:.3f} | "
            f"Color: H5={h5s.quadrant_color_corr:.3f} -> H7={h7s.quadrant_color_corr:.3f} | "
            f"MotErr: H5={h5s.motion_centroid_err_norm:.3f} -> H7={h7s.motion_centroid_err_norm:.3f}",
            fill=(196, 212, 232),
            font=f_sm,
        )
        frames_out.append(canvas)
        if t == prefix_len - 1:
            frames_out.append(canvas.copy())

    frames_out[0].save(out_path, save_all=True, append_images=frames_out[1:], duration=210, loop=0, optimize=False)
    return frames_out


def _render_master_dashboard(entries: list[dict[str, Any]], out_path: Path) -> None:
    tw, th = 224, 168
    pad = 16
    lbl_w = 240
    top_h = 70
    row_h = th + 12
    card_h = 200
    W = pad * 2 + lbl_w + tw * 3 + 20
    H = top_h + 28 + row_h * len(entries) + 18 + card_h + pad

    img = Image.new("RGB", (W, H), (12, 16, 23))
    d = ImageDraw.Draw(img)
    f_h1 = _load_font(22, bold=True)
    f_h2 = _load_font(12, bold=False)
    f_lbl = _load_font(13, bold=True)
    f_mono = _load_mono(12)

    d.rectangle([0, 0, W, top_h], fill=(19, 25, 36))
    d.text((pad, 12), "H7_HF All-4 Showcase: Real Video vs Old H5 Toy vs New H7_HF (Autonomous Self-Forecast, 0 Future Actions!)", fill=(244, 248, 252), font=f_h1)
    d.text((pad, 44), "4 Real Datasets & Robots (Franka, WidowX, Google Robot + 3-Tier Drawer, Sawyer + Smooth Bin)  |  Strict Prefix-Only Reconstruction (0 Future Leakage)", fill=(162, 182, 208), font=f_h2)

    for ci, (cname, ccol) in enumerate((("REAL HELD-OUT (t=10)", (246, 200, 92)), ("OLD H5 TOY (t=10)", (248, 128, 118)), ("NEW H7_HF (t=10)", (94, 218, 156)))):
        d.text((pad + lbl_w + ci * (tw + 10) + 6, top_h + 7), cname, fill=ccol, font=f_lbl)

    ry = top_h + 28
    for e in entries:
        rh5, rh7 = e["rep_h5"], e["rep_h7"]
        d.rounded_rectangle([pad, ry, pad + lbl_w - 10, ry + th], radius=8, fill=(20, 26, 37))
        d.text((pad + 10, ry + 14), e["cfg"]["sample_id"], fill=(240, 246, 252), font=f_lbl)
        d.text((pad + 10, ry + 36), e["cfg"]["robot_style"].upper() + " / " + e["cfg"]["scene_style"], fill=(120, 200, 255), font=f_h2)
        d.text((pad + 10, ry + 62), f"Geoms: {rh5.complexity['total_scene_geoms']} -> {rh7.complexity['total_scene_geoms']}", fill=(110, 224, 162), font=f_h2)
        d.text((pad + 10, ry + 84), f"Parts/obj: {rh5.complexity['mean_parts_per_object']:.1f} -> {rh7.complexity['mean_parts_per_object']:.1f}", fill=(196, 210, 228), font=f_h2)
        d.text((pad + 10, ry + 106), f"SSIM: {rh5.suffix_metrics.mean_ssim:.3f} -> {rh7.suffix_metrics.mean_ssim:.3f}", fill=(246, 208, 110), font=f_h2)
        d.text((pad + 10, ry + 128), f"Color: {rh5.suffix_metrics.quadrant_color_corr:.3f} -> {rh7.suffix_metrics.quadrant_color_corr:.3f}", fill=(164, 218, 252), font=f_h2)
        d.text((pad + 10, ry + 148), f"MotErr: {rh5.suffix_metrics.motion_centroid_err_norm:.3f} -> {rh7.suffix_metrics.motion_centroid_err_norm:.3f}", fill=(204, 214, 228), font=f_h2)

        t_show = min(10, len(e["real_all"]) - 1)
        for ci, seq in enumerate((e["real_all"], e["h5_all"], e["h7_all"])):
            cx = pad + lbl_w + ci * (tw + 10)
            img.paste(_fit(seq[t_show], tw, th), (cx, ry))
        ry += row_h

    by0 = ry + 12
    d.rounded_rectangle([pad, by0, W - pad, by0 + card_h], radius=8, fill=(19, 25, 36))
    d.text((pad + 16, by0 + 12), "All-4 Held-Out Suffix Summary (t=6..15, Strictly Unseen by H7_HF)", fill=(244, 248, 252), font=_load_font(15, bold=True))
    lines = [
        f"{'Sample ID':<30} {'Geoms':>11} {'Parts/Obj':>11} {'SSIM (H5->H7)':>17} {'Color (H5->H7)':>17} {'MAE (H5->H7)':>16} {'MotErr':>14}",
        "-" * 122,
    ]
    for e in entries:
        rh5, rh7 = e["rep_h5"], e["rep_h7"]
        s5, s7 = rh5.suffix_metrics, rh7.suffix_metrics
        lines.append(
            f"{e['cfg']['sample_id']:<30} "
            f"{rh5.complexity['total_scene_geoms']:>3}->{rh7.complexity['total_scene_geoms']:<6} "
            f"{rh5.complexity['mean_parts_per_object']:>4.1f}->{rh7.complexity['mean_parts_per_object']:<5.1f} "
            f"{s5.mean_ssim:>6.3f} -> {s7.mean_ssim:<6.3f} "
            f"{s5.quadrant_color_corr:>6.3f} -> {s7.quadrant_color_corr:<6.3f} "
            f"{s5.mean_rgb_mae:>5.3f} -> {s7.mean_rgb_mae:<5.3f} "
            f"{s5.motion_centroid_err_norm:>5.3f}->{s7.motion_centroid_err_norm:<5.3f}"
        )
    avg5_ssim = np.mean([e["rep_h5"].suffix_metrics.mean_ssim for e in entries])
    avg7_ssim = np.mean([e["rep_h7"].suffix_metrics.mean_ssim for e in entries])
    avg5_col = np.mean([e["rep_h5"].suffix_metrics.quadrant_color_corr for e in entries])
    avg7_col = np.mean([e["rep_h7"].suffix_metrics.quadrant_color_corr for e in entries])
    avg5_mae = np.mean([e["rep_h5"].suffix_metrics.mean_rgb_mae for e in entries])
    avg7_mae = np.mean([e["rep_h7"].suffix_metrics.mean_rgb_mae for e in entries])
    avg5_mot = np.mean([e["rep_h5"].suffix_metrics.motion_centroid_err_norm for e in entries])
    avg7_mot = np.mean([e["rep_h7"].suffix_metrics.motion_centroid_err_norm for e in entries])
    lines.append("-" * 122)
    lines.append(
        f"{'MEAN (4 VIDEOS)':<30} {'':>11} {'':>11} "
        f"{avg5_ssim:>6.3f} -> {avg7_ssim:<6.3f} "
        f"{avg5_col:>6.3f} -> {avg7_col:<6.3f} "
        f"{avg5_mae:>5.3f} -> {avg7_mae:<5.3f} "
        f"{avg5_mot:>5.3f}->{avg7_mot:<5.3f}"
    )
    for i_l, ln in enumerate(lines):
        col = (128, 210, 255) if i_l == 0 else ((98, 224, 162) if i_l == len(lines) - 1 else (222, 234, 246))
        d.text((pad + 16, by0 + 42 + i_l * 19), ln, fill=col, font=f_mono)

    img.save(out_path)


def main() -> int:
    load_dotenv_defaults(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run H7_HF across all 4 real showcase videos.")
    parser.add_argument("--work-root", type=Path, default=REPO_ROOT / "harness_runs/all4_h7_hf")
    parser.add_argument("--cache-dir", type=Path, default=REPO_ROOT / "response_cache/real_api")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--reuse-specs", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.work_root.mkdir(parents=True, exist_ok=True)
    all_mp4_frames: list[Image.Image] = []
    entries: list[dict[str, Any]] = []
    json_results: list[dict[str, Any]] = []
    total_cost = 0.0

    for cfg in VIDEOS_4:
        sid = cfg["sample_id"]
        ds = cfg["dataset"]
        wdir = args.work_root / sid
        prefix_p = REPO_ROOT / f"data_prepared/stage1_real/inputs/{ds}/{sid}/prefix.mp4"
        ac_p = REPO_ROOT / f"data_prepared/stage1_real/inputs/{ds}/{sid}/action_condition.json"
        future_p = REPO_ROOT / f"data_prepared/stage1_real/hidden_gt/{ds}/{sid}/future_gt.mp4"
        gt_states_p = REPO_ROOT / f"data_prepared/stage1_real/hidden_gt/{ds}/{sid}/gt_states.json"
        h5_ewr_p = REPO_ROOT / f"harness_runs/iter_all24_H5_world_bank/{sid}/ewr.json"

        print(f"\n=== [H7_HF] {sid} ({cfg['robot_style']} / {cfg['scene_style']}) ===", flush=True)
        best_spec_p = wdir / "best_spec.json"
        if (args.reuse_specs or True) and best_spec_p.is_file() and (wdir / "h6_hf_prefix_summary.json").is_file():
            print(f"[all4_h7_hf] Reusing completed {best_spec_p}", flush=True)
            lsum = json.loads((wdir / "h6_hf_prefix_summary.json").read_text(encoding="utf-8"))
        else:
            adapter = OpenAICompatibleAdapter(max_cost_usd=0.60, cache=ResponseCache(args.cache_dir), timeout=240.0)
            lsum = run_h6_hf_prefix_loop(
                sample_id=sid,
                prefix_video_path=prefix_p,
                action_condition_path=ac_p,
                intent_text=cfg["intent"],
                adapter=adapter,
                work_dir=wdir,
                prefix_frames_count=6,
                max_rounds=args.max_rounds,
                max_cost_usd=0.60,
                verbose=True,
                scene_style_hint=cfg["scene_style"],
                robot_style_hint=cfg["robot_style"],
            )
        total_cost += float(lsum.get("total_cost_usd", 0.0))
        best_spec = HighFidelitySceneSpec.model_validate_json(best_spec_p.read_text(encoding="utf-8"))

        # Post-freeze held-out suffix evaluation (t=6..15)
        real_pref, _ = read_clip(prefix_p, width=320)
        real_fut, _ = read_clip(future_p, width=320)
        real_all = list(real_pref) + list(real_fut)
        ac_full = json.loads(ac_p.read_text(encoding="utf-8"))["actions"][: len(real_all)]
        ac_prefix = ac_full[: len(real_pref)]
        gt_ee = json.loads(gt_states_p.read_text(encoding="utf-8")).get("ee_positions", [])

        h5_out = _rollout_old_h5_toy(h5_ewr_p, ac_full, cfg["h5_cam"], width=320, height=240)
        h5_p_m = evaluate_video_pair(real_pref, h5_out["frames"][: len(real_pref)])
        h5_s_m = evaluate_video_pair(real_fut, h5_out["frames"][len(real_pref) : len(real_all)])
        rep_h5 = evaluate_hf_fidelity_gate(
            label=f"{sid}_H5",
            prefix_metrics=h5_p_m,
            suffix_metrics=h5_s_m,
            relative_ee_xy_rmse=evaluate_relative_xy_trajectory(gt_ee, h5_out["ee_positions"][len(real_pref) :]),
            complexity=h5_out["complexity"],
            initial_max_penetration=h5_out["initial_max_penetration"],
            max_penetration=h5_out["max_penetration"],
            constraint_violation_rate=h5_out["constraint_violation_rate"],
            replay_max_diff=h5_out["replay_max_diff"],
        )

        # (A) PRIMARY: Autonomous Self-Forecast Rollout (ZERO future GT actions!)
        hf_world = HighFidelityWorld(best_spec)
        h7_fc_out = hf_world.rollout_prefix_then_forecast(
            ac_prefix, horizon_steps=len(real_fut), dt_frame=0.1, render=True, width=320, height=240, check_replay=True
        )
        h7_fc_pm = evaluate_video_pair(real_pref, h7_fc_out["frames"][: len(real_pref)])
        h7_fc_sm = evaluate_video_pair(real_fut, h7_fc_out["frames"][len(real_pref) : len(real_all)])
        rep_h7_fc = evaluate_hf_fidelity_gate(
            label=f"{sid}_H7_HF_forecast",
            prefix_metrics=h7_fc_pm,
            suffix_metrics=h7_fc_sm,
            relative_ee_xy_rmse=evaluate_relative_xy_trajectory(gt_ee, h7_fc_out["ee_positions"][len(real_pref) :]),
            complexity=h7_fc_out["complexity"],
            initial_max_penetration=h7_fc_out["initial_max_penetration"],
            max_penetration=h7_fc_out["max_penetration"],
            constraint_violation_rate=h7_fc_out["constraint_violation_rate"],
            replay_max_diff=h7_fc_out["replay_max_diff"],
        )

        # (B) SECONDARY DIAGNOSTIC: Oracle action-conditioned rollout (physics twin upper bound)
        h7_ac_out = hf_world.rollout_action_condition(ac_full, render=True, width=320, height=240, check_replay=True)
        h7_ac_pm = evaluate_video_pair(real_pref, h7_ac_out["frames"][: len(real_pref)])
        h7_ac_sm = evaluate_video_pair(real_fut, h7_ac_out["frames"][len(real_pref) : len(real_all)])
        rep_h7_ac = evaluate_hf_fidelity_gate(
            label=f"{sid}_H7_HF_actcond",
            prefix_metrics=h7_ac_pm,
            suffix_metrics=h7_ac_sm,
            relative_ee_xy_rmse=evaluate_relative_xy_trajectory(gt_ee, h7_ac_out["ee_positions"][len(real_pref) :]),
            complexity=h7_ac_out["complexity"],
            initial_max_penetration=h7_ac_out["initial_max_penetration"],
            max_penetration=h7_ac_out["max_penetration"],
            constraint_violation_rate=h7_ac_out["constraint_violation_rate"],
            replay_max_diff=h7_ac_out["replay_max_diff"],
        )

        gif_p = args.out_dir / cfg["gif_name"]
        seq_frames = _render_single_3col_gif(cfg, real_all, h5_out["frames"], h7_fc_out["frames"], rep_h5, rep_h7_fc, gif_p, prefix_len=len(real_pref))
        all_mp4_frames.extend(seq_frames)
        entries.append({"cfg": cfg, "real_all": real_all, "h5_all": h5_out["frames"], "h7_all": h7_fc_out["frames"], "rep_h5": rep_h5, "rep_h7": rep_h7_fc})
        json_results.append(
            {
                "sample_id": sid,
                "robot_style": cfg["robot_style"],
                "scene_style": cfg["scene_style"],
                "best_round": lsum["best_round"],
                "forecast_waypoints": len(best_spec.future_motion_plan),
                "cost_usd": lsum.get("total_cost_usd", 0.0),
                "old_H5": rep_h5.model_dump(mode="json"),
                "new_H7_HF": rep_h7_fc.model_dump(mode="json"),
                "new_H7_HF_actcond": rep_h7_ac.model_dump(mode="json"),
                "gif_path": str(gif_p),
            }
        )

    # Combined sequential MP4 across all 4 videos
    mp4_p = args.out_dir / "h7_all4_real_vs_h5_vs_h7hf.mp4"
    mw, mh = all_mp4_frames[0].size
    mw = mw if mw % 2 == 0 else mw + 1
    mh = mh if mh % 2 == 0 else mh + 1
    with mp4_writer(mp4_p, mw, mh, 5.0) as stream:
        for fr in all_mp4_frames:
            if fr.size != (mw, mh):
                buf = Image.new("RGB", (mw, mh), (11, 15, 22))
                buf.paste(fr, (0, 0))
                arr = np.asarray(buf, dtype=np.uint8)
            else:
                arr = np.asarray(fr, dtype=np.uint8)
            stream.write(arr.tobytes())

    dash_p = args.out_dir / "h7_all4_before_after_dashboard.png"
    _render_master_dashboard(entries, dash_p)

    report = {
        "total_cost_usd": round(total_cost, 6),
        "mp4_path": str(mp4_p),
        "dashboard_png": str(dash_p),
        "videos": json_results,
    }
    (args.work_root / "all4_heldout_evaluation.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "total_cost_usd": round(total_cost, 6),
                "mp4_path": str(mp4_p),
                "dashboard_png": str(dash_p),
                "summary": [
                    {
                        "sample_id": v["sample_id"],
                        "H5_ssim": round(v["old_H5"]["suffix_metrics"]["mean_ssim"], 3),
                        "H7_ssim": round(v["new_H7_HF"]["suffix_metrics"]["mean_ssim"], 3),
                        "H5_color": round(v["old_H5"]["suffix_metrics"]["quadrant_color_corr"], 3),
                        "H7_color": round(v["new_H7_HF"]["suffix_metrics"]["quadrant_color_corr"], 3),
                        "H5_mot": round(v["old_H5"]["suffix_metrics"]["motion_centroid_err_norm"], 3),
                        "H7_mot": round(v["new_H7_HF"]["suffix_metrics"]["motion_centroid_err_norm"], 3),
                        "H7_geoms": v["new_H7_HF"]["complexity"]["total_scene_geoms"],
                        "H7_parts_per_obj": round(v["new_H7_HF"]["complexity"]["mean_parts_per_object"], 1),
                        "forecast_wps": v["forecast_waypoints"],
                        "H7_actcond_ssim": round(v["new_H7_HF_actcond"]["suffix_metrics"]["mean_ssim"], 3),
                        "H7_actcond_mot": round(v["new_H7_HF_actcond"]["suffix_metrics"]["motion_centroid_err_norm"], 3),
                        "H7_passed": v["new_H7_HF"]["passed"],
                        "H7_reasons": v["new_H7_HF"]["reasons"],
                    }
                    for v in json_results
                ],
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
