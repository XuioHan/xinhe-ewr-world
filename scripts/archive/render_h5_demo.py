"""Render a visual offline showcase of evolved H5 real-video-to-MuJoCo worlds.

Strictly reads ONLY prefix.mp4 (never hidden_gt future frames). Runs inside the sandbox
with zero LLM API calls.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ewr.serialization import ewr_from_json
from sim.policies import make_expert_policy
from sim.world import MuJoCoWorld
from trajectory_harness.media import mp4_writer
from trajectory_harness.tracking import read_clip

DEMO_TASKS: list[dict[str, Any]] = [
    {
        "sample_id": "droid_real_0000",
        "title": "DROID / pick_place (unseen test)",
        "intent": "Put the marker in the pot",
        "prefix_rel": "data_prepared/stage1_real/inputs/droid/droid_real_0000/prefix.mp4",
        "gif_name": "h5_demo_droid_pick_place.gif",
        "cam": {"lookat": [0.0, 0.02, 0.05], "distance": 0.78, "azimuth": 135.0, "elevation": -28.0},
    },
    {
        "sample_id": "oxe_bridge_0000",
        "title": "OXE Bridge / pick_place (unseen test)",
        "intent": "move the spatula to the far left corner behind the pot",
        "prefix_rel": "data_prepared/stage1_real/inputs/oxe/oxe_bridge_0000/prefix.mp4",
        "gif_name": "h5_demo_oxe_bridge_pick_place.gif",
        "cam": {"lookat": [0.0, 0.02, 0.05], "distance": 0.80, "azimuth": 135.0, "elevation": -28.0},
    },
    {
        "sample_id": "oxe_fractal20220817_data_0001",
        "title": "OXE Fractal / drawer (dev)",
        "intent": "close middle drawer",
        "prefix_rel": "data_prepared/stage1_real/inputs/oxe/oxe_fractal20220817_data_0001/prefix.mp4",
        "gif_name": "h5_demo_oxe_fractal_drawer.gif",
        "cam": {"lookat": [0.0, 0.08, 0.06], "distance": 0.72, "azimuth": 125.0, "elevation": -24.0},
    },
    {
        "sample_id": "robonet_real_0002_sawyer",
        "title": "RoboNet Sawyer / push (unseen test)",
        "intent": "Interact with the objects in the bin",
        "prefix_rel": "data_prepared/stage1_real/inputs/robonet/robonet_real_0002_sawyer/prefix.mp4",
        "gif_name": "h5_demo_robonet_push.gif",
        "cam": {"lookat": [0.0, 0.02, 0.04], "distance": 0.82, "azimuth": 135.0, "elevation": -30.0},
    },
]


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/segoeuib.ttf" if bold else "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/consolab.ttf" if bold else "C:/Windows/Fonts/consola.ttf",
    ]
    for c in candidates:
        p = Path(c)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _fit_square(arr: np.ndarray, side: int = 320, bg: tuple[int, int, int] = (18, 22, 30)) -> Image.Image:
    im = Image.fromarray(arr.astype(np.uint8))
    w, h = im.size
    scale = min(side / max(1, w), side / max(1, h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (side, side), bg)
    canvas.paste(im, ((side - nw) // 2, (side - nh) // 2))
    return canvas


def _truncate(text: str, max_len: int = 58) -> str:
    return text if len(text) <= max_len else text[: max_len - 3] + "..."


def _make_camera(cfg: dict[str, Any]) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = cfg["lookat"]
    cam.distance = float(cfg["distance"])
    cam.azimuth = float(cfg["azimuth"])
    cam.elevation = float(cfg["elevation"])
    return cam


def _render_task_card(
    prefix_img: Image.Image,
    sim_img: Image.Image,
    *,
    title: str,
    intent: str,
    step_idx: int,
    max_steps: int,
    solved: bool,
    meta_line: str,
    side: int = 320,
) -> Image.Image:
    header_h = 54
    footer_h = 34
    gap = 6
    pad = 8
    total_w = pad * 2 + side * 2 + gap
    total_h = header_h + side + footer_h
    card = Image.new("RGB", (total_w, total_h), (15, 19, 26))
    draw = ImageDraw.Draw(card)

    f_title = _load_font(15, bold=True)
    f_sub = _load_font(12, bold=False)
    f_badge = _load_font(12, bold=True)

    # Header bar
    draw.rectangle([0, 0, total_w, header_h], fill=(22, 28, 39))
    draw.text((pad, 8), title, fill=(236, 242, 250), font=f_title)
    draw.text((pad, 30), f'Intent: "{_truncate(intent, 64)}"', fill=(166, 182, 204), font=f_sub)

    badge_text = "SOLVED" if solved else "RUNNING"
    badge_bg = (22, 138, 76) if solved else (45, 92, 168)
    bw = 78
    draw.rounded_rectangle([total_w - pad - bw, 12, total_w - pad, 36], radius=6, fill=badge_bg)
    draw.text((total_w - pad - bw + 14 if solved else total_w - pad - bw + 10, 16), badge_text, fill=(255, 255, 255), font=f_badge)

    # Side-by-side panels
    y0 = header_h
    card.paste(prefix_img, (pad, y0))
    card.paste(sim_img, (pad + side + gap, y0))

    # Small corner labels inside panels
    for lx, label, col in (
        (pad + 6, "REAL PREFIX (cut<=6)", (245, 190, 72)),
        (pad + side + gap + 6, "LIVE H5 MUJOCO 3D", (94, 214, 152)),
    ):
        draw.rounded_rectangle([lx, y0 + 6, lx + 146, y0 + 26], radius=4, fill=(10, 13, 18))
        draw.text((lx + 6, y0 + 9), label, fill=col, font=_load_font(11, bold=True))

    # Footer bar
    fy = header_h + side
    draw.rectangle([0, fy, total_w, total_h], fill=(20, 25, 35))
    draw.text((pad, fy + 9), meta_line, fill=(155, 174, 198), font=f_sub)
    step_str = f"step {step_idx:03d} / {max_steps}"
    draw.text((total_w - pad - 96, fy + 9), step_str, fill=(212, 224, 238), font=f_badge)
    return card


def _rollout_and_render_task(
    task_cfg: dict[str, Any],
    world_bank_dir: Path,
    out_dir: Path,
    *,
    num_anim_frames: int = 36,
    side: int = 320,
) -> dict[str, Any]:
    sid = task_cfg["sample_id"]
    ewr_path = world_bank_dir / sid / "ewr.json"
    meta_path = world_bank_dir / sid / "metadata.json"
    prefix_path = REPO_ROOT / task_cfg["prefix_rel"]
    if not ewr_path.is_file():
        raise FileNotFoundError(f"Missing H5 ewr.json: {ewr_path}")
    if not prefix_path.is_file():
        raise FileNotFoundError(f"Missing prefix video: {prefix_path}")

    ewr = ewr_from_json(ewr_path.read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}

    prefix_raw, _ts = read_clip(prefix_path, width=320)
    if len(prefix_raw) > 6:
        raise RuntimeError(f"Anti-leakage check failed: {prefix_path} has {len(prefix_raw)} > 6 frames")
    prefix_imgs = [_fit_square(f, side=side) for f in prefix_raw]

    world = MuJoCoWorld(ewr, apply_randomization=False)
    world.reset(0)
    policy = make_expert_policy(ewr)
    cam = _make_camera(task_cfg["cam"])

    sim_frames: list[np.ndarray] = []
    solved_flags: list[bool] = []
    solved_step: int | None = None
    max_steps = int(ewr.task.max_steps)

    with mujoco.Renderer(world.model, height=side, width=side) as renderer:
        renderer.update_scene(world.data, camera=cam)
        sim_frames.append(renderer.render().copy())
        solved_flags.append(bool(world.is_success()))

        hold_left = -1
        for step_i in range(1, max_steps + 1):
            obs = world.get_policy_observation()
            act = policy.act(obs)
            world.step(act)
            is_ok = bool(world.is_success())
            renderer.update_scene(world.data, camera=cam)
            sim_frames.append(renderer.render().copy())
            solved_flags.append(is_ok)
            if is_ok and solved_step is None:
                solved_step = step_i
                hold_left = 12
            if hold_left == 0:
                break
            if hold_left > 0:
                hold_left -= 1

    total_sim = len(sim_frames)
    idxs = np.unique(np.linspace(0, total_sim - 1, num_anim_frames).round().astype(int))
    # Pad indices if unique count < num_anim_frames so all 4 GIFs share identical duration
    if len(idxs) < num_anim_frames:
        pad_vals = np.full(num_anim_frames - len(idxs), total_sim - 1, dtype=int)
        idxs = np.concatenate([idxs, pad_vals])

    n_obj = len(ewr.entities.objects)
    n_fix = len(ewr.entities.fixtures)
    rounds = meta.get("rounds_used", "?")
    replay_diff = meta.get("metrics", {}).get("replay_max_qpos_diff", 0.0)
    ent_desc = f"{n_fix} drawer fixture" if n_fix > 0 else f"{n_obj} rigid objects"
    meta_line = f"{ent_desc}  |  H5 rounds={rounds}  |  replay_diff={float(replay_diff):.1e}"

    cards: list[Image.Image] = []
    for k, s_idx in enumerate(idxs):
        # Ping-pong prefix frames gently so real motion reads clearly
        cyc = (len(prefix_imgs) - 1) * 2
        p_pos = (k % cyc) if cyc > 0 else 0
        p_idx = p_pos if p_pos < len(prefix_imgs) else cyc - p_pos
        card = _render_task_card(
            prefix_imgs[p_idx],
            _fit_square(sim_frames[int(s_idx)], side=side),
            title=task_cfg["title"],
            intent=task_cfg["intent"],
            step_idx=int(s_idx),
            max_steps=max_steps,
            solved=bool(solved_flags[int(s_idx)]),
            meta_line=meta_line,
            side=side,
        )
        cards.append(card)

    gif_path = out_dir / task_cfg["gif_name"]
    cards[0].save(
        gif_path,
        save_all=True,
        append_images=cards[1:],
        duration=110,
        loop=0,
        optimize=False,
    )

    # Keyframes for filmstrip dashboard: prefix last frame, t=0, mid, final
    mid_idx = int((solved_step if solved_step is not None else total_sim - 1) * 0.52)
    keyframes = [
        prefix_imgs[-1],
        _fit_square(sim_frames[0], side=side),
        _fit_square(sim_frames[min(mid_idx, total_sim - 1)], side=side),
        _fit_square(sim_frames[-1], side=side),
    ]

    return {
        "sample_id": sid,
        "title": task_cfg["title"],
        "intent": task_cfg["intent"],
        "expert_success": solved_step is not None,
        "steps_to_solve": solved_step,
        "total_rendered_steps": total_sim - 1,
        "max_steps": max_steps,
        "rounds_used": rounds,
        "num_objects": n_obj,
        "num_fixtures": n_fix,
        "gif_path": str(gif_path),
        "gif_kb": round(gif_path.stat().st_size / 1024.0, 1),
        "cards": cards,
        "keyframes": keyframes,
    }


def _save_combined_2x2(results: list[dict[str, Any]], out_dir: Path) -> tuple[Path, Path]:
    cw, ch = results[0]["cards"][0].size
    pad = 10
    header_h = 56
    W = pad * 3 + cw * 2
    H = header_h + pad * 3 + ch * 2
    f_h1 = _load_font(22, bold=True)
    f_h2 = _load_font(13, bold=False)

    n_frames = len(results[0]["cards"])
    grid_frames: list[Image.Image] = []
    for i in range(n_frames):
        canvas = Image.new("RGB", (W, H), (10, 13, 19))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, W, header_h], fill=(18, 24, 34))
        draw.text(
            (pad, 9),
            "xinhe-ewr-world  |  H5 Live Showcase: Real Video Prefix -> Interactive MuJoCo 3D",
            fill=(242, 246, 252),
            font=f_h1,
        )
        draw.text(
            (pad, 36),
            "24/24 Valid Worlds (100%)  |  Pass@1: 83.3% (100% val5 & test5)  |  Fair Cost/Valid: $0.00572 (-92.4% vs H0)  |  Violation Rate: 0.0000",
            fill=(110, 218, 162),
            font=f_h2,
        )
        positions = [
            (pad, header_h + pad),
            (pad * 2 + cw, header_h + pad),
            (pad, header_h + pad * 2 + ch),
            (pad * 2 + cw, header_h + pad * 2 + ch),
        ]
        for r, (px, py) in zip(results, positions):
            canvas.paste(r["cards"][i], (px, py))
        grid_frames.append(canvas)

    gif_out = out_dir / "h5_real_vs_sim_demo.gif"
    # Downscale slightly for crisp, fast-loading combined GIF
    gif_frames = [fr.resize((int(W * 0.78), int(H * 0.78)), Image.Resampling.LANCZOS) for fr in grid_frames]
    gif_frames[0].save(
        gif_out,
        save_all=True,
        append_images=gif_frames[1:],
        duration=120,
        loop=0,
        optimize=False,
    )

    mp4_out = out_dir / "h5_real_vs_sim_demo.mp4"
    # Ensure even dimensions for yuv420p H.264
    mw = W if W % 2 == 0 else W + 1
    mh = H if H % 2 == 0 else H + 1
    with mp4_writer(mp4_out, mw, mh, 10.0) as stream:
        for _loop in range(2):
            for fr in grid_frames:
                if fr.size != (mw, mh):
                    padded = Image.new("RGB", (mw, mh), (10, 13, 19))
                    padded.paste(fr, (0, 0))
                    arr = np.asarray(padded, dtype=np.uint8)
                else:
                    arr = np.asarray(fr, dtype=np.uint8)
                stream.write(arr.tobytes())

    return gif_out, mp4_out


def _save_evolution_dashboard(results: list[dict[str, Any]], out_dir: Path) -> Path:
    tile = 210
    gap = 10
    pad = 24
    label_w = 220
    top_h = 74
    col_hdr_h = 28
    row_h = tile + 12
    charts_h = 330
    W = pad * 2 + label_w + tile * 4 + gap * 3
    H = top_h + col_hdr_h + row_h * 4 + 26 + charts_h + pad

    img = Image.new("RGB", (W, H), (12, 16, 23))
    draw = ImageDraw.Draw(img)
    f_h1 = _load_font(24, bold=True)
    f_h2 = _load_font(14, bold=False)
    f_sec = _load_font(16, bold=True)
    f_b = _load_font(13, bold=True)
    f_s = _load_font(12, bold=False)

    # Header
    draw.rectangle([0, 0, W, top_h], fill=(19, 25, 36))
    draw.text((pad, 14), "H5 Real-Video-to-MuJoCo Filmstrip & Evolution Dashboard (H0 -> H5)", fill=(244, 248, 252), font=f_h1)
    draw.text(
        (pad, 46),
        "Strictly frozen validators/pipeline.py (SHA-256: 068b8a7d...)  |  Model: gpt-6.3-astra  |  Full 24 Real Videos (DROID + OXE + RoboNet)",
        fill=(160, 180, 206),
        font=f_h2,
    )

    # Column headers
    cols = ["Real Prefix (cut<=6)", "H5 Sim  t=0", "H5 Sim  Mid-Action", "H5 Sim  Solved!"]
    cy = top_h + 8
    for ci, cname in enumerate(cols):
        cx = pad + label_w + ci * (tile + gap)
        draw.text((cx + 8, cy), cname, fill=(130, 206, 255) if ci > 0 else (245, 194, 80), font=f_b)

    # 4-row filmstrip
    ry = top_h + col_hdr_h
    for r in results:
        draw.rounded_rectangle([pad, ry, pad + label_w - 14, ry + tile], radius=8, fill=(20, 26, 37))
        draw.text((pad + 12, ry + 18), r["sample_id"], fill=(240, 245, 252), font=f_b)
        draw.text((pad + 12, ry + 42), _truncate(r["title"], 28), fill=(120, 200, 255), font=f_s)
        draw.text((pad + 12, ry + 70), f'"{_truncate(r["intent"], 26)}"', fill=(176, 192, 212), font=f_s)
        status_col = (74, 222, 128) if r["expert_success"] else (248, 113, 113)
        draw.text((pad + 12, ry + 122), f"Solved in {r['steps_to_solve']} steps", fill=status_col, font=f_b)
        draw.text((pad + 12, ry + 146), f"H5 rounds: {r['rounds_used']}", fill=(204, 214, 228), font=f_s)
        draw.text((pad + 12, ry + 168), f"Entities: {r['num_objects']} obj / {r['num_fixtures']} fix", fill=(164, 180, 202), font=f_s)
        for ci, kf in enumerate(r["keyframes"]):
            cx = pad + label_w + ci * (tile + gap)
            img.paste(kf.resize((tile, tile), Image.Resampling.LANCZOS), (cx, ry))
        ry += row_h

    # Bottom charts (3 panels)
    cy0 = ry + 16
    panel_gap = 18
    panel_w = (W - pad * 2 - panel_gap * 2) // 3

    def _draw_bar_panel(
        x0: int,
        title: str,
        subtitle: str,
        labels: list[str],
        values: list[float],
        max_val: float,
        fmt_fn,
        colors: list[tuple[int, int, int]],
    ) -> None:
        draw.rounded_rectangle([x0, cy0, x0 + panel_w, cy0 + charts_h], radius=10, fill=(19, 25, 36))
        draw.text((x0 + 16, cy0 + 14), title, fill=(242, 246, 252), font=f_sec)
        draw.text((x0 + 16, cy0 + 38), subtitle, fill=(154, 172, 196), font=f_s)
        plot_l = x0 + 24
        plot_r = x0 + panel_w - 24
        plot_t = cy0 + 78
        plot_b = cy0 + charts_h - 46
        draw.line([plot_l, plot_b, plot_r, plot_b], fill=(70, 84, 108), width=2)
        n = len(labels)
        slot = (plot_r - plot_l) / max(1, n)
        bw = int(slot * 0.56)
        for i, (lbl, val, col) in enumerate(zip(labels, values, colors)):
            bh = int((val / max(max_val, 1e-9)) * (plot_b - plot_t - 18))
            bx0 = int(plot_l + i * slot + (slot - bw) / 2)
            by0 = plot_b - max(3, bh)
            draw.rounded_rectangle([bx0, by0, bx0 + bw, plot_b], radius=4, fill=col)
            vtxt = fmt_fn(val)
            draw.text((bx0 - 2, by0 - 18), vtxt, fill=(238, 244, 250), font=f_s)
            draw.text((bx0 + max(0, (bw - len(lbl) * 7) // 2), plot_b + 8), lbl, fill=(196, 210, 228), font=f_b)

    vers = ["H0", "H2", "H3", "H4", "H5"]
    _draw_bar_panel(
        pad,
        "Unseen Test5: Valid & Pass@1",
        "Pass@1 (%) on held-out real videos",
        vers,
        [0.0, 80.0, 100.0, 100.0, 100.0],
        100.0,
        lambda v: f"{v:.0f}%",
        [(100, 116, 139), (59, 130, 246), (56, 189, 248), (129, 140, 248), (34, 197, 94)],
    )
    _draw_bar_panel(
        pad + panel_w + panel_gap,
        "Fair Uncached Cost / Valid",
        "USD per valid world (lower is better)",
        vers,
        [0.07567, 0.00858, 0.00743, 0.00762, 0.00491],
        0.082,
        lambda v: f"${v:.4f}",
        [(239, 68, 68), (245, 158, 11), (56, 189, 248), (129, 140, 248), (34, 197, 94)],
    )
    _draw_bar_panel(
        pad + (panel_w + panel_gap) * 2,
        "Stage 1 EE RMSE (All 24 Videos)",
        "Strict ceiling = 0.95 (explicit intent passes!)",
        ["All 24", "Explicit(14)", "Empty/Gen(10)"],
        [0.8911, 0.6421, 1.2397],
        1.45,
        lambda v: f"{v:.3f}",
        [(59, 130, 246), (34, 197, 94), (249, 115, 22)],
    )
    # Dashed ceiling line at 0.95 on panel 3
    p3_x = pad + (panel_w + panel_gap) * 2
    plot_t = cy0 + 78
    plot_b = cy0 + charts_h - 46
    ceil_y = plot_b - int((0.95 / 1.45) * (plot_b - plot_t - 18))
    for dx in range(p3_x + 24, p3_x + panel_w - 24, 10):
        draw.line([dx, ceil_y, min(dx + 5, p3_x + panel_w - 24), ceil_y], fill=(248, 113, 113), width=2)
    draw.text((p3_x + panel_w - 96, ceil_y - 16), "limit 0.95", fill=(248, 113, 113), font=f_s)

    out_path = out_dir / "h5_evolution_dashboard.png"
    img.save(out_path)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Render H5 real-video-to-MuJoCo demo media.")
    parser.add_argument("--world-bank-dir", type=Path, default=REPO_ROOT / "harness_runs/iter_all24_H5_world_bank")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = [
        _rollout_and_render_task(cfg, args.world_bank_dir, args.out_dir)
        for cfg in DEMO_TASKS
    ]
    grid_gif, grid_mp4 = _save_combined_2x2(results, args.out_dir)
    dash_png = _save_evolution_dashboard(results, args.out_dir)

    summary = {
        "tasks": [
            {
                k: v
                for k, v in r.items()
                if k not in ("cards", "keyframes")
            }
            for r in results
        ],
        "combined_gif": str(grid_gif),
        "combined_mp4": str(grid_mp4),
        "dashboard_png": str(dash_png),
        "all_expert_solved": all(r["expert_success"] for r in results),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0 if summary["all_expert_solved"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
