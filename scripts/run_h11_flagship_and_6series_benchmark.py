"""H11_HF General Harness Evolution Benchmark:
- Part 0 ($0 API): Re-audit historical H10_HF Part-2 worlds under the hardened H11 Real-Video Grounding Judge
                   (demonstrates catching hallucinated drawer_cabinet & visual mismatch that H10 missed!).
- Part A (Flagship gpt-6.3-astra + H11_HF): 5 full-horizon real videos across 3 robots & 3 skills with
                   AdaptivePromptRouter, structures[], butcher_block, slim 5-DOF arm, structure-aware
                   prefix-0 calibrator, and 50/50 Ghost+Edge diagnostic overlay.
- Part B (6-Series Gentle Ladder + Selective Prompting A/B): gpt-6.3-astra vs gpt-6.2-astra (Adaptive)
                   vs gpt-6.2-sol (Adaptive) vs gpt-6.2-sol (Fixed Zero-Language Ablation) on 3 core tasks.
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

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from adapters.cache import ResponseCache
from adapters.openai_adapter import OpenAICompatibleAdapter, load_dotenv_defaults
from evaluation.future_world_judge import FutureWorldJudgment, judge_future_world
from harness.adaptive_prompt import AdaptivePromptRouter
from harness.high_fidelity_loop import run_h6_hf_prefix_loop
from sim.high_fidelity import HighFidelitySceneSpec, HighFidelityWorld
from trajectory_harness.media import mp4_writer

DISTILLED_H11_PLAYBOOK = (
    "- Fixed-base 5-DOF articulated arm: keep movable objects & containers within [-0.28, +0.28] XY so elbow-up IK stays clear of singularities.\n"
    "- Real-Video Grounding (CRITICAL): NEVER emit drawer_cabinet unless a real drawer cabinet is clearly visible! Match table_yaw_deg, surface_style ('butcher_block'|'wood_grain'|'stovetop'|'matte'), and add major room context (cardboard dividers, adjacent dark tables, light floors, shelves, backsplashes) in structures[] (contype=0).\n"
    "- Ghost+Edge Alignment (Rounds 2-3): inspect Row 3 of the diagnostic strip (Cyan=Real edges, Green=Sim edges, Yellow=Locked). Shift camera pos/lookat/fovy, table_yaw_deg, and object scales until Cyan & Green contours lock!\n"
    "- Hollow containers: ALWAYS use containers[] (segments=16, outer_radius>=0.062m, wall_thickness<=0.006m); set lift_z >= container.height + 0.115.\n"
    "- Graspable/pushable targets & DR (4/5 required): movable=true, mass in [0.09, 0.18], narrowest grasp width <= 0.036m, goal_tolerance <= 0.058m, peak_penetration <= 8mm; leave >=1.5cm clearance from bowl walls & landmarks so ±1.2cm pose jitter passes 5/5 trials."
)

H11_TASKS: list[dict[str, Any]] = [
    {
        "sample_id": "droid_real_0000",
        "slug": "t1_droid_marker_pot",
        "short_title": "T1 DROID Franka: Marker -> Hollow Pot (9.6s Future)",
        "raw_video": "data_raw/droid/droid_real_0000/exterior_1.mp4",
        "raw_actions": "data_raw/droid/droid_real_0000/actions.json",
        "prefix_sec": 1.5,
        "expected_robot": "franka",
        "expected_skill": "pick_and_place",
        "expected_scene_style": "open_tabletop",
        "prompt_tiers": {
            "zero_language": "",
            "raw_minimal": "Put the marker in the pot",
            "structured_goal_cue": "Pick up the marker resting on the diagonal wooden table and drop it inside the open silver metallic pot.",
        },
        "gif_name": "h11_t1_droid_pot_11s.gif",
    },
    {
        "sample_id": "oxe_fractal20220817_data_0001",
        "slug": "t2_fractal_close_drawer",
        "short_title": "T2 OXE Fractal Google Robot: Close Middle Drawer (5.4s Future)",
        "raw_video": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0001/video.mp4",
        "raw_actions": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0001/actions.json",
        "prefix_sec": 1.2,
        "expected_robot": "google_robot",
        "expected_skill": "close_drawer",
        "expected_scene_style": "drawer_cabinet",
        "prompt_tiers": {
            "zero_language": "",
            "raw_minimal": "close middle drawer",
            "structured_goal_cue": "Push the pulled-open middle drawer of the 3-tier office cabinet completely shut.",
        },
        "gif_name": "h11_t2_fractal_drawer_6_5s.gif",
    },
    {
        "sample_id": "oxe_bridge_0002",
        "slug": "t3_bridge_cheese_cloth",
        "short_title": "T3 OXE Bridge WidowX: Cheese -> Purple Cloth (3.2s Future)",
        "raw_video": "data_raw/oxe/bridge/oxe_bridge_0002/video.mp4",
        "raw_actions": "data_raw/oxe/bridge/oxe_bridge_0002/actions.json",
        "prefix_sec": 0.8,
        "expected_robot": "widowx",
        "expected_skill": "pick_and_place",
        "expected_scene_style": "open_tabletop",
        "prompt_tiers": {
            "zero_language": "",
            "raw_minimal": "Put the cheese onto the cloth",
            "structured_goal_cue": "Pick up the yellow cheese block next to the silver bowl on the wooden table and place it onto the dark purple cloth.",
        },
        "gif_name": "h11_t3_bridge_cheese_4s.gif",
    },
    {
        "sample_id": "droid_real_0006",
        "slug": "t4_droid_round_pen_bowl",
        "short_title": "T4 Unseen DROID Franka: Pen Out of Bowl -> Round Table (10.1s Future)",
        "raw_video": "data_raw/droid/droid_real_0006/exterior_1.mp4",
        "raw_actions": "data_raw/droid/droid_real_0006/actions.json",
        "prefix_sec": 2.0,
        "expected_robot": "franka",
        "expected_skill": "pick_and_place",
        "expected_scene_style": "open_tabletop",
        "prompt_tiers": {
            "zero_language": "",
            "raw_minimal": "Take the pen out of the bowl and place it on the table",
            "structured_goal_cue": "Grasp the pen sitting inside the white bowl on the round table, lift it clear of the rim, and set it onto the open tabletop.",
        },
        "gif_name": "h11_t4_droid_round_12s.gif",
    },
    {
        "sample_id": "oxe_fractal20220817_data_0003",
        "slug": "t5_fractal_push_can",
        "short_title": "T5 OXE Fractal Google Robot: Push Red Can Near Bottle (1.7s Future)",
        "raw_video": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0003/video.mp4",
        "raw_actions": "data_raw/oxe/fractal20220817_data/oxe_fractal20220817_data_0003/actions.json",
        "prefix_sec": 0.5,
        "expected_robot": "google_robot",
        "expected_skill": "push_object",
        "expected_scene_style": "open_tabletop",
        "prompt_tiers": {
            "zero_language": "",
            "raw_minimal": "push coke can near water bottle",
            "structured_goal_cue": "Push the red soda can across the tabletop so it slides neatly next to the upright water bottle without knocking it over.",
        },
        "gif_name": "h11_t5_fractal_push_2_2s.gif",
    },
]

PARTB_CORE_SLUGS = ["t1_droid_marker_pot", "t4_droid_round_pen_bowl", "t3_bridge_cheese_cloth"]


def _load_full_episode(video_path: Path, actions_path: Path, prefix_sec: float) -> dict[str, Any]:
    meta = imageio_ffmpeg.read_frames(str(video_path))
    info = next(meta)
    w, h = info["size"]
    raw_fps = float(info.get("fps", 10.0) or 10.0)
    raw_frames = [np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3).copy() for raw in meta]
    dur_raw = len(raw_frames) / max(raw_fps, 1e-6)
    target_fps = 10.0
    n_10hz = max(12, int(round(dur_raw * target_fps)))
    idxs = [int(round(x)) for x in np.linspace(0, len(raw_frames) - 1, n_10hz)]
    frames_10 = [
        np.asarray(Image.fromarray(raw_frames[i]).resize((320, 240), Image.Resampling.BILINEAR), dtype=np.uint8)
        for i in idxs
    ]
    ac = json.loads(actions_path.read_text(encoding="utf-8"))
    raw_actions = [list(map(float, r)) for r in ac.get("actions", [])]
    if raw_actions:
        a_idxs = [int(round(x)) for x in np.linspace(0, len(raw_actions) - 1, n_10hz)]
        actions = [raw_actions[i] for i in a_idxs]
    else:
        actions = [[0.0] * 7 for _ in range(n_10hz)]
    n_prefix = max(4, min(n_10hz - 5, int(round(prefix_sec * target_fps))))
    dur_total = n_10hz / target_fps
    dur_prefix = n_prefix / target_fps
    dur_future = (n_10hz - n_prefix) / target_fps
    return {
        "fps": target_fps,
        "frames": np.stack(frames_10, axis=0),
        "actions": actions,
        "action_space": str(ac.get("action_space", "raw_actions")),
        "n_total": n_10hz,
        "n_prefix": n_prefix,
        "dur_total": dur_total,
        "dur_prefix": dur_prefix,
        "dur_future": dur_future,
    }


def _resample_frames(frames: np.ndarray | list[np.ndarray], target_n: int) -> list[np.ndarray]:
    if len(frames) == target_n:
        return [np.asarray(f, dtype=np.uint8) for f in frames]
    idxs = [int(round(x)) for x in np.linspace(0, len(frames) - 1, target_n)]
    return [np.asarray(frames[i], dtype=np.uint8) for i in idxs]


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ("C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _evaluate_spec_with_h11_judge(
    *,
    label: str,
    spec: HighFidelitySceneSpec,
    ep: dict[str, Any],
    expected_robot: str,
    expected_skill: str,
    expected_scene_style: str,
    render_wh: tuple[int, int] = (240, 180),
) -> tuple[FutureWorldJudgment, dict[str, Any], list[np.ndarray], list[np.ndarray]]:
    world = HighFidelityWorld(spec)
    n_pref = ep["n_prefix"]
    real_pref = ep["frames"][:n_pref]
    real_fut_raw = ep["frames"][n_pref:]
    prefix_acts = ep["actions"][:n_pref]

    sim_pref_out = world.rollout_action_condition(prefix_acts, render=True, width=render_wh[0], height=render_wh[1])
    auto_out = world.rollout_autonomous_task(
        prefix_acts,
        future_duration_sec=ep["dur_future"],
        future_fps=10.0,
        render=True,
        width=render_wh[0],
        height=render_wh[1],
        check_replay=True,
    )
    rl_ready = world.verify_rl_training_readiness(n_seeds=3)
    sim_fut_frames = auto_out["frames"]
    real_fut_10hz = _resample_frames(real_fut_raw, len(sim_fut_frames))

    judgment = judge_future_world(
        label=label,
        spec=spec,
        real_future_frames=real_fut_10hz,
        sim_future_frames=sim_fut_frames,
        auto_out=auto_out,
        rl_readiness=rl_ready,
        prefix_actions=prefix_acts,
        real_anchor_frame=real_pref[-1],
        sim_anchor_frame=sim_pref_out["frames"][-1],
        expected_robot=expected_robot,
        expected_skill=expected_skill,
        expected_scene_style=expected_scene_style,
        n_robustness_trials=5,
    )
    return judgment, auto_out, sim_pref_out["frames"], real_fut_10hz


def _save_split_gif_and_frames(
    *,
    title: str,
    ep: dict[str, Any],
    sim_pref_frames: list[np.ndarray],
    sim_fut_frames: list[np.ndarray],
    real_fut_10hz: list[np.ndarray],
    auto_out: dict[str, Any],
    judgment: FutureWorldJudgment,
    routing_tag: str,
    gif_path: Path,
    tile_w: int = 320,
    tile_h: int = 240,
) -> list[np.ndarray]:
    f_hdr = _font(14)
    f_sub = _font(12)
    f_badge = _font(12)
    n_pref_10 = max(4, min(len(sim_pref_frames), int(round(ep["dur_prefix"] * 10.0))))
    real_pref_10 = _resample_frames(ep["frames"][: ep["n_prefix"]], n_pref_10)
    sim_pref_10 = _resample_frames(sim_pref_frames, n_pref_10)

    n_fut = min(len(real_fut_10hz), len(sim_fut_frames))
    total_frames = n_pref_10 + n_fut
    hdr_h = 46
    gap = 8
    W = tile_w * 2 + gap * 3
    H = hdr_h + tile_h + 26
    out_frames: list[np.ndarray] = []
    phase_labels = auto_out.get("phase_labels", [])

    for fi in range(total_frames):
        is_pref = fi < n_pref_10
        if is_pref:
            r_arr = real_pref_10[fi]
            s_arr = sim_pref_10[fi]
            phase_txt = "PREFIX OBSERVED"
            phase_col = (245, 198, 86)
        else:
            k = fi - n_pref_10
            r_arr = real_fut_10hz[k]
            s_arr = sim_fut_frames[k]
            pl = phase_labels[k] if k < len(phase_labels) else "AUTONOMOUS"
            phase_txt = f"AUTONOMOUS FUTURE [{pl}]"
            phase_col = (94, 224, 152)

        t_sec = fi / 10.0
        canvas = Image.new("RGB", (W, H), (14, 18, 26))
        draw = ImageDraw.Draw(canvas)
        draw.text((gap, 4), title, font=f_hdr, fill=(242, 246, 252))
        dv = judgment.dynamic_visual
        pr = judgment.physics_robustness
        grade_col = (94, 224, 152) if judgment.passed_strict_gate else (246, 108, 102)
        draw.text(
            (gap, 24),
            f"H11 Grade {judgment.grade} ({judgment.composite_score:.1f}) | Ground={judgment.real_video_grounding_score:.1f} | "
            f"Edge={dv.edge_structure_corr:.2f} | DR={pr.perturbed_success_count}/{pr.perturbed_trials} | {routing_tag}",
            font=f_sub,
            fill=grade_col,
        )

        r_im = Image.fromarray(r_arr).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        s_im = Image.fromarray(s_arr).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        canvas.paste(r_im, (gap, hdr_h))
        canvas.paste(s_im, (gap * 2 + tile_w, hdr_h))

        # Subtle overlay badges
        draw.rectangle([gap + 4, hdr_h + 4, gap + 190, hdr_h + 22], fill=(10, 14, 20))
        draw.text((gap + 8, hdr_h + 6), f"REAL VIDEO t={t_sec:.1f}s", font=f_badge, fill=(245, 198, 86))
        sx = gap * 2 + tile_w
        draw.rectangle([sx + 4, hdr_h + 4, sx + tile_w - 6, hdr_h + 22], fill=(10, 14, 20))
        draw.text((sx + 8, hdr_h + 6), f"H11 5-DOF SIM: {phase_txt[:28]}", font=f_badge, fill=phase_col)

        # Progress bar
        bar_y = hdr_h + tile_h + 8
        bar_w = W - gap * 2
        draw.rectangle([gap, bar_y, gap + bar_w, bar_y + 10], fill=(32, 38, 52))
        cut_x = gap + int(bar_w * (n_pref_10 / max(1, total_frames)))
        cur_x = gap + int(bar_w * ((fi + 1) / max(1, total_frames)))
        draw.rectangle([gap, bar_y, min(cur_x, cut_x), bar_y + 10], fill=(245, 198, 86))
        if cur_x > cut_x:
            draw.rectangle([cut_x, bar_y, cur_x, bar_y + 10], fill=(94, 224, 152))
        draw.line([(cut_x, bar_y - 3), (cut_x, bar_y + 13)], fill=(255, 95, 95), width=2)

        out_frames.append(np.asarray(canvas, dtype=np.uint8))

    # Write smooth GIF (downsample stride=2 for long >8s episodes to stay crisp & compact)
    stride = 2 if len(out_frames) > 65 else 1
    gif_imgs = [Image.fromarray(f) for f in out_frames[::stride]]
    gif_path.parent.mkdir(parents=True, exist_ok=True)
    gif_imgs[0].save(
        gif_path,
        save_all=True,
        append_images=gif_imgs[1:],
        duration=int(100 * stride),
        loop=0,
        optimize=True,
    )
    return out_frames


def _render_part_a_dashboard(rows: list[dict[str, Any]], out_path: Path) -> None:
    tw, th = 220, 165
    pad = 10
    hdr_h = 66
    row_hdr = 42
    cols = 6  # Real Pref | Sim Pref | Real Mid | Sim Mid | Real End | Sim End
    W = pad * (cols + 1) + tw * cols
    H = hdr_h + len(rows) * (row_hdr + th + pad) + 16
    canvas = Image.new("RGB", (W, H), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)
    f_title = _font(21)
    f_sub = _font(13)
    f_row = _font(14)
    f_lbl = _font(11)

    n_pass = sum(1 for r in rows if r["judgment"].passed_strict_gate)
    mean_comp = float(np.mean([r["judgment"].composite_score for r in rows]))
    mean_ground = float(np.mean([r["judgment"].real_video_grounding_score for r in rows]))
    mean_edge = float(np.mean([r["judgment"].dynamic_visual.edge_structure_corr for r in rows]))
    draw.text(
        (pad, 8),
        f"H11_HF Flagship (gpt-6.3-astra) — Real-Video Grounded 5-DOF Fixed-Base Worlds ({n_pass}/{len(rows)} Strict Grounding Gate PASS)",
        font=f_title,
        fill=(245, 248, 255),
    )
    draw.text(
        (pad, 38),
        f"Mean Composite={mean_comp:.1f} | Mean Grounding={mean_ground:.1f} | Mean EdgeCorr={mean_edge:.3f} | "
        "Selective AdaptivePromptRouter + Static Structures + Ghost+Edge Overlay + Hardened Judge",
        font=f_sub,
        fill=(160, 210, 250),
    )

    col_headers = [
        ("REAL Prefix (t0)", (245, 198, 86)),
        ("SIM Prefix (t0)", (110, 224, 160)),
        ("REAL Unseen Mid", (245, 198, 86)),
        ("SIM Autonomous Mid", (110, 224, 160)),
        ("REAL Unseen End", (245, 198, 86)),
        ("SIM Autonomous End", (110, 224, 160)),
    ]

    for ri, row in enumerate(rows):
        y0 = hdr_h + ri * (row_hdr + th + pad)
        j: FutureWorldJudgment = row["judgment"]
        dv = j.dynamic_visual
        pr = j.physics_robustness
        rt = row["routing_summary"]
        gcol = (94, 224, 152) if j.passed_strict_gate else (246, 110, 104)
        draw.rectangle([pad, y0, W - pad, y0 + row_hdr - 4], fill=(24, 30, 42))
        draw.text(
            (pad + 8, y0 + 3),
            f"{row['title']}  |  Grade {j.grade} ({j.composite_score:.1f})  |  Prompt: {rt}",
            font=f_row,
            fill=gcol,
        )
        draw.text(
            (pad + 8, y0 + 21),
            f"Grounding={j.real_video_grounding_score:.1f} | VisDyn={j.visual_dynamics_score:.1f} | "
            f"FG_SSIM={dv.foreground_ssim:.3f} | EdgeCorr={dv.edge_structure_corr:.3f} | Hist={dv.color_hist_similarity:.3f} | "
            f"EndCC={dv.end_state_color_corr:.3f} | SweptIoU={dv.swept_activity_iou:.3f} | DR={pr.perturbed_success_count}/{pr.perturbed_trials} | "
            f"PeakPen={pr.peak_future_penetration_mm:.1f}mm | Structs={row['n_structures']}",
            font=f_lbl,
            fill=(210, 220, 235),
        )
        imgs = row["strip_imgs"]
        for ci, arr in enumerate(imgs):
            x = pad + ci * (tw + pad)
            y = y0 + row_hdr
            im = Image.fromarray(arr).resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(im, (x, y))
            lbl, lcol = col_headers[ci]
            draw.rectangle([x + 2, y + 2, x + 136, y + 17], fill=(12, 16, 24))
            draw.text((x + 6, y + 3), lbl, font=f_lbl, fill=lcol)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _render_part_b_dashboard(
    task_metas: list[dict[str, Any]],
    arm_order: list[tuple[str, str]],
    grid: dict[tuple[str, str], dict[str, Any]],
    out_path: Path,
) -> None:
    tw, th = 232, 174
    pad = 10
    hdr_h = 66
    row_hdr = 30
    cell_footer = 54
    cols = 1 + len(arm_order)  # Real End + 4 model/policy arms
    W = pad * (cols + 1) + tw * cols
    H = hdr_h + len(task_metas) * (row_hdr + th + cell_footer + pad) + 20
    canvas = Image.new("RGB", (W, H), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)
    f_title = _font(20)
    f_sub = _font(13)
    f_row = _font(14)
    f_lbl = _font(11)

    draw.text(
        (pad, 8),
        "H11_HF 6-Series Gentle Model Ladder & Selective Adaptive Prompting A/B (Hardened Real-Video Grounding Judge)",
        font=f_title,
        fill=(245, 248, 255),
    )
    draw.text(
        (pad, 36),
        "Comparing Flagship gpt-6.3-astra vs gpt-6.2-astra (Adaptive) vs gpt-6.2-sol (Adaptive) vs gpt-6.2-sol (Fixed 0-Word) — Autonomous End State",
        font=f_sub,
        fill=(160, 210, 250),
    )

    for ri, tmeta in enumerate(task_metas):
        slug = tmeta["slug"]
        y0 = hdr_h + ri * (row_hdr + th + cell_footer + pad)
        draw.rectangle([pad, y0, W - pad, y0 + row_hdr - 4], fill=(24, 30, 42))
        draw.text((pad + 8, y0 + 6), tmeta["short_title"], font=f_row, fill=(245, 208, 104))

        # Col 0: Real Future End Frame
        ref_cell = grid[(slug, arm_order[0][0])]
        x0 = pad
        y_img = y0 + row_hdr
        r_im = Image.fromarray(ref_cell["real_end_img"]).resize((tw, th), Image.Resampling.BILINEAR)
        canvas.paste(r_im, (x0, y_img))
        draw.rectangle([x0 + 2, y_img + 2, x0 + 165, y_img + 18], fill=(10, 14, 22))
        draw.text((x0 + 6, y_img + 4), "REAL UNSEEN END STATE", font=f_lbl, fill=(245, 198, 86))
        draw.text((x0 + 4, y_img + th + 6), f"Expected: {tmeta['expected_robot']}", font=f_lbl, fill=(205, 215, 230))
        draw.text((x0 + 4, y_img + th + 21), f"Skill: {tmeta['expected_skill']}", font=f_lbl, fill=(205, 215, 230))
        draw.text((x0 + 4, y_img + th + 36), f"Archetype: {tmeta['expected_scene_style']}", font=f_lbl, fill=(205, 215, 230))

        # Arms
        for ai, (arm_key, arm_title) in enumerate(arm_order):
            cell = grid[(slug, arm_key)]
            j: FutureWorldJudgment = cell["judgment"]
            dv = j.dynamic_visual
            pr = j.physics_robustness
            x = pad + (ai + 1) * (tw + pad)
            s_im = Image.fromarray(cell["sim_end_img"]).resize((tw, th), Image.Resampling.BILINEAR)
            canvas.paste(s_im, (x, y_img))
            gcol = (94, 224, 152) if j.passed_strict_gate else (246, 110, 104)
            draw.rectangle([x + 2, y_img + 2, x + tw - 4, y_img + 18], fill=(10, 14, 22))
            draw.text((x + 6, y_img + 4), arm_title[:33], font=f_lbl, fill=(130, 215, 255))
            draw.text(
                (x + 4, y_img + th + 4),
                f"Grade {j.grade} ({j.composite_score:.1f}) | Grd={j.real_video_grounding_score:.1f}",
                font=f_lbl,
                fill=gcol,
            )
            draw.text(
                (x + 4, y_img + th + 19),
                f"Edge={dv.edge_structure_corr:.2f} | FG={dv.foreground_ssim:.2f} | DR={pr.perturbed_success_count}/{pr.perturbed_trials}",
                font=f_lbl,
                fill=(210, 220, 235),
            )
            draw.text(
                (x + 4, y_img + th + 34),
                f"Prompt: {cell['routing_short']}",
                font=f_lbl,
                fill=(245, 208, 120),
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _format_routing_short(loop_summary: dict[str, Any]) -> str:
    pr = loop_summary.get("prompt_routing")
    if not pr:
        return str(loop_summary.get("prompt_granularity", "raw"))
    tier_map = {"zero_language": "0w", "raw_minimal": "min", "structured_goal_cue": "cue"}
    t0 = tier_map.get(pr.get("initial_prompt_tier", ""), pr.get("initial_prompt_tier", ""))
    wc = pr.get("initial_word_count", 0)
    if pr.get("escalated_round2"):
        t1 = tier_map.get(pr.get("escalated_prompt_tier", ""), pr.get("escalated_prompt_tier", ""))
        return f"{t0}({wc}w)->{t1} [ESC]"
    return f"{t0}({wc}w)"


def run_part0_reaudit_h10() -> list[dict[str, Any]]:
    """Re-audit H10_HF Part-2 saved specs under the hardened H11 Real-Video Grounding Judge ($0 API)."""
    base_dir = REPO_ROOT / "harness_runs" / "h10_benchmark" / "downgrade_ab"
    if not base_dir.exists():
        return []
    slug_map = {
        "ab1_droid_marker_pot": H11_TASKS[0],
        "ab2_droid_round_pen_bowl": H11_TASKS[3],
        "ab3_bridge_cheese_cloth": H11_TASKS[2],
    }
    ep_cache: dict[str, dict[str, Any]] = {}
    results: list[dict[str, Any]] = []
    for old_slug, tmeta in slug_map.items():
        if old_slug not in ep_cache:
            ep_cache[old_slug] = _load_full_episode(REPO_ROOT / tmeta["raw_video"], REPO_ROOT / tmeta["raw_actions"], tmeta["prefix_sec"])
        ep = ep_cache[old_slug]
        for arm in ("weak_legacy_h9", "weak_resilient_h10", "strong_resilient_h10"):
            sp = base_dir / old_slug / arm / "best_spec.json"
            if not sp.exists():
                continue
            spec = HighFidelitySceneSpec.model_validate_json(sp.read_text(encoding="utf-8"))
            j, _ao, _sp, _rf = _evaluate_spec_with_h11_judge(
                label=f"h10_reaudit_{arm}_{old_slug}",
                spec=spec,
                ep=ep,
                expected_robot=tmeta["expected_robot"],
                expected_skill=tmeta["expected_skill"],
                expected_scene_style=tmeta["expected_scene_style"],
                render_wh=(192, 144),
            )
            results.append(
                {
                    "arm": arm,
                    "slug": old_slug,
                    "grade_h11": j.grade,
                    "passed_h11": j.passed_strict_gate,
                    "composite_h11": j.composite_score,
                    "grounding_h11": j.real_video_grounding_score,
                    "vis_dyn_h11": j.visual_dynamics_score,
                    "edge_corr": j.dynamic_visual.edge_structure_corr,
                    "end_cc": j.dynamic_visual.end_state_color_corr,
                    "dr": f"{j.physics_robustness.perturbed_success_count}/{j.physics_robustness.perturbed_trials}",
                    "peak_pen_mm": j.physics_robustness.peak_future_penetration_mm,
                    "grounding_fails": j.grounding_gate_failures,
                    "hard_fails": j.hard_gate_failures,
                }
            )
    return results


def _run_or_load_arm_task(
    *,
    arm_key: str,
    model_name: str,
    policy: str,
    allow_esc: bool,
    max_rounds: int,
    tmeta: dict[str, Any],
    ep: dict[str, Any],
    run_root: Path,
    cache_dir: Path,
    force: bool = False,
) -> dict[str, Any]:
    work_dir = run_root / arm_key / tmeta["slug"]
    work_dir.mkdir(parents=True, exist_ok=True)
    eval_cache_path = work_dir / "h11_eval_summary.json"
    best_spec_path = work_dir / "best_spec.json"
    loop_sum_path = work_dir / "h6_hf_prefix_summary.json"

    if not force and best_spec_path.exists() and loop_sum_path.exists():
        print(f"[H11_HF] Loading cached run: {arm_key} / {tmeta['slug']}", flush=True)
        loop_summary = json.loads(loop_sum_path.read_text(encoding="utf-8"))
        spec = HighFidelitySceneSpec.model_validate_json(best_spec_path.read_text(encoding="utf-8"))
    else:
        print(f"\n================ [H11_HF] {arm_key} ({model_name}, policy={policy}) on {tmeta['slug']} ================", flush=True)
        adapter = OpenAICompatibleAdapter(
            model=model_name,
            max_cost_usd=0.80,
            cache=ResponseCache(cache_dir),
            timeout=240.0,
        )
        router = AdaptivePromptRouter(policy=policy, allow_round2_escalation=allow_esc)  # type: ignore[arg-type]
        pref_192 = np.stack(
            [
                np.asarray(Image.fromarray(f).resize((192, 144), Image.Resampling.BILINEAR), dtype=np.uint8)
                for f in ep["frames"][: ep["n_prefix"]]
            ],
            axis=0,
        )
        loop_summary = run_h6_hf_prefix_loop(
            sample_id=f"h11_{arm_key}_{tmeta['sample_id']}",
            prefix_video_path=None,
            action_condition_path=None,
            intent_text=tmeta["prompt_tiers"]["raw_minimal"],
            adapter=adapter,
            work_dir=work_dir,
            prefix_frames_count=ep["n_prefix"],
            max_rounds=max_rounds,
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
            playbook_guidance=DISTILLED_H11_PLAYBOOK,
            adaptive_router=router,
            prompt_tiers=tmeta["prompt_tiers"],
        )
        spec = HighFidelitySceneSpec.model_validate_json(Path(loop_summary["best_spec_path"]).read_text(encoding="utf-8"))

    j, auto_out, sim_pref_frames, real_fut_10hz = _evaluate_spec_with_h11_judge(
        label=f"{arm_key}_{tmeta['slug']}",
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
        f"[H11_JUDGE] {arm_key}/{tmeta['slug']} -> Grade {j.grade} ({j.composite_score:.1f}) | "
        f"Ground={j.real_video_grounding_score:.1f} | VisDyn={j.visual_dynamics_score:.1f} | "
        f"Edge={dv.edge_structure_corr:.3f} | FG_SSIM={dv.foreground_ssim:.3f} | EndCC={dv.end_state_color_corr:.3f} | "
        f"DR={pr.perturbed_success_count}/{pr.perturbed_trials} | PeakPen={pr.peak_future_penetration_mm:.1f}mm | "
        f"Prompt={_format_routing_short(loop_summary)} | Fails={j.hard_gate_failures}",
        flush=True,
    )
    eval_rec = {
        "arm_key": arm_key,
        "model_name": model_name,
        "policy": policy,
        "slug": tmeta["slug"],
        "sample_id": tmeta["sample_id"],
        "routing": loop_summary.get("prompt_routing"),
        "routing_short": _format_routing_short(loop_summary),
        "best_round": loop_summary.get("best_round"),
        "cost_usd": loop_summary.get("total_cost_usd", 0.0),
        "n_structures": len(spec.structures),
        "surface_style": spec.enclosure.surface_style,
        "judgment": j.model_dump(),
    }
    eval_cache_path.write_text(json.dumps(eval_rec, indent=2, ensure_ascii=False), encoding="utf-8")
    return {
        "eval_rec": eval_rec,
        "judgment": j,
        "spec": spec,
        "loop_summary": loop_summary,
        "auto_out": auto_out,
        "sim_pref_frames": sim_pref_frames,
        "real_fut_10hz": real_fut_10hz,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run H11_HF Flagship (gpt-6.3-astra) + 6.2-Series Adaptive Prompting Benchmark")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path(r"C:\Users\27367\.gemini\antigravity\brain\148716ee-b17b-4a71-b07d-f79c4cf43684"),
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--render-completed-only", action="store_true", help="Render dashboards/GIFs/MP4 for all completed cached runs without making new API calls.")
    args = parser.parse_args()

    load_dotenv_defaults(REPO_ROOT / ".env")
    run_root = REPO_ROOT / "harness_runs" / "h11_grounded_benchmark"
    run_root.mkdir(parents=True, exist_ok=True)
    cache_dir = REPO_ROOT / "response_cache" / "real_api"
    art_dir = args.artifacts_dir
    art_dir.mkdir(parents=True, exist_ok=True)

    # --- Part 0: Re-audit H10_HF saved worlds under hardened H11 Real-Video Grounding Judge ---
    print("=== PART 0: Re-auditing Historical H10_HF Worlds Under Hardened H11 Real-Video Grounding Judge ===", flush=True)
    part0_cache = run_root / "part0_h10_reaudit.json"
    if not args.force and part0_cache.exists():
        part0_rows = json.loads(part0_cache.read_text(encoding="utf-8"))
        print(f"  [H10->H11 Re-Audit] Loaded cached Part 0 ({len(part0_rows)} rows)", flush=True)
    else:
        part0_rows = run_part0_reaudit_h10()
        part0_cache.write_text(json.dumps(part0_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in part0_rows:
        print(
            f"  [H10->H11 Re-Audit] {r['arm']:22s} | {r['slug']:24s} -> Grade {r['grade_h11']:4s} ({r['composite_h11']:5.1f}) | "
            f"Ground={r['grounding_h11']:5.1f} | Edge={r['edge_corr']:.3f} | DR={r['dr']} | Fails={r['hard_fails']}",
            flush=True,
        )

    # Preload episodes
    eps: dict[str, dict[str, Any]] = {
        t["slug"]: _load_full_episode(REPO_ROOT / t["raw_video"], REPO_ROOT / t["raw_actions"], t["prefix_sec"])
        for t in H11_TASKS
    }

    # --- Part A: Flagship gpt-6.3-astra + H11_HF across 5 Full-Horizon Real Videos ---
    print("\n=== PART A: Flagship gpt-6.3-astra + H11_HF (Adaptive Prompting) Across 5 Real Videos ===", flush=True)
    part_a_results: dict[str, dict[str, Any]] = {}
    dash_a_rows: list[dict[str, Any]] = []
    all_mp4_frames: list[np.ndarray] = []

    for tmeta in H11_TASKS:
        slug = tmeta["slug"]
        ep = eps[slug]
        work_check = run_root / "astra63_h11_adaptive" / slug / "best_spec.json"
        if args.render_completed_only and not work_check.exists():
            print(f"[H11_HF] Skipping incomplete task in --render-completed-only mode: {slug}", flush=True)
            continue
        res = _run_or_load_arm_task(
            arm_key="astra63_h11_adaptive",
            model_name="gpt-6.3-astra",
            policy="adaptive",
            allow_esc=True,
            max_rounds=3,
            tmeta=tmeta,
            ep=ep,
            run_root=run_root,
            cache_dir=cache_dir,
            force=args.force,
        )
        part_a_results[slug] = res
        sim_fut = res["auto_out"]["frames"]
        real_fut = res["real_fut_10hz"]
        mid_i = len(sim_fut) // 2
        dash_a_rows.append(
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
        clip_frames = _save_split_gif_and_frames(
            title=tmeta["short_title"],
            ep=ep,
            sim_pref_frames=res["sim_pref_frames"],
            sim_fut_frames=sim_fut,
            real_fut_10hz=real_fut,
            auto_out=res["auto_out"],
            judgment=res["judgment"],
            routing_tag=f"Prompt:{_format_routing_short(res['loop_summary'])}",
            gif_path=art_dir / tmeta["gif_name"],
        )
        all_mp4_frames.extend(clip_frames)
        # Short pause hold on end state (0.8s)
        all_mp4_frames.extend([clip_frames[-1]] * 8)

    if dash_a_rows:
        dash_a_path = art_dir / "h11_flagship_astra_5videos_dashboard.png"
        _render_part_a_dashboard(dash_a_rows, dash_a_path)
    else:
        dash_a_path = art_dir / "h11_flagship_astra_5videos_dashboard.png"
    mp4_path = art_dir / "h11_flagship_astra_demo.mp4"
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
    print(f"[H11_HF] Saved Part A dashboard: {dash_a_path} & demo MP4: {mp4_path}", flush=True)

    # --- Part B: 6-Series Gentle Ladder & Selective Prompting A/B ---
    print("\n=== PART B: 6-Series Gentle Model Ladder (6.3-astra vs 6.2-astra vs 6.2-sol Adaptive vs 6.2-sol Fixed 0-Word) ===", flush=True)
    core_tasks = [t for t in H11_TASKS if t["slug"] in PARTB_CORE_SLUGS]
    arm_specs = [
        ("astra63_h11_adaptive", "gpt-6.3-astra (H11 Adaptive)", "gpt-6.3-astra", "adaptive", True, 3),
        ("astra62_h11_adaptive", "gpt-6.2-astra (H11 Adaptive)", "gpt-6.2-astra", "adaptive", True, 3),
        ("sol62_h11_adaptive", "gpt-6.2-sol (H11 Adaptive)", "gpt-6.2-sol", "adaptive", True, 3),
        ("sol62_h11_fixed_zero", "gpt-6.2-sol (Fixed 0-Word)", "gpt-6.2-sol", "fixed_zero", False, 2),
    ]
    grid: dict[tuple[str, str], dict[str, Any]] = {}
    part_b_records: list[dict[str, Any]] = []

    if not args.render_completed_only:
        for arm_key, arm_label, model_name, policy, allow_esc, max_r in arm_specs:
            for tmeta in core_tasks:
                slug = tmeta["slug"]
                ep = eps[slug]
                if arm_key == "astra63_h11_adaptive":
                    res = part_a_results[slug]
                else:
                    res = _run_or_load_arm_task(
                        arm_key=arm_key,
                        model_name=model_name,
                        policy=policy,
                        allow_esc=allow_esc,
                        max_rounds=max_r,
                        tmeta=tmeta,
                        ep=ep,
                        run_root=run_root,
                        cache_dir=cache_dir,
                        force=args.force,
                    )
                grid[(slug, arm_key)] = {
                    "judgment": res["judgment"],
                    "real_end_img": res["real_fut_10hz"][-1],
                    "sim_end_img": res["auto_out"]["frames"][-1],
                    "routing_short": _format_routing_short(res["loop_summary"]),
                }
                part_b_records.append(res["eval_rec"])

    dash_b_path = art_dir / "h11_6series_adaptive_prompt_dashboard.png"
    if grid and all((t["slug"], a[0]) in grid for t in core_tasks for a in arm_specs):
        _render_part_b_dashboard(
            core_tasks,
            [(a[0], a[1]) for a in arm_specs],
            grid,
            dash_b_path,
        )
        print(f"[H11_HF] Saved Part B 6-Series & Adaptive Prompting dashboard: {dash_b_path}", flush=True)

    full_summary = {
        "part0_h10_reaudit_under_h11_judge": part0_rows,
        "part_a_flagship_63_astra_5videos": [part_a_results[t["slug"]]["eval_rec"] for t in H11_TASKS if t["slug"] in part_a_results],
        "part_b_6series_adaptive_ab": part_b_records,
        "artifacts": {
            "part_a_dashboard": str(dash_a_path),
            "part_a_demo_mp4": str(mp4_path),
            "part_b_dashboard": str(dash_b_path) if dash_b_path.exists() else None,
        },
    }
    summary_path = run_root / "h11_benchmark_summary.json"
    summary_path.write_text(json.dumps(full_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[H11_HF] ALL COMPLETE! Summary saved to: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
