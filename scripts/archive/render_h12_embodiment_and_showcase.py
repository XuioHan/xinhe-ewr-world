"""Zero-cost ($0 API) local showcase renderer for the Modular High-Detail Embodiment Asset Library
+ re-render of all 5 verified H12 flagship worlds & H11-vs-H12 T5 red-can comparison with hardware-faithful arms!
"""

from __future__ import annotations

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

from scripts.run_h11_flagship_and_6series_benchmark import (
    _evaluate_spec_with_h11_judge,
    _font,
    _format_routing_short,
    _load_full_episode,
    _render_part_a_dashboard,
    _save_split_gif_and_frames,
)
from scripts.run_h12_grounded_polish_benchmark import H12_TASKS, _render_t5_before_after_board
from sim.embodiment_library import EMBODIMENT_REGISTRY
from sim.high_fidelity import (
    BinEnclosureSpec,
    CameraSpec,
    HighFidelitySceneSpec,
    HighFidelityWorld,
    MultiPartObjectSpec,
    ObjectPartSpec,
    RobotArmSpec,
)
from trajectory_harness.media import mp4_writer

ART_DIR = Path(r"C:\Users\27367\.gemini\antigravity\brain\148716ee-b17b-4a71-b07d-f79c4cf43684")


def render_embodiment_library_showcase(out_path: Path) -> None:
    """Render crisp 2x2 studio closeups of Franka Panda, Google Robot, WidowX-250, and Sawyer."""
    tw, th = 360, 270
    pad = 14
    hdr_h = 62
    cap_h = 46
    W = pad * 3 + tw * 2
    H = hdr_h + (th + cap_h + pad) * 2 + 12
    canvas = Image.new("RGB", (W, H), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)
    f_title = _font(20)
    f_sub = _font(12)
    f_card = _font(14)
    f_desc = _font(11)

    draw.text((pad, 8), "Modular High-Detail Embodiment Asset Library (sim/embodiment_library.py)", font=f_title, fill=(245, 248, 255))
    draw.text(
        (pad, 36),
        "4 Hardware-Faithful 5-DOF Articulated Models + Embodiment-Agnostic Registry (Extensible to Dexterous Hands, Quadrupeds & Menagerie Meshes)",
        font=f_sub,
        fill=(155, 212, 252),
    )

    configs = [
        ("franka", "back_right", (0.04, 0.02, 0.14), (0.30, -0.44, 0.34), (0.08, 0.06, 0.14)),
        ("google_robot", "right_front", (0.04, 0.00, 0.14), (-0.18, -0.44, 0.30), (0.10, -0.02, 0.13)),
        ("widowx", "top_center", (0.00, 0.00, 0.14), (0.28, -0.42, 0.32), (0.00, 0.08, 0.14)),
        ("sawyer", "back_center", (0.00, 0.00, 0.14), (0.32, -0.44, 0.34), (0.00, 0.08, 0.14)),
    ]

    for idx, (key, mount, ee_pos, cam_pos, cam_look) in enumerate(configs):
        prof = EMBODIMENT_REGISTRY[key]
        spec = HighFidelitySceneSpec(
            world_id=f"emb_showcase_{key}",
            robot=RobotArmSpec(
                embodiment_family=prof.family,
                robot_style=key,  # type: ignore[arg-type]
                arm_mount_side=mount,  # type: ignore[arg-type]
                kinematics_mode="articulated_fixed_base",
                init_ee_pos=ee_pos,
                init_ee_yaw_deg=-15.0,
                init_gripper_open=0.032,
                workspace_min=(-0.45, -0.45, 0.018),
                workspace_max=(0.45, 0.45, 0.44),
            ),
            enclosure=BinEnclosureSpec(
                scene_style="open_tabletop",
                surface_style="wood_grain",
                mat_rgba=(0.56, 0.46, 0.36, 1.0),
                wall_rgba=(0.24, 0.27, 0.33, 1.0),
                sky_rgb=(0.28, 0.31, 0.38),
                ambient_strength=0.48,
            ),
            camera=CameraSpec(pos=cam_pos, lookat=cam_look, fovy=44.0, width=tw, height=th),
            objects=[
                MultiPartObjectSpec(
                    name="demo_can",
                    init_pos=(0.02, -0.02, 0.0),
                    movable=True,
                    parts=[
                        ObjectPartSpec(name="body", shape="cylinder", size=[0.018, 0.036], pos=[0, 0, 0.038], rgba=[0.78, 0.14, 0.12, 1.0]),
                        ObjectPartSpec(name="rim", shape="cylinder", size=[0.017, 0.004], pos=[0, 0, 0.075], rgba=[0.78, 0.79, 0.80, 1.0]),
                    ],
                )
            ],
        )
        w = HighFidelityWorld(spec)
        w.reset(0)
        img = w.render(width=tw, height=th)

        r, c = divmod(idx, 2)
        x = pad + c * (tw + pad)
        y = hdr_h + r * (th + cap_h + pad)
        canvas.paste(Image.fromarray(img), (x, y))
        draw.rectangle([x, y + th, x + tw, y + th + cap_h], fill=(24, 30, 42))
        draw.text((x + 8, y + th + 4), f"{prof.display_name}  [{prof.gripper_style}]", font=f_card, fill=(115, 224, 168))
        desc = prof.description
        draw.text((x + 8, y + th + 24), desc[:66] + ("..." if len(desc) > 66 else ""), font=f_desc, fill=(205, 215, 230))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    print(f"[H12] Saved Embodiment Asset Library Showcase -> {out_path}", flush=True)


def rerender_h12_flagship_with_detailed_arms() -> None:
    """Re-evaluate & re-render all 5 verified flagship worlds + T5 before/after with the new detailed hardware arms ($0 API!)."""
    h11_root = REPO_ROOT / "harness_runs" / "h11_grounded_benchmark"
    h12_root = REPO_ROOT / "harness_runs" / "h12_polish_benchmark"

    # Best verified spec source for each of the 5 flagship videos:
    # (For T2, use H11's crisp 76-geom cabinet upgraded cleanly with Google Robot right_front tan-scoop hardware!)
    sources = {
        "t1_droid_marker_pot": (h12_root / "astra63_h12_adaptive" / "t1_droid_marker_pot", False),
        "t2_fractal_close_drawer": (h11_root / "astra63_h11_adaptive" / "t2_fractal_close_drawer", True),
        "t3_bridge_cheese_cloth": (h12_root / "astra63_h12_adaptive" / "t3_bridge_cheese_cloth", False),
        "t4_droid_round_pen_bowl": (h12_root / "astra63_h12_adaptive" / "t4_droid_round_pen_bowl", False),
        "t5_fractal_push_can": (h12_root / "astra63_h12_adaptive" / "t5_fractal_push_can", False),
    }

    dash_rows: list[dict[str, Any]] = []
    all_mp4_frames: list[np.ndarray] = []
    final_records: list[dict[str, Any]] = []
    t5_ep = None
    t5_h12_res = None

    for tmeta in H12_TASKS:
        slug = tmeta["slug"]
        ep = _load_full_episode(REPO_ROOT / tmeta["raw_video"], REPO_ROOT / tmeta["raw_actions"], tmeta["prefix_sec"])
        src_dir, snap_right_front = sources[slug]
        spec = HighFidelitySceneSpec.model_validate_json((src_dir / "best_spec.json").read_text(encoding="utf-8"))
        lsum = json.loads((src_dir / "h6_hf_prefix_summary.json").read_text(encoding="utf-8"))
        if snap_right_front:
            spec = copy.deepcopy(spec)
            spec.robot.arm_mount_side = "right_front"
            spec.robot.embodiment_family = "mobile_manipulator"

        j, auto_out, sim_pref, real_fut = _evaluate_spec_with_h11_judge(
            label=f"h12_emb_{slug}",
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
            f"[H12+EMB] {slug:25s} | Grade {j.grade:4s} ({j.composite_score:5.1f}) | Ground={j.real_video_grounding_score:5.1f} | "
            f"Edge={dv.edge_structure_corr:.3f} | FG={dv.foreground_ssim:.3f} | EndCC={dv.end_state_color_corr:.3f} | "
            f"IoU={dv.swept_activity_iou:.3f} | Dir={dv.motion_direction_cosine:+.2f} | DR={pr.perturbed_success_count}/5 | "
            f"Disp={auto_out['target_displacement_m']:.3f}m | DistGoal={auto_out['final_target_to_goal_xy_m']:.3f}m | "
            f"Pen={pr.peak_future_penetration_mm:.1f}mm | Fails={j.hard_gate_failures}",
            flush=True,
        )
        sim_fut = auto_out["frames"]
        mid_i = len(sim_fut) // 2
        dash_rows.append(
            {
                "title": tmeta["short_title"],
                "judgment": j,
                "routing_summary": _format_routing_short(lsum),
                "n_structures": len(spec.structures),
                "strip_imgs": [ep["frames"][0], sim_pref[0], real_fut[mid_i], sim_fut[mid_i], real_fut[-1], sim_fut[-1]],
            }
        )
        gif_name = tmeta["gif_name"] if not tmeta.get("reuse_h11") else f"h12_{slug}.gif"
        clip_frames = _save_split_gif_and_frames(
            title=tmeta["short_title"],
            ep=ep,
            sim_pref_frames=sim_pref,
            sim_fut_frames=sim_fut,
            real_fut_10hz=real_fut,
            auto_out=auto_out,
            judgment=j,
            routing_tag=f"H12+Emb:{spec.robot.robot_style}",
            gif_path=ART_DIR / gif_name,
        )
        all_mp4_frames.extend(clip_frames)
        all_mp4_frames.extend([clip_frames[-1]] * 8)
        final_records.append(
            {
                "slug": slug,
                "robot_style": spec.robot.robot_style,
                "arm_mount_side": spec.robot.arm_mount_side,
                "routing_short": _format_routing_short(lsum),
                "disp_m": round(float(auto_out["target_displacement_m"]), 4),
                "dist_goal_m": round(float(auto_out["final_target_to_goal_xy_m"]), 4),
                "judgment": j.model_dump(),
            }
        )
        if slug == "t5_fractal_push_can":
            t5_ep = ep
            t5_h12_res = (j, auto_out, sim_pref, lsum)

    dash_path = ART_DIR / "h12_flagship_astra_5videos_dashboard.png"
    _render_part_a_dashboard(dash_rows, dash_path)
    mp4_path = ART_DIR / "h12_flagship_astra_demo.mp4"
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

    # Re-render T5 Before/After Board with authentic Google Robot tan scoop paddles!
    assert t5_ep is not None and t5_h12_res is not None
    h11_t5_spec = HighFidelitySceneSpec.model_validate_json(
        (h11_root / "astra63_h11_adaptive" / "t5_fractal_push_can" / "best_spec.json").read_text(encoding="utf-8")
    )
    sol62_t5_spec = HighFidelitySceneSpec.model_validate_json(
        (h12_root / "sol62_h12_adaptive" / "t5_fractal_push_can" / "best_spec.json").read_text(encoding="utf-8")
    )
    sol62_lsum = json.loads((h12_root / "sol62_h12_adaptive" / "t5_fractal_push_can" / "h6_hf_prefix_summary.json").read_text(encoding="utf-8"))
    j_h11, ao_h11, pref_h11, _ = _evaluate_spec_with_h11_judge(
        label="h11_t5_emb", spec=h11_t5_spec, ep=t5_ep, expected_robot="google_robot", expected_skill=("push_object", "pick_and_place"), expected_scene_style="open_tabletop", render_wh=(240, 180)
    )
    j_s62, ao_s62, pref_s62, _ = _evaluate_spec_with_h11_judge(
        label="sol62_t5_emb", spec=sol62_t5_spec, ep=t5_ep, expected_robot="google_robot", expected_skill=("push_object", "pick_and_place"), expected_scene_style="open_tabletop", render_wh=(240, 180)
    )

    def _mk_row(title: str, j: Any, ao: dict[str, Any], pref_f: list[np.ndarray], rtag: str) -> dict[str, Any]:
        sf = ao["frames"]
        dv = j.dynamic_visual
        pr = j.physics_robustness
        return {
            "title": f"{title}  |  Grade {j.grade} ({j.composite_score:.1f})  |  Prompt: {rtag}",
            "sub": (
                f"Disp={ao['target_displacement_m']:.3f}m | DistToGoal={ao['final_target_to_goal_xy_m']:.3f}m | "
                f"Ground={j.real_video_grounding_score:.1f} | Edge={dv.edge_structure_corr:.3f} | DirCos={dv.motion_direction_cosine:+.2f} | "
                f"DR={pr.perturbed_success_count}/5 | PeakPen={pr.peak_future_penetration_mm:.1f}mm | Fails={j.hard_gate_failures}"
            ),
            "col": (94, 224, 152) if j.passed_strict_gate else (246, 118, 108),
            "imgs": [pref_f[0], pref_f[-1], sf[len(sf) // 2], sf[-1]],
        }

    _render_t5_before_after_board(
        t5_ep,
        [
            _mk_row("BEFORE — H11 gpt-6.3-astra (0w blind nudge -> never reached water bottle!)", j_h11, ao_h11, pref_h11, "0w(0w)"),
            _mk_row("AFTER — H12 gpt-6.3-astra + Tan-Scoop Google Robot (Full Transport)", t5_h12_res[0], t5_h12_res[1], t5_h12_res[2], _format_routing_short(t5_h12_res[3])),
            _mk_row("AFTER — H12 gpt-6.2-sol + Tan-Scoop Google Robot (Mid-Tier 6.2 Adaptive)", j_s62, ao_s62, pref_s62, _format_routing_short(sol62_lsum)),
        ],
        ART_DIR / "h12_t5_red_can_h11_vs_h12_compare.png",
    )

    out_json = h12_root / "h12_embodiment_final_summary.json"
    out_json.write_text(json.dumps({"flagship_5videos_with_embodiment_lib": final_records}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[H12+EMB] Saved all updated dashboards, MP4, GIFs, and summary -> {out_json}", flush=True)


if __name__ == "__main__":
    render_embodiment_library_showcase(ART_DIR / "h12_embodiment_asset_library_showcase.png")
    rerender_h12_flagship_with_detailed_arms()
