"""H14_HF Offline ($0 API) Visual Demo Showcase Generator.

Generates and stages under `harness_runs/h14_general_planning_assets/` and the artifact directory:
  1. 5-video Real-vs-Sim split GIFs (`t1..t5_h14.gif`) + concatenated `h14_flagship_5videos_demo.mp4`
  2. High-detail `contype=0` procedural object & drawer-handle asset gallery (`h14_object_assets_gallery.png`)
  3. Multi-stage `skill_steps[]` 2-object sequential pick-and-place GIF (`h14_multistage_chain_demo.gif`)
  4. Copies existing dashboard & T2 before/after comparison PNGs into the artifact directory.
"""

from __future__ import annotations

import copy
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_h11_flagship_and_6series_benchmark import (
    _font,
    _load_full_episode,
    _save_split_gif_and_frames,
)
from scripts.run_h12_grounded_polish_benchmark import H12_TASKS
from scripts.run_h14_general_planning_and_assets import _evaluate_spec_h14
from sim.high_fidelity import (
    BinEnclosureSpec,
    CameraSpec,
    DrawerCabinetSpec,
    HighFidelitySceneSpec,
    HighFidelityWorld,
    HollowContainerSpec,
    MultiPartObjectSpec,
    ObjectPartSpec,
    RobotArmSpec,
    SkillStepSpec,
    TaskProgramSpec,
)
from trajectory_harness.media import mp4_writer

RUN_ROOT = REPO_ROOT / "harness_runs" / "h14_general_planning_assets"
ART_DIR = Path(r"C:\Users\27367\.gemini\antigravity\brain\77872134-37a8-4d40-956c-710a3e63ea7a")


def render_5video_mp4_and_gifs() -> list[dict[str, Any]]:
    h11_root = REPO_ROOT / "harness_runs" / "h11_grounded_benchmark"
    h12_root = REPO_ROOT / "harness_runs" / "h12_polish_benchmark"
    h13_root = REPO_ROOT / "harness_runs" / "h13_menagerie_proportions"

    sources = {
        "t1_droid_marker_pot": h13_root / "astra63_h13_live" / "t1_droid_marker_pot",
        "t2_fractal_close_drawer": h11_root / "astra63_h11_adaptive" / "t2_fractal_close_drawer",
        "t3_bridge_cheese_cloth": h12_root / "astra63_h12_adaptive" / "t3_bridge_cheese_cloth",
        "t4_droid_round_pen_bowl": h13_root / "astra63_h13_live" / "t4_droid_round_pen_bowl",
        "t5_fractal_push_can": h12_root / "astra63_h12_adaptive" / "t5_fractal_push_can",
    }

    all_mp4_frames: list[np.ndarray] = []
    summaries: list[dict[str, Any]] = []
    for tmeta in H12_TASKS:
        slug = tmeta["slug"]
        ep = _load_full_episode(REPO_ROOT / tmeta["raw_video"], REPO_ROOT / tmeta["raw_actions"], tmeta["prefix_sec"])
        spec = HighFidelitySceneSpec.model_validate_json((sources[slug] / "best_spec.json").read_text(encoding="utf-8"))
        spec = copy.deepcopy(spec)
        spec.robot.use_menagerie_meshes = True
        if slug == "t2_fractal_close_drawer":
            spec.robot.arm_mount_side = "right_front"
            spec.robot.base_anchor_pos = None
            spec.robot.embodiment_family = "mobile_manipulator"
            if spec.drawer_cabinet is not None:
                spec.drawer_cabinet.handle_style = "bar_pull"

        j, auto_out, sim_pref, real_fut, pacing = _evaluate_spec_h14(
            label=f"h14_demo_{slug}",
            spec=spec,
            ep=ep,
            expected_robot=tmeta["expected_robot"],
            expected_skill=tmeta["expected_skill"],
            expected_scene_style=tmeta["expected_scene_style"],
            render_wh=(240, 180),
        )
        assert j.passed_strict_gate, f"Unexpected strict gate regression on {slug}: {j.hard_gate_failures}"
        gif_path = RUN_ROOT / f"{slug}_h14.gif"
        clip_frames = _save_split_gif_and_frames(
            title=tmeta["short_title"],
            ep=ep,
            sim_pref_frames=sim_pref,
            sim_fut_frames=auto_out["frames"],
            real_fut_10hz=real_fut,
            auto_out=auto_out,
            judgment=j,
            routing_tag=f"H14:{spec.robot.robot_style}|pace={pacing['recommended_pacing_profile']}",
            gif_path=gif_path,
        )
        all_mp4_frames.extend(clip_frames)
        all_mp4_frames.extend([clip_frames[-1]] * 8)
        summaries.append(
            {
                "slug": slug,
                "grade": j.grade,
                "score": j.composite_score,
                "dr": f"{j.physics_robustness.perturbed_success_count}/5",
                "gif_path": str(gif_path),
            }
        )
        print(f"[H14 DEMO] Rendered {gif_path.name} | Grade {j.grade} ({j.composite_score:.1f}) | DR={j.physics_robustness.perturbed_success_count}/5", flush=True)

    mp4_path = RUN_ROOT / "h14_flagship_5videos_demo.mp4"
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
    print(f"[H14 DEMO] Saved 5-video MP4 -> {mp4_path} ({len(all_mp4_frames)} frames)", flush=True)
    return summaries


def render_object_assets_gallery() -> Path:
    # Left panel: tabletop gallery of high-detail contype=0 procedural objects & containers
    spec_table = HighFidelitySceneSpec(
        world_id="h14_assets_table_gallery",
        robot=RobotArmSpec(
            robot_style="franka",
            arm_mount_side="back_right",
            use_menagerie_meshes=True,
            init_ee_pos=(0.24, 0.16, 0.30),
        ),
        enclosure=BinEnclosureSpec(
            scene_style="open_tabletop",
            surface_style="butcher_block",
            mat_rgba=(0.56, 0.40, 0.26, 1.0),
            wall_rgba=(0.74, 0.74, 0.76, 1.0),
            ambient_strength=0.52,
        ),
        camera=CameraSpec(pos=(0.0, -0.44, 0.30), lookat=(0.0, 0.04, 0.05), fovy=46.0, width=480, height=360),
        containers=[
            HollowContainerSpec(name="ceramic_mug", init_pos=(-0.18, 0.13, 0.0), outer_radius=0.048, wall_thickness=0.005, height=0.078, rgba=(0.86, 0.84, 0.80, 1.0), asset_preset="mug"),
            HollowContainerSpec(name="small_bowl", init_pos=(0.0, 0.15, 0.0), outer_radius=0.062, wall_thickness=0.005, height=0.052, rgba=(0.90, 0.89, 0.87, 1.0), asset_preset="bowl"),
            HollowContainerSpec(name="steel_pot", init_pos=(0.18, 0.13, 0.0), outer_radius=0.068, wall_thickness=0.005, height=0.082, rgba=(0.56, 0.58, 0.62, 1.0), asset_preset="pot"),
        ],
        objects=[
            MultiPartObjectSpec(
                name="water_bottle",
                init_pos=(-0.17, -0.02, 0.058),
                movable=True,
                asset_preset="bottle",
                parts=[ObjectPartSpec(name="body", shape="cylinder", size=[0.022, 0.056], rgba=[0.72, 0.84, 0.94, 0.82])],
            ),
            MultiPartObjectSpec(
                name="coke_can",
                init_pos=(-0.05, -0.04, 0.054),
                movable=True,
                asset_preset="can",
                parts=[ObjectPartSpec(name="body", shape="cylinder", size=[0.028, 0.052], rgba=[0.80, 0.11, 0.09, 1.0])],
            ),
            MultiPartObjectSpec(
                name="blue_pen",
                init_pos=(0.06, -0.04, 0.010),
                init_euler_deg=(0.0, 0.0, 18.0),
                movable=True,
                asset_preset="pen",
                parts=[ObjectPartSpec(name="barrel", shape="cylinder", size=[0.007, 0.055], euler=[0.0, 90.0, 0.0], rgba=[0.12, 0.30, 0.82, 1.0])],
            ),
            MultiPartObjectSpec(
                name="table_cup",
                init_pos=(0.18, -0.03, 0.044),
                movable=True,
                asset_preset="cup",
                parts=[ObjectPartSpec(name="body", shape="cylinder", size=[0.036, 0.042], rgba=[0.28, 0.54, 0.62, 1.0])],
            ),
        ],
        task_program=TaskProgramSpec(skill_type="pick_up", target_object="coke_can", lift_z=0.20, horizon_sec=2.0),
    )
    w_tbl = HighFidelityWorld(spec_table)
    w_tbl.reset(0)
    img_left = w_tbl.render(width=480, height=360)

    # Right panel: drawer_cabinet with bar_pull handle + bottle + google_robot Menagerie CAD foreground mount
    spec_cab = HighFidelitySceneSpec(
        world_id="h14_assets_drawer_gallery",
        robot=RobotArmSpec(
            robot_style="google_robot",
            arm_mount_side="right_front",
            embodiment_family="mobile_manipulator",
            use_menagerie_meshes=True,
            init_ee_pos=(0.19, -0.18, 0.19),
            workspace_min=(-0.45, -0.45, 0.018),
            workspace_max=(0.45, 0.45, 0.44),
        ),
        enclosure=BinEnclosureSpec(
            scene_style="drawer_cabinet",
            surface_style="matte",
            mat_rgba=(0.56, 0.53, 0.50, 1.0),
            wall_rgba=(0.46, 0.44, 0.42, 1.0),
            ambient_strength=0.50,
        ),
        camera=CameraSpec(pos=(-0.18, -0.62, 0.44), lookat=(0.02, 0.06, 0.16), fovy=44.0, width=480, height=360),
        drawer_cabinet=DrawerCabinetSpec(
            base_pos=(0.0, 0.14, 0.15),
            size=(0.19, 0.14, 0.15),
            drawer_yaw_deg=-8.0,
            active_tier="middle",
            handle_style="bar_pull",
            init_qpos=0.14,
            cabinet_rgba=(0.66, 0.63, 0.58, 1.0),
            drawer_front_rgba=(0.76, 0.72, 0.67, 1.0),
            handle_rgba=(0.18, 0.18, 0.20, 1.0),
        ),
        objects=[
            MultiPartObjectSpec(
                name="water_bottle",
                init_pos=(-0.06, 0.14, 0.305),
                movable=False,
                asset_preset="bottle",
                parts=[ObjectPartSpec(name="body", shape="cylinder", size=[0.022, 0.055], rgba=[0.74, 0.85, 0.94, 0.86])],
            )
        ],
        task_program=TaskProgramSpec(skill_type="close_drawer", horizon_sec=3.8),
    )
    w_cab = HighFidelityWorld(spec_cab)
    w_cab.reset(0)
    img_right = w_cab.render(width=480, height=360)

    pad = 14
    hdr_h = 62
    lbl_h = 30
    W = 480 * 2 + pad * 3
    H = hdr_h + lbl_h + 360 + pad + 18
    canvas = Image.new("RGB", (W, H), (14, 18, 26))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 10), "H14_HF Lightweight Procedural Object & Handle Visual Asset Library (contype=0, mass=0)", font=_font(18), fill=(245, 248, 255))
    draw.text(
        (pad, 36),
        "Pure-Python inline revolved meshes + parametric trims: zero Git binary bloat, zero inertia/CoM perturbation, H13 realistic proportions preserved",
        font=_font(12),
        fill=(155, 212, 252),
    )

    panels = [
        (pad, "Tabletop Assets: mug (C-handle) · bowl · pot · bottle (revolved shoulder) · can (pull-tab/rims) · pen (clip/nib) · cup", img_left),
        (pad * 2 + 480, "Drawer Cabinet bar_pull Handle + bottle + Google Robot Menagerie CAD (right_front 0.34, -0.34, 0.0)", img_right),
    ]
    for x0, title, arr in panels:
        draw.rectangle([x0, hdr_h, x0 + 480, hdr_h + lbl_h - 3], fill=(26, 33, 46))
        draw.text((x0 + 8, hdr_h + 7), title, font=_font(11), fill=(240, 214, 118))
        canvas.paste(Image.fromarray(arr), (x0, hdr_h + lbl_h))

    out_path = RUN_ROOT / "h14_object_assets_gallery.png"
    canvas.save(out_path)
    print(f"[H14 DEMO] Saved asset gallery -> {out_path}", flush=True)
    return out_path


def render_multistage_chain_gif() -> Path:
    spec = HighFidelitySceneSpec(
        world_id="h14_demo_two_obj_chain",
        robot=RobotArmSpec(
            robot_style="franka",
            arm_mount_side="back_right",
            kinematics_mode="articulated_fixed_base",
            use_menagerie_meshes=True,
            init_ee_pos=(0.04, 0.02, 0.22),
            workspace_min=(-0.45, -0.45, 0.018),
            workspace_max=(0.45, 0.45, 0.44),
        ),
        enclosure=BinEnclosureSpec(
            scene_style="open_tabletop",
            surface_style="wood_grain",
            mat_rgba=(0.64, 0.50, 0.36, 1.0),
            ambient_strength=0.50,
        ),
        camera=CameraSpec(pos=(0.0, -0.48, 0.36), lookat=(0.0, 0.04, 0.04), fovy=48.0, width=320, height=240),
        objects=[
            MultiPartObjectSpec(
                name="red_block",
                init_pos=(-0.10, -0.02, 0.020),
                mass=0.10,
                movable=True,
                asset_preset="none",
                parts=[ObjectPartSpec(name="core", shape="box", size=[0.016, 0.016, 0.018], rgba=[0.82, 0.20, 0.18, 1.0])],
            ),
            MultiPartObjectSpec(
                name="blue_block",
                init_pos=(0.10, -0.02, 0.020),
                mass=0.10,
                movable=True,
                asset_preset="none",
                parts=[ObjectPartSpec(name="core", shape="box", size=[0.016, 0.016, 0.018], rgba=[0.18, 0.34, 0.84, 1.0])],
            ),
        ],
        task_program=TaskProgramSpec(
            skill_type="pick_and_place",
            target_object="red_block",
            goal_pos=(-0.08, 0.12, 0.018),
            lift_z=0.18,
            goal_tolerance=0.055,
            horizon_sec=6.4,
            skill_steps=[
                SkillStepSpec(
                    skill_type="pick_and_place",
                    target_object="red_block",
                    goal_pos=(-0.08, 0.12, 0.018),
                    lift_z=0.18,
                    goal_tolerance=0.055,
                    duration_ratio=1.0,
                    label="move_red",
                ),
                SkillStepSpec(
                    skill_type="pick_and_place",
                    target_object="blue_block",
                    goal_pos=(0.08, 0.12, 0.018),
                    lift_z=0.18,
                    goal_tolerance=0.055,
                    duration_ratio=1.0,
                    label="move_blue",
                ),
            ],
        ),
    )
    world = HighFidelityWorld(spec)
    out = world.rollout_autonomous_task([], future_duration_sec=6.4, future_fps=10.0, render=True, width=320, height=240, check_replay=False)
    assert out["task_success"] is True and all(r["success"] for r in out["step_results"]), f"Chain failed: {out['step_results']}"

    pil_frames: list[Image.Image] = []
    f_hdr = _font(12)
    f_sub = _font(11)
    for fi, (arr, ph) in enumerate(zip(out["frames"], out["phase_labels"])):
        im = Image.fromarray(arr).convert("RGB")
        canvas = Image.new("RGB", (320, 280), (14, 18, 26))
        draw = ImageDraw.Draw(canvas)
        step_txt = "Step 1/2: red_block -> (-0.08, 0.12)" if ph.startswith("S1:") else ("Step 2/2: blue_block -> (+0.08, 0.12)" if ph.startswith("S2:") else "Init")
        col = (245, 130, 120) if ph.startswith("S1:") else ((120, 192, 255) if ph.startswith("S2:") else (230, 235, 245))
        draw.text((8, 4), f"H14 skill_steps[] Multi-Stage Chain | t={fi*0.1:.1f}s", font=f_hdr, fill=(245, 248, 255))
        draw.text((8, 21), f"{step_txt} | {ph}", font=f_sub, fill=col)
        canvas.paste(im, (0, 40))
        pil_frames.append(canvas)

    out_path = RUN_ROOT / "h14_multistage_chain_demo.gif"
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=100, loop=0)
    print(f"[H14 DEMO] Saved multi-stage chain GIF -> {out_path} ({len(pil_frames)} frames, task_success=True)", flush=True)
    return out_path


def stage_artifacts() -> None:
    ART_DIR.mkdir(parents=True, exist_ok=True)
    to_copy = (
        "h14_flagship_5videos_dashboard.png",
        "h14_t2_before_after_compare.png",
        "h14_object_assets_gallery.png",
        "t2_fractal_close_drawer_h14.gif",
        "h14_multistage_chain_demo.gif",
        "h14_flagship_5videos_demo.mp4",
    )
    for name in to_copy:
        src = RUN_ROOT / name
        dst = ART_DIR / name
        assert src.is_file(), f"Missing expected showcase asset: {src}"
        shutil.copy2(src, dst)
        print(f"[H14 DEMO] Staged {name} -> {dst}", flush=True)


def main() -> None:
    RUN_ROOT.mkdir(parents=True, exist_ok=True)
    render_5video_mp4_and_gifs()
    render_object_assets_gallery()
    render_multistage_chain_gif()
    stage_artifacts()


if __name__ == "__main__":
    main()
