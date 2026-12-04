"""Offscreen MuJoCo renderer generating MP4, GIF, storyboards, and repair comparison demos."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from benchmarks.loader import load_all_tasks, load_selection_tasks
from ewr.serialization import ewr_from_json
from sim.policies import make_expert_policy
from sim.templates import build_ewr_from_task_spec
from sim.world import MuJoCoWorld

WORLD_BANK_DIR = ROOT_DIR / "world_bank"
WORLD_BANK_HIDDEN_DIR = ROOT_DIR / "world_bank_hidden"
WORLD_BANK_HARD_DIR = ROOT_DIR / "world_bank_hard"
OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

CAMERA_PRESETS: dict[str, dict[str, object]] = {
    "push_01": {
        "lookat": [0.05, 0.0, 0.03],
        "distance": 0.56,
        "azimuth": 135.0,
        "elevation": -28.0,
    },
    "pick_place_01": {
        "lookat": [0.01, 0.02, 0.05],
        "distance": 0.62,
        "azimuth": 135.0,
        "elevation": -28.0,
    },
    "drawer_01": {
        "lookat": [0.0, 0.06, 0.06],
        "distance": 0.62,
        "azimuth": 145.0,
        "elevation": -25.0,
    },
    "push_fix_clipping": {
        "lookat": [0.0, 0.0, 0.018],
        "distance": 0.34,
        "azimuth": 140.0,
        "elevation": -14.0,
    },
    "push_fix_unreachable": {
        "lookat": [0.24, 0.0, 0.02],
        "distance": 1.15,
        "azimuth": 115.0,
        "elevation": -36.0,
    },
    "drawer_open_and_close": {
        "lookat": [0.0, 0.06, 0.06],
        "distance": 0.64,
        "azimuth": 145.0,
        "elevation": -25.0,
    },
    "hidden_drawer_then_place": {
        "lookat": [-0.03, 0.04, 0.06],
        "distance": 0.68,
        "azimuth": 140.0,
        "elevation": -26.0,
    },
    "hidden_clear_then_drawer": {
        "lookat": [0.04, 0.06, 0.06],
        "distance": 0.68,
        "azimuth": 142.0,
        "elevation": -26.0,
    },
    "drawer_fix_handle_out": {
        "lookat": [0.0, 0.24, 0.05],
        "distance": 0.92,
        "azimuth": 135.0,
        "elevation": -28.0,
    },
    "pick_over_barrier": {
        "lookat": [0.0, 0.0, 0.05],
        "distance": 0.60,
        "azimuth": 135.0,
        "elevation": -28.0,
    },
    "stack_two_cubes": {
        "lookat": [-0.01, 0.0, 0.05],
        "distance": 0.58,
        "azimuth": 135.0,
        "elevation": -27.0,
    },
    "push_around_barrier": {
        "lookat": [0.01, 0.05, 0.03],
        "distance": 0.64,
        "azimuth": 135.0,
        "elevation": -30.0,
    },
}


def _make_camera(preset_name: str) -> mujoco.MjvCamera:
    cfg = CAMERA_PRESETS[preset_name]
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.lookat[:] = cfg["lookat"]
    cam.distance = float(cfg["distance"])
    cam.azimuth = float(cfg["azimuth"])
    cam.elevation = float(cfg["elevation"])
    return cam


def _add_studio_skybox_and_lighting(world: MuJoCoWorld) -> None:
    """Boost headlight and rebuild model with a clean studio skybox for crisp visuals."""
    xml = world.mjcf_xml.replace(
        "<asset>",
        '<asset>\n    <texture type="skybox" builtin="gradient" rgb1="0.90 0.94 0.98" rgb2="0.72 0.79 0.87" width="256" height="256"/>',
        1,
    )
    world.mjcf_xml = xml
    world.model = mujoco.MjModel.from_xml_string(xml)
    world.data = mujoco.MjData(world.model)
    world.model.vis.headlight.ambient[:] = [0.35, 0.35, 0.35]
    world.model.vis.headlight.diffuse[:] = [0.75, 0.75, 0.75]


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _annotate_frame(
    rgb: np.ndarray,
    *,
    title: str,
    subtitle: str,
    phase_label: str | None = None,
    badge_text: str | None = None,
    badge_color: tuple[int, int, int] = (34, 139, 34),
) -> np.ndarray:
    img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(img, "RGBA")
    font_title = _load_font(17)
    font_sub = _load_font(13)

    box_h = 84 if phase_label else 62
    draw.rectangle([(10, 10), (415, 10 + box_h)], fill=(18, 24, 34, 200))
    draw.text((18, 14), title, fill=(245, 248, 255, 255), font=font_title)
    draw.text((18, 38), subtitle, fill=(195, 212, 232, 255), font=font_sub)
    if phase_label:
        draw.text((18, 58), phase_label, fill=(255, 224, 130, 255), font=font_sub)

    if badge_text:
        draw.rectangle([(450, 10), (630, 46)], fill=(*badge_color, 225))
        draw.text((462, 18), badge_text, fill=(255, 255, 255, 255), font=font_title)

    return np.asarray(img)


def _resolve_ewr_path(task_id: str) -> Path:
    for base_dir in (WORLD_BANK_DIR, WORLD_BANK_HIDDEN_DIR, WORLD_BANK_HARD_DIR):
        candidate = base_dir / task_id / "ewr.json"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"Could not find ewr.json for '{task_id}' in {WORLD_BANK_DIR}, {WORLD_BANK_HIDDEN_DIR}, or {WORLD_BANK_HARD_DIR}"
    )


def _stage_label(ewr, stage_idx: int, is_succ: bool) -> str | None:
    if not ewr.task.stages:
        return None
    n = len(ewr.task.stages)
    if is_succ or stage_idx >= n:
        return f"Phase {n}/{n}: {ewr.task.stages[-1].stage_id} (Done)"
    return f"Phase {stage_idx + 1}/{n}: {ewr.task.stages[stage_idx].stage_id}"


def _update_stage_goal_visibility(world: MuJoCoWorld, stage_idx: int, is_succ: bool) -> None:
    stages = world.ewr.task.stages
    if not stages:
        return
    active_idx = -1 if is_succ else stage_idx
    for idx, st in enumerate(stages):
        if st.goal_pos is not None:
            sid = mujoco.mj_name2id(
                world.model, mujoco.mjtObj.mjOBJ_SITE, f"goal_site_{st.stage_id}"
            )
            if sid >= 0:
                world.model.site_rgba[sid, 3] = 0.45 if idx == active_idx else 0.0


def render_task_demo(task_id: str) -> tuple[list[np.ndarray], dict[str, object]]:
    ewr_path = _resolve_ewr_path(task_id)
    ewr = ewr_from_json(ewr_path.read_text(encoding="utf-8"))
    world = MuJoCoWorld(ewr, apply_randomization=False)
    _add_studio_skybox_and_lighting(world)
    world.reset(0)

    expert = make_expert_policy(ewr)
    expert.reset()

    cam = _make_camera(task_id)
    renderer = mujoco.Renderer(world.model, height=480, width=640)

    frames: list[np.ndarray] = []
    stage_history: list[int] = [0]
    obs = world.get_policy_observation()
    dist0 = world._compute_goal_distance()

    _update_stage_goal_visibility(world, 0, False)
    renderer.update_scene(world.data, camera=cam)
    frames.append(
        _annotate_frame(
            renderer.render(),
            title=f"Demo: {task_id} ({ewr.task.template})",
            subtitle=f"Step 0/{ewr.task.max_steps} | Goal Dist: {dist0:.4f} m",
            phase_label=_stage_label(ewr, 0, False),
        )
    )

    solved_step: int | None = None
    final_dist = dist0
    for step_idx in range(1, ewr.task.max_steps + 1):
        act = expert.act(obs)
        obs, _, _, _, info = world.step(act)
        final_dist = float(info["goal_distance"])
        is_succ = bool(info["is_success"])
        cur_stage = int(info["stage_idx"])
        stage_history.append(cur_stage)

        _update_stage_goal_visibility(world, cur_stage, is_succ)
        renderer.update_scene(world.data, camera=cam)
        solved_frame = _annotate_frame(
            renderer.render(),
            title=f"Demo: {task_id} ({ewr.task.template})",
            subtitle=(
                f"Solved at step {step_idx} | Goal Dist: {final_dist:.4f} m"
                if is_succ
                else f"Step {step_idx}/{ewr.task.max_steps} | Goal Dist: {final_dist:.4f} m"
            ),
            phase_label=_stage_label(ewr, cur_stage, is_succ),
            badge_text="SUCCESS" if is_succ else None,
            badge_color=(28, 150, 68),
        )
        frames.append(solved_frame)

        if is_succ and solved_step is None:
            solved_step = step_idx
            if ewr.task.template == "push":
                # Freeze solved pose for push tasks to avoid pusher momentum overshoot.
                for _ in range(12):
                    stage_history.append(len(ewr.task.stages))
                    frames.append(solved_frame.copy())
            else:
                settle_act = np.array(
                    [0.0, 0.0, 0.0, -1.0 if ewr.entities.agent.kind == "cartesian_gripper" else 0.0],
                    dtype=np.float64,
                )
                for _ in range(12):
                    world.step(settle_act)
                    stage_history.append(len(ewr.task.stages))
                    _update_stage_goal_visibility(world, len(ewr.task.stages), True)
                    renderer.update_scene(world.data, camera=cam)
                    frames.append(
                        _annotate_frame(
                            renderer.render(),
                            title=f"Demo: {task_id} ({ewr.task.template})",
                            subtitle=f"Solved at step {solved_step} | Goal Dist: {world._compute_goal_distance():.4f} m",
                            phase_label=_stage_label(ewr, len(ewr.task.stages), True),
                            badge_text="SUCCESS",
                            badge_color=(28, 150, 68),
                        )
                    )
            break

    renderer.close()

    mp4_path = OUTPUT_DIR / f"{task_id}_demo.mp4"
    gif_path = OUTPUT_DIR / f"{task_id}_demo.gif"
    imageio.mimsave(str(mp4_path), frames, fps=30, macro_block_size=1)
    imageio.mimsave(str(gif_path), frames[::2], fps=15, loop=0)

    n = len(frames)
    if ewr.task.stages:
        p1_idx = next((i for i, st in enumerate(stage_history) if st >= 1), n // 3)
        p2_mid_idx = min(n - 1, (p1_idx + (solved_step or (n - 1))) // 2)
        key_indices = [0, p1_idx, p2_mid_idx, n - 1]
    else:
        key_indices = [0, n // 3, (2 * n) // 3, n - 1]

    keyframes = [frames[i] for i in key_indices]
    stats = {
        "task_id": task_id,
        "frames": n,
        "solved_step": solved_step,
        "final_dist": final_dist,
        "mp4": str(mp4_path),
        "gif": str(gif_path),
    }
    return keyframes, stats


def render_repair_comparison() -> Path:
    tasks = {t.task_id: t for t in load_all_tasks()}
    spec = tasks["push_fix_clipping"]
    cam = _make_camera("push_fix_clipping")

    panels: list[np.ndarray] = []
    configs = [
        (
            build_ewr_from_task_spec(spec, repaired=False),
            "Round 1: Initial EWR (Faulty)",
            "init_pos.z = 0.005 -> Penetration 20.0 mm",
            "FAIL: geometry",
            (196, 44, 44),
        ),
        (
            ewr_from_json(_resolve_ewr_path("push_fix_clipping").read_text(encoding="utf-8")),
            "Round 2: Repaired EWR (WorldBank)",
            "init_pos.z = 0.025 -> Penetration 0.0 mm",
            "PASS: repaired",
            (28, 150, 68),
        ),
    ]

    for ewr, title, sub, badge, color in configs:
        world = MuJoCoWorld(ewr, apply_randomization=False)
        _add_studio_skybox_and_lighting(world)
        world.reset(0)
        renderer = mujoco.Renderer(world.model, height=480, width=640)
        renderer.update_scene(world.data, camera=cam)
        rgb = renderer.render()
        renderer.close()
        panels.append(
            _annotate_frame(rgb, title=title, subtitle=sub, badge_text=badge, badge_color=color)
        )

    combined = np.concatenate(panels, axis=1)
    out_path = OUTPUT_DIR / "repair_comparison.png"
    Image.fromarray(combined).save(out_path)
    return out_path


def render_repairs_trio_comparison() -> Path:
    """Build 3x2 comparison sheet for clipping, unreachable goal, and drawer handle out."""
    tasks = {t.task_id: t for t in load_selection_tasks(include_hidden=False)}
    trio_specs = [
        (
            "push_fix_clipping",
            "Round 1 FAIL (geometry): block init_pos.z=0.005 (-20mm clipping)",
            "Round 2 PASS: raised init_pos.z=0.025 (0.0mm clipping)",
        ),
        (
            "push_fix_unreachable",
            "Round 1 FAIL (geometry): goal_pos x=0.65 > workspace_max=0.30",
            "Round 2 PASS: relocated goal_pos x=0.16 inside workspace",
        ),
        (
            "drawer_fix_handle_out",
            "Round 1 FAIL (geometry): base_pos y=0.52 (handle outside 0.30)",
            "Round 2 PASS: moved base_pos y=0.18 (handle inside workspace)",
        ),
    ]

    rows: list[np.ndarray] = []
    for task_id, fail_sub, pass_sub in trio_specs:
        spec = tasks[task_id]
        cam = _make_camera(task_id)
        pair_configs = [
            (
                build_ewr_from_task_spec(spec, repaired=False),
                f"{task_id} | Round 1",
                fail_sub,
                "FAIL: geometry",
                (196, 44, 44),
            ),
            (
                ewr_from_json(_resolve_ewr_path(task_id).read_text(encoding="utf-8")),
                f"{task_id} | Round 2",
                pass_sub,
                "PASS: repaired",
                (28, 150, 68),
            ),
        ]
        panels: list[np.ndarray] = []
        for ewr, title, sub, badge, color in pair_configs:
            world = MuJoCoWorld(ewr, apply_randomization=False)
            _add_studio_skybox_and_lighting(world)
            world.reset(0)
            renderer = mujoco.Renderer(world.model, height=480, width=640)
            renderer.update_scene(world.data, camera=cam)
            rgb = renderer.render()
            renderer.close()
            panels.append(
                _annotate_frame(rgb, title=title, subtitle=sub, badge_text=badge, badge_color=color)
            )
        rows.append(np.concatenate(panels, axis=1))

    grid = np.concatenate(rows, axis=0)
    out_path = OUTPUT_DIR / "repairs_trio_comparison.png"
    Image.fromarray(grid).save(out_path)
    return out_path


def build_storyboard(rows: list[list[np.ndarray]], filename: str = "all_demos_storyboard.png") -> Path:
    thumb_w, thumb_h = 320, 240
    row_imgs = []
    for row in rows:
        thumbs = [
            np.asarray(Image.fromarray(f).resize((thumb_w, thumb_h), Image.Resampling.LANCZOS))
            for f in row
        ]
        row_imgs.append(np.concatenate(thumbs, axis=1))
    grid = np.concatenate(row_imgs, axis=0)
    out_path = OUTPUT_DIR / filename
    Image.fromarray(grid).save(out_path)
    return out_path


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Render MuJoCo offline demos.")
    parser.add_argument(
        "--force-all",
        action="store_true",
        help="Re-render existing base/multistage/repair demos in addition to hard_tasks.",
    )
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    base_ids = ("push_01", "pick_place_01", "drawer_01")
    if args.force_all or not (OUTPUT_DIR / "all_demos_storyboard.png").exists():
        base_rows: list[list[np.ndarray]] = []
        for task_id in base_ids:
            keyframes, stats = render_task_demo(task_id)
            base_rows.append(keyframes)
            print(
                f"[{task_id}] solved_step={stats['solved_step']} "
                f"final_dist={stats['final_dist']:.4f}m "
                f"frames={stats['frames']} -> {stats['mp4']}"
            )
        print(f"Storyboard saved: {build_storyboard(base_rows, 'all_demos_storyboard.png')}")

    multi_ids = ("drawer_open_and_close", "hidden_drawer_then_place", "hidden_clear_then_drawer")
    if args.force_all or not (OUTPUT_DIR / "multistage_composite_storyboard.png").exists():
        multi_rows: list[list[np.ndarray]] = []
        for task_id in multi_ids:
            keyframes, stats = render_task_demo(task_id)
            multi_rows.append(keyframes)
            print(
                f"[{task_id}] solved_step={stats['solved_step']} "
                f"final_dist={stats['final_dist']:.4f}m "
                f"frames={stats['frames']} -> {stats['mp4']}"
            )
        print(
            f"Multistage storyboard saved: {build_storyboard(multi_rows, 'multistage_composite_storyboard.png')}"
        )

    if args.force_all or not (OUTPUT_DIR / "repair_comparison.png").exists():
        print(f"Repair comparison saved: {render_repair_comparison()}")
    if args.force_all or not (OUTPUT_DIR / "repairs_trio_comparison.png").exists():
        print(f"Repairs trio comparison saved: {render_repairs_trio_comparison()}")

    hard_rows: list[list[np.ndarray]] = []
    for task_id in ("pick_over_barrier", "stack_two_cubes", "push_around_barrier"):
        keyframes, stats = render_task_demo(task_id)
        hard_rows.append(keyframes)
        print(
            f"[{task_id}] solved_step={stats['solved_step']} "
            f"final_dist={stats['final_dist']:.4f}m "
            f"frames={stats['frames']} -> {stats['mp4']}"
        )

    hard_storyboard_path = build_storyboard(hard_rows, "hard_tasks_storyboard.png")
    print(f"Hard tasks storyboard saved: {hard_storyboard_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
