"""Bridge between real video prefixes / Sol 3D proxy outputs and interactive 6-field EWR worlds."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.video_tasks import VideoTaskSpec, infer_template_from_intent
from ewr.schema import (
    AgentEntity,
    DynamicsConfig,
    EWR,
    EntitiesConfig,
    ObservationConfig,
    RandomizationConfig,
    RigidObject,
    SpatialRelation,
    TableEntity,
    TaskConfig,
    VideoConditioningMeta,
)
from trajectory_harness.dynamics import Model as SolModel
from trajectory_harness.media import prefix_content
from trajectory_harness.pushing import movable_names
from trajectory_harness.replay import flush_support, quaternion as sol_euler_to_quat, vertical_extent
from trajectory_harness.schema import Trajectory as SolTrajectory

_FIXED_BODY_KEYWORDS: tuple[str, ...] = (
    "table",
    "tabletop",
    "tray",
    "work_surface",
    "floor",
    "ground",
    "platform",
    "surface",
    "wall",
    "mount",
    "background",
    "baseplate",
)


def infer_intent_direction_xy(intent_prompt: str) -> tuple[float, float]:
    """Infer an approximate tabletop XY unit direction vector from a Chinese/English intent cue."""
    text = intent_prompt.strip().lower()
    if not text:
        return (1.0, 0.0)

    # Handle turn-around phrases ("往右移动后折向左侧") by taking the clause after "折向/转向".
    for sep in ("折向", "转向", "再向", "再往"):
        if sep in text:
            text = text.split(sep)[-1]

    dx = 0.0
    dy = 0.0
    if any(tok in text for tok in ("往左", "向左", "左侧", "left")):
        dx -= 1.0
    if any(tok in text for tok in ("往右", "向右", "右侧", "right")):
        dx += 1.0
    if any(tok in text for tok in ("镜头", "近处", "向前", "toward", "camera")):
        dy -= 1.0
    if any(tok in text for tok in ("远离", "深处", "向后", "away", "back")):
        dy += 1.0

    norm = math.hypot(dx, dy)
    if norm < 1e-6:
        return (1.0, 0.0)
    return (dx / norm, dy / norm)


def encode_real_video_prefix(
    spec: VideoTaskSpec,
    *,
    sample_frames_override: int | None = None,
    max_edge: int = 640,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Decode ONLY the prefix frames of a real .mp4 video into OpenAI multimodal content blocks."""
    if not spec.video_path:
        raise ValueError(f"VideoTaskSpec '{spec.task_id}' has no video_path configured.")
    path = Path(spec.video_path)
    if not path.is_file():
        raise FileNotFoundError(f"Real video prefix not found: {path}")
    samples = sample_frames_override if sample_frames_override is not None else spec.sample_frames
    blocks, records, last_pts, aspect, _ = prefix_content(
        path,
        count=spec.prefix_frames,
        samples=samples,
        speed=spec.input_speed,
        max_edge=max_edge,
    )
    meta = {
        "video_path": str(path),
        "prefix_frames": spec.prefix_frames,
        "sampled_frames": len(records),
        "max_edge": max_edge,
        "last_pts_seconds": last_pts,
        "aspect_ratio": aspect,
    }
    return blocks, records, meta


def _clamp_size(shape: str, size: list[float]) -> list[float]:
    if shape == "box":
        return [float(np.clip(x, 0.015, 0.075)) for x in size[:3]]
    if shape == "sphere":
        return [float(np.clip(size[0], 0.016, 0.055))]
    # cylinder or capsule: [radius, half_length]
    return [
        float(np.clip(size[0], 0.014, 0.045)),
        float(np.clip(size[1], 0.016, 0.055)),
    ]


def _normalize_quat(quat_arr: np.ndarray) -> tuple[float, float, float, float]:
    norm = float(np.linalg.norm(quat_arr))
    if norm <= 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    q = quat_arr / norm
    return (float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def _body_xy_radius(shape: str, size: list[float]) -> float:
    if shape == "box":
        return float(math.hypot(size[0], size[1]))
    if shape == "sphere":
        return float(size[0])
    return float(max(size[0], size[1]))


def _is_fixed_slab(body: Any) -> bool:
    if flush_support(body):
        return True
    low = body.name.lower()
    return any(tok in low for tok in _FIXED_BODY_KEYWORDS)


def _forecast_displacement_xy(
    forecast_ewr: SolTrajectory | None,
    target_name: str,
) -> tuple[float, float] | None:
    if forecast_ewr is None:
        return None
    body = next((b for b in forecast_ewr.bodies if b.name == target_name), None)
    if body is None or len(body.poses) < 2:
        return None
    p0 = np.asarray(body.poses[0].xyz[:2], dtype=np.float64)
    p1 = np.asarray(body.poses[-1].xyz[:2], dtype=np.float64)
    delta = p1 - p0
    dist = float(np.linalg.norm(delta))
    if dist < 0.025:
        return None
    return (float(delta[0] / dist), float(delta[1] / dist))


def sol_model_to_ewr(
    sol_model: SolModel | dict[str, Any],
    *,
    task_id: str,
    intent_prompt: str = "",
    forecast_ewr: SolTrajectory | dict[str, Any] | None = None,
    source_video: VideoConditioningMeta | None = None,
    template: str | None = None,
    max_steps: int = 160,
    workspace_min: tuple[float, float, float] = (-0.30, -0.30, 0.012),
    workspace_max: tuple[float, float, float] = (0.30, 0.30, 0.30),
) -> EWR:
    """Deterministically lift a Sol 3D proxy Model (+ intent cue) into a valid interactive 6-field EWR."""
    model = sol_model if isinstance(sol_model, SolModel) else SolModel.model_validate(sol_model)
    forecast = (
        None
        if forecast_ewr is None
        else (
            forecast_ewr
            if isinstance(forecast_ewr, SolTrajectory)
            else SolTrajectory.model_validate(forecast_ewr)
        )
    )

    resolved_template = template or infer_template_from_intent(intent_prompt)
    if resolved_template == "drawer":
        # Drawer requires articulated fixtures; fall back to push if Sol model only has rigid proxies.
        resolved_template = "push"

    rigid_set = set(model.rigid_group)
    movable_set = set(movable_names(model))
    bodies_by_name = {b.name: b for b in model.scene.bodies}
    palm_body = bodies_by_name[model.rigid_group[0]]
    palm_xy_raw = np.asarray(palm_body.poses[0].xyz[:2], dtype=np.float64)

    candidate_bodies = [
        b for b in model.scene.bodies if b.name not in rigid_set and not _is_fixed_slab(b)
    ]

    # Compute centering/scaling transform from Sol world frame into interactive tabletop workspace.
    if candidate_bodies:
        pts_xy = np.array([b.poses[0].xyz[:2] for b in candidate_bodies] + [palm_xy_raw], dtype=np.float64)
        origin_xy = np.mean(pts_xy, axis=0)
        max_span = float(np.max(np.abs(pts_xy - origin_xy)))
    else:
        origin_xy = palm_xy_raw
        max_span = 0.10
    xy_scale = min(1.0, 0.16 / max_span) if max_span > 0.16 else 1.0

    def map_xy(raw_xy: tuple[float, float] | np.ndarray) -> tuple[float, float]:
        shifted = (np.asarray(raw_xy, dtype=np.float64) - origin_xy) * xy_scale
        return (
            float(np.clip(shifted[0], workspace_min[0] + 0.08, workspace_max[0] - 0.08)),
            float(np.clip(shifted[1], workspace_min[1] + 0.08, workspace_max[1] - 0.08)),
        )

    ewr_objects: list[RigidObject] = []
    for b in candidate_bodies:
        clamped_size = _clamp_size(b.shape, list(b.size))
        # Build a temporary body copy with clamped size to compute exact orientation-aware vertical_extent.
        tmp_body = b.model_copy(update={"size": clamped_size})
        hz = float(vertical_extent(tmp_body))
        quat = _normalize_quat(sol_euler_to_quat(b.poses[0].rpy))
        mx, my = map_xy(b.poses[0].xyz[:2])
        mz = float(np.clip(hz + 0.0005, workspace_min[2] + 0.002, workspace_max[2] - 0.02))
        is_movable = b.name in movable_set or (b.name in model.supported and not _is_fixed_slab(b))
        # Rolling shapes (capsule/sphere/cylinder) need realistic rolling resistance to represent plush/tabletop toys.
        obj_friction = (
            (0.55, 0.02, 0.025)
            if b.shape in {"capsule", "sphere", "cylinder"}
            else (0.45, 0.005, 0.0001)
        )
        ewr_objects.append(
            RigidObject(
                name=b.name,
                shape=b.shape,
                size=clamped_size,
                mass=0.22 if is_movable else 1.5,
                friction=obj_friction,
                init_pos=(mx, my, mz),
                init_quat=quat,
                movable=is_movable,
                rgba=(float(b.color[0]), float(b.color[1]), float(b.color[2]), 1.0),
            )
        )

    # Guarantee at least one movable tabletop object so the interactive RL world is valid and solvable.
    movable_objs = [o for o in ewr_objects if o.movable]
    if not movable_objs:
        default_obj = RigidObject(
            name="target_toy",
            shape="box",
            size=[0.026, 0.026, 0.026],
            mass=0.22,
            friction=(0.45, 0.005, 0.0001),
            init_pos=(0.0, 0.0, 0.0265),
            movable=True,
            rgba=(0.82, 0.34, 0.24, 1.0),
        )
        ewr_objects.append(default_obj)
        movable_objs = [default_obj]

    # Resolve any initial XY overlaps among tabletop objects so Layer 3 penetration stays <= 2mm.
    for i in range(len(ewr_objects)):
        for j in range(i + 1, len(ewr_objects)):
            a, b = ewr_objects[i], ewr_objects[j]
            min_sep = _body_xy_radius(a.shape, a.size) + _body_xy_radius(b.shape, b.size) + 0.015
            dx = b.init_pos[0] - a.init_pos[0]
            dy = b.init_pos[1] - a.init_pos[1]
            dist = math.hypot(dx, dy)
            if dist < min_sep:
                ux, uy = (1.0, 0.0) if dist < 1e-6 else (dx / dist, dy / dist)
                nx = float(np.clip(a.init_pos[0] + ux * min_sep, workspace_min[0] + 0.06, workspace_max[0] - 0.06))
                ny = float(np.clip(a.init_pos[1] + uy * min_sep, workspace_min[1] + 0.06, workspace_max[1] - 0.06))
                ewr_objects[j] = b.model_copy(update={"init_pos": (nx, ny, b.init_pos[2])})

    # Choose the movable object closest to the Sol palm as primary target entity.
    palm_xy = map_xy(palm_xy_raw)
    movable_objs = [o for o in ewr_objects if o.movable]
    target_obj = min(
        movable_objs,
        key=lambda o: math.hypot(o.init_pos[0] - palm_xy[0], o.init_pos[1] - palm_xy[1]),
    )

    # Determine motion direction: prefer observed Sol push displacement, else Chinese/English intent cue.
    dir_xy = _forecast_displacement_xy(forecast, target_obj.name) or infer_intent_direction_xy(intent_prompt)
    travel = 0.12 if resolved_template == "push" else 0.14
    gx = float(np.clip(target_obj.init_pos[0] + dir_xy[0] * travel, workspace_min[0] + 0.06, workspace_max[0] - 0.06))
    gy = float(np.clip(target_obj.init_pos[1] + dir_xy[1] * travel, workspace_min[1] + 0.06, workspace_max[1] - 0.06))
    # If clamping collapsed travel distance (object near boundary), flip direction along the free axis.
    if math.hypot(gx - target_obj.init_pos[0], gy - target_obj.init_pos[1]) < 0.085:
        dir_xy = (-dir_xy[0], -dir_xy[1])
        gx = float(np.clip(target_obj.init_pos[0] + dir_xy[0] * travel, workspace_min[0] + 0.06, workspace_max[0] - 0.06))
        gy = float(np.clip(target_obj.init_pos[1] + dir_xy[1] * travel, workspace_min[1] + 0.06, workspace_max[1] - 0.06))
    goal_pos = (gx, gy, target_obj.init_pos[2])

    # Place interactive agent behind the target along -dir_xy so scripted expert & RL have clear approach.
    standoff = _body_xy_radius(target_obj.shape, target_obj.size) + 0.065
    ax = float(np.clip(target_obj.init_pos[0] - dir_xy[0] * standoff, workspace_min[0] + 0.04, workspace_max[0] - 0.04))
    ay = float(np.clip(target_obj.init_pos[1] - dir_xy[1] * standoff, workspace_min[1] + 0.04, workspace_max[1] - 0.04))
    az = 0.12 if resolved_template == "pick_place" else float(np.clip(target_obj.init_pos[2], 0.025, 0.06))

    # Ensure agent does not initially collide with any tabletop object.
    for obj in ewr_objects:
        safe_d = _body_xy_radius(obj.shape, obj.size) + 0.045
        if math.hypot(ax - obj.init_pos[0], ay - obj.init_pos[1]) < safe_d and abs(az - obj.init_pos[2]) < 0.05:
            az = max(az, min(workspace_max[2] - 0.04, obj.init_pos[2] + 0.07))

    agent_kind = "cartesian_gripper" if resolved_template == "pick_place" else "cartesian_pusher"
    obs_fields = (
        ["ee_pos", "ee_vel", "gripper_width", "target_pos", "goal_delta"]
        if resolved_template == "pick_place"
        else ["ee_pos", "ee_vel", "target_pos", "goal_delta"]
    )
    table_rgba = (
        float(model.scene.floor_color[0]),
        float(model.scene.floor_color[1]),
        float(model.scene.floor_color[2]),
        1.0,
    )

    return EWR(
        entities=EntitiesConfig(
            table=TableEntity(rgba=table_rgba),
            agent=AgentEntity(
                kind=agent_kind,
                init_pos=(ax, ay, az),
                init_gripper=0.04 if agent_kind == "cartesian_gripper" else 0.035,
                workspace_min=workspace_min,
                workspace_max=workspace_max,
                max_step_delta=0.025,
            ),
            objects=ewr_objects,
            fixtures=[],
        ),
        relations=[
            SpatialRelation(subject=o.name, predicate="on", object="table") for o in ewr_objects
        ],
        dynamics=DynamicsConfig(),
        task=TaskConfig(
            task_id=task_id,
            template=resolved_template,  # type: ignore[arg-type]
            description=intent_prompt.strip() or f"Video-grounded task {task_id}",
            target_entity=target_obj.name,
            goal_pos=goal_pos,
            goal_tolerance=0.038,
            max_steps=max_steps,
            reward_type="dense",
            success_bonus=10.0,
            source_video=source_video,
        ),
        observation=ObservationConfig(fields=obs_fields, include_images=False),
        randomization=RandomizationConfig(
            object_pos_noise_xy=0.005,
            goal_pos_noise_xy=0.0,
            mass_scale_range=(0.9, 1.1),
            friction_scale_range=(0.9, 1.1),
        ),
    )


def sol_episode_to_ewr(
    episode_dir: Path | str,
    *,
    task_id: str | None = None,
    intent_prompt: str | None = None,
    video_path: str | None = None,
    video_sha256: str | None = None,
    prefix_frames: int = 6,
    cut_frame: int | None = None,
) -> EWR:
    """Load an existing Sol episode directory (history/model.json + optional forecasts/selected/ewr.json) and bridge to EWR."""
    ep = Path(episode_dir)
    model_path = ep / "history" / "model.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"Sol model checkpoint not found: {model_path}")
    raw_model = json.loads(model_path.read_text(encoding="utf-8"))

    cond_path = ep / "condition.json"
    cond = json.loads(cond_path.read_text(encoding="utf-8")) if cond_path.is_file() else {}
    resolved_id = task_id or str(cond.get("id") or ep.name)
    resolved_intent = (
        intent_prompt
        if intent_prompt is not None
        else str(cond.get("instruction", ""))
    )
    resolved_cut = cut_frame if cut_frame is not None else cond.get("cut")

    forecast_path = ep / "forecasts" / "selected" / "ewr.json"
    raw_forecast = (
        json.loads(forecast_path.read_text(encoding="utf-8"))
        if forecast_path.is_file()
        else None
    )

    meta = VideoConditioningMeta(
        video_id=resolved_id,
        video_path=video_path,
        video_sha256=video_sha256,
        prefix_frames=prefix_frames,
        cut_frame=int(resolved_cut) if resolved_cut is not None else None,
        intent_prompt=resolved_intent,
        sol_source_dir=str(ep.resolve()),
    )
    return sol_model_to_ewr(
        raw_model,
        task_id=resolved_id,
        intent_prompt=resolved_intent,
        forecast_ewr=raw_forecast,
        source_video=meta,
    )


def build_ewr_from_video_task_spec(
    spec: VideoTaskSpec,
    *,
    repaired: bool = True,
) -> EWR:
    """Build an interactive EWR from a VideoTaskSpec (bridging Sol artifacts if present, else deterministic template)."""
    if spec.sol_run_dir and (Path(spec.sol_run_dir) / "history" / "model.json").is_file():
        ewr = sol_episode_to_ewr(
            spec.sol_run_dir,
            task_id=spec.task_id,
            intent_prompt=spec.intent_prompt,
            video_path=spec.video_path,
            video_sha256=spec.video_sha256,
            prefix_frames=spec.prefix_frames,
            cut_frame=spec.cut_frame,
        )
        if not repaired and spec.category == "video_fix_clipping":
            bad_obj = ewr.entities.objects[0].model_copy(
                update={"init_pos": (ewr.entities.objects[0].init_pos[0], ewr.entities.objects[0].init_pos[1], 0.004)}
            )
            ewr = ewr.model_copy(
                update={"entities": ewr.entities.model_copy(update={"objects": [bad_obj, *ewr.entities.objects[1:]]})}
            )
        return ewr

    dir_xy = infer_intent_direction_xy(spec.intent_prompt)
    template = spec.template if spec.template in ("push", "pick_place") else "push"
    obj_half = 0.026
    obj_z = 0.004 if (not repaired and spec.category == "video_fix_clipping") else (obj_half + 0.0005)
    init_xy = (-0.04 * dir_xy[0], -0.04 * dir_xy[1])
    travel = 0.13 if template == "push" else 0.15
    gx = float(np.clip(init_xy[0] + dir_xy[0] * travel, spec.workspace_min[0] + 0.06, spec.workspace_max[0] - 0.06))
    gy = float(np.clip(init_xy[1] + dir_xy[1] * travel, spec.workspace_min[1] + 0.06, spec.workspace_max[1] - 0.06))
    if not repaired and spec.category == "video_fix_unreachable":
        gx = spec.workspace_max[0] + 0.25

    standoff = 0.095
    ax = float(np.clip(init_xy[0] - dir_xy[0] * standoff, spec.workspace_min[0] + 0.04, spec.workspace_max[0] - 0.04))
    ay = float(np.clip(init_xy[1] - dir_xy[1] * standoff, spec.workspace_min[1] + 0.04, spec.workspace_max[1] - 0.04))
    az = 0.12 if template == "pick_place" else 0.03

    meta = VideoConditioningMeta(
        video_id=spec.task_id,
        video_path=spec.video_path,
        video_sha256=spec.video_sha256,
        prefix_frames=spec.prefix_frames,
        cut_frame=spec.cut_frame,
        intent_prompt=spec.intent_prompt,
        sol_source_dir=spec.sol_run_dir,
    )
    obs_fields = (
        ["ee_pos", "ee_vel", "gripper_width", "target_pos", "goal_delta"]
        if template == "pick_place"
        else ["ee_pos", "ee_vel", "target_pos", "goal_delta"]
    )
    return EWR(
        entities=EntitiesConfig(
            table=TableEntity(),
            agent=AgentEntity(
                kind="cartesian_gripper" if template == "pick_place" else "cartesian_pusher",
                init_pos=(ax, ay, az),
                init_gripper=0.04,
                workspace_min=spec.workspace_min,
                workspace_max=spec.workspace_max,
                max_step_delta=0.025,
            ),
            objects=[
                RigidObject(
                    name="toy_object",
                    shape="box",
                    size=[obj_half, obj_half, obj_half],
                    mass=0.22,
                    friction=(0.45, 0.005, 0.0001),
                    init_pos=(init_xy[0], init_xy[1], obj_z),
                    movable=True,
                    rgba=(0.82, 0.36, 0.24, 1.0),
                )
            ],
            fixtures=[],
        ),
        relations=[SpatialRelation(subject="toy_object", predicate="on", object="table")],
        dynamics=DynamicsConfig(),
        task=TaskConfig(
            task_id=spec.task_id,
            template=template,  # type: ignore[arg-type]
            description=spec.description,
            target_entity="toy_object",
            goal_pos=(gx, gy, obj_half + 0.0005),
            goal_tolerance=0.038,
            max_steps=spec.max_steps,
            reward_type="dense",
            success_bonus=10.0,
            source_video=meta,
        ),
        observation=ObservationConfig(fields=obs_fields, include_images=False),
        randomization=RandomizationConfig(),
    )
