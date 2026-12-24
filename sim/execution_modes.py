"""Action-condition injection and aligned dual execution engines (animation vs physics)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from benchmarks.dataset_schema import ActionConditionSequence, CameraCalibration
from ewr.schema import EWR
from sim.world import MuJoCoWorld

ExecutionMode = Literal["physics_engine", "animation_engine"]


class ExecutionCondition(BaseModel):
    """Unified execution condition shared by animation_engine and physics_engine."""

    model_config = ConfigDict(extra="forbid")

    mode: ExecutionMode = "physics_engine"
    seed: int = 0
    fps: float = Field(default=10.0, gt=0.0)
    action_sequence: list[list[float]] = Field(default_factory=list)
    action_condition_path: str | None = None
    camera_calibration: CameraCalibration | None = None
    horizon_steps: int | None = Field(default=None, ge=1)
    render_frames: bool = False
    contact_force_threshold: float = Field(default=0.05, ge=0.0)
    penetration_limit_m: float = Field(default=0.005, gt=0.0)
    apply_randomization: bool = False


class RolloutContactEvent(BaseModel):
    """Unified contact event tuple recorded by both engines."""

    model_config = ConfigDict(extra="forbid")

    timestamp: float
    step: int
    body_a: str
    body_b: str
    normal_force: float = Field(ge=0.0)


class UnifiedRolloutRecord(BaseModel):
    """Uniform rollout schema emitted by both animation_engine and physics_engine."""

    model_config = ConfigDict(extra="forbid")

    task_id: str
    mode: ExecutionMode
    seed: int
    fps: float
    timestamps: list[float]
    ee_positions: list[list[float]]
    ee_velocities: list[list[float]]
    object_positions: dict[str, list[list[float]]]
    object_velocities: dict[str, list[list[float]]]
    fixture_qpos: dict[str, list[float]]
    contact_events: list[RolloutContactEvent]
    invariant_violations: list[str]
    constraint_violation_rate: float = Field(ge=0.0, le=1.0)
    penetration_rate: float = Field(ge=0.0, le=1.0)
    out_of_bounds_rate: float = Field(ge=0.0, le=1.0)
    divergence_rate: float = Field(ge=0.0, le=1.0)
    max_penetration: float = Field(ge=0.0)
    success: bool
    failure: bool
    rendered_frame_count: int = 0
    rendered_frames_dir: str | None = None
    camera_calibrated: bool = False


def load_action_condition(path: Path | str) -> ActionConditionSequence:
    """Load and validate an ActionConditionSequence JSON file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Action condition file not found: {p}")
    return ActionConditionSequence.model_validate_json(p.read_text(encoding="utf-8"))


def _resolve_actions(condition: ExecutionCondition) -> list[list[float]]:
    if condition.action_sequence:
        actions = [list(map(float, row)) for row in condition.action_sequence]
    elif condition.action_condition_path:
        seq = load_action_condition(condition.action_condition_path)
        actions = [list(map(float, row)) for row in seq.actions]
    else:
        actions = []

    if condition.horizon_steps is not None:
        if len(actions) >= condition.horizon_steps:
            actions = actions[: condition.horizon_steps]
        elif actions:
            last = actions[-1]
            actions = actions + [list(last) for _ in range(condition.horizon_steps - len(actions))]
        else:
            actions = [[0.0, 0.0, 0.0, 0.0] for _ in range(condition.horizon_steps)]
    return actions


def _render_topdown_rgb(
    ee_pos: np.ndarray,
    obj_positions: dict[str, list[float]],
    goal_pos: tuple[float, float, float] | None,
    *,
    width: int = 160,
    height: int = 160,
) -> np.ndarray:
    """Headless deterministic RGB renderer driven directly by world state."""
    img = np.full((height, width, 3), (218, 212, 200), dtype=np.uint8)
    img[::16, :] = (200, 194, 182)
    img[:, ::16] = (200, 194, 182)

    def to_px(xyz: np.ndarray | list[float] | tuple[float, float, float]) -> tuple[int, int]:
        u = int(np.clip((float(xyz[0]) + 0.30) / 0.60 * (width - 1), 6, width - 7))
        v = int(np.clip((0.30 - float(xyz[1])) / 0.60 * (height - 1), 6, height - 7))
        return u, v

    def draw_box(u: int, v: int, r: int, color: tuple[int, int, int]) -> None:
        img[max(0, v - r) : min(height, v + r), max(0, u - r) : min(width, u + r)] = color

    if goal_pos is not None:
        gu, gv = to_px(goal_pos)
        draw_box(gu, gv, 9, (50, 185, 80))
    for name in sorted(obj_positions.keys()):
        ou, ov = to_px(obj_positions[name])
        draw_box(ou, ov, 7, (55, 130, 225))
    eu, ev = to_px(ee_pos)
    draw_box(eu, ev, 5, (225, 70, 55))
    return img


class DualEngineExecutor:
    """Execute the same EWR under animation_engine or physics_engine with aligned contract."""

    def __init__(self, ewr: EWR) -> None:
        self.ewr = ewr

    def _extract_contacts(
        self,
        world: MuJoCoWorld,
        *,
        timestamp: float,
        step_idx: int,
        force_threshold: float,
        kinematic_mode: bool,
    ) -> list[RolloutContactEvent]:
        events: list[RolloutContactEvent] = []
        ncon = int(world.data.ncon)
        for ci in range(ncon):
            con = world.data.contact[ci]
            ba = (
                mujoco.mj_id2name(
                    world.model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    int(world.model.geom_bodyid[con.geom1]),
                )
                or "world"
            )
            bb = (
                mujoco.mj_id2name(
                    world.model,
                    mujoco.mjtObj.mjOBJ_BODY,
                    int(world.model.geom_bodyid[con.geom2]),
                )
                or "world"
            )
            if kinematic_mode:
                dist = float(con.dist)
                if dist <= 0.002:
                    est_force = max(force_threshold, abs(dist) * 100.0)
                    events.append(
                        RolloutContactEvent(
                            timestamp=round(timestamp, 6),
                            step=step_idx,
                            body_a=ba,
                            body_b=bb,
                            normal_force=float(est_force),
                        )
                    )
            else:
                force = np.zeros(6, dtype=np.float64)
                mujoco.mj_contactForce(world.model, world.data, ci, force)
                nf = float(abs(force[0]))
                if nf >= force_threshold:
                    events.append(
                        RolloutContactEvent(
                            timestamp=round(timestamp, 6),
                            step=step_idx,
                            body_a=ba,
                            body_b=bb,
                            normal_force=nf,
                        )
                    )
        return events

    def run(
        self,
        condition: ExecutionCondition,
        *,
        render_output_dir: Path | str | None = None,
    ) -> UnifiedRolloutRecord:
        world = MuJoCoWorld(self.ewr, apply_randomization=condition.apply_randomization)
        world.reset(condition.seed)
        actions = _resolve_actions(condition)
        fps = float(condition.fps)

        obj_names = sorted(world._obj_meta.keys())
        fix_names = sorted(world._fix_meta.keys())

        timestamps: list[float] = []
        ee_positions: list[list[float]] = []
        ee_velocities: list[list[float]] = []
        obj_positions: dict[str, list[list[float]]] = {n: [] for n in obj_names}
        obj_velocities: dict[str, list[list[float]]] = {n: [] for n in obj_names}
        fixture_qpos: dict[str, list[float]] = {n: [] for n in fix_names}
        contact_events: list[RolloutContactEvent] = []
        violations_all: list[str] = []

        penetration_steps = 0
        oob_steps = 0
        divergence_steps = 0
        violation_steps = 0
        max_pen_seen = 0.0

        frames_dir: Path | None = None
        rendered_count = 0
        if condition.render_frames and render_output_dir is not None:
            frames_dir = Path(render_output_dir)
            frames_dir.mkdir(parents=True, exist_ok=True)

        prev_ee: np.ndarray | None = None
        prev_objs: dict[str, np.ndarray] = {}

        def record_frame(step_idx: int, timestamp: float) -> None:
            nonlocal prev_ee, rendered_count, max_pen_seen
            nonlocal penetration_steps, oob_steps, divergence_steps, violation_steps
            st = world.get_state()
            ee_cur = np.asarray(st["ee_pos"], dtype=np.float64)
            if prev_ee is None:
                ee_vel = np.zeros(3, dtype=np.float64)
            else:
                ee_vel = (ee_cur - prev_ee) * fps
            prev_ee = ee_cur.copy()

            timestamps.append(round(timestamp, 6))
            ee_positions.append([float(x) for x in ee_cur])
            ee_velocities.append([float(x) for x in ee_vel])

            for n in obj_names:
                cur_p = np.asarray(st["object_positions"][n], dtype=np.float64)
                if n not in prev_objs:
                    vel_p = np.zeros(3, dtype=np.float64)
                else:
                    vel_p = (cur_p - prev_objs[n]) * fps
                prev_objs[n] = cur_p.copy()
                obj_positions[n].append([float(x) for x in cur_p])
                obj_velocities[n].append([float(x) for x in vel_p])

            for n in fix_names:
                fixture_qpos[n].append(float(st["fixture_qpos"][n]))

            contact_events.extend(
                self._extract_contacts(
                    world,
                    timestamp=timestamp,
                    step_idx=step_idx,
                    force_threshold=condition.contact_force_threshold,
                    kinematic_mode=(condition.mode == "animation_engine"),
                )
            )

            ok, step_viols = world.check_invariants()
            step_pen = float(st["max_penetration"])
            max_pen_seen = max(max_pen_seen, step_pen)
            is_pen = step_pen > condition.penetration_limit_m
            is_oob = any("escaped workspace" in v or "fell below table" in v for v in step_viols)
            is_div = any(
                ("non-finite" in v) or ("explosion" in v) or ("excessive contact" in v)
                for v in step_viols
            ) or not all(math.isfinite(x) for x in ee_cur)

            if is_pen:
                penetration_steps += 1
                step_viols = list(step_viols) + [
                    f"penetration {step_pen:.5f}m > {condition.penetration_limit_m:.5f}m"
                ]
            if is_oob:
                oob_steps += 1
            if is_div:
                divergence_steps += 1
            if (not ok) or is_pen or is_oob or is_div:
                violation_steps += 1
                violations_all.extend(step_viols)

            if frames_dir is not None:
                rgb = _render_topdown_rgb(ee_cur, st["object_positions"], self.ewr.task.goal_pos)
                Image.fromarray(rgb).save(frames_dir / f"frame_{step_idx:04d}.png")
                rendered_count += 1

        # Record initial state t=0 aligned across both modes.
        record_frame(0, 0.0)

        agent = self.ewr.entities.agent
        wmin = np.asarray(agent.workspace_min, dtype=np.float64)
        wmax = np.asarray(agent.workspace_max, dtype=np.float64)

        for idx, raw_act in enumerate(actions, start=1):
            act = np.asarray(raw_act, dtype=np.float64).reshape(-1)
            if act.shape[0] < 3:
                raise ValueError(f"action[{idx - 1}] must have >=3 dims, got {act.shape}")
            act = np.clip(act, -1.0, 1.0)

            if condition.mode == "physics_engine":
                world.step(act)
            else:
                # Kinematic animation_engine: advances EE directly without dynamics integration.
                cur_ee = np.array(
                    [float(world.data.qpos[q]) for q in world._ee_joint_qadr], dtype=np.float64
                )
                next_ee = np.clip(cur_ee + act[:3] * agent.max_step_delta, wmin, wmax)
                for ax_i, qadr in enumerate(world._ee_joint_qadr):
                    world.data.qpos[qadr] = next_ee[ax_i]
                    world.data.qvel[world._ee_joint_vadr[ax_i]] = (next_ee[ax_i] - cur_ee[ax_i]) * fps
                if world._has_gripper:
                    grip_cmd = float(act[3]) if act.shape[0] >= 4 else 1.0
                    width = 0.002 + 0.5 * (grip_cmd + 1.0) * (0.045 - 0.002)
                    for qadr in world._finger_qadr:
                        world.data.qpos[qadr] = width
                world._step_count += 1
                mujoco.mj_forward(world.model, world.data)

            record_frame(idx, idx / fps)

        n_frames = max(1, len(timestamps))
        calib_flag = bool(condition.camera_calibration and condition.camera_calibration.calibrated)
        return UnifiedRolloutRecord(
            task_id=self.ewr.task.task_id,
            mode=condition.mode,
            seed=condition.seed,
            fps=fps,
            timestamps=timestamps,
            ee_positions=ee_positions,
            ee_velocities=ee_velocities,
            object_positions=obj_positions,
            object_velocities=obj_velocities,
            fixture_qpos=fixture_qpos,
            contact_events=contact_events,
            invariant_violations=sorted(set(violations_all)),
            constraint_violation_rate=violation_steps / n_frames,
            penetration_rate=penetration_steps / n_frames,
            out_of_bounds_rate=oob_steps / n_frames,
            divergence_rate=divergence_steps / n_frames,
            max_penetration=max_pen_seen,
            success=world.is_success(),
            failure=world.is_failure(),
            rendered_frame_count=rendered_count,
            rendered_frames_dir=str(frames_dir) if frames_dir is not None else None,
            camera_calibrated=calib_flag,
        )
