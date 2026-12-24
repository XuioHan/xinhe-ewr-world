"""High-fidelity multi-part MuJoCo scene schema, MJCF compiler, and action-conditioned runtime.

Completely additive module (does NOT modify frozen ewr/schema.py, sim/world.py,
validators/pipeline.py, or harness/promote.py).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from typing import Any, Literal

import mujoco
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ewr.schema import FORBIDDEN_OBS_FIELDS
from harness.hf_constants import (
    CLOSE_DRAWER_HANDLE_STANDOFF_EXTRA_M,
    FLAT_SUPPORT_MAX_HEIGHT_M,
    FLAT_SUPPORT_MIN_SPAN_M,
    MAX_GOAL_Z_MISMATCH_M,
    MAX_INITIAL_VISUAL_CLIP_OBJECT_MM,
    MAX_INITIAL_VISUAL_CLIP_TABLE_MM,
    MAX_VISUAL_CLIP_ARM_MM,
    MOBILE_MANIPULATOR_RIGHT_FRONT_ANCHOR,
    MOBILE_MANIPULATOR_SHOULDER_Z_M,
    PACING_GAMMA_MAX,
    PACING_GAMMA_MIN,
)
from sim.embodiment_library import (
    EmbodimentFamily,
    add_detailed_finger_visuals,
    add_detailed_forearm_geoms,
    add_detailed_gripper_housing,
    add_detailed_pedestal_geoms,
    add_detailed_turret_geoms,
    add_detailed_upper_arm_geoms,
    add_detailed_wrist_pitch_geoms,
    add_embodiment_materials,
    add_menagerie_mesh_assets,
)
from sim.object_asset_library import (
    DrawerHandleStyle,
    ObjectAssetPreset,
    add_container_visual_details,
    add_drawer_handle_visuals,
    add_object_asset_materials,
    add_object_visual_details,
)


class CameraSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pos: tuple[float, float, float] = (0.0, -0.56, 0.42)
    lookat: tuple[float, float, float] = (0.0, 0.04, 0.04)
    fovy: float = Field(default=48.0, ge=25.0, le=85.0)
    width: int = Field(default=320, ge=64, le=640)
    height: int = Field(default=240, ge=48, le=480)


class BinEnclosureSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_style: Literal["enclosed_bin", "open_tabletop", "drawer_cabinet"] = "enclosed_bin"
    table_shape: Literal["rect", "round"] = "rect"
    surface_style: Literal["matte", "wood_grain", "butcher_block", "mottled_gray", "stovetop"] = "matte"
    table_yaw_deg: float = Field(default=0.0, ge=-85.0, le=85.0)
    mat_size: tuple[float, float, float] = (0.28, 0.24, 0.02)
    mat_rgba: tuple[float, float, float, float] = (0.64, 0.65, 0.67, 1.0)
    wall_rgba: tuple[float, float, float, float] = (0.62, 0.50, 0.36, 1.0)
    rim_rgba: tuple[float, float, float, float] = (0.48, 0.38, 0.27, 1.0)
    outer_table_rgba: tuple[float, float, float, float] = (0.26, 0.27, 0.29, 1.0)
    sky_rgb: tuple[float, float, float] = (0.58, 0.57, 0.55)
    ambient_strength: float = Field(default=0.42, ge=0.1, le=0.9)
    use_checker_floor: bool = False
    wall_height: float = Field(default=0.115, ge=0.04, le=0.30)
    wall_tilt_deg: float = Field(default=26.0, ge=0.0, le=45.0)
    has_corner_tape: bool = True
    has_side_trays: bool = True


class DrawerCabinetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_pos: tuple[float, float, float] = (0.0, 0.14, 0.14)
    size: tuple[float, float, float] = (0.19, 0.14, 0.14)
    drawer_yaw_deg: float = Field(default=0.0, ge=-60.0, le=60.0)
    cabinet_rgba: tuple[float, float, float, float] = (0.76, 0.74, 0.70, 1.0)
    drawer_front_rgba: tuple[float, float, float, float] = (0.83, 0.81, 0.77, 1.0)
    handle_rgba: tuple[float, float, float, float] = (0.22, 0.22, 0.25, 1.0)
    active_tier: Literal["top", "middle", "bottom"] = "bottom"
    handle_style: DrawerHandleStyle = "bar_pull"
    init_qpos: float = Field(default=0.14, ge=0.0, le=0.22)
    slide_range: tuple[float, float] = (0.0, 0.22)


class HollowContainerSpec(BaseModel):
    """Smooth 16-segment open-top hollow cylindrical pot, pan, or bowl."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    init_pos: tuple[float, float, float] = (0.08, 0.05, 0.0)
    outer_radius: float = Field(default=0.058, ge=0.025, le=0.18)
    wall_thickness: float = Field(default=0.006, ge=0.003, le=0.025)
    height: float = Field(default=0.075, ge=0.018, le=0.20)
    rgba: tuple[float, float, float, float] = (0.58, 0.59, 0.61, 1.0)
    specular: float = Field(default=0.62, ge=0.0, le=1.0)
    shininess: float = Field(default=0.58, ge=0.0, le=1.0)
    has_handles: bool = False
    handle_length: float = Field(default=0.0, ge=0.0, le=0.22)
    handle_yaw_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    segments: int = Field(default=16, ge=8, le=24)
    asset_preset: ObjectAssetPreset = "auto"


class SkillStepSpec(BaseModel):
    """Single primitive step inside an optional multi-stage `TaskProgramSpec.skill_steps[]` chain."""

    model_config = ConfigDict(extra="forbid")

    skill_type: Literal[
        "pick_and_place",
        "pick_up",
        "close_drawer",
        "open_drawer",
        "push_object",
        "sweep_waypoints",
        "retract",
        "wait",
    ] = "pick_and_place"
    target_object: str | None = None
    destination_object: str | None = None
    goal_pos: tuple[float, float, float] | None = None
    lift_z: float | None = Field(default=None, ge=0.06, le=0.36)
    goal_tolerance: float | None = Field(default=None, ge=0.015, le=0.14)
    duration_ratio: float = Field(default=1.0, gt=0.05, le=10.0)
    label: str = ""


class TaskProgramSpec(BaseModel):
    """Structured purposeful manipulation goal executed autonomously by closed-loop MuJoCo physics."""

    model_config = ConfigDict(extra="forbid")

    skill_type: Literal["pick_and_place", "pick_up", "close_drawer", "open_drawer", "push_object", "sweep_waypoints"] = "sweep_waypoints"
    target_object: str | None = None
    destination_object: str | None = None
    goal_pos: tuple[float, float, float] | None = None
    lift_z: float = Field(default=0.17, ge=0.06, le=0.36)
    goal_tolerance: float = Field(default=0.048, ge=0.015, le=0.14)
    horizon_sec: float = Field(default=5.0, gt=0.5, le=15.0)
    skill_steps: list[SkillStepSpec] = Field(default_factory=list)
    pacing_profile: Literal["auto_prefix", "uniform", "front_loaded", "back_loaded"] = "auto_prefix"
    active_phase_window: tuple[float, float] | None = None

    @field_validator("active_phase_window")
    @classmethod
    def _validate_active_phase_window(cls, v: tuple[float, float] | None) -> tuple[float, float] | None:
        if v is None:
            return None
        lo, hi = float(v[0]), float(v[1])
        if not (0.0 <= lo < hi <= 1.0):
            raise ValueError(f"active_phase_window must satisfy 0.0 <= lo < hi <= 1.0, got {v}")
        return (lo, hi)


class RobotArmSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    embodiment_family: EmbodimentFamily = "fixed_base_arm"
    robot_style: Literal["sawyer", "franka", "widowx", "google_robot"] = "sawyer"
    arm_mount_side: Literal["back_center", "back_right", "back_left", "right_front", "top_center"] = "back_center"
    kinematics_mode: Literal["articulated_fixed_base", "cartesian_floating"] = "articulated_fixed_base"
    use_menagerie_meshes: bool = True
    base_anchor_pos: tuple[float, float, float] | None = None
    init_ee_pos: tuple[float, float, float] = (-0.02, 0.02, 0.085)
    init_ee_yaw_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    init_gripper_open: float = Field(default=0.030, ge=0.004, le=0.048)
    workspace_min: tuple[float, float, float] = (-0.28, -0.24, 0.018)
    workspace_max: tuple[float, float, float] = (0.28, 0.24, 0.32)
    action_scale_xyz: tuple[float, float, float] = (1.0, 1.0, 0.5)
    # Signed 1-indexed axis map from raw action [dx, dy, dz] -> world [X, Y, Z].
    # Example: (1, 2, 3) identity; (-2, 1, 3) maps raw[0]->-Y, raw[1]->+X, raw[2]->+Z.
    action_axis_map: tuple[int, int, int] = (1, 2, 3)
    action_yaw_scale: float = Field(default=0.6, ge=-3.0, le=3.0)

    @field_validator("action_axis_map")
    @classmethod
    def _validate_axis_map(cls, v: tuple[int, int, int]) -> tuple[int, int, int]:
        abs_axes = [abs(int(x)) for x in v]
        if sorted(abs_axes) != [1, 2, 3]:
            raise ValueError(f"action_axis_map must be a signed permutation of (1,2,3), got {v}")
        return (int(v[0]), int(v[1]), int(v[2]))


class ObjectPartSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    shape: Literal["box", "sphere", "cylinder", "capsule", "ellipsoid"] = "box"
    size: list[float] = Field(min_length=1, max_length=3)
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    euler: tuple[float, float, float] = (0.0, 0.0, 0.0)
    rgba: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1.0)
    specular: float = Field(default=0.22, ge=0.0, le=1.0)
    shininess: float = Field(default=0.28, ge=0.0, le=1.0)

    @field_validator("size")
    @classmethod
    def _validate_size(cls, v: list[float]) -> list[float]:
        out = [float(x) for x in v]
        if any((not math.isfinite(x) or x <= 0.001) for x in out):
            raise ValueError(f"part size entries must be finite and > 0.001, got {v}")
        return out


class MultiPartObjectSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    init_pos: tuple[float, float, float]
    init_euler_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mass: float = Field(default=0.18, ge=0.08, le=10.0)
    friction: tuple[float, float, float] = (0.55, 0.008, 0.0005)
    movable: bool = True
    parts: list[ObjectPartSpec] = Field(min_length=1)
    asset_preset: ObjectAssetPreset = "auto"


class FutureWaypointSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    t_sec: float = Field(gt=0.0, le=15.0)
    ee_pos: tuple[float, float, float]
    ee_yaw_deg: float = Field(default=0.0, ge=-180.0, le=180.0)
    gripper_open: float = Field(default=0.032, ge=0.004, le=0.048)
    phase_label: str = ""


class StaticStructureSpec(BaseModel):
    """Static visual/architectural room context (dividers, side benches, shelves, backsplashes, floors).
    Compiled with contype=0/conaffinity=0 so rich background faithfulness never injects spurious collisions."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    shape: Literal["box", "cylinder"] = "box"
    pos: tuple[float, float, float] = (0.0, 0.35, 0.15)
    euler: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size: list[float] = Field(min_length=2, max_length=3)
    rgba: tuple[float, float, float, float] = (0.55, 0.50, 0.44, 1.0)
    specular: float = Field(default=0.14, ge=0.0, le=1.0)
    shininess: float = Field(default=0.18, ge=0.0, le=1.0)

    @field_validator("size")
    @classmethod
    def _validate_struct_size(cls, v: list[float]) -> list[float]:
        out = [float(x) for x in v]
        if any((not math.isfinite(x) or x <= 0.002) for x in out):
            raise ValueError(f"structure size entries must be finite and > 0.002, got {v}")
        return out


class HighFidelitySceneSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    world_id: str = Field(min_length=1)
    scene_summary: str = ""
    robot: RobotArmSpec
    enclosure: BinEnclosureSpec = Field(default_factory=BinEnclosureSpec)
    drawer_cabinet: DrawerCabinetSpec | None = None
    containers: list[HollowContainerSpec] = Field(default_factory=list)
    structures: list[StaticStructureSpec] = Field(default_factory=list)
    camera: CameraSpec = Field(default_factory=CameraSpec)
    objects: list[MultiPartObjectSpec] = Field(min_length=1)
    task_program: TaskProgramSpec | None = None
    future_motion_plan: list[FutureWaypointSpec] = Field(default_factory=list)
    timestep: float = Field(default=0.0015, ge=0.0005, le=0.005)
    frame_skip: int = Field(default=10, ge=1, le=50)


def _fmt(vals: tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{float(x):.5f}" for x in vals)


def _camera_xyaxes(pos: tuple[float, float, float], lookat: tuple[float, float, float]) -> str:
    """Compute upright MuJoCo camera xyaxes looking from pos toward lookat with world +Z up."""
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(lookat, dtype=np.float64)
    fwd = t - p
    fnorm = float(np.linalg.norm(fwd))
    if fnorm < 1e-6:
        fwd = np.array([0.0, 1.0, -0.5], dtype=np.float64)
    else:
        fwd = fwd / fnorm
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(fwd, world_up))) > 0.98:
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(fwd, world_up)
    right = right / max(float(np.linalg.norm(right)), 1e-8)
    up = np.cross(right, fwd)
    up = up / max(float(np.linalg.norm(up)), 1e-8)
    return _fmt([right[0], right[1], right[2], up[0], up[1], up[2]])


def _euler_deg_to_rot(euler_deg: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = [math.radians(float(a)) for a in euler_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rot_x @ rot_y @ rot_z


def _part_z_half_extent(part: ObjectPartSpec, body_rot: np.ndarray) -> float:
    r_part = body_rot @ _euler_deg_to_rot(part.euler)
    r2 = r_part[2, :]
    s = part.size
    if part.shape == "sphere":
        return float(s[0])
    if part.shape in ("box", "ellipsoid"):
        sx = float(s[0])
        sy = float(s[1]) if len(s) > 1 else sx
        sz = float(s[2]) if len(s) > 2 else sy
        if part.shape == "box":
            return abs(r2[0]) * sx + abs(r2[1]) * sy + abs(r2[2]) * sz
        return float(math.sqrt((r2[0] * sx) ** 2 + (r2[1] * sy) ** 2 + (r2[2] * sz) ** 2))
    # cylinder or capsule: [radius, half_length] along local Z
    rad = float(s[0])
    hl = float(s[1]) if len(s) > 1 else rad
    if part.shape == "capsule":
        return abs(r2[2]) * hl + rad
    return abs(r2[2]) * hl + rad * math.sqrt(max(0.0, 1.0 - r2[2] ** 2))


def _sanitize_part_size(shape: str, size: list[float]) -> list[float]:
    if shape == "sphere":
        return [float(np.clip(size[0], 0.005, 0.12))]
    if shape in ("capsule", "cylinder"):
        r = float(np.clip(size[0], 0.004, 0.09))
        hl = float(np.clip(size[1] if len(size) > 1 else r, 0.004, 0.14))
        return [r, hl]
    sx = float(np.clip(size[0], 0.004, 0.18))
    sy = float(np.clip(size[1] if len(size) > 1 else sx, 0.004, 0.18))
    sz = float(np.clip(size[2] if len(size) > 2 else sy, 0.003, 0.12))
    return [sx, sy, sz]


def _compute_grounded_z(obj: MultiPartObjectSpec, table_top_z: float = 0.0) -> float:
    rot = _euler_deg_to_rot(obj.init_euler_deg)
    min_local_z = 0.0
    for p in obj.parts:
        clean_p = p.model_copy(update={"size": _sanitize_part_size(p.shape, p.size)})
        center_z = float((rot @ np.asarray(clean_p.pos, dtype=np.float64))[2])
        hz = _part_z_half_extent(clean_p, rot)
        min_local_z = min(min_local_z, center_z - hz)
    required_z = table_top_z - min_local_z + 0.0005
    return max(float(obj.init_pos[2]), required_z)


def _resolve_arm_kinematics_params(spec: HighFidelitySceneSpec) -> tuple[tuple[float, float, float], float, float, float, float]:
    """Return fixed-base pedestal anchor (bx, by, bz), shoulder height z_sh, L1, L2, h_wrist."""
    if spec.robot.base_anchor_pos is not None:
        base = (float(spec.robot.base_anchor_pos[0]), float(spec.robot.base_anchor_pos[1]), float(spec.robot.base_anchor_pos[2]))
    else:
        if spec.enclosure.scene_style == "enclosed_bin":
            mx, my, _mz = spec.enclosure.mat_size
            wh = float(spec.enclosure.wall_height)
            tilt_rad = math.radians(abs(float(spec.enclosure.wall_tilt_deg)))
            wall_flare = wh * math.sin(tilt_rad)
            x_clear = max(0.34, float(mx) + 0.145 + wall_flare)
            y_clear = max(0.34, float(my) + 0.165 + wall_flare)
            mount_map = {
                "back_right": (x_clear, y_clear, 0.0),
                "back_left": (-x_clear, y_clear, 0.0),
                "right_front": (x_clear, -max(0.34, float(my) + 0.14 + wall_flare), 0.0),
                "top_center": (0.0, y_clear + 0.04, 0.0),
                "back_center": (0.0, y_clear + 0.04, 0.0),
            }
        else:
            mount_map = {
                "back_right": (0.34, 0.34, 0.0),
                "back_left": (-0.34, 0.34, 0.0),
                "right_front": MOBILE_MANIPULATOR_RIGHT_FRONT_ANCHOR,
                "top_center": (0.0, 0.36, 0.0),
                "back_center": (0.0, 0.40, 0.0),
            }
        base = mount_map.get(spec.robot.arm_mount_side, (0.0, 0.40, 0.0))
    if spec.robot.arm_mount_side == "right_front" and spec.robot.robot_style == "google_robot":
        z_sh = MOBILE_MANIPULATOR_SHOULDER_Z_M
    else:
        z_sh = 0.38 if spec.enclosure.scene_style == "drawer_cabinet" else 0.34
    l1 = 0.40
    l2 = 0.38
    h_wrist = 0.088
    return base, z_sh, l1, l2, h_wrist


def _add_fixed_base_articulated_arm(
    worldbody: ET.Element,
    actuator: ET.Element,
    spec: HighFidelitySceneSpec,
    *,
    menagerie_active: bool = False,
) -> ET.Element:
    """Build a true FIXED-BASE 5-DOF articulated robot arm bolted permanently to a pedestal in worldbody.

    Kinematic chain:
      worldbody -> arm_base_pedestal (FIXED, immobile)
        -> arm_turret (arm_j1_base_yaw, Z hinge)
          -> arm_upper_link (arm_j2_shoulder_pitch, Y hinge, length L1)
            -> arm_forearm_link (arm_j3_elbow_pitch, Y hinge, length L2)
              -> arm_wrist_pitch_link (arm_j4_wrist_pitch, Y hinge, drops h_wrist)
                -> ee_yaw_link (arm_j5_wrist_yaw, Z hinge, mounts gripper & fingers)
    """
    base_pos, z_sh, l1, l2, h_wrist = _resolve_arm_kinematics_params(spec)
    rstyle = spec.robot.robot_style

    # 1. Fixed base pedestal bolted permanently to worldbody (hardware-faithful per embodiment!)
    ped = ET.SubElement(worldbody, "body", {"name": "arm_base_pedestal", "pos": _fmt(base_pos)})
    add_detailed_pedestal_geoms(ped, rstyle, z_sh, menagerie_active=menagerie_active)

    # 2. J1 Shoulder Turret (Base Yaw around +Z)
    turret = ET.SubElement(ped, "body", {"name": "arm_turret", "pos": _fmt((0.0, 0.0, z_sh)), "gravcomp": "1"})
    ET.SubElement(turret, "inertial", {"pos": "0 0 0", "mass": "0.35", "diaginertia": "0.002 0.002 0.002"})
    ET.SubElement(turret, "joint", {"name": "arm_j1_base_yaw", "type": "hinge", "axis": "0 0 1", "range": "-360 360", "damping": "4.0", "armature": "0.06"})
    ET.SubElement(actuator, "position", {"name": "act_arm_j1", "joint": "arm_j1_base_yaw", "kp": "900", "kv": "75", "forcerange": "-260 260", "ctrlrange": "-6.28318 6.28318"})
    add_detailed_turret_geoms(turret, rstyle)

    # 3. J2 Upper Arm (Shoulder Pitch around +Y, length L1 along +X)
    upper = ET.SubElement(turret, "body", {"name": "arm_upper_link", "pos": "0 0 0", "gravcomp": "1"})
    ET.SubElement(upper, "inertial", {"pos": _fmt((l1 * 0.5, 0.0, 0.0)), "mass": "0.45", "diaginertia": "0.004 0.006 0.006"})
    ET.SubElement(upper, "joint", {"name": "arm_j2_shoulder_pitch", "type": "hinge", "axis": "0 1 0", "range": "-160 160", "damping": "4.5", "armature": "0.08"})
    ET.SubElement(actuator, "position", {"name": "act_arm_j2", "joint": "arm_j2_shoulder_pitch", "kp": "1100", "kv": "88", "forcerange": "-320 320", "ctrlrange": "-2.7925 2.7925"})
    add_detailed_upper_arm_geoms(upper, rstyle, l1)

    # 4. J3 Forearm (Elbow Pitch around +Y, length L2 along +X)
    forearm = ET.SubElement(upper, "body", {"name": "arm_forearm_link", "pos": _fmt((l1, 0.0, 0.0)), "gravcomp": "1"})
    ET.SubElement(forearm, "inertial", {"pos": _fmt((l2 * 0.5, 0.0, 0.0)), "mass": "0.35", "diaginertia": "0.003 0.005 0.005"})
    ET.SubElement(forearm, "joint", {"name": "arm_j3_elbow_pitch", "type": "hinge", "axis": "0 1 0", "range": "-170 170", "damping": "3.8", "armature": "0.06"})
    ET.SubElement(actuator, "position", {"name": "act_arm_j3", "joint": "arm_j3_elbow_pitch", "kp": "950", "kv": "76", "forcerange": "-260 260", "ctrlrange": "-2.9670 2.9670"})
    add_detailed_forearm_geoms(forearm, rstyle, l2)

    # 5. J4 Wrist Pitch (levels gripper vertically straight down when q2+q3+q4 = 0)
    wrist_p = ET.SubElement(forearm, "body", {"name": "arm_wrist_pitch_link", "pos": _fmt((l2, 0.0, 0.0)), "gravcomp": "1"})
    ET.SubElement(wrist_p, "inertial", {"pos": _fmt((0.0, 0.0, -h_wrist * 0.5)), "mass": "0.20", "diaginertia": "0.001 0.001 0.001"})
    ET.SubElement(wrist_p, "joint", {"name": "arm_j4_wrist_pitch", "type": "hinge", "axis": "0 1 0", "range": "-170 170", "damping": "2.4", "armature": "0.04"})
    ET.SubElement(actuator, "position", {"name": "act_arm_j4", "joint": "arm_j4_wrist_pitch", "kp": "880", "kv": "68", "forcerange": "-180 180", "ctrlrange": "-2.9670 2.9670"})
    add_detailed_wrist_pitch_geoms(wrist_p, rstyle)

    # 6. J5 Wrist Yaw (rotates parallel gripper around vertical world Z)
    ee_yaw_body = ET.SubElement(wrist_p, "body", {"name": "ee_yaw_link", "pos": _fmt((0.0, 0.0, -h_wrist)), "gravcomp": "1"})
    ET.SubElement(ee_yaw_body, "inertial", {"pos": "0 0 0.03", "mass": "0.22", "diaginertia": "0.0008 0.0008 0.0008"})
    ET.SubElement(ee_yaw_body, "joint", {"name": "arm_j5_wrist_yaw", "type": "hinge", "axis": "0 0 1", "range": "-360 360", "damping": "1.8", "armature": "0.02"})
    ET.SubElement(actuator, "position", {"name": "act_arm_j5", "joint": "arm_j5_wrist_yaw", "kp": "420", "kv": "34", "forcerange": "-120 120", "ctrlrange": "-6.28318 6.28318"})
    ET.SubElement(ee_yaw_body, "site", {"name": "ee_site", "pos": "0 0 0", "size": "0.004", "rgba": "0 0 0 0"})
    add_detailed_gripper_housing(ee_yaw_body, rstyle, menagerie_active=menagerie_active)
    return ee_yaw_body


def _add_arm_geometry(ee_body: ET.Element, spec: RobotArmSpec) -> None:
    """Attach articulated visual arm assembly matching real Sawyer/Franka/WidowX/Google Robot."""
    style = spec.robot_style
    if style == "sawyer":
        link_mat = "robot_red"
        wrist_mat = "robot_black"
        accent_mat = "robot_silver"
    elif style == "franka":
        link_mat = "robot_white"
        wrist_mat = "robot_dark_cap"
        accent_mat = "robot_silver"
    elif style == "google_robot":
        link_mat = "robot_google_gray"
        wrist_mat = "robot_dark_cap"
        accent_mat = "robot_white"
    else:
        link_mat = "robot_dark_cap"
        wrist_mat = "robot_black"
        accent_mat = "robot_silver"

    visual_geoms: list[dict[str, str]] = [
        # Parallel-jaw gripper housing
        {"name": "grip_body_main", "type": "box", "pos": "0 0 0.048", "size": "0.032 0.025 0.030", "material": accent_mat, "mass": "0.45"},
        {"name": "grip_lower_plate", "type": "box", "pos": "0 0 0.018", "size": "0.034 0.024 0.006", "material": wrist_mat},
        {"name": "grip_linear_rail", "type": "box", "pos": "0 -0.025 0.020", "size": "0.031 0.003 0.005", "material": accent_mat},
        {"name": "grip_side_bracket", "type": "box", "pos": "0.034 0 0.040", "size": "0.005 0.012 0.018", "material": wrist_mat},
        {"name": "grip_front_label", "type": "box", "pos": "0 -0.026 0.048", "size": "0.014 0.002 0.012", "material": wrist_mat},
    ]
    if style == "sawyer":
        visual_geoms.extend([
            {"name": "hose_seg_1", "type": "capsule", "fromto": "0.035 -0.005 0.052 0.068 -0.028 0.040", "size": "0.0045", "material": "hose_dark"},
            {"name": "hose_seg_2", "type": "capsule", "fromto": "0.068 -0.028 0.040 0.060 -0.055 0.018", "size": "0.0045", "material": "hose_dark"},
            {"name": "hose_seg_3", "type": "capsule", "fromto": "0.060 -0.055 0.018 0.018 -0.058 0.016", "size": "0.0045", "material": "hose_dark"},
            {"name": "hose_seg_4", "type": "capsule", "fromto": "0.018 -0.058 0.016 -0.022 -0.032 0.036", "size": "0.0045", "material": "hose_dark"},
        ])
    elif style == "widowx":
        visual_geoms.extend([
            {"name": "wrist_servo_l", "type": "cylinder", "pos": "-0.026 0 0.062", "euler": "0 90 0", "size": "0.016 0.010", "material": wrist_mat},
            {"name": "wrist_servo_r", "type": "cylinder", "pos": "0.026 0 0.062", "euler": "0 90 0", "size": "0.016 0.010", "material": wrist_mat},
            {"name": "wrist_cam_mount", "type": "box", "pos": "0 -0.034 0.068", "size": "0.018 0.010 0.010", "material": wrist_mat},
        ])
    elif style == "franka":
        visual_geoms.extend([
            {"name": "franka_cam_bar", "type": "box", "pos": "0 -0.036 0.058", "size": "0.042 0.012 0.010", "material": wrist_mat},
            {"name": "franka_cable_loop", "type": "capsule", "fromto": "0.030 0.010 0.080 0.050 0.020 0.140", "size": "0.006", "material": "hose_dark"},
        ])
    mount = spec.arm_mount_side
    if mount == "right_front":
        # Google Robot entering cleanly from lower-right / right-front
        fa_end = (0.095, -0.045, 0.175)
        el_pos = (0.105, -0.050, 0.180)
        ua_end = (0.265, -0.145, 0.255)
    elif mount == "back_right":
        # Franka Panda entering cleanly from back-right
        fa_end = (0.042, 0.055, 0.255)
        el_pos = (0.045, 0.058, 0.262)
        ua_end = (0.165, 0.185, 0.365)
    elif mount == "back_left":
        # Franka/arm entering cleanly from back-left (side-view scenes)
        fa_end = (-0.055, 0.045, 0.245)
        el_pos = (-0.060, 0.048, 0.252)
        ua_end = (-0.185, 0.165, 0.345)
    elif mount == "top_center":
        # WidowX compact vertical mount from top-back
        fa_end = (0.0, 0.035, 0.245)
        el_pos = (0.0, 0.038, 0.252)
        ua_end = (0.0, 0.145, 0.355)
    else:
        # Sawyer default back-center/left
        fa_end = (-0.018, 0.045, 0.258)
        el_pos = (-0.020, 0.045, 0.264)
        ua_end = (-0.105, 0.195, 0.345)

    visual_geoms.extend([
        {"name": "wrist_flange", "type": "cylinder", "pos": "0 0 0.084", "size": "0.033 0.009", "material": wrist_mat},
        {"name": "wrist_cuff", "type": "cylinder", "pos": "0 0 0.112", "size": "0.036 0.022", "material": wrist_mat},
        {"name": "wrist_emblem", "type": "cylinder", "pos": "0 -0.034 0.110", "euler": "90 0 0", "size": "0.009 0.004", "material": "robot_white"},
        {"name": "wrist_accent_band", "type": "cylinder", "pos": "0 0 0.138", "size": "0.037 0.008", "material": link_mat},
        {"name": "forearm_link", "type": "capsule", "fromto": f"0 0 0.142 {fa_end[0]:.4f} {fa_end[1]:.4f} {fa_end[2]:.4f}", "size": "0.034", "material": link_mat},
        {"name": "elbow_drum", "type": "cylinder", "pos": _fmt(el_pos), "euler": "90 0 0", "size": "0.043 0.028", "material": wrist_mat},
        {"name": "elbow_ring", "type": "cylinder", "pos": _fmt((el_pos[0], el_pos[1] - 0.028, el_pos[2])), "euler": "90 0 0", "size": "0.030 0.004", "material": accent_mat},
        {"name": "upper_arm_link", "type": "capsule", "fromto": f"{el_pos[0]:.4f} {el_pos[1]:.4f} {el_pos[2]:.4f} {ua_end[0]:.4f} {ua_end[1]:.4f} {ua_end[2]:.4f}", "size": "0.035", "material": link_mat},
    ])
    for attrs in visual_geoms:
        g = dict(attrs)
        g["contype"] = "0"
        g["conaffinity"] = "0"
        if "mass" not in g:
            g["mass"] = "0.0005"
        ET.SubElement(ee_body, "geom", g)


def _add_hollow_container(
    worldbody: ET.Element,
    cont: HollowContainerSpec,
    support_z: float = 0.0,
    asset: ET.Element | None = None,
) -> None:
    """Compile a smooth 16-segment open-top hollow cylindrical pot, pan, or bowl."""
    r_out = float(cont.outer_radius)
    wt = min(float(cont.wall_thickness), r_out * 0.35)
    h = float(cont.height)
    r_mid = r_out - wt * 0.5
    n_seg = int(cont.segments)
    seg_half_w = r_mid * math.tan(math.pi / n_seg) * 1.05
    mat_name = f"mat_cont_{cont.name}"

    body = ET.SubElement(
        worldbody,
        "body",
        {"name": f"cont_{cont.name}", "pos": _fmt((cont.init_pos[0], cont.init_pos[1], support_z))},
    )
    # Recessed circular floor disc
    ET.SubElement(
        body,
        "geom",
        {
            "name": f"cont_{cont.name}_floor",
            "type": "cylinder",
            "pos": _fmt((0.0, 0.0, wt * 0.5)),
            "size": _fmt((r_out, wt * 0.5)),
            "friction": "0.8 0.01 0.001",
            "material": mat_name,
        },
    )
    # Smooth circular ring wall
    wall_h = max(0.010, h - wt)
    wall_cz = wt + wall_h * 0.5
    for k in range(n_seg):
        ang = (2.0 * math.pi * k) / n_seg
        sx = r_mid * math.cos(ang)
        sy = r_mid * math.sin(ang)
        deg = math.degrees(ang)
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"cont_{cont.name}_wall_{k:02d}",
                "type": "box",
                "pos": _fmt((sx, sy, wall_cz)),
                "euler": _fmt((0.0, 0.0, deg)),
                "size": _fmt((wt * 0.5, seg_half_w, wall_h * 0.5)),
                "friction": "0.6 0.01 0.001",
                "material": mat_name,
            },
        )
    if cont.has_handles:
        for side, sgn in (("l", -1.0), ("r", 1.0)):
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"cont_{cont.name}_ear_{side}",
                    "type": "capsule",
                    "pos": _fmt((sgn * (r_out + 0.010), 0.0, h * 0.78)),
                    "euler": "90 0 0",
                    "size": "0.004 0.014",
                    "material": mat_name,
                    "contype": "0",
                    "conaffinity": "0",
                },
            )
    if cont.handle_length > 0.01:
        ang_h = math.radians(float(cont.handle_yaw_deg))
        hx = (r_out + cont.handle_length * 0.5) * math.cos(ang_h)
        hy = (r_out + cont.handle_length * 0.5) * math.sin(ang_h)
        ET.SubElement(
            body,
            "geom",
            {
                "name": f"cont_{cont.name}_long_handle",
                "type": "box",
                "pos": _fmt((hx, hy, h * 0.85)),
                "euler": _fmt((0.0, -8.0, cont.handle_yaw_deg)),
                "size": _fmt((cont.handle_length * 0.5, 0.009, 0.004)),
                "material": mat_name,
                "contype": "0",
                "conaffinity": "0",
            },
        )
    if asset is not None:
        add_container_visual_details(asset, body, cont, support_z=support_z)
    ET.SubElement(
        body,
        "site",
        {"name": f"site_cont_{cont.name}", "pos": _fmt((0.0, 0.0, wt + 0.015)), "size": "0.004", "rgba": "0 0 0 0"},
    )


def _add_drawer_cabinet(worldbody: ET.Element, cab_spec: DrawerCabinetSpec) -> None:
    """Build a realistic 3-tier drawer chest with one physically sliding active tier."""
    bx, by, bz = cab_spec.size
    px, py, pz = cab_spec.base_pos
    wt = 0.010
    # Compute tier spacing strictly inside the inner shell cavity so top & bottom drawers never clip shell walls!
    inner_half_z = max(0.06, bz - wt - 0.004)
    tier_h = (inner_half_z * 2.0) / 3.0

    cab = ET.SubElement(
        worldbody,
        "body",
        {"name": "cabinet_shell", "pos": _fmt((px, py, pz)), "euler": _fmt((0.0, 0.0, cab_spec.drawer_yaw_deg))},
    )
    shell_geoms = [
        ("cabinet_top", (0.0, 0.0, bz - wt * 0.5), (bx, by, wt * 0.5)),
        ("cabinet_bottom", (0.0, 0.0, -bz + wt * 0.5), (bx, by, wt * 0.5)),
        ("cabinet_left", (-bx + wt * 0.5, 0.0, 0.0), (wt * 0.5, by, bz)),
        ("cabinet_right", (bx - wt * 0.5, 0.0, 0.0), (wt * 0.5, by, bz)),
        ("cabinet_back", (0.0, by - wt * 0.5, 0.0), (bx, wt * 0.5, bz)),
    ]
    for gname, gpos, gsize in shell_geoms:
        ET.SubElement(cab, "geom", {"name": gname, "type": "box", "pos": _fmt(gpos), "size": _fmt(gsize), "material": "cabinet_body"})

    # Center Z offsets for top, middle, bottom tiers strictly inside [-inner_half_z, +inner_half_z]
    tier_z_map = {"top": tier_h, "middle": 0.0, "bottom": -tier_h}
    for tname, tz in tier_z_map.items():
        if tname == cab_spec.active_tier:
            # Physically sliding active drawer tray
            tray = ET.SubElement(cab, "body", {"name": "drawer_active_tray", "pos": _fmt((0.0, 0.0, tz))})
            ET.SubElement(
                tray,
                "joint",
                {
                    "name": "joint_active_drawer",
                    "type": "slide",
                    "axis": "0 -1 0",
                    "range": f"{cab_spec.slide_range[0]:.5f} {cab_spec.slide_range[1]:.5f}",
                    "damping": "2.5",
                    "armature": "0.05",
                },
            )
            inner_x = max(0.05, bx - wt - 0.008)
            inner_y = max(0.05, by - wt - 0.008)
            half_th = tier_h * 0.41
            ET.SubElement(tray, "geom", {"name": "drawer_active_bottom", "type": "box", "pos": _fmt((0.0, 0.0, -half_th + 0.005)), "size": _fmt((inner_x, inner_y, 0.005)), "mass": "0.25", "material": "cabinet_body"})
            ET.SubElement(tray, "geom", {"name": "drawer_active_left", "type": "box", "pos": _fmt((-inner_x + 0.005, 0.0, 0.0)), "size": _fmt((0.005, inner_y, half_th)), "mass": "0.10", "material": "cabinet_body"})
            ET.SubElement(tray, "geom", {"name": "drawer_active_right", "type": "box", "pos": _fmt((inner_x - 0.005, 0.0, 0.0)), "size": _fmt((0.005, inner_y, half_th)), "mass": "0.10", "material": "cabinet_body"})
            hw_bar = min(0.065, bx * 0.42)
            h_mat_phys = "drawer_handle" if cab_spec.handle_style == "simple_box" else "emb_invis_contact"
            ET.SubElement(tray, "geom", {"name": "drawer_active_front", "type": "box", "pos": _fmt((0.0, -by + 0.006, 0.0)), "size": _fmt((bx - wt - 0.004, 0.008, half_th)), "mass": "0.20", "material": "drawer_front"})
            ET.SubElement(tray, "geom", {"name": "drawer_active_handle", "type": "box", "pos": _fmt((0.0, -by - 0.012, 0.0)), "size": _fmt((hw_bar, 0.008, 0.008)), "mass": "0.05", "material": h_mat_phys})
            add_drawer_handle_visuals(
                tray,
                prefix="drawer_active_handle",
                center_pos=(0.0, -by - 0.012, 0.0),
                handle_half_w=hw_bar,
                handle_style=cab_spec.handle_style,
                handle_mat="drawer_handle",
                front_half_x=bx - wt - 0.004,
                front_half_z=half_th,
            )
        else:
            hw_bar = min(0.065, bx * 0.42)
            h_mat_phys = "drawer_handle" if cab_spec.handle_style == "simple_box" else "emb_invis_contact"
            ET.SubElement(cab, "geom", {"name": f"drawer_{tname}_front", "type": "box", "pos": _fmt((0.0, -by + 0.006, tz)), "size": _fmt((bx - wt - 0.004, 0.008, tier_h * 0.41)), "material": "drawer_front"})
            ET.SubElement(cab, "geom", {"name": f"drawer_{tname}_handle", "type": "box", "pos": _fmt((0.0, -by - 0.012, tz)), "size": _fmt((hw_bar, 0.008, 0.008)), "material": h_mat_phys})
            add_drawer_handle_visuals(
                cab,
                prefix=f"drawer_{tname}_handle",
                center_pos=(0.0, -by - 0.012, tz),
                handle_half_w=hw_bar,
                handle_style=cab_spec.handle_style,
                handle_mat="drawer_handle",
                front_half_x=bx - wt - 0.004,
                front_half_z=tier_h * 0.41,
            )


def compile_hf_scene_to_mjcf(spec: HighFidelitySceneSpec, *, legacy_open_wall_back: bool = False) -> str:
    """Compile a HighFidelitySceneSpec into a deterministic, richly detailed MuJoCo MJCF XML."""
    root = ET.Element("mujoco", {"model": spec.world_id})
    ET.SubElement(
        root,
        "option",
        {
            "timestep": f"{spec.timestep:.6g}",
            "gravity": "0 0 -9.81",
            "integrator": "implicitfast",
            "iterations": "80",
        },
    )

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", {"offwidth": "640", "offheight": "480"})
    ET.SubElement(visual, "quality", {"shadowsize": "2048", "offsamples": "4"})
    amb = float(spec.enclosure.ambient_strength)
    ET.SubElement(
        visual,
        "headlight",
        {"ambient": _fmt([amb, amb, amb]), "diffuse": "0.55 0.54 0.52", "specular": "0.14 0.14 0.14"},
    )

    asset = ET.SubElement(root, "asset")
    sky = spec.enclosure.sky_rgb
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "sky",
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": _fmt(sky),
            "rgb2": _fmt([max(0.0, c * 0.65) for c in sky]),
            "width": "256",
            "height": "256",
        },
    )
    if spec.enclosure.use_checker_floor:
        ET.SubElement(
            asset,
            "texture",
            {
                "name": "tex_mat",
                "type": "2d",
                "builtin": "checker",
                "rgb1": _fmt(spec.enclosure.mat_rgba[:3]),
                "rgb2": _fmt([max(0.0, c - 0.045) for c in spec.enclosure.mat_rgba[:3]]),
                "width": "256",
                "height": "256",
                "mark": "edge",
                "markrgb": "0.55 0.56 0.58",
            },
        )
        ET.SubElement(
            asset,
            "material",
            {"name": "mat_floor", "texture": "tex_mat", "texrepeat": "3 3", "specular": "0.06", "shininess": "0.10"},
        )
    elif spec.enclosure.surface_style == "wood_grain":
        ET.SubElement(
            asset,
            "texture",
            {
                "name": "tex_wood",
                "type": "2d",
                "builtin": "gradient",
                "rgb1": _fmt(spec.enclosure.mat_rgba[:3]),
                "rgb2": _fmt([max(0.0, c * 0.88) for c in spec.enclosure.mat_rgba[:3]]),
                "width": "256",
                "height": "256",
                "random": "0.03",
            },
        )
        ET.SubElement(
            asset,
            "material",
            {"name": "mat_floor", "texture": "tex_wood", "texrepeat": "1 6", "specular": "0.16", "shininess": "0.22"},
        )
    elif spec.enclosure.surface_style == "butcher_block":
        ET.SubElement(
            asset,
            "texture",
            {
                "name": "tex_butcher",
                "type": "2d",
                "builtin": "checker",
                "rgb1": _fmt(spec.enclosure.mat_rgba[:3]),
                "rgb2": _fmt([max(0.0, c * 0.82) for c in spec.enclosure.mat_rgba[:3]]),
                "width": "256",
                "height": "256",
                "mark": "edge",
                "markrgb": _fmt([max(0.0, c * 0.72) for c in spec.enclosure.mat_rgba[:3]]),
                "random": "0.02",
            },
        )
        ET.SubElement(
            asset,
            "material",
            {"name": "mat_floor", "texture": "tex_butcher", "texrepeat": "1 10", "specular": "0.18", "shininess": "0.26"},
        )
    elif spec.enclosure.surface_style == "mottled_gray":
        ET.SubElement(
            asset,
            "texture",
            {
                "name": "tex_mottle",
                "type": "2d",
                "builtin": "flat",
                "rgb1": _fmt(spec.enclosure.mat_rgba[:3]),
                "rgb2": _fmt([max(0.0, c - 0.02) for c in spec.enclosure.mat_rgba[:3]]),
                "width": "256",
                "height": "256",
                "random": "0.04",
            },
        )
        ET.SubElement(
            asset,
            "material",
            {"name": "mat_floor", "texture": "tex_mottle", "texrepeat": "2 2", "specular": "0.06", "shininess": "0.10"},
        )
    else:
        ET.SubElement(
            asset,
            "material",
            {"name": "mat_floor", "rgba": _fmt(spec.enclosure.mat_rgba), "specular": "0.05", "shininess": "0.08"},
        )
    ET.SubElement(
        asset,
        "material",
        {"name": "outer_table", "rgba": _fmt(spec.enclosure.outer_table_rgba), "specular": "0.12", "shininess": "0.16"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "bin_wall", "rgba": _fmt(spec.enclosure.wall_rgba), "specular": "0.10", "shininess": "0.14"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "bin_rim", "rgba": _fmt(spec.enclosure.rim_rgba), "specular": "0.12", "shininess": "0.16"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "tape_white", "rgba": "0.84 0.82 0.76 1.0", "specular": "0.18", "shininess": "0.22"},
    )
    ET.SubElement(
        asset,
        "material",
        {"name": "tray_metal", "rgba": "0.58 0.59 0.61 1.0", "specular": "0.45", "shininess": "0.42"},
    )
    # Robot materials
    ET.SubElement(asset, "material", {"name": "robot_red", "rgba": "0.66 0.11 0.10 1.0", "specular": "0.42", "shininess": "0.48"})
    ET.SubElement(asset, "material", {"name": "robot_black", "rgba": "0.11 0.11 0.12 1.0", "specular": "0.24", "shininess": "0.28"})
    ET.SubElement(asset, "material", {"name": "robot_dark_cap", "rgba": "0.20 0.21 0.23 1.0", "specular": "0.22", "shininess": "0.26"})
    ET.SubElement(asset, "material", {"name": "robot_white", "rgba": "0.90 0.90 0.91 1.0", "specular": "0.30", "shininess": "0.35"})
    ET.SubElement(asset, "material", {"name": "robot_silver", "rgba": "0.70 0.69 0.65 1.0", "specular": "0.65", "shininess": "0.62"})
    ET.SubElement(asset, "material", {"name": "hose_dark", "rgba": "0.15 0.16 0.18 1.0", "specular": "0.32", "shininess": "0.30"})
    ET.SubElement(asset, "material", {"name": "robot_google_gray", "rgba": "0.78 0.79 0.80 1.0", "specular": "0.22", "shininess": "0.24"})
    add_embodiment_materials(asset)
    add_object_asset_materials(asset)
    menagerie_active = add_menagerie_mesh_assets(
        asset,
        spec.robot.robot_style,
        use_menagerie_meshes=spec.robot.use_menagerie_meshes,
    )
    cab_spec = spec.drawer_cabinet
    if cab_spec is not None:
        ET.SubElement(asset, "material", {"name": "cabinet_body", "rgba": _fmt(cab_spec.cabinet_rgba), "specular": "0.10", "shininess": "0.14"})
        ET.SubElement(asset, "material", {"name": "drawer_front", "rgba": _fmt(cab_spec.drawer_front_rgba), "specular": "0.14", "shininess": "0.18"})
        ET.SubElement(asset, "material", {"name": "drawer_handle", "rgba": _fmt(cab_spec.handle_rgba), "specular": "0.50", "shininess": "0.50"})

    for cont in spec.containers:
        ET.SubElement(
            asset,
            "material",
            {
                "name": f"mat_cont_{cont.name}",
                "rgba": _fmt(cont.rgba),
                "specular": f"{cont.specular:.3f}",
                "shininess": f"{cont.shininess:.3f}",
            },
        )
    ET.SubElement(asset, "material", {"name": "stove_glass", "rgba": "0.07 0.07 0.08 1.0", "specular": "0.65", "shininess": "0.70"})
    ET.SubElement(asset, "material", {"name": "stove_ring", "rgba": "0.62 0.14 0.12 1.0", "specular": "0.35", "shininess": "0.35"})
    # Register per-part materials for objects
    for obj in spec.objects:
        for part in obj.parts:
            ET.SubElement(
                asset,
                "material",
                {
                    "name": f"mat_{obj.name}_{part.name}",
                    "rgba": _fmt(part.rgba),
                    "specular": f"{part.specular:.3f}",
                    "shininess": f"{part.shininess:.3f}",
                },
            )
    for st in spec.structures:
        ET.SubElement(
            asset,
            "material",
            {
                "name": f"mat_struct_{st.name}",
                "rgba": _fmt(st.rgba),
                "specular": f"{st.specular:.3f}",
                "shininess": f"{st.shininess:.3f}",
            },
        )

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        {"pos": "0.18 -0.42 1.15", "dir": "-0.08 0.30 -1.0", "diffuse": "0.82 0.80 0.76", "castshadow": "true"},
    )
    ET.SubElement(
        worldbody,
        "light",
        {"pos": "-0.48 0.30 0.92", "dir": "0.35 -0.20 -1.0", "diffuse": "0.36 0.37 0.40", "castshadow": "false"},
    )
    ET.SubElement(
        worldbody,
        "camera",
        {
            "name": "front_cam",
            "pos": _fmt(spec.camera.pos),
            "xyaxes": _camera_xyaxes(spec.camera.pos, spec.camera.lookat),
            "fovy": f"{spec.camera.fovy:.2f}",
        },
    )

    # Scene archetype: enclosed_bin / open_tabletop / drawer_cabinet
    enc = spec.enclosure
    mx, my, mz = enc.mat_size
    wh = enc.wall_height
    tilt = enc.wall_tilt_deg
    ET.SubElement(
        worldbody,
        "geom",
        {"name": "outer_table", "type": "box", "pos": "0 0.04 -0.048", "size": "1.2 1.2 0.02", "material": "outer_table", "contype": "0", "conaffinity": "0"},
    )
    for st in spec.structures:
        st_sz = st.size[:2] if st.shape == "cylinder" else (st.size[:3] if len(st.size) >= 3 else [st.size[0], st.size[1], 0.05])
        ET.SubElement(
            worldbody,
            "geom",
            {
                "name": f"struct_{st.name}",
                "type": st.shape,
                "pos": _fmt(st.pos),
                "euler": _fmt(st.euler),
                "size": _fmt(st_sz),
                "material": f"mat_struct_{st.name}",
                "contype": "0",
                "conaffinity": "0",
            },
        )
    if enc.scene_style == "open_tabletop":
        tyaw = _fmt((0.0, 0.0, enc.table_yaw_deg))
        tbl_body = ET.SubElement(worldbody, "body", {"name": "table_frame", "pos": "0 0 0", "euler": tyaw})
        tx_h = max(0.18, mx)
        ty_h = max(0.14, my)
        emit_open_wall = legacy_open_wall_back or (len(spec.structures) == 0)
        rear_mount = spec.robot.arm_mount_side in ("back_left", "back_right", "back_center", "top_center")
        ax_w, ay_w, _az_w = _resolve_arm_kinematics_params(spec)[0]
        yaw_r = math.radians(float(enc.table_yaw_deg))
        arm_local_y = -float(ax_w) * math.sin(yaw_r) + float(ay_w) * math.cos(yaw_r)
        if enc.table_shape == "round":
            tr = max(0.24, min(0.55, max(mx, my)))
            ET.SubElement(
                tbl_body,
                "geom",
                {"name": "table_mat", "type": "cylinder", "pos": _fmt((0.0, 0.0, -mz)), "size": _fmt((tr, mz)), "material": "mat_floor", "friction": "0.75 0.01 0.001", "solref": "0.005 1.0"},
            )
            ET.SubElement(
                tbl_body,
                "geom",
                {"name": "table_edge_front", "type": "cylinder", "pos": _fmt((0.0, 0.0, -mz - 0.012)), "size": _fmt((tr * 0.96, 0.012)), "material": "bin_rim", "contype": "0", "conaffinity": "0"},
            )
            if emit_open_wall:
                wb_y = max(tr + 0.18, 0.48, arm_local_y + 0.16) if (not legacy_open_wall_back and rear_mount) else (tr + 0.18)
                ET.SubElement(
                    tbl_body,
                    "geom",
                    {"name": "wall_back", "type": "box", "pos": _fmt((0.0, wb_y, 0.14)), "size": _fmt((tr + 0.35, 0.015, 0.24)), "material": "bin_wall", "contype": "0", "conaffinity": "0"},
                )
        else:
            ET.SubElement(
                tbl_body,
                "geom",
                {"name": "table_mat", "type": "box", "pos": _fmt((0.0, 0.0, -mz)), "size": _fmt((tx_h, ty_h, mz)), "material": "mat_floor", "friction": "0.75 0.01 0.001", "solref": "0.005 1.0"},
            )
            if emit_open_wall:
                wb_y = max(ty_h + 0.04, 0.48, arm_local_y + 0.16) if (not legacy_open_wall_back and rear_mount) else (ty_h + 0.04)
                pushed_back = (not legacy_open_wall_back) and (wb_y > ty_h + 0.045)
                ET.SubElement(
                    tbl_body,
                    "geom",
                    {"name": "wall_back", "type": "box", "pos": _fmt((0.0, wb_y, 0.18)), "size": _fmt((tx_h + 0.15, 0.015, 0.22)), "material": "bin_wall", "contype": "0", "conaffinity": "0"},
                )
                if not pushed_back:
                    ET.SubElement(
                        tbl_body,
                        "geom",
                        {"name": "wall_back_trim", "type": "box", "pos": _fmt((0.0, ty_h + 0.025, 0.020)), "size": _fmt((tx_h + 0.15, 0.020, 0.022)), "material": "bin_rim", "contype": "0", "conaffinity": "0"},
                    )
            ET.SubElement(
                tbl_body,
                "geom",
                {"name": "table_edge_front", "type": "box", "pos": _fmt((0.0, -ty_h - 0.01, -0.022)), "size": _fmt((tx_h, 0.012, 0.024)), "material": "bin_rim", "contype": "0", "conaffinity": "0"},
            )
        if enc.surface_style == "stovetop":
            # Black ceramic 4-burner stovetop inset cleanly flush at z=0.0005 (visual only so contacts stay flush on mat)
            ET.SubElement(
                tbl_body,
                "geom",
                {"name": "stove_panel", "type": "box", "pos": "-0.02 0.0 0.0004", "size": "0.21 0.16 0.0008", "material": "stove_glass", "contype": "0", "conaffinity": "0"},
            )
            for bi, (bx_p, by_p, br_p) in enumerate(((-0.11, 0.06, 0.048), (0.07, 0.06, 0.044), (-0.11, -0.06, 0.044), (0.07, -0.06, 0.048))):
                ET.SubElement(
                    tbl_body,
                    "geom",
                    {"name": f"stove_burner_{bi}", "type": "cylinder", "pos": _fmt((bx_p, by_p, 0.0011)), "size": _fmt((br_p, 0.0005)), "material": "stove_ring", "contype": "0", "conaffinity": "0"},
                )
    elif enc.scene_style == "drawer_cabinet":
        ET.SubElement(
            worldbody,
            "geom",
            {"name": "table_mat", "type": "box", "pos": _fmt((0.0, 0.0, -mz)), "size": "0.85 0.85 0.02", "material": "mat_floor", "friction": "0.65 0.008 0.0005", "solref": "0.006 1.0"},
        )
        cab_wb_y = 0.42
        if not legacy_open_wall_back and spec.structures:
            max_y_back = 0.0
            for st in spec.structures:
                if "floor" in st.name.lower():
                    continue
                if st.shape == "cylinder":
                    hy = float(st.size[0])
                    hz = float(st.size[1]) if len(st.size) >= 2 else 0.05
                else:
                    rs = _euler_deg_to_rot(st.euler)
                    sx = float(st.size[0])
                    sy = float(st.size[1]) if len(st.size) >= 2 else 0.05
                    sz = float(st.size[2]) if len(st.size) >= 3 else 0.05
                    hy = abs(float(rs[1, 0])) * sx + abs(float(rs[1, 1])) * sy + abs(float(rs[1, 2])) * sz
                    hz = abs(float(rs[2, 0])) * sx + abs(float(rs[2, 1])) * sy + abs(float(rs[2, 2])) * sz
                if float(st.pos[2]) + hz <= 0.004:
                    continue
                max_y_back = max(max_y_back, float(st.pos[1]) + hy)
            cab_wb_y = max(0.42, max_y_back + 0.04)
        ET.SubElement(
            worldbody,
            "geom",
            {"name": "wall_back", "type": "box", "pos": _fmt((0.0, cab_wb_y, 0.25)), "size": "0.95 0.015 0.35", "material": "bin_wall", "contype": "0", "conaffinity": "0"},
        )
        if spec.drawer_cabinet is not None:
            _add_drawer_cabinet(worldbody, spec.drawer_cabinet)
    else:
        ET.SubElement(
            worldbody,
            "geom",
            {"name": "table_mat", "type": "box", "pos": _fmt((0.0, 0.0, -mz)), "size": _fmt((mx, my, mz)), "material": "mat_floor", "friction": "0.65 0.008 0.0005", "solref": "0.006 1.0"},
        )
        # Walls placed cleanly outside the mat footprint so objects never clip them
        wt = 0.012
        wall_defs = [
            ("wall_back", (0.0, my + wt + 0.030, wh * 0.65), (-tilt, 0.0, 0.0), (mx + 0.08, wt, wh), "bin_wall"),
            ("wall_back_rim", (0.0, my + wt + 0.072, wh * 1.38), (0.0, 0.0, 0.0), (mx + 0.09, 0.014, 0.010), "bin_rim"),
            ("wall_left", (-(mx + wt + 0.028), 0.02, wh * 0.65), (0.0, -tilt, 0.0), (wt, my + 0.08, wh), "bin_wall"),
            ("wall_right", (mx + wt + 0.028, 0.02, wh * 0.65), (0.0, tilt, 0.0), (wt, my + 0.08, wh), "bin_wall"),
            ("wall_front_lip", (0.0, -(my + 0.022), 0.020), (18.0, 0.0, 0.0), (mx + 0.05, 0.028, 0.036), "bin_rim"),
        ]
        for wname, wpos, weuler, wsize, wmat in wall_defs:
            ET.SubElement(
                worldbody,
                "geom",
                {"name": wname, "type": "box", "pos": _fmt(wpos), "euler": _fmt(weuler), "size": _fmt(wsize), "material": wmat},
            )
        if enc.has_corner_tape:
            for tname, tpos, tsize, teuler in (
                ("tape_fl", (-mx + 0.03, -my + 0.03, 0.0012), (0.040, 0.010, 0.001), (0.0, 0.0, 42.0)),
                ("tape_fr", (mx - 0.03, -my + 0.03, 0.0012), (0.040, 0.010, 0.001), (0.0, 0.0, -42.0)),
                ("tape_bl", (-mx + 0.03, my - 0.03, 0.0012), (0.040, 0.010, 0.001), (0.0, 0.0, -42.0)),
                ("tape_br", (mx - 0.03, my - 0.03, 0.0012), (0.040, 0.010, 0.001), (0.0, 0.0, 42.0)),
            ):
                ET.SubElement(
                    worldbody,
                    "geom",
                    {"name": tname, "type": "box", "pos": _fmt(tpos), "euler": _fmt(teuler), "size": _fmt(tsize), "material": "tape_white", "contype": "0", "conaffinity": "0"},
                )
        if enc.has_side_trays:
            ET.SubElement(
                worldbody,
                "geom",
                {"name": "side_tray_left", "type": "box", "pos": _fmt((-(mx + 0.14), 0.14, 0.06)), "size": "0.06 0.12 0.035", "material": "tray_metal", "contype": "0", "conaffinity": "0"},
            )
            ET.SubElement(
                worldbody,
                "geom",
                {"name": "side_tray_right", "type": "box", "pos": _fmt((mx + 0.14, 0.14, 0.06)), "size": "0.06 0.12 0.035", "material": "tray_metal", "contype": "0", "conaffinity": "0"},
            )

    # Smooth hollow containers (pots, pans, bowls)
    cab_ref = spec.drawer_cabinet
    cont_support_z: dict[str, float] = {}
    for cont in spec.containers:
        sup_z = 0.0
        if cab_ref is not None:
            cx, cy, cz = cab_ref.base_pos
            csx, csy, csz = cab_ref.size
            if abs(cont.init_pos[0] - cx) <= csx + 0.03 and abs(cont.init_pos[1] - cy) <= csy + 0.03:
                sup_z = cz + csz
        cont_support_z[cont.name] = sup_z
        _add_hollow_container(worldbody, cont, support_z=sup_z, asset=asset)

    # Multi-part rigid objects (auto-grounded on table, cabinet top, OR inside hollow container floor!)
    placed_xy: list[tuple[float, float]] = []
    for obj in spec.objects:
        ox, oy = float(obj.init_pos[0]), float(obj.init_pos[1])
        inside_cont: HollowContainerSpec | None = None
        for cont in spec.containers:
            d_c = math.hypot(ox - float(cont.init_pos[0]), oy - float(cont.init_pos[1]))
            inner_r = float(cont.outer_radius) - float(cont.wall_thickness)
            if d_c < max(0.010, inner_r - 0.002):
                inside_cont = cont
                break
        if obj.movable:
            if inside_cont is None:
                # Only nudge away from container outer wall if straddling the thin wall rim
                for cont in spec.containers:
                    dx_c = ox - float(cont.init_pos[0])
                    dy_c = oy - float(cont.init_pos[1])
                    d_c = math.hypot(dx_c, dy_c)
                    inner_r = float(cont.outer_radius) - float(cont.wall_thickness)
                    if inner_r - 0.002 <= d_c < float(cont.outer_radius) + 0.015 and d_c > 1e-6:
                        push_c = (float(cont.outer_radius) + 0.018 - d_c) / d_c
                        ox += dx_c * push_c
                        oy += dy_c * push_c
            for px_o, py_o in placed_xy:
                dx_o, dy_o = ox - px_o, oy - py_o
                d_xy = math.hypot(dx_o, dy_o)
                if 1e-6 < d_xy < 0.055:
                    push_s = (0.058 - d_xy) / d_xy
                    ox += dx_o * push_s
                    oy += dy_o * push_s
        placed_xy.append((ox, oy))
        if inside_cont is not None:
            sup_z = cont_support_z[inside_cont.name] + float(inside_cont.wall_thickness) + 0.001
        else:
            sup_z = 0.0
            if cab_ref is not None:
                cx, cy, cz = cab_ref.base_pos
                csx, csy, csz = cab_ref.size
                if abs(ox - cx) <= csx + 0.02 and abs(oy - cy) <= csy + 0.02:
                    sup_z = cz + csz
        gz = _compute_grounded_z(obj, table_top_z=sup_z)
        body = ET.SubElement(
            worldbody,
            "body",
            {
                "name": f"obj_{obj.name}",
                "pos": _fmt((ox, oy, gz)),
                "euler": _fmt(obj.init_euler_deg),
            },
        )
        if obj.movable:
            ET.SubElement(body, "freejoint", {"name": f"joint_{obj.name}"})
        part_mass = max(0.01, obj.mass / max(1, len(obj.parts)))
        clean_parts: list[ObjectPartSpec] = []
        for p in obj.parts:
            csize = _sanitize_part_size(p.shape, p.size)
            clean_parts.append(p.model_copy(update={"size": csize}))
            condim = "6" if (p.shape in ("sphere", "capsule", "cylinder", "ellipsoid") and obj.friction[2] > 0.0008) else "4"
            ET.SubElement(
                body,
                "geom",
                {
                    "name": f"geom_{obj.name}_{p.name}",
                    "type": p.shape,
                    "pos": _fmt(p.pos),
                    "euler": _fmt(p.euler),
                    "size": _fmt(csize),
                    "mass": f"{part_mass:.5f}",
                    "friction": _fmt(obj.friction),
                    "condim": condim,
                    "solref": "0.005 1.0",
                    "solimp": "0.95 0.99 0.001",
                    "material": f"mat_{obj.name}_{p.name}",
                },
            )
        add_object_visual_details(asset, body, obj, clean_parts)
        ET.SubElement(body, "site", {"name": f"site_{obj.name}", "pos": "0 0 0", "size": "0.004", "rgba": "0 0 0 0"})

    # Robot arm: fixed-base 5-DOF articulated kinematic chain (default) OR legacy floating cartesian
    actuator = ET.SubElement(root, "actuator")
    robot = spec.robot
    wmin, wmax = robot.workspace_min, robot.workspace_max
    if robot.kinematics_mode == "articulated_fixed_base":
        ee_yaw_body = _add_fixed_base_articulated_arm(worldbody, actuator, spec, menagerie_active=menagerie_active)
    else:
        ee_body = ET.SubElement(worldbody, "body", {"name": "ee_base", "pos": "0 0 0", "gravcomp": "1"})
        ET.SubElement(ee_body, "inertial", {"pos": "0 0 0", "mass": "0.1", "diaginertia": "0.0005 0.0005 0.0005"})
        for idx, ax_name in enumerate(("x", "y", "z")):
            avec = ["0", "0", "0"]
            avec[idx] = "1"
            ET.SubElement(
                ee_body,
                "joint",
                {"name": f"ee_{ax_name}", "type": "slide", "axis": " ".join(avec), "range": f"{wmin[idx]:.5f} {wmax[idx]:.5f}", "damping": "4.0", "armature": "0.02"},
            )
            ET.SubElement(
                actuator,
                "position",
                {"name": f"act_ee_{ax_name}", "joint": f"ee_{ax_name}", "kp": "950", "kv": "68", "forcerange": "-260 260", "ctrlrange": f"{wmin[idx]:.5f} {wmax[idx]:.5f}"},
            )
        ee_yaw_body = ET.SubElement(ee_body, "body", {"name": "ee_yaw_link", "pos": "0 0 0", "gravcomp": "1"})
        ET.SubElement(
            ee_yaw_body,
            "joint",
            {"name": "ee_yaw", "type": "hinge", "axis": "0 0 1", "range": "-180 180", "damping": "2.0", "armature": "0.02"},
        )
        ET.SubElement(
            actuator,
            "position",
            {"name": "act_ee_yaw", "joint": "ee_yaw", "kp": "45", "kv": "6", "forcerange": "-25 25", "ctrlrange": "-3.14159 3.14159"},
        )
        ET.SubElement(ee_yaw_body, "site", {"name": "ee_site", "pos": "0 0 0", "size": "0.004", "rgba": "0 0 0 0"})
        _add_arm_geometry(ee_yaw_body, robot)

    for side, sign in (("l", -1), ("r", 1)):
        fb = ET.SubElement(ee_yaw_body, "body", {"name": f"finger_{side}", "pos": "0 0 0", "gravcomp": "1"})
        ET.SubElement(
            fb,
            "joint",
            {"name": f"finger_{side}_joint", "type": "slide", "axis": f"{sign} 0 0", "range": "0.000 0.048", "damping": "2.5", "armature": "0.02"},
        )
        pad_mat, tip_mat = add_detailed_finger_visuals(
            fb, robot.robot_style, side, sign, menagerie_active=menagerie_active
        )
        ET.SubElement(
            fb,
            "geom",
            {
                "name": f"finger_{side}_pad",
                "type": "box",
                "pos": _fmt((sign * 0.005, 0.0, -0.006)),
                "size": "0.0052 0.0095 0.022",
                "mass": "0.05",
                "friction": "2.2 0.02 0.002",
                "condim": "4",
                "solref": "0.004 1.0",
                "solimp": "0.95 0.99 0.001",
                "material": pad_mat,
            },
        )
        ET.SubElement(
            fb,
            "geom",
            {
                "name": f"finger_{side}_tip_rubber",
                "type": "box",
                "pos": _fmt((sign * 0.005, 0.0, -0.025)),
                "size": "0.0056 0.010 0.0055",
                "mass": "0.015",
                "friction": "2.5 0.02 0.002",
                "condim": "4",
                "solref": "0.004 1.0",
                "solimp": "0.95 0.99 0.001",
                "material": tip_mat,
            },
        )
        ET.SubElement(
            actuator,
            "position",
            {"name": f"act_finger_{side}", "joint": f"finger_{side}_joint", "kp": "950", "kv": "38", "forcerange": "-16 16", "ctrlrange": "0.000 0.048"},
        )

    return ET.tostring(root, encoding="unicode")


def scene_complexity_metrics(spec: HighFidelitySceneSpec, mjcf_xml: str | None = None) -> dict[str, Any]:
    """Compute anti-toy structural fidelity metrics from a HighFidelitySceneSpec."""
    xml_text = mjcf_xml if mjcf_xml is not None else compile_hf_scene_to_mjcf(spec)
    root = ET.fromstring(xml_text)
    all_geoms = root.findall(".//geom")
    robot_geoms = 0
    enclosure_geoms = 0
    for g in all_geoms:
        name = g.attrib.get("name", "")
        if any(name.startswith(p) for p in ("grip_", "hose_", "wrist_", "forearm_", "elbow_", "upper_arm_", "finger_", "arm_", "franka_")):
            robot_geoms += 1
        elif any(name.startswith(p) for p in ("outer_table", "table_mat", "table_edge_", "wall_", "tape_", "side_tray_", "cabinet_", "drawer_", "stove_", "struct_")):
            enclosure_geoms += 1
    obj_parts = [len(o.parts) for o in spec.objects] + [c.segments + 1 for c in spec.containers]
    total_obj_count = len(spec.objects) + len(spec.containers)
    total_parts = sum(obj_parts)
    return {
        "robot_geom_count": robot_geoms,
        "enclosure_geom_count": enclosure_geoms,
        "num_objects": total_obj_count,
        "total_object_parts": total_parts,
        "mean_parts_per_object": (total_parts / total_obj_count) if total_obj_count else 0.0,
        "total_scene_geoms": len(all_geoms),
    }


def _geom_world_obb(model: mujoco.MjModel, data: mujoco.MjData, gid: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return world-frame `(center, rot_3x3, half_extents)` OBB approximation for a MuJoCo geom."""
    c = np.asarray(data.geom_xpos[gid], dtype=np.float64).copy()
    r = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3).copy()
    gtype = int(model.geom_type[gid])
    sz = model.geom_size[gid]
    if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        e = np.array([float(sz[0]), float(sz[1]), float(sz[2])], dtype=np.float64)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        e = np.array([float(sz[0]), float(sz[0]), float(sz[1])], dtype=np.float64)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        e = np.array([float(sz[0]), float(sz[0]), float(sz[1]) + float(sz[0])], dtype=np.float64)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        e = np.array([float(sz[0]), float(sz[0]), float(sz[0])], dtype=np.float64)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
        e = np.array([float(sz[0]), float(sz[1]), float(sz[2])], dtype=np.float64)
    else:
        rb = float(model.geom_rbound[gid])
        e = np.array([rb, rb, rb], dtype=np.float64)
    return c, r, e


def _obb_penetration_mtv(
    c1: np.ndarray,
    r1: np.ndarray,
    e1: np.ndarray,
    c2: np.ndarray,
    r2: np.ndarray,
    e2: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Exact 3D OBB Separating Axis Theorem overlap depth (m) and MTV unit vector pointing 1 -> 2."""
    d = c2 - c1
    axes: list[np.ndarray] = [r1[:, i] for i in range(3)] + [r2[:, i] for i in range(3)]
    for i in range(3):
        for j in range(3):
            cr = np.cross(r1[:, i], r2[:, j])
            nrm = float(np.linalg.norm(cr))
            if nrm > 1e-6:
                axes.append(cr / nrm)
    min_ov = 1e9
    best_ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    for ax in axes:
        p1 = float(abs(np.dot(r1[:, 0], ax)) * e1[0] + abs(np.dot(r1[:, 1], ax)) * e1[1] + abs(np.dot(r1[:, 2], ax)) * e1[2])
        p2 = float(abs(np.dot(r2[:, 0], ax)) * e2[0] + abs(np.dot(r2[:, 1], ax)) * e2[1] + abs(np.dot(r2[:, 2], ax)) * e2[2])
        dist = float(abs(np.dot(d, ax)))
        ov = p1 + p2 - dist
        if ov <= 0.0:
            return 0.0, best_ax
        if ov < min_ov:
            min_ov = ov
            sgn = 1.0 if float(np.dot(d, ax)) >= 0.0 else -1.0
            best_ax = ax * sgn
    return float(min_ov), best_ax


class HighFidelityWorld:
    """Deterministic action-conditioned MuJoCo runtime for HighFidelitySceneSpec."""

    def __init__(
        self,
        spec: HighFidelitySceneSpec,
        *,
        allow_legacy_stacking: bool = False,
        legacy_open_wall_back: bool = False,
    ) -> None:
        self.spec = spec
        self._allow_legacy_stacking = bool(allow_legacy_stacking)
        self._legacy_open_wall_back = bool(legacy_open_wall_back)
        self.mjcf_xml = compile_hf_scene_to_mjcf(spec, legacy_open_wall_back=self._legacy_open_wall_back)
        self.model = mujoco.MjModel.from_xml_string(self.mjcf_xml)
        self.data = mujoco.MjData(self.model)
        self._is_articulated = spec.robot.kinematics_mode == "articulated_fixed_base"
        self._base_pos, self._z_sh, self._l1, self._l2, self._h_wrist = _resolve_arm_kinematics_params(spec)
        if self._is_articulated:
            self._arm_joint_names = [
                "arm_j1_base_yaw",
                "arm_j2_shoulder_pitch",
                "arm_j3_elbow_pitch",
                "arm_j4_wrist_pitch",
                "arm_j5_wrist_yaw",
            ]
            self._arm_qadr = [int(self.model.jnt_qposadr[self.model.joint(jn).id]) for jn in self._arm_joint_names]
            self._arm_dofadr = [int(self.model.jnt_dofadr[self.model.joint(jn).id]) for jn in self._arm_joint_names]
            self._ee_qadr: list[int] = []
            self._yaw_qadr = self._arm_qadr[4]
            self._finger_ctrl_idx = (5, 6)
            self._base_body_id: int | None = int(self.model.body("arm_base_pedestal").id)
        else:
            self._arm_joint_names = []
            self._arm_qadr = []
            self._arm_dofadr = []
            self._ee_qadr = [int(self.model.jnt_qposadr[self.model.joint(f"ee_{ax}").id]) for ax in ("x", "y", "z")]
            self._yaw_qadr = int(self.model.jnt_qposadr[self.model.joint("ee_yaw").id])
            self._finger_ctrl_idx = (4, 5)
            self._base_body_id = None
        self._finger_qadr = [int(self.model.jnt_qposadr[self.model.joint(f"finger_{s}_joint").id]) for s in ("l", "r")]
        self._ee_site_id = int(self.model.site("ee_site").id)
        self._obj_body_ids = {o.name: int(self.model.body(f"obj_{o.name}").id) for o in spec.objects}
        self._obj_specs = {o.name: o for o in spec.objects}
        self._cont_site_ids = {c.name: int(self.model.site(f"site_cont_{c.name}").id) for c in spec.containers}
        self._cont_specs = {c.name: c for c in spec.containers}
        self._drawer_qadr: int | None = None
        self._drawer_front_gid: int | None = None
        self._drawer_handle_gid: int | None = None
        if spec.drawer_cabinet is not None and spec.enclosure.scene_style == "drawer_cabinet":
            self._drawer_qadr = int(self.model.jnt_qposadr[self.model.joint("joint_active_drawer").id])
            self._drawer_front_gid = int(self.model.geom("drawer_active_front").id)
            self._drawer_handle_gid = int(self.model.geom("drawer_active_handle").id)
        self._ctrl = np.zeros(self.model.nu, dtype=np.float64)
        self._target_ee_xyz = np.asarray(spec.robot.init_ee_pos, dtype=np.float64).copy()
        self._target_ee_yaw = math.radians(float(spec.robot.init_ee_yaw_deg))
        self._last_ik_q1 = 0.0
        self._last_ik_q5 = 0.0
        self._step_results: list[dict[str, Any]] = []
        self._active_step_override: SkillStepSpec | None = None

    @staticmethod
    def _wrap_pi(a: float) -> float:
        return (a + math.pi) % (2.0 * math.pi) - math.pi

    def _solve_5dof_ik(
        self,
        ee_xyz: np.ndarray,
        world_yaw_rad: float,
        *,
        prev_q1: float | None = None,
        prev_q5: float | None = None,
    ) -> tuple[np.ndarray, bool]:
        """Exact closed-form elbow-up analytical IK for the fixed-base 5-DOF articulated arm."""
        bx, by, bz = self._base_pos
        dx = float(ee_xyz[0]) - bx
        dy = float(ee_xyz[1]) - by
        r_raw = math.hypot(dx, dy)
        dz = (float(ee_xyz[2]) + self._h_wrist) - (bz + self._z_sh)

        raw_q1 = math.atan2(dy, dx) if r_raw > 1e-6 else 0.0
        if prev_q1 is not None:
            q1 = prev_q1 + self._wrap_pi(raw_q1 - prev_q1)
            q1 = float(np.clip(q1, -6.20, 6.20))
        else:
            q1 = raw_q1

        l1, l2 = self._l1, self._l2
        d_raw = math.hypot(r_raw, dz)
        max_reach = l1 + l2 - 0.012
        min_reach = abs(l1 - l2) + 0.020
        reachable = (min_reach <= d_raw <= max_reach)
        if d_raw > max_reach and d_raw > 1e-6:
            scale = max_reach / d_raw
            r_eff = r_raw * scale
            dz_eff = dz * scale
            d_eff = max_reach
        elif d_raw < min_reach:
            r_eff = max(min_reach, r_raw)
            dz_eff = dz
            d_eff = math.hypot(r_eff, dz_eff)
        else:
            r_eff = r_raw
            dz_eff = dz
            d_eff = d_raw

        cos_q3 = float(np.clip((d_eff * d_eff - l1 * l1 - l2 * l2) / (2.0 * l1 * l2), -0.998, 0.998))
        # Elbow-up branch: q3 > 0 bends forearm downward while upper arm pitches upward (q2 < 0)
        q3 = math.acos(cos_q3)
        q2 = math.atan2(-dz_eff, r_eff) - math.atan2(l2 * math.sin(q3), l1 + l2 * math.cos(q3))
        q4 = -(q2 + q3)
        raw_q5 = self._wrap_pi(float(world_yaw_rad) - q1)
        if prev_q5 is not None:
            q5 = prev_q5 + self._wrap_pi(raw_q5 - prev_q5)
            q5 = float(np.clip(q5, -6.20, 6.20))
        else:
            q5 = raw_q5
        q = np.array(
            [
                float(np.clip(q1, -6.20, 6.20)),
                float(np.clip(q2, -2.78, 2.78)),
                float(np.clip(q3, -2.95, 2.95)),
                float(np.clip(q4, -2.95, 2.95)),
                float(np.clip(q5, -6.20, 6.20)),
            ],
            dtype=np.float64,
        )
        return q, reachable

    def _set_cartesian_ctrl(self, ee_xyz: np.ndarray, world_yaw_rad: float, grip_open: float | None = None) -> bool:
        """Command either the fixed-base 5-DOF joint actuators (via IK) or legacy cartesian actuators."""
        r = self.spec.robot
        clamped = np.array(
            [float(np.clip(ee_xyz[i], r.workspace_min[i], r.workspace_max[i])) for i in range(3)],
            dtype=np.float64,
        )
        self._target_ee_xyz = clamped
        self._target_ee_yaw = float(world_yaw_rad)
        reachable = True
        if self._is_articulated:
            q_ik, reachable = self._solve_5dof_ik(clamped, self._target_ee_yaw, prev_q1=self._last_ik_q1, prev_q5=self._last_ik_q5)
            self._last_ik_q1 = float(q_ik[0])
            self._last_ik_q5 = float(q_ik[4])
            self._ctrl[0:5] = q_ik
        else:
            self._ctrl[0:3] = clamped
            self._ctrl[3] = float(np.clip(self._target_ee_yaw, -3.14, 3.14))
        if grip_open is not None:
            gv = float(np.clip(grip_open, 0.000, 0.048))
            self._ctrl[self._finger_ctrl_idx[0]] = gv
            self._ctrl[self._finger_ctrl_idx[1]] = gv
        self.data.ctrl[:] = self._ctrl
        return reachable

    def _current_world_ee_yaw(self) -> float:
        if self._is_articulated:
            return float(self.data.qpos[self._arm_qadr[0]] + self.data.qpos[self._arm_qadr[4]])
        return float(self.data.qpos[self._yaw_qadr])

    def reset(self, seed: int = 0) -> None:
        _ = seed
        mujoco.mj_resetData(self.model, self.data)
        if self._drawer_qadr is not None and self.spec.drawer_cabinet is not None:
            self.data.qpos[self._drawer_qadr] = float(
                np.clip(self.spec.drawer_cabinet.init_qpos, self.spec.drawer_cabinet.slide_range[0], self.spec.drawer_cabinet.slide_range[1])
            )
        r = self.spec.robot
        init_xyz = np.array(
            [float(np.clip(r.init_ee_pos[i], r.workspace_min[i], r.workspace_max[i])) for i in range(3)],
            dtype=np.float64,
        )
        yaw = math.radians(float(r.init_ee_yaw_deg))
        grip = float(np.clip(r.init_gripper_open, 0.004, 0.048))
        self._target_ee_xyz = init_xyz.copy()
        self._target_ee_yaw = yaw
        if self._is_articulated:
            q_ik, _reach = self._solve_5dof_ik(init_xyz, yaw, prev_q1=None, prev_q5=None)
            self._last_ik_q1 = float(q_ik[0])
            self._last_ik_q5 = float(q_ik[4])
            for qi, adr in enumerate(self._arm_qadr):
                self.data.qpos[adr] = float(q_ik[qi])
                self._ctrl[qi] = float(q_ik[qi])
        else:
            for i in range(3):
                self.data.qpos[self._ee_qadr[i]] = float(init_xyz[i])
                self._ctrl[i] = float(init_xyz[i])
            self.data.qpos[self._yaw_qadr] = yaw
            self._ctrl[3] = yaw
        self.data.qpos[self._finger_qadr[0]] = grip
        self.data.qpos[self._finger_qadr[1]] = grip
        self._ctrl[self._finger_ctrl_idx[0]] = grip
        self._ctrl[self._finger_ctrl_idx[1]] = grip
        self.data.ctrl[:] = self._ctrl
        mujoco.mj_forward(self.model, self.data)
        self._init_obj_z: dict[str, float] = {nm: float(self.data.xpos[bid][2]) for nm, bid in self._obj_body_ids.items()}
        self._step_results = []
        self._active_step_override = None

    def _map_raw_delta_xyz(self, raw_xyz: list[float]) -> np.ndarray:
        r = self.spec.robot
        delta = np.zeros(3, dtype=np.float64)
        for out_axis in range(3):
            code = r.action_axis_map[out_axis]
            src_idx = abs(code) - 1
            sign = 1.0 if code > 0 else -1.0
            delta[out_axis] = sign * float(raw_xyz[src_idx]) * float(r.action_scale_xyz[out_axis])
        return delta

    def step_raw_action(self, action: list[float]) -> None:
        r = self.spec.robot
        raw_xyz = [float(action[0]) if len(action) > 0 else 0.0, float(action[1]) if len(action) > 1 else 0.0, float(action[2]) if len(action) > 2 else 0.0]
        delta_xyz = self._map_raw_delta_xyz(raw_xyz)
        next_xyz = self._target_ee_xyz + delta_xyz
        next_yaw = self._target_ee_yaw
        if len(action) >= 7:
            next_yaw = float(np.clip(next_yaw + float(action[5]) * r.action_yaw_scale, -3.14, 3.14))
        elif len(action) >= 4:
            next_yaw = float(np.clip(next_yaw + float(action[3]) * r.action_yaw_scale, -3.14, 3.14))
        grip_val: float | None = None
        if len(action) >= 5:
            grip_val = 0.036 if float(action[-1]) > 0.35 else 0.008
        self._set_cartesian_ctrl(next_xyz, next_yaw, grip_val)
        for _ in range(self.spec.frame_skip):
            mujoco.mj_step(self.model, self.data)

    def max_penetration(self) -> float:
        worst = 0.0
        for ci in range(int(self.data.ncon)):
            dist = float(self.data.contact[ci].dist)
            if dist < 0.0:
                worst = max(worst, -dist)
        return worst

    def render(self, width: int | None = None, height: int | None = None) -> np.ndarray:
        w = int(width or self.spec.camera.width)
        h = int(height or self.spec.camera.height)
        with mujoco.Renderer(self.model, height=h, width=w) as renderer:
            renderer.update_scene(self.data, camera="front_cam")
            return renderer.render().copy()

    def rollout_action_condition(
        self,
        actions: list[list[float]],
        *,
        render: bool = True,
        width: int | None = None,
        height: int | None = None,
        check_replay: bool = True,
    ) -> dict[str, Any]:
        """Run deterministic rollout across len(actions) frames, optionally verifying replay."""
        self.reset(0)
        w = int(width or self.spec.camera.width)
        h = int(height or self.spec.camera.height)
        frames: list[np.ndarray] = []
        ee_pos: list[list[float]] = []
        obj_pos: dict[str, list[list[float]]] = {k: [] for k in self._obj_body_ids}
        init_pen = self.max_penetration()
        worst_pen = init_pen
        viol_steps = 0
        dt = float(self.spec.timestep * self.spec.frame_skip)

        renderer = mujoco.Renderer(self.model, height=h, width=w) if render else None
        try:
            def _record() -> None:
                ee_pos.append([float(x) for x in self.data.site_xpos[self._ee_site_id]])
                for name, bid in self._obj_body_ids.items():
                    obj_pos[name].append([float(x) for x in self.data.xpos[bid]])
                if renderer is not None:
                    renderer.update_scene(self.data, camera="front_cam")
                    frames.append(renderer.render().copy())

            _record()
            for act in actions[:-1] if len(actions) > 1 else []:
                self.step_raw_action(act)
                p = self.max_penetration()
                worst_pen = max(worst_pen, p)
                finite_ok = bool(np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
                if p > 0.008 or not finite_ok:
                    viol_steps += 1
                _record()
        finally:
            if renderer is not None:
                renderer.close()

        qpos_ref = self.data.qpos.copy()
        replay_max_diff = 0.0
        if check_replay:
            self.reset(0)
            for act in actions[:-1] if len(actions) > 1 else []:
                self.step_raw_action(act)
            replay_max_diff = float(np.max(np.abs(self.data.qpos - qpos_ref))) if qpos_ref.size else 0.0

        return {
            "timestamps": [round(i * dt, 6) for i in range(len(ee_pos))],
            "ee_positions": ee_pos,
            "object_positions": obj_pos,
            "frames": frames,
            "initial_max_penetration": init_pen,
            "max_penetration": worst_pen,
            "constraint_violation_rate": viol_steps / max(1, len(ee_pos) - 1),
            "replay_max_diff": replay_max_diff,
            "complexity": scene_complexity_metrics(self.spec, self.mjcf_xml),
        }

    def _interpolate_forecast_pose(
        self,
        t_after: float,
        cut_pos: np.ndarray,
        cut_yaw: float,
        cut_grip: float,
        last_vel: np.ndarray,
    ) -> tuple[np.ndarray, float, float]:
        wps = sorted(self.spec.future_motion_plan, key=lambda w: float(w.t_sec))
        if not wps:
            # Mildly damped velocity extrapolation fallback when no waypoints provided
            damp = math.exp(-1.5 * t_after)
            pos = cut_pos + last_vel * (t_after * damp)
            return pos, cut_yaw, cut_grip

        knots_t = [0.0] + [float(w.t_sec) for w in wps]
        knots_p = [cut_pos] + [np.asarray(w.ee_pos, dtype=np.float64) for w in wps]
        knots_y = [cut_yaw] + [math.radians(float(w.ee_yaw_deg)) for w in wps]
        knots_g = [cut_grip] + [float(w.gripper_open) for w in wps]

        if t_after >= knots_t[-1]:
            return knots_p[-1], knots_y[-1], knots_g[-1]
        for i in range(len(knots_t) - 1):
            t0, t1 = knots_t[i], knots_t[i + 1]
            if t0 <= t_after <= t1:
                u = (t_after - t0) / max(t1 - t0, 1e-6)
                pos = (1.0 - u) * knots_p[i] + u * knots_p[i + 1]
                yaw = (1.0 - u) * knots_y[i] + u * knots_y[i + 1]
                grip = (1.0 - u) * knots_g[i] + u * knots_g[i + 1]
                return pos, yaw, grip
        return knots_p[-1], knots_y[-1], knots_g[-1]

    def rollout_prefix_then_forecast(
        self,
        prefix_actions: list[list[float]],
        *,
        horizon_steps: int = 10,
        dt_frame: float = 0.1,
        render: bool = True,
        width: int | None = None,
        height: int | None = None,
        check_replay: bool = True,
    ) -> dict[str, Any]:
        """Run exact prefix actions (0..t_cut), then AUTONOMOUSLY execute spec.future_motion_plan (ZERO future GT actions!)."""
        r = self.spec.robot
        w = int(width or self.spec.camera.width)
        h = int(height or self.spec.camera.height)
        dt = float(self.spec.timestep * self.spec.frame_skip)

        def _execute_once(renderer: Any | None) -> tuple[list[np.ndarray], list[list[float]], dict[str, list[list[float]]], float, float, int]:
            self.reset(0)
            frames_loc: list[np.ndarray] = []
            ee_loc: list[list[float]] = []
            obj_loc: dict[str, list[list[float]]] = {k: [] for k in self._obj_body_ids}
            init_p = self.max_penetration()
            worst_p = init_p
            vsteps = 0

            def _rec() -> None:
                ee_loc.append([float(x) for x in self.data.site_xpos[self._ee_site_id]])
                for nm, bid in self._obj_body_ids.items():
                    obj_loc[nm].append([float(x) for x in self.data.xpos[bid]])
                if renderer is not None:
                    renderer.update_scene(self.data, camera="front_cam")
                    frames_loc.append(renderer.render().copy())

            _rec()
            for act in prefix_actions[:-1] if len(prefix_actions) > 1 else []:
                self.step_raw_action(act)
                p = self.max_penetration()
                worst_p = max(worst_p, p)
                fin_ok = bool(np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
                if p > 0.008 or not fin_ok:
                    vsteps += 1
                _rec()

            cut_pos = np.asarray(self.data.site_xpos[self._ee_site_id], dtype=np.float64).copy()
            cut_yaw = self._current_world_ee_yaw()
            cut_grip = float(self.data.qpos[self._finger_qadr[0]])
            if len(ee_loc) >= 2:
                last_vel = (np.asarray(ee_loc[-1]) - np.asarray(ee_loc[-2])) / max(dt_frame, 1e-6)
            else:
                last_vel = np.zeros(3, dtype=np.float64)

            for k in range(1, horizon_steps + 1):
                t_after = k * dt_frame
                tgt_p, tgt_y, tgt_g = self._interpolate_forecast_pose(t_after, cut_pos, cut_yaw, cut_grip, last_vel)
                self._set_cartesian_ctrl(tgt_p, tgt_y, tgt_g)
                substeps = max(self.spec.frame_skip, min(45, int(round(dt_frame / max(self.spec.timestep, 1e-4)))))
                for _ in range(substeps):
                    mujoco.mj_step(self.model, self.data)
                p = self.max_penetration()
                worst_p = max(worst_p, p)
                fin_ok = bool(np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
                if p > 0.008 or not fin_ok:
                    vsteps += 1
                _rec()
            return frames_loc, ee_loc, obj_loc, init_p, worst_p, vsteps

        renderer = mujoco.Renderer(self.model, height=h, width=w) if render else None
        try:
            frames, ee_pos, obj_pos, init_pen, worst_pen, viol_steps = _execute_once(renderer)
        finally:
            if renderer is not None:
                renderer.close()

        qpos_ref = self.data.qpos.copy()
        replay_max_diff = 0.0
        if check_replay:
            _execute_once(None)
            replay_max_diff = float(np.max(np.abs(self.data.qpos - qpos_ref))) if qpos_ref.size else 0.0

        return {
            "timestamps": [round(i * dt, 6) for i in range(len(ee_pos))],
            "ee_positions": ee_pos,
            "object_positions": obj_pos,
            "frames": frames,
            "initial_max_penetration": init_pen,
            "max_penetration": worst_pen,
            "constraint_violation_rate": viol_steps / max(1, len(ee_pos) - 1),
            "replay_max_diff": replay_max_diff,
            "used_forecast_waypoints": len(self.spec.future_motion_plan),
            "complexity": scene_complexity_metrics(self.spec, self.mjcf_xml),
        }

    # ------------------------------------------------------------------
    # H8_HF Closed-Loop Autonomous Physical Skill Execution & RL API
    # ------------------------------------------------------------------

    def _resolved_skill_steps(self) -> list[SkillStepSpec]:
        tp = self.spec.task_program
        if tp is None:
            return []
        if tp.skill_steps:
            return list(tp.skill_steps)
        return [
            SkillStepSpec(
                skill_type=tp.skill_type,
                target_object=tp.target_object,
                destination_object=tp.destination_object,
                goal_pos=tp.goal_pos,
                lift_z=tp.lift_z,
                goal_tolerance=tp.goal_tolerance,
                duration_ratio=1.0,
                label=tp.skill_type,
            )
        ]

    def _effective_step(self, step_override: SkillStepSpec | None = None) -> SkillStepSpec | None:
        if step_override is not None:
            return step_override
        if self._active_step_override is not None:
            return self._active_step_override
        steps = self._resolved_skill_steps()
        if not steps:
            return None
        # Prefer last non-glue step for standalone queries when multi-step chain is present
        for st in reversed(steps):
            if st.skill_type not in ("retract", "wait"):
                return st
        return steps[-1]

    def _resolve_step_target_name(self, step: SkillStepSpec | None) -> str | None:
        if step is not None and step.target_object:
            if step.target_object in self._obj_body_ids:
                return step.target_object
            low = step.target_object.lower()
            for name in self._obj_body_ids:
                if low in name.lower() or name.lower() in low:
                    return name
        tp = self.spec.task_program
        if tp is not None and tp.target_object:
            if tp.target_object in self._obj_body_ids:
                return tp.target_object
            low = tp.target_object.lower()
            for name in self._obj_body_ids:
                if low in name.lower() or name.lower() in low:
                    return name
        for o in self.spec.objects:
            if o.movable:
                return o.name
        return self.spec.objects[0].name if self.spec.objects else None

    def _resolve_target_name(self) -> str | None:
        return self._resolve_step_target_name(self._effective_step())

    def _resolve_step_destination_container(self, step: SkillStepSpec | None) -> HollowContainerSpec | None:
        dest = step.destination_object if (step is not None and step.destination_object is not None) else None
        if dest is None and step is None and self.spec.task_program is not None:
            dest = self.spec.task_program.destination_object
        if not dest:
            return None
        if dest in self._cont_specs:
            return self._cont_specs[dest]
        low = dest.lower()
        for cname, cspec in self._cont_specs.items():
            if low in cname.lower() or cname.lower() in low:
                return cspec
        return None

    def _resolve_destination_container(self) -> HollowContainerSpec | None:
        return self._resolve_step_destination_container(self._effective_step())

    def _resolve_step_destination_object_name(self, step: SkillStepSpec | None) -> str | None:
        dest = step.destination_object if (step is not None and step.destination_object is not None) else None
        if dest is None and step is None and self.spec.task_program is not None:
            dest = self.spec.task_program.destination_object
        if not dest:
            return None
        if dest in self._obj_body_ids:
            return dest
        low = dest.lower()
        for name in self._obj_body_ids:
            if low in name.lower() or name.lower() in low:
                return name
        return None

    def _resolve_destination_object_name(self) -> str | None:
        return self._resolve_step_destination_object_name(self._effective_step())

    def _object_extents(self, obj_name: str) -> tuple[float, float, float]:
        """Return (z_bot_local, z_top_local, horiz_radius) from MultiPartObjectSpec parts."""
        obj = next((o for o in self.spec.objects if o.name == obj_name), None)
        if obj is None:
            return -0.02, 0.02, 0.022
        z_lo, z_hi, r_max = 1e9, -1e9, 0.015
        eye3 = np.eye(3, dtype=np.float64)
        for p in obj.parts:
            hz = _part_z_half_extent(p, eye3)
            z_lo = min(z_lo, float(p.pos[2]) - hz)
            z_hi = max(z_hi, float(p.pos[2]) + hz)
            cs = _sanitize_part_size(p.shape, p.size)
            rp = _euler_deg_to_rot(p.euler)
            if p.shape == "sphere":
                hr = cs[0]
            elif p.shape in ("cylinder", "capsule"):
                hr = max(abs(float(rp[0, 2])) * cs[1] + cs[0], abs(float(rp[1, 2])) * cs[1] + cs[0])
            else:
                hx = abs(float(rp[0, 0])) * cs[0] + abs(float(rp[0, 1])) * cs[1] + abs(float(rp[0, 2])) * cs[2]
                hy = abs(float(rp[1, 0])) * cs[0] + abs(float(rp[1, 1])) * cs[1] + abs(float(rp[1, 2])) * cs[2]
                hr = max(hx, hy)
            r_max = max(r_max, math.hypot(float(p.pos[0]), float(p.pos[1])) + hr)
        if z_lo > z_hi:
            return -0.02, 0.02, 0.022
        return float(z_lo), float(z_hi), float(np.clip(r_max, 0.012, 0.085))

    def _object_grasp_half_width(self, obj_name: str) -> float:
        """Return the narrowest horizontal half-width of the target object for snug in-bowl grasping."""
        spec = self._obj_specs.get(obj_name)
        if spec is None:
            return 0.012
        xs: list[float] = []
        ys: list[float] = []
        for p in spec.parts:
            cs = _sanitize_part_size(p.shape, p.size)
            rp = _euler_deg_to_rot(p.euler)
            if p.shape == "sphere":
                hx = hy = cs[0]
            elif p.shape in ("cylinder", "capsule"):
                rad, hl = cs[0], cs[1]
                hx = abs(float(rp[0, 2])) * hl + rad
                hy = abs(float(rp[1, 2])) * hl + rad
            else:
                hx = abs(float(rp[0, 0])) * cs[0] + abs(float(rp[0, 1])) * cs[1] + abs(float(rp[0, 2])) * cs[2]
                hy = abs(float(rp[1, 0])) * cs[0] + abs(float(rp[1, 1])) * cs[1] + abs(float(rp[1, 2])) * cs[2]
            xs.extend([p.pos[0] - hx, p.pos[0] + hx])
            ys.extend([p.pos[1] - hy, p.pos[1] + hy])
        span_x = (max(xs) - min(xs)) if xs else 0.024
        span_y = (max(ys) - min(ys)) if ys else 0.024
        return float(np.clip(0.5 * min(span_x, span_y), 0.004, 0.036))

    def _object_top_z(self, obj_name: str) -> float:
        bid = self._obj_body_ids[obj_name]
        pos_z = float(self.data.xpos[bid][2])
        spec = self._obj_specs[obj_name]
        rot = self.data.xmat[bid].reshape(3, 3)
        max_z = 0.005
        for p in spec.parts:
            clean_p = p.model_copy(update={"size": _sanitize_part_size(p.shape, p.size)})
            cz = float((rot @ np.asarray(clean_p.pos, dtype=np.float64))[2])
            hz = _part_z_half_extent(clean_p, rot)
            max_z = max(max_z, cz + hz)
        return pos_z + max_z

    def _is_flat_support_object(self, obj_name: str) -> bool:
        """Return True iff `obj_name` is a low, wide flat support (cloth/plate/tray), NOT a tall narrow landmark (bottle/can)."""
        spec = self._obj_specs.get(obj_name)
        if spec is None:
            return False
        z_lo, z_hi, _r_max = self._object_extents(obj_name)
        height = float(z_hi - z_lo)
        xs: list[float] = []
        ys: list[float] = []
        for p in spec.parts:
            cs = _sanitize_part_size(p.shape, p.size)
            rp = _euler_deg_to_rot(p.euler)
            if p.shape == "sphere":
                hx = hy = cs[0]
            elif p.shape in ("cylinder", "capsule"):
                rad, hl = cs[0], cs[1]
                hx = abs(float(rp[0, 2])) * hl + rad
                hy = abs(float(rp[1, 2])) * hl + rad
            else:
                hx = abs(float(rp[0, 0])) * cs[0] + abs(float(rp[0, 1])) * cs[1] + abs(float(rp[0, 2])) * cs[2]
                hy = abs(float(rp[1, 0])) * cs[0] + abs(float(rp[1, 1])) * cs[1] + abs(float(rp[1, 2])) * cs[2]
            xs.extend([float(p.pos[0]) - hx, float(p.pos[0]) + hx])
            ys.extend([float(p.pos[1]) - hy, float(p.pos[1]) + hy])
        span_x = (max(xs) - min(xs)) if xs else 0.0
        span_y = (max(ys) - min(ys)) if ys else 0.0
        return height <= FLAT_SUPPORT_MAX_HEIGHT_M and min(span_x, span_y) >= FLAT_SUPPORT_MIN_SPAN_M

    def _resolve_step_goal_pos(self, step: SkillStepSpec | None) -> np.ndarray:
        cont = self._resolve_step_destination_container(step)
        if cont is not None:
            sid = self._cont_site_ids[cont.name]
            return np.asarray(self.data.site_xpos[sid], dtype=np.float64).copy()
        tp = self.spec.task_program
        explicit_goal = (step.goal_pos if (step is not None and step.goal_pos is not None) else (tp.goal_pos if tp is not None else None))
        dest_obj = self._resolve_step_destination_object_name(step)
        if dest_obj is not None:
            bid = self._obj_body_ids[dest_obj]
            p = np.asarray(self.data.xpos[bid], dtype=np.float64).copy()
            top_z = self._object_top_z(dest_obj)
            # H15_HF: NEVER silently stack onto tall/narrow landmarks (e.g. water bottles/cans) when an
            # explicit tabletop goal_pos beside the landmark is provided!
            if (not self._allow_legacy_stacking) and explicit_goal is not None and (not self._is_flat_support_object(dest_obj)):
                eg = np.asarray(explicit_goal, dtype=np.float64)
                xy_dist = float(np.linalg.norm(eg[:2] - p[:2]))
                if xy_dist >= 0.035 and float(eg[2]) < top_z - 0.035:
                    return eg.copy()
            p[2] = top_z + 0.015
            return p
        if explicit_goal is not None:
            return np.asarray(explicit_goal, dtype=np.float64).copy()
        return np.array([0.0, 0.0, 0.02], dtype=np.float64)

    def _resolve_goal_pos(self) -> np.ndarray:
        return self._resolve_step_goal_pos(self._effective_step())

    def audit_visual_interpenetration(self, *, time_s: float = 0.0) -> dict[str, Any]:
        """Audit `contype=0` structures, walls, and primitive robot arm links for clipping (穿模) at `time_s`."""
        prim_types = {
            int(mujoco.mjtGeom.mjGEOM_BOX),
            int(mujoco.mjtGeom.mjGEOM_CYLINDER),
            int(mujoco.mjtGeom.mjGEOM_CAPSULE),
            int(mujoco.mjtGeom.mjGEOM_SPHERE),
            int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
        }
        table_gids: list[tuple[str, int]] = []
        obj_gids: list[tuple[str, int]] = []
        struct_gids: list[tuple[str, int]] = []
        wall_gids: list[tuple[str, int]] = []
        arm_link_gids: list[tuple[str, int]] = []
        arm_ee_gids: list[tuple[str, int]] = []
        arm_link_prefixes = ("arm_base_", "arm_turret_", "upper_arm_", "forearm_", "elbow_", "wrist_")
        arm_ee_prefixes = ("grip_", "finger_")
        wall_names = {"wall_back", "wall_back_trim", "wall_left", "wall_right"}
        cab_names = {"cabinet_top", "cabinet_left", "cabinet_right", "cabinet_back"}

        table_z_bot = -0.04
        for g in range(self.model.ngeom):
            nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if not nm:
                continue
            gtype = int(self.model.geom_type[g])
            if self.spec.enclosure.scene_style == "drawer_cabinet":
                if nm in cab_names:
                    table_gids.append((nm, g))
            else:
                if nm == "table_mat":
                    table_gids.append((nm, g))
                    c_t, _r_t, e_t = _geom_world_obb(self.model, self.data, g)
                    table_z_bot = float(c_t[2] - e_t[2])
            if nm in wall_names and gtype in prim_types:
                wall_gids.append((nm, g))
            elif nm.startswith(("geom_", "cont_")) and int(self.model.geom_contype[g]) > 0:
                obj_gids.append((nm, g))
            elif nm.startswith("struct_") and gtype in prim_types:
                sc, sr, se = _geom_world_obb(self.model, self.data, g)
                s_z_max = float(sc[2] + abs(sr[2, 0]) * se[0] + abs(sr[2, 1]) * se[1] + abs(sr[2, 2]) * se[2])
                is_floor_slab = (s_z_max <= table_z_bot + 0.004) or ("floor" in nm.lower() and s_z_max <= 0.004)
                if not is_floor_slab:
                    struct_gids.append((nm, g))
            elif gtype in prim_types:
                if any(nm.startswith(pref) for pref in arm_link_prefixes):
                    arm_link_gids.append((nm, g))
                elif any(nm.startswith(pref) for pref in arm_ee_prefixes):
                    arm_ee_gids.append((nm, g))

        t_round = round(float(time_s), 2)
        max_table_clip_mm = 0.0
        max_obj_clip_mm = 0.0
        max_arm_clip_mm = 0.0
        clip_pairs: list[dict[str, Any]] = []

        # 1. Room backdrop structures vs table/cabinet and hero objects/containers
        for s_nm, s_gid in struct_gids:
            sc, sr, se = _geom_world_obb(self.model, self.data, s_gid)
            for t_nm, t_gid in table_gids:
                tc, tr, te = _geom_world_obb(self.model, self.data, t_gid)
                ov, mtv = _obb_penetration_mtv(tc, tr, te, sc, sr, se)
                ov_mm = ov * 1000.0
                if ov_mm > 2.0:
                    max_table_clip_mm = max(max_table_clip_mm, ov_mm)
                    clip_pairs.append(
                        {
                            "geom_a": s_nm,
                            "geom_b": t_nm,
                            "overlap_mm": round(ov_mm, 2),
                            "kind": "struct_table_clip",
                            "time_s": t_round,
                            "mtv": [round(float(x), 4) for x in mtv],  # table -> struct
                        }
                    )
            for o_nm, o_gid in obj_gids:
                oc, orot, oe = _geom_world_obb(self.model, self.data, o_gid)
                ov, mtv = _obb_penetration_mtv(oc, orot, oe, sc, sr, se)
                ov_mm = ov * 1000.0
                if ov_mm > 2.0:
                    max_obj_clip_mm = max(max_obj_clip_mm, ov_mm)
                    clip_pairs.append(
                        {
                            "geom_a": s_nm,
                            "geom_b": o_nm,
                            "overlap_mm": round(ov_mm, 2),
                            "kind": "struct_object_clip",
                            "time_s": t_round,
                            "mtv": [round(float(x), 4) for x in mtv],  # obj -> struct
                        }
                    )

        # 2. All primitive arm links & EE/fingers vs walls and non-floor backdrop structures
        all_arm_gids = arm_link_gids + arm_ee_gids
        for a_nm, a_gid in all_arm_gids:
            ac, ar, ae = _geom_world_obb(self.model, self.data, a_gid)
            for w_nm, w_gid in wall_gids:
                wc, wr, we = _geom_world_obb(self.model, self.data, w_gid)
                ov, mtv = _obb_penetration_mtv(ac, ar, ae, wc, wr, we)
                ov_mm = ov * 1000.0
                if ov_mm > 2.0:
                    max_arm_clip_mm = max(max_arm_clip_mm, ov_mm)
                    clip_pairs.append(
                        {
                            "geom_a": a_nm,
                            "geom_b": w_nm,
                            "overlap_mm": round(ov_mm, 2),
                            "kind": "arm_wall_clip",
                            "time_s": t_round,
                            "mtv": [round(float(x), 4) for x in mtv],  # arm -> wall
                        }
                    )
            for s_nm, s_gid in struct_gids:
                sc, sr, se = _geom_world_obb(self.model, self.data, s_gid)
                ov, mtv = _obb_penetration_mtv(ac, ar, ae, sc, sr, se)
                ov_mm = ov * 1000.0
                if ov_mm > 2.0:
                    max_arm_clip_mm = max(max_arm_clip_mm, ov_mm)
                    clip_pairs.append(
                        {
                            "geom_a": a_nm,
                            "geom_b": s_nm,
                            "overlap_mm": round(ov_mm, 2),
                            "kind": "arm_struct_clip",
                            "time_s": t_round,
                            "mtv": [round(float(x), 4) for x in mtv],  # arm -> struct
                        }
                    )

        # 3. Arm link bodies (excluding fingers/gripper so valid grasps pass!) vs objects and tabletop
        for a_nm, a_gid in arm_link_gids:
            ac, ar, ae = _geom_world_obb(self.model, self.data, a_gid)
            for o_nm, o_gid in obj_gids:
                oc, orot, oe = _geom_world_obb(self.model, self.data, o_gid)
                ov, mtv = _obb_penetration_mtv(oc, orot, oe, ac, ar, ae)
                ov_mm = ov * 1000.0
                if ov_mm > 2.0:
                    max_obj_clip_mm = max(max_obj_clip_mm, ov_mm)
                    clip_pairs.append(
                        {
                            "geom_a": a_nm,
                            "geom_b": o_nm,
                            "overlap_mm": round(ov_mm, 2),
                            "kind": "arm_object_clip",
                            "time_s": t_round,
                            "mtv": [round(float(x), 4) for x in mtv],
                        }
                    )
            if self.spec.enclosure.scene_style != "drawer_cabinet":
                for t_nm, t_gid in table_gids:
                    tc, tr, te = _geom_world_obb(self.model, self.data, t_gid)
                    ov, mtv = _obb_penetration_mtv(tc, tr, te, ac, ar, ae)
                    ov_mm = ov * 1000.0
                    if ov_mm > 2.0:
                        max_arm_clip_mm = max(max_arm_clip_mm, ov_mm)
                        clip_pairs.append(
                            {
                                "geom_a": a_nm,
                                "geom_b": t_nm,
                                "overlap_mm": round(ov_mm, 2),
                                "kind": "arm_table_clip",
                                "time_s": t_round,
                                "mtv": [round(float(x), 4) for x in mtv],
                            }
                        )

        clip_pairs.sort(key=lambda d: d["overlap_mm"], reverse=True)
        max_all = max(max_table_clip_mm, max_obj_clip_mm, max_arm_clip_mm)
        passed = (
            max_table_clip_mm <= MAX_INITIAL_VISUAL_CLIP_TABLE_MM
            and max_obj_clip_mm <= MAX_INITIAL_VISUAL_CLIP_OBJECT_MM
            and max_arm_clip_mm <= MAX_VISUAL_CLIP_ARM_MM
        )
        return {
            "max_table_clip_mm": round(max_table_clip_mm, 2),
            "max_object_clip_mm": round(max_obj_clip_mm, 2),
            "max_arm_clip_mm": round(max_arm_clip_mm, 2),
            "max_initial_visual_clip_mm": round(max_all, 2) if t_round == 0.0 else 0.0,
            "peak_rollout_visual_clip_mm": round(max_all, 2),
            "max_visual_clip_mm": round(max_all, 2),
            "worst_time_s": t_round if max_all > 0.0 else 0.0,
            "passed": passed,
            "clip_pairs": clip_pairs[:12],
        }

    def audit_end_state_semantics(
        self,
        *,
        end_obj_positions: dict[str, list[float]] | None = None,
    ) -> dict[str, Any]:
        """Audit final rollout state for unstable stacking on tall/narrow landmarks, height mismatch, or floating objects."""
        tp = self.spec.task_program
        anomalies: list[str] = []
        if tp is None or tp.skill_type not in ("pick_and_place", "push_object"):
            return {"passed": True, "anomalies": []}
        tname = self._resolve_target_name()
        if tname is None:
            return {"passed": True, "anomalies": []}

        def _pos(nm: str) -> np.ndarray:
            if end_obj_positions is not None and nm in end_obj_positions:
                return np.asarray(end_obj_positions[nm], dtype=np.float64)
            return np.asarray(self.data.xpos[self._obj_body_ids[nm]], dtype=np.float64)

        tpos = _pos(tname)
        z_lo_t, z_hi_t, r_t = self._object_extents(tname)
        t_z_bot = float(tpos[2] + z_lo_t)

        # (a) Unstable stacking on top of tall/narrow non-container landmark (e.g. Coke can balanced on water bottle!)
        resting_on_any = False
        for o_nm in self._obj_body_ids:
            if o_nm == tname:
                continue
            opos = _pos(o_nm)
            z_lo_o, z_hi_o, r_o = self._object_extents(o_nm)
            other_top_z = float(opos[2] + z_hi_o)
            xy_d = float(np.linalg.norm(tpos[:2] - opos[:2]))
            if xy_d <= r_t + r_o + 0.015 and t_z_bot >= other_top_z - 0.025:
                resting_on_any = True
                if not self._is_flat_support_object(o_nm):
                    anomalies.append(f"unstable_landmark_stacking:{tname}_on_{o_nm}(z={tpos[2]:.3f}m)")

        # (b) Explicit tabletop goal height mismatch (e.g. goal_pos.z=0.015m vs ended at z=0.277m)
        dest_cont = self._resolve_destination_container()
        if tp.goal_pos is not None and float(tp.goal_pos[2]) <= 0.06 and dest_cont is None:
            if abs(float(tpos[2]) - float(tp.goal_pos[2])) > MAX_GOAL_Z_MISMATCH_M:
                anomalies.append(
                    f"end_state_height_mismatch:{tname}_z={tpos[2]:.3f}m_vs_goal_z={tp.goal_pos[2]:.3f}m"
                )

        # (c) Floating ungrounded target
        in_cont = self._container_containing_point(tpos[:2]) is not None
        on_cabinet = False
        if self.spec.drawer_cabinet is not None:
            cx, cy, _cz = self.spec.drawer_cabinet.base_pos
            csx, csy, _csz = self.spec.drawer_cabinet.size
            on_cabinet = abs(float(tpos[0]) - cx) <= csx + 0.03 and abs(float(tpos[1]) - cy) <= csy + 0.03
        if t_z_bot > 0.038 and (not in_cont) and (not on_cabinet) and (not resting_on_any):
            anomalies.append(f"floating_ungrounded_end_state:{tname}_z_bot={t_z_bot:.3f}m")

        return {"passed": len(anomalies) == 0, "anomalies": anomalies}

    def _best_grasp_yaw(self, obj_name: str) -> float:
        """Align parallel gripper jaws across the narrower horizontal axis of the target object."""
        bid = self._obj_body_ids[obj_name]
        spec = self._obj_specs[obj_name]
        rot = self.data.xmat[bid].reshape(3, 3)
        live_yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
        xs: list[float] = []
        ys: list[float] = []
        for p in spec.parts:
            cs = _sanitize_part_size(p.shape, p.size)
            rp = _euler_deg_to_rot(p.euler)
            if p.shape == "sphere":
                hx = hy = cs[0]
            elif p.shape in ("cylinder", "capsule"):
                rad, hl = cs[0], cs[1]
                hx = abs(float(rp[0, 2])) * hl + rad
                hy = abs(float(rp[1, 2])) * hl + rad
            else:
                hx = abs(float(rp[0, 0])) * cs[0] + abs(float(rp[0, 1])) * cs[1] + abs(float(rp[0, 2])) * cs[2]
                hy = abs(float(rp[1, 0])) * cs[0] + abs(float(rp[1, 1])) * cs[1] + abs(float(rp[1, 2])) * cs[2]
            xs.extend([p.pos[0] - hx, p.pos[0] + hx])
            ys.extend([p.pos[1] - hy, p.pos[1] + hy])
        span_x = (max(xs) - min(xs)) if xs else 0.02
        span_y = (max(ys) - min(ys)) if ys else 0.02
        # Gripper fingers open along gripper local X -> pinch narrowest axis
        yaw = (live_yaw + math.pi * 0.5) if span_x > span_y else live_yaw
        # Wrap to [-pi/2, pi/2] (symmetric parallel jaws)
        while yaw > math.pi * 0.5:
            yaw -= math.pi
        while yaw < -math.pi * 0.5:
            yaw += math.pi
        return float(yaw)

    def _drawer_geometry_info(self) -> tuple[np.ndarray, np.ndarray, float] | None:
        if self._drawer_qadr is None or self._drawer_front_gid is None:
            return None
        front_pos = np.asarray(self.data.geom_xpos[self._drawer_front_gid], dtype=np.float64).copy()
        rot = self.data.geom_xmat[self._drawer_front_gid].reshape(3, 3)
        # Local +Y points INTO the cabinet (pushing shut direction)
        push_dir = np.asarray(rot[:, 1], dtype=np.float64)
        nrm = float(np.linalg.norm(push_dir))
        if nrm > 1e-6:
            push_dir = push_dir / nrm
        else:
            push_dir = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        qpos_val = float(self.data.qpos[self._drawer_qadr])
        return front_pos, push_dir, qpos_val

    def get_rl_observation(self) -> dict[str, list[float]]:
        """Leakage-free low-dimensional physical state + joint proprioception for PPO/SAC training."""
        ee_pos = np.asarray(self.data.site_xpos[self._ee_site_id], dtype=np.float64)
        if self._is_articulated:
            vel6 = np.zeros(6, dtype=np.float64)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_SITE, self._ee_site_id, vel6, 0)
            ee_vel = vel6[3:6]
            joint_qpos = [round(float(self.data.qpos[a]), 6) for a in self._arm_qadr]
            joint_qvel = [round(float(self.data.qvel[a]), 6) for a in self._arm_dofadr]
        else:
            ee_vel = np.array([float(self.data.qvel[self.model.jnt_dofadr[self.model.joint(f"ee_{ax}").id]]) for ax in ("x", "y", "z")], dtype=np.float64)
            joint_qpos = []
            joint_qvel = []
        grip_w = float(self.data.qpos[self._finger_qadr[0]] + self.data.qpos[self._finger_qadr[1]])
        tname = self._resolve_target_name()
        if tname is not None:
            tpos = np.asarray(self.data.xpos[self._obj_body_ids[tname]], dtype=np.float64)
        else:
            tpos = np.zeros(3, dtype=np.float64)
        gpos = self._resolve_goal_pos()
        dq = float(self.data.qpos[self._drawer_qadr]) if self._drawer_qadr is not None else 0.0
        obs: dict[str, list[float]] = {
            "ee_pos": [round(float(x), 6) for x in ee_pos],
            "ee_vel": [round(float(x), 6) for x in ee_vel],
            "gripper_width": [round(grip_w, 6)],
            "target_pos": [round(float(x), 6) for x in tpos],
            "goal_pos": [round(float(x), 6) for x in gpos],
            "target_to_goal": [round(float(x), 6) for x in (gpos - tpos)],
            "drawer_qpos": [round(dq, 6)],
        }
        if self._is_articulated:
            obs["joint_qpos"] = joint_qpos
            obs["joint_qvel"] = joint_qvel
        leaked = set(obs.keys()) & set(FORBIDDEN_OBS_FIELDS)
        if leaked:
            raise RuntimeError(f"Forbidden observation fields leaked: {sorted(leaked)}")
        return obs

    def _container_containing_point(self, xy: np.ndarray) -> tuple[HollowContainerSpec, float, float] | None:
        """Return (container_spec, floor_z, rim_z) if xy lies inside a hollow container's cavity."""
        for cname, cspec in self._cont_specs.items():
            spos = np.asarray(self.data.site_xpos[self._cont_site_ids[cname]], dtype=np.float64)
            dist = float(np.linalg.norm(xy[:2] - spos[:2]))
            if dist <= float(cspec.outer_radius - cspec.wall_thickness + 0.008):
                floor_z = float(spos[2]) - float(cspec.wall_thickness) - 0.015
                rim_z = floor_z + float(cspec.height)
                return cspec, floor_z, rim_z
        return None

    def _is_step_success(self, step: SkillStepSpec | None) -> bool:
        """Evaluate true physical completion of a single SkillStepSpec from live MuJoCo state."""
        if step is None:
            return False
        if step.skill_type in ("retract", "wait"):
            return self.max_penetration() <= 0.012
        if step.skill_type == "close_drawer":
            if self._drawer_qadr is None:
                return False
            return float(self.data.qpos[self._drawer_qadr]) <= 0.025
        if step.skill_type == "open_drawer":
            if self._drawer_qadr is None:
                return False
            return float(self.data.qpos[self._drawer_qadr]) >= 0.115
        tname = self._resolve_step_target_name(step)
        if tname is None:
            return False
        tpos = np.asarray(self.data.xpos[self._obj_body_ids[tname]], dtype=np.float64)
        if step.skill_type == "pick_up":
            ee_pos = np.asarray(self.data.site_xpos[self._ee_site_id], dtype=np.float64)
            init_z = float(getattr(self, "_init_obj_z", {}).get(tname, 0.02))
            lifted = float(tpos[2]) >= init_z + 0.055
            near_ee = float(np.linalg.norm(tpos - ee_pos)) <= 0.085
            return lifted and near_ee
        tp = self.spec.task_program
        tol = float(step.goal_tolerance if step.goal_tolerance is not None else (tp.goal_tolerance if tp is not None else 0.048))
        gpos = self._resolve_step_goal_pos(step)
        dist_xy = float(np.linalg.norm(tpos[:2] - gpos[:2]))
        if step.skill_type == "push_object":
            # Respect strict goal_tolerance (never inflate 0.025m up to 0.055m!) so half-pushed objects fail cleanly
            eff_tol = max(tol, 0.032)
            return dist_xy <= eff_tol and abs(float(tpos[2] - gpos[2])) <= 0.085
        if step.skill_type == "pick_and_place":
            grip_open = float(self.data.qpos[self._finger_qadr[0]])
            cont = self._resolve_step_destination_container(step)
            if cont is not None:
                inner_r = max(float(cont.outer_radius - cont.wall_thickness + 0.010), tol)
                floor_z = float(self.data.site_xpos[self._cont_site_ids[cont.name]][2]) - cont.wall_thickness - 0.015
                in_height = floor_z - 0.01 <= float(tpos[2]) <= floor_z + float(cont.height) + 0.040
                return dist_xy <= inner_r and in_height and grip_open >= 0.022
            return dist_xy <= tol and abs(float(tpos[2] - gpos[2])) <= 0.075 and grip_open >= 0.022
        return False

    def is_task_success(self) -> bool:
        """Evaluate true physical task completion from live MuJoCo state."""
        tp = self.spec.task_program
        if tp is None:
            return False
        if tp.skill_steps:
            if self._step_results:
                non_glue = [r for r in self._step_results if r.get("skill_type") not in ("retract", "wait")]
                if non_glue:
                    return all(bool(r.get("success", False)) for r in non_glue)
                return all(bool(r.get("success", False)) for r in self._step_results)
            return self._is_step_success(self._effective_step())
        return self._is_step_success(self._effective_step())

    def compute_reward(self) -> float:
        """Dense shaped RL reward + terminal success bonus from live physical state."""
        tp = self.spec.task_program
        if tp is None:
            return 0.0
        step = self._effective_step()
        if step is None:
            return 0.0
        ee_pos = np.asarray(self.data.site_xpos[self._ee_site_id], dtype=np.float64)
        completed_bonus = 0.0
        if tp.skill_steps and self._step_results:
            completed_bonus = 2.0 * sum(
                1.0 for r in self._step_results if r.get("success") and r.get("skill_type") not in ("retract", "wait")
            )
        bonus = 5.0 if self.is_task_success() else 0.0
        if step.skill_type == "close_drawer":
            info = self._drawer_geometry_info()
            if info is None:
                return 0.0
            fpos, _pdir, dq = info
            return float(-6.0 * dq - 1.2 * float(np.linalg.norm(ee_pos - fpos)) + completed_bonus + bonus)
        if step.skill_type == "open_drawer":
            info = self._drawer_geometry_info()
            if info is None:
                return 0.0
            fpos, _pdir, dq = info
            return float(6.0 * dq - 1.2 * float(np.linalg.norm(ee_pos - fpos)) + completed_bonus + bonus)
        tname = self._resolve_step_target_name(step)
        if tname is None:
            return 0.0
        tpos = np.asarray(self.data.xpos[self._obj_body_ids[tname]], dtype=np.float64)
        d_ee_t = float(np.linalg.norm(ee_pos - tpos))
        if step.skill_type == "pick_up":
            init_z = float(getattr(self, "_init_obj_z", {}).get(tname, 0.02))
            lift_gain = max(0.0, float(tpos[2]) - init_z)
            return float(-1.5 * d_ee_t + 12.0 * lift_gain + completed_bonus + bonus)
        gpos = self._resolve_step_goal_pos(step)
        d_t_g = float(np.linalg.norm(tpos[:2] - gpos[:2]))
        return float(-1.5 * d_ee_t - 4.5 * d_t_g + completed_bonus + bonus)

    def step_rl_action(self, act_4d: list[float] | np.ndarray) -> tuple[dict[str, list[float]], float, bool, dict[str, Any]]:
        """Standard normalized [-1, 1]^4 operational-space RL step: [dx, dy, dz, grip_cmd]."""
        a = np.clip(np.asarray(act_4d, dtype=np.float64).reshape(-1), -1.0, 1.0)
        delta = np.array([float(a[i]) * 0.025 if i < len(a) else 0.0 for i in range(3)], dtype=np.float64)
        gv = float(np.clip(0.026 + 0.020 * float(a[3]), 0.004, 0.048)) if len(a) >= 4 else None
        reachable = self._set_cartesian_ctrl(self._target_ee_xyz + delta, self._target_ee_yaw, gv)
        for _ in range(self.spec.frame_skip):
            mujoco.mj_step(self.model, self.data)
        obs = self.get_rl_observation()
        rew = self.compute_reward()
        succ = self.is_task_success()
        info = {"is_success": succ, "max_penetration": self.max_penetration(), "ik_reachable": reachable}
        return obs, rew, succ, info

    def step_joint_rl_action(self, act_6d: list[float] | np.ndarray) -> tuple[dict[str, list[float]], float, bool, dict[str, Any]]:
        """Direct joint-space [-1, 1]^6 embodied RL step: [dq1, dq2, dq3, dq4, dq5, grip_cmd]."""
        if not self._is_articulated:
            return self.step_rl_action(act_6d)
        a = np.clip(np.asarray(act_6d, dtype=np.float64).reshape(-1), -1.0, 1.0)
        limits = [(-6.20, 6.20), (-2.78, 2.78), (-2.95, 2.95), (-2.95, 2.95), (-6.20, 6.20)]
        for ji in range(5):
            dq = (float(a[ji]) * 0.12) if ji < len(a) else 0.0
            lo, hi = limits[ji]
            self._ctrl[ji] = float(np.clip(self._ctrl[ji] + dq, lo, hi))
        if len(a) >= 6:
            gv = float(np.clip(0.026 + 0.020 * float(a[5]), 0.004, 0.048))
            self._ctrl[5] = gv
            self._ctrl[6] = gv
        self.data.ctrl[:] = self._ctrl
        for _ in range(self.spec.frame_skip):
            mujoco.mj_step(self.model, self.data)
        self._target_ee_xyz = np.asarray(self.data.site_xpos[self._ee_site_id], dtype=np.float64).copy()
        self._target_ee_yaw = self._current_world_ee_yaw()
        self._last_ik_q1 = float(self.data.qpos[self._arm_qadr[0]])
        self._last_ik_q5 = float(self.data.qpos[self._arm_qadr[4]])
        obs = self.get_rl_observation()
        rew = self.compute_reward()
        succ = self.is_task_success()
        info = {"is_success": succ, "max_penetration": self.max_penetration(), "control_space": "joint_6d"}
        return obs, rew, succ, info

    def _smoothstep(self, u: float) -> float:
        x = float(np.clip(u, 0.0, 1.0))
        return x * x * (3.0 - 2.0 * x)

    def _compute_pacing_warp(
        self,
        u_prog: float,
        pacing_profile: str,
        active_window: tuple[float, float] | None,
        prefix_actions: list[list[float]],
        prefix_pacing: dict[str, Any] | None,
        *,
        future_duration_sec: float = 3.0,
    ) -> tuple[float, dict[str, Any]]:
        """Warp normalized future progress `u_prog` in [0,1] using prefix-ONLY motion rhythm."""
        if pacing_profile == "uniform":
            return float(np.clip(u_prog, 0.0, 1.0)), {"profile": "uniform", "window": [0.0, 1.0], "gamma": 1.0}
        if pacing_profile == "auto_prefix" and not prefix_actions and prefix_pacing is None and active_window is None:
            return float(np.clip(u_prog, 0.0, 1.0)), {"profile": "uniform_noop", "window": [0.0, 1.0], "gamma": 1.0}

        if pacing_profile == "front_loaded":
            u_lo, u_hi, gamma = 0.0, 0.90, max(PACING_GAMMA_MIN, 0.86)
        elif pacing_profile == "back_loaded":
            u_lo, u_hi, gamma = 0.06, 0.98, min(PACING_GAMMA_MAX, 1.16)
        elif prefix_pacing is not None:
            # Keep auto_prefix conservative on short horizons so grasp/cradle/settle windows never lose stability!
            if future_duration_sec < 2.5 and active_window is None:
                u_lo, u_hi = 0.0, 1.0
                gamma = float(np.clip(prefix_pacing.get("phase_warp_gamma", 1.0), 0.96, 1.05))
            else:
                win = prefix_pacing.get("recommended_active_window") or [0.0, 1.0]
                u_lo = float(np.clip(win[0], 0.0, 0.12))
                u_hi = float(np.clip(win[1], 0.92, 1.0))
                gamma = float(np.clip(prefix_pacing.get("phase_warp_gamma", 1.0), 0.92, 1.12))
        else:
            speeds = [float(np.linalg.norm(a[:3])) for a in prefix_actions if len(a) >= 3]
            if len(speeds) >= 3 and future_duration_sec >= 2.5:
                split = max(1, int(round(len(speeds) * 0.65)))
                early = float(np.mean(speeds[:split]))
                late = float(np.mean(speeds[split:]))
                ratio = late / max(early, 1e-4) if early > 1e-4 else (1.4 if late > 1e-3 else 1.0)
                if ratio > 1.25:
                    u_lo, u_hi, gamma = 0.0, 0.95, 0.94
                elif ratio < 0.70 or max(speeds) < 0.005:
                    u_lo, u_hi, gamma = 0.02, 0.99, 1.08
                else:
                    u_lo, u_hi, gamma = 0.0, 1.0, 1.0
            else:
                u_lo, u_hi, gamma = 0.0, 1.0, 1.0

        if active_window is not None:
            u_lo, u_hi = float(active_window[0]), float(active_window[1])

        u_lin = float(np.clip((u_prog - u_lo) / max(u_hi - u_lo, 0.20), 0.0, 1.0))
        u_warped = float(u_lin ** gamma) if u_lin > 0.0 else 0.0
        return u_warped, {"profile": pacing_profile, "window": [round(u_lo, 3), round(u_hi, 3)], "gamma": round(gamma, 3)}

    def _compute_closed_loop_command(
        self,
        u_prog: float,
        cut_pos: np.ndarray,
        cut_yaw: float,
        cut_grip: float,
        last_vel: np.ndarray,
        t_after: float,
        state_cache: dict[str, Any],
        step_override: SkillStepSpec | None = None,
    ) -> tuple[np.ndarray, float, float, str]:
        """Compute closed-loop physical control target using ONLY live MuJoCo state & task_program / step_override."""
        tp = self.spec.task_program
        step = step_override if step_override is not None else self._effective_step()
        if tp is None or step is None or step.skill_type == "sweep_waypoints":
            pos, yaw, grip = self._interpolate_forecast_pose(t_after, cut_pos, cut_yaw, cut_grip, last_vel)
            return pos, yaw, grip, "AUTONOMOUS_WAYPOINT"

        skill = step.skill_type
        if skill == "wait":
            return cut_pos.copy(), cut_yaw, cut_grip, "WAIT_HOLD"

        if skill == "retract":
            s = self._smoothstep(u_prog)
            ret_z = float(min(self.spec.robot.workspace_max[2] - 0.02, max(float(cut_pos[2]) + 0.08, 0.20)))
            ret_pos = np.array([float(cut_pos[0]), float(cut_pos[1]), ret_z], dtype=np.float64)
            return (1.0 - s) * cut_pos + s * ret_pos, cut_yaw, 0.044, "RETRACT_DONE"

        if skill == "close_drawer":
            info = self._drawer_geometry_info()
            if info is None:
                return cut_pos, cut_yaw, cut_grip, "NO_DRAWER"
            front_pos, push_dir, dq = info
            if "drawer_init_front" not in state_cache:
                state_cache["drawer_init_front"] = front_pos.copy()
                state_cache["drawer_init_qpos"] = dq
                state_cache["drawer_push_dir"] = push_dir.copy()
                state_cache["drawer_closed_front"] = front_pos + push_dir * max(0.0, dq)
                push_yaw = math.atan2(float(push_dir[1]), float(push_dir[0])) - math.pi * 0.5
                while push_yaw > math.pi * 0.5:
                    push_yaw -= math.pi
                while push_yaw < -math.pi * 0.5:
                    push_yaw += math.pi
                state_cache["drawer_push_yaw"] = push_yaw
            pdir = state_cache["drawer_push_dir"]
            init_f = state_cache["drawer_init_front"]
            closed_f = state_cache["drawer_closed_front"]
            pyaw = float(state_cache["drawer_push_yaw"])
            push_z = float(max(self.spec.robot.workspace_min[2] + 0.018, front_pos[2] + 0.016))
            # Measure live outer handle standoff so fingers push squarely on the handle face WITHOUT clipping!
            handle_standoff = 0.024
            if self._drawer_handle_gid is not None:
                hpos = np.asarray(self.data.geom_xpos[self._drawer_handle_gid], dtype=np.float64)
                handle_standoff = max(0.018, float(np.dot(front_pos - hpos, pdir)) + CLOSE_DRAWER_HANDLE_STANDOFF_EXTRA_M)
            pre_pos = np.array([init_f[0] - (handle_standoff + 0.068) * pdir[0], init_f[1] - (handle_standoff + 0.068) * pdir[1], push_z], dtype=np.float64)
            clear_out_pos = np.array([cut_pos[0] - 0.12 * pdir[0], cut_pos[1] - 0.12 * pdir[1], max(cut_pos[2], push_z)], dtype=np.float64)
            if float(np.dot(cut_pos[:2] - init_f[:2], pdir[:2])) < -0.055:
                clear_out_pos = np.array([cut_pos[0], cut_pos[1], push_z], dtype=np.float64)
            contact_pos = np.array([front_pos[0] - (handle_standoff + 0.014) * pdir[0], front_pos[1] - (handle_standoff + 0.014) * pdir[1], push_z], dtype=np.float64)
            shut_pos = np.array([closed_f[0] - (handle_standoff + 0.008) * pdir[0], closed_f[1] - (handle_standoff + 0.008) * pdir[1], push_z], dtype=np.float64)
            retract_pos = np.array([closed_f[0] - (handle_standoff + 0.075) * pdir[0], closed_f[1] - (handle_standoff + 0.075) * pdir[1], push_z + 0.035], dtype=np.float64)
            if u_prog < 0.12:
                s = self._smoothstep(u_prog / 0.12)
                return (1.0 - s) * cut_pos + s * clear_out_pos, pyaw, 0.010, "APPROACH_DRAWER"
            if u_prog < 0.26:
                s = self._smoothstep((u_prog - 0.12) / 0.14)
                return (1.0 - s) * clear_out_pos + s * pre_pos, pyaw, 0.010, "APPROACH_DRAWER"
            if u_prog < 0.36:
                s = self._smoothstep((u_prog - 0.26) / 0.10)
                return (1.0 - s) * pre_pos + s * contact_pos, pyaw, 0.010, "ALIGN_FRONT_PANEL"
            if u_prog < 0.84:
                s = self._smoothstep((u_prog - 0.36) / 0.48)
                if dq <= 0.010:
                    return shut_pos, pyaw, 0.010, "DRAWER_SHUT"
                tgt = (1.0 - s) * contact_pos + s * (shut_pos + 0.003 * pdir)
                return tgt, pyaw, 0.010, "PUSH_DRAWER_SHUT"
            s = self._smoothstep((u_prog - 0.84) / 0.16)
            return (1.0 - s) * shut_pos + s * retract_pos, pyaw, 0.020, "RETRACT_DONE"

        if skill == "open_drawer":
            info = self._drawer_geometry_info()
            if info is None:
                return cut_pos, cut_yaw, cut_grip, "NO_DRAWER"
            front_pos, push_dir, _dq = info
            handle_pos = np.asarray(self.data.geom_xpos[self._drawer_handle_gid], dtype=np.float64) if self._drawer_handle_gid is not None else (front_pos - 0.018 * push_dir)
            if "open_pull_dir" not in state_cache:
                state_cache["open_pull_dir"] = -push_dir.copy()
                state_cache["open_start_h"] = handle_pos.copy()
                pyaw = math.atan2(float(push_dir[1]), float(push_dir[0])) - math.pi * 0.5
                state_cache["open_yaw"] = pyaw
            pull = state_cache["open_pull_dir"]
            h0 = state_cache["open_start_h"]
            oyaw = float(state_cache["open_yaw"])
            hz = float(max(self.spec.robot.workspace_min[2] + 0.015, h0[2] + 0.016))
            above = np.array([h0[0] + 0.010 * pull[0], h0[1] + 0.010 * pull[1], hz + 0.06], dtype=np.float64)
            grasp = np.array([h0[0], h0[1], hz], dtype=np.float64)
            pulled = np.array([h0[0] + 0.16 * pull[0], h0[1] + 0.16 * pull[1], hz], dtype=np.float64)
            if u_prog < 0.20:
                s = self._smoothstep(u_prog / 0.20)
                return (1.0 - s) * cut_pos + s * above, oyaw, 0.044, "APPROACH_HANDLE"
            if u_prog < 0.34:
                s = self._smoothstep((u_prog - 0.20) / 0.14)
                return (1.0 - s) * above + s * grasp, oyaw, 0.044, "DESCEND_HANDLE"
            if u_prog < 0.44:
                return grasp, oyaw, 0.005, "GRASP_HANDLE"
            if u_prog < 0.86:
                s = self._smoothstep((u_prog - 0.44) / 0.42)
                return (1.0 - s) * grasp + s * pulled, oyaw, 0.005, "PULL_DRAWER_OPEN"
            return pulled + np.array([0.0, 0.0, 0.06]), oyaw, 0.044, "RELEASE_RETRACT"

        tname = self._resolve_step_target_name(step)
        if tname is None:
            return cut_pos, cut_yaw, cut_grip, "NO_TARGET"
        tbid = self._obj_body_ids[tname]
        tpos = np.asarray(self.data.xpos[tbid], dtype=np.float64).copy()
        gpos = self._resolve_step_goal_pos(step)
        step_tol = float(step.goal_tolerance if step.goal_tolerance is not None else tp.goal_tolerance)
        step_lift_z = float(step.lift_z if step.lift_z is not None else tp.lift_z)

        if skill == "push_object":
            z_lo, z_hi, r_obj = self._object_extents(tname)
            obj_h = max(0.015, z_hi - z_lo)
            z_mid = float(tpos[2] + 0.5 * (z_lo + z_hi))
            # Case A: Object fits inside parallel jaws (e.g., Coke can, bottle, block) -> Low-altitude CRADLE-SLIDE!
            # Prevents tall round cans from rolling off sideways or tipping over, and delivers dead-on to goal_pos!
            if r_obj <= 0.038:
                if u_prog < 0.24 or "grasp_yaw" not in state_cache:
                    state_cache["grasp_yaw"] = self._best_grasp_yaw(tname)
                gyaw = float(state_cache["grasp_yaw"])
                open_w = float(np.clip(r_obj + 0.022, 0.036, 0.046))
                # Place rubber finger tips squarely around the object's true vertical midpoint
                cradle_z = float(max(self.spec.robot.workspace_min[2] + 0.016, min(0.14, z_mid + 0.018)))
                skim_z = float(min(self.spec.robot.workspace_max[2] - 0.02, cradle_z + 0.020))
                approach_z = float(min(self.spec.robot.workspace_max[2] - 0.02, max(cradle_z + 0.085, tpos[2] + z_hi + 0.065)))
                above_t = np.array([tpos[0], tpos[1], approach_z], dtype=np.float64)
                grasp_p = np.array([tpos[0], tpos[1], cradle_z], dtype=np.float64)
                goal_skim = np.array([gpos[0], gpos[1], skim_z], dtype=np.float64)
                goal_set = np.array([gpos[0], gpos[1], cradle_z + 0.003], dtype=np.float64)
                goal_ret = np.array([gpos[0], gpos[1], approach_z], dtype=np.float64)
                if u_prog < 0.18:
                    # Rise vertically FIRST so low-starting grippers NEVER clip the side of tall standing cans/bottles!
                    s_xy = self._smoothstep(max(0.0, (u_prog - 0.04) / 0.14))
                    s_z = self._smoothstep(min(1.0, u_prog / 0.10))
                    p_app = np.array([
                        (1.0 - s_xy) * cut_pos[0] + s_xy * above_t[0],
                        (1.0 - s_xy) * cut_pos[1] + s_xy * above_t[1],
                        (1.0 - s_z) * cut_pos[2] + s_z * above_t[2],
                    ], dtype=np.float64)
                    return p_app, gyaw, open_w, "APPROACH_TARGET"
                if u_prog < 0.31:
                    s = self._smoothstep((u_prog - 0.18) / 0.13)
                    return (1.0 - s) * above_t + s * grasp_p, gyaw, open_w, "DESCEND_CRADLE"
                if u_prog < 0.45:
                    live_ee = np.asarray(self.data.site_xpos[self._ee_site_id], dtype=np.float64)
                    if abs(float(live_ee[2]) - cradle_z) > 0.010 and u_prog < 0.37:
                        return grasp_p, gyaw, open_w, "DESCEND_CRADLE"
                    state_cache["slide_start_xy"] = tpos[:2].copy()
                    return grasp_p, gyaw, 0.000, "CRADLE_CLOSE"
                if u_prog < 0.78:
                    s = self._smoothstep((u_prog - 0.45) / 0.33)
                    sxy = state_cache.get("slide_start_xy", tpos[:2])
                    p0 = np.array([sxy[0], sxy[1], skim_z], dtype=np.float64)
                    return (1.0 - s) * p0 + s * goal_skim, gyaw, 0.000, "SLIDE_TO_GOAL"
                if u_prog < 0.88:
                    s = self._smoothstep((u_prog - 0.78) / 0.06)
                    pos = (1.0 - s) * goal_skim + s * goal_set
                    if u_prog < 0.84:
                        return pos, gyaw, 0.000, "SET_AT_GOAL"
                    return goal_set, gyaw, open_w, "RELEASE_AT_GOAL"
                s = self._smoothstep((u_prog - 0.88) / 0.12)
                return (1.0 - s) * goal_set + s * goal_ret, gyaw, open_w, "RETRACT_DONE"

            # Case B: Wide non-graspable object (r_obj > 0.038m) -> Solid closed-finger bumper push (ZERO center gap!)
            if "push_u" not in state_cache:
                dxy = gpos[:2] - tpos[:2]
                dist = float(np.linalg.norm(dxy))
                uvec = (dxy / dist) if dist > 1e-5 else np.array([1.0, 0.0], dtype=np.float64)
                state_cache["push_u"] = uvec
                state_cache["push_init_t"] = tpos.copy()
            uvec = state_cache["push_u"]
            live_d = gpos[:2] - tpos[:2]
            live_dist = float(np.linalg.norm(live_d))
            u_live = (live_d / live_dist) if live_dist > 0.012 else uvec
            pyaw = math.atan2(float(u_live[1]), float(u_live[0])) - math.pi * 0.5
            while pyaw > math.pi * 0.5:
                pyaw -= math.pi
            while pyaw < -math.pi * 0.5:
                pyaw += math.pi
            contact_z = float(tpos[2] + z_lo + 0.35 * obj_h)
            push_z = float(max(0.034, min(0.11, contact_z + 0.022)))
            bump_off = float(r_obj + 0.024)
            behind_hi = np.array([tpos[0] - (bump_off + 0.025) * u_live[0], tpos[1] - (bump_off + 0.025) * u_live[1], push_z + 0.068], dtype=np.float64)
            behind_lo = np.array([tpos[0] - (bump_off + 0.010) * u_live[0], tpos[1] - (bump_off + 0.010) * u_live[1], push_z], dtype=np.float64)
            if u_prog < 0.18:
                s = self._smoothstep(u_prog / 0.18)
                return (1.0 - s) * cut_pos + s * behind_hi, pyaw, 0.002, "APPROACH_BEHIND"
            if u_prog < 0.30:
                s = self._smoothstep((u_prog - 0.18) / 0.12)
                return (1.0 - s) * behind_hi + s * behind_lo, pyaw, 0.002, "LOWER_BEHIND"
            if u_prog < 0.88:
                stop_tol = min(0.018, max(0.012, step_tol * 0.45))
                if live_dist <= stop_tol or "push_done_pos" in state_cache:
                    if "push_done_pos" not in state_cache:
                        ee_now = np.asarray(self.data.site_xpos[self._ee_site_id], dtype=np.float64).copy()
                        state_cache["push_done_pos"] = np.array([ee_now[0] - 0.025 * u_live[0], ee_now[1] - 0.025 * u_live[1], push_z], dtype=np.float64)
                    return state_cache["push_done_pos"], pyaw, 0.006, "GOAL_REACHED"
                # Stay strictly behind object center while advancing smoothly toward goal
                push_xy = tpos[:2] - max(0.006, r_obj - 0.016) * u_live
                return np.array([push_xy[0], push_xy[1], push_z], dtype=np.float64), pyaw, 0.002, "PUSH_TO_GOAL"
            done_p = state_cache.get("push_done_pos", np.asarray(self.data.site_xpos[self._ee_site_id], dtype=np.float64))
            s = self._smoothstep((u_prog - 0.88) / 0.12)
            ret = np.array([done_p[0] - 0.04 * uvec[0], done_p[1] - 0.04 * uvec[1], push_z + 0.085], dtype=np.float64)
            return (1.0 - s) * done_p + s * ret, pyaw, 0.038, "RETRACT_DONE"

        # pick_up OR pick_and_place (container-aware grasp -> lift -> optional carry & drop -> retract)
        # Track live object yaw during approach/descend so rolling pens/bottles stay aligned perpendicular to jaws!
        if u_prog < 0.30 or "grasp_yaw" not in state_cache:
            state_cache["grasp_yaw"] = self._best_grasp_yaw(tname)
        gyaw = float(state_cache["grasp_yaw"])

        # Check LIVE if target is INSIDE a hollow bowl/mug so jaws stay strictly clear of the nearest inner wall!
        src_cont_info = self._container_containing_point(tpos[:2])
        if src_cont_info is not None:
            state_cache["src_cont_info"] = src_cont_info
        else:
            src_cont_info = state_cache.get("src_cont_info")
        open_w = 0.046
        src_clear_z = 0.15
        src_floor_guard = 0.032
        if src_cont_info is not None:
            src_c, src_fl, src_rim = src_cont_info
            c_xy = np.asarray(self.data.site_xpos[self._cont_site_ids[src_c.name]][:2], dtype=np.float64)
            inner_r = float(src_c.outer_radius - src_c.wall_thickness)
            d_off = float(np.linalg.norm(tpos[:2] - c_xy))
            avail_r = max(0.016, inner_r * 0.94 - d_off)
            # Snug grasp opening sized to actual target half-width so compact mugs/cups (r=0.044-0.056m) clear cleanly!
            target_hw = self._object_grasp_half_width(tname)
            desired_open = float(np.clip(target_hw + 0.014, 0.015, 0.036))
            open_w = float(np.clip(min(desired_open, avail_r - 0.011), 0.012, 0.034))
            src_clear_z = max(src_clear_z, src_rim + 0.095)
            # Finger rubber tips reach ee_z - 0.0305 -> +0.029 keeps 1.5mm inner-floor clearance while firmly gripping thin pens!
            src_floor_guard = max(0.030, src_fl + float(src_c.wall_thickness) + 0.029)

        cont = self._resolve_step_destination_container(step)
        if cont is not None and skill == "pick_and_place":
            floor_z = float(self.data.site_xpos[self._cont_site_ids[cont.name]][2]) - cont.wall_thickness - 0.015
            rim_z = floor_z + float(cont.height)
            clear_z = float(min(self.spec.robot.workspace_max[2] - 0.01, max(step_lift_z, rim_z + 0.095, src_clear_z, 0.165)))
            drop_z = float(min(clear_z - 0.02, rim_z + 0.038))
        else:
            clear_z = float(min(self.spec.robot.workspace_max[2] - 0.01, max(step_lift_z, gpos[2] + 0.10, src_clear_z, 0.165)))
            drop_z = float(max(0.036, gpos[2] + 0.020))

        z_lo_p, z_hi_p, _r_p = self._object_extents(tname)
        z_mid_p = float(tpos[2] + 0.5 * (z_lo_p + z_hi_p))
        grasp_z = float(max(self.spec.robot.workspace_min[2] + 0.013, max(src_floor_guard, z_mid_p + 0.020)))
        above_target = np.array([tpos[0], tpos[1], clear_z], dtype=np.float64)
        grasp_pos = np.array([tpos[0], tpos[1], grasp_z], dtype=np.float64)
        live_ee = np.asarray(self.data.site_xpos[self._ee_site_id], dtype=np.float64)

        if skill == "pick_up":
            if u_prog < 0.20:
                s_xy = self._smoothstep(max(0.0, (u_prog - 0.04) / 0.16))
                s_z = self._smoothstep(min(1.0, u_prog / 0.12))
                return np.array([
                    (1.0 - s_xy) * cut_pos[0] + s_xy * above_target[0],
                    (1.0 - s_xy) * cut_pos[1] + s_xy * above_target[1],
                    (1.0 - s_z) * cut_pos[2] + s_z * above_target[2],
                ], dtype=np.float64), gyaw, open_w, "APPROACH_TARGET"
            if u_prog < 0.38:
                s = self._smoothstep((u_prog - 0.20) / 0.18)
                return (1.0 - s) * above_target + s * grasp_pos, gyaw, open_w, "DESCEND_GRASP"
            if u_prog < 0.54:
                if abs(float(live_ee[2]) - grasp_z) > 0.008 and u_prog < 0.46:
                    return grasp_pos, gyaw, open_w, "DESCEND_GRASP"
                state_cache["locked_grasp_xy"] = tpos[:2].copy()
                state_cache["locked_grasp_z"] = grasp_z
                return grasp_pos, gyaw, 0.000, "CLOSE_GRIPPER"
            if u_prog < 0.84:
                s = self._smoothstep((u_prog - 0.54) / 0.30)
                lxy = state_cache.get("locked_grasp_xy", tpos[:2])
                lz = float(state_cache.get("locked_grasp_z", grasp_z))
                p0 = np.array([lxy[0], lxy[1], lz], dtype=np.float64)
                p1 = np.array([lxy[0], lxy[1], clear_z], dtype=np.float64)
                return (1.0 - s) * p0 + s * p1, gyaw, 0.000, "LIFT_TARGET"
            lxy = state_cache.get("locked_grasp_xy", tpos[:2])
            return np.array([lxy[0], lxy[1], clear_z], dtype=np.float64), gyaw, 0.000, "HOLD_LIFTED"

        above_goal = np.array([gpos[0], gpos[1], clear_z], dtype=np.float64)
        drop_pos = np.array([gpos[0], gpos[1], drop_z], dtype=np.float64)

        if u_prog < 0.16:
            s_xy = self._smoothstep(max(0.0, (u_prog - 0.03) / 0.13))
            s_z = self._smoothstep(min(1.0, u_prog / 0.10))
            return np.array([
                (1.0 - s_xy) * cut_pos[0] + s_xy * above_target[0],
                (1.0 - s_xy) * cut_pos[1] + s_xy * above_target[1],
                (1.0 - s_z) * cut_pos[2] + s_z * above_target[2],
            ], dtype=np.float64), gyaw, open_w, "APPROACH_TARGET"
        if u_prog < 0.30:
            s = self._smoothstep((u_prog - 0.16) / 0.14)
            return (1.0 - s) * above_target + s * grasp_pos, gyaw, open_w, "DESCEND_GRASP"
        if u_prog < 0.44:
            # Never close fingers while still above target — wait until live_ee reaches grasp_z!
            if abs(float(live_ee[2]) - grasp_z) > 0.008 and u_prog < 0.36:
                return grasp_pos, gyaw, open_w, "DESCEND_GRASP"
            state_cache["locked_grasp_xy"] = tpos[:2].copy()
            state_cache["locked_grasp_z"] = grasp_z
            return grasp_pos, gyaw, 0.000, "CLOSE_GRIPPER"
        if u_prog < 0.58:
            s = self._smoothstep((u_prog - 0.44) / 0.14)
            lxy = state_cache.get("locked_grasp_xy", tpos[:2])
            lz = float(state_cache.get("locked_grasp_z", grasp_z))
            p0 = np.array([lxy[0], lxy[1], lz], dtype=np.float64)
            p1 = np.array([lxy[0], lxy[1], clear_z], dtype=np.float64)
            return (1.0 - s) * p0 + s * p1, gyaw, 0.000, "LIFT_TARGET"
        if u_prog < 0.75:
            s = self._smoothstep((u_prog - 0.58) / 0.17)
            lxy = state_cache.get("locked_grasp_xy", tpos[:2])
            p0 = np.array([lxy[0], lxy[1], clear_z], dtype=np.float64)
            return (1.0 - s) * p0 + s * above_goal, gyaw, 0.000, "CARRY_TO_GOAL"
        if u_prog < 0.87:
            s = self._smoothstep((u_prog - 0.75) / 0.07)
            pos = (1.0 - s) * above_goal + s * drop_pos
            if u_prog < 0.82:
                return pos, gyaw, 0.000, "LOWER_TO_DROP"
            return drop_pos, gyaw, 0.046, "RELEASE_IN_GOAL"
        s = self._smoothstep((u_prog - 0.87) / 0.13)
        return (1.0 - s) * drop_pos + s * above_goal, gyaw, 0.046, "RETRACT_DONE"

    def rollout_autonomous_task(
        self,
        prefix_actions: list[list[float]],
        *,
        future_duration_sec: float | None = None,
        future_fps: float = 10.0,
        render: bool = True,
        width: int | None = None,
        height: int | None = None,
        check_replay: bool = True,
        prefix_pacing: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Run prefix actions (0..t_cut), then AUTONOMOUSLY execute full-horizon closed-loop physical task (single or multi-step)."""
        r = self.spec.robot
        w = int(width or self.spec.camera.width)
        h = int(height or self.spec.camera.height)
        tp = self.spec.task_program
        dur = float(future_duration_sec if future_duration_sec is not None else (tp.horizon_sec if tp is not None else 3.0))
        n_future = max(1, int(round(dur * future_fps)))
        dt_future = 1.0 / max(future_fps, 1.0)
        substeps_future = max(self.spec.frame_skip, min(55, int(round(dt_future / max(self.spec.timestep, 1e-4)))))
        steps = self._resolved_skill_steps()
        total_ratio = sum(float(s.duration_ratio) for s in steps) or 1.0
        step_bounds: list[tuple[float, float]] = []
        acc = 0.0
        for s in steps:
            nxt = acc + float(s.duration_ratio) / total_ratio
            step_bounds.append((acc, nxt))
            acc = nxt
        if step_bounds:
            step_bounds[-1] = (step_bounds[-1][0], 1.0)

        def _run_once(
            renderer: Any | None,
            *,
            audit_clip: bool = True,
        ) -> tuple[
            list[np.ndarray],
            list[str],
            list[list[float]],
            dict[str, list[list[float]]],
            list[float],
            float,
            float,
            int,
            list[dict[str, Any]],
            dict[str, Any],
            dict[str, Any],
        ]:
            self.reset(0)
            frames_loc: list[np.ndarray] = []
            phases_loc: list[str] = []
            ee_loc: list[list[float]] = []
            obj_loc: dict[str, list[list[float]]] = {k: [] for k in self._obj_body_ids}
            dq_loc: list[float] = []
            init_p = self.max_penetration()
            worst_p = init_p
            vsteps = 0

            clip_samples: list[dict[str, Any]] = []
            sample_stride = max(1, n_future // 10)
            if audit_clip:
                clip_samples.append(self.audit_visual_interpenetration(time_s=0.0))

            def _rec(phase_lbl: str) -> None:
                phases_loc.append(phase_lbl)
                ee_loc.append([float(x) for x in self.data.site_xpos[self._ee_site_id]])
                for nm, bid in self._obj_body_ids.items():
                    obj_loc[nm].append([float(x) for x in self.data.xpos[bid]])
                dq_loc.append(float(self.data.qpos[self._drawer_qadr]) if self._drawer_qadr is not None else 0.0)
                if renderer is not None:
                    renderer.update_scene(self.data, camera="front_cam")
                    frames_loc.append(renderer.render().copy())

            _rec("PREFIX")
            for act in prefix_actions[:-1] if len(prefix_actions) > 1 else []:
                self.step_raw_action(act)
                p = self.max_penetration()
                worst_p = max(worst_p, p)
                fin_ok = bool(np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
                if p > 0.012 or not fin_ok:
                    vsteps += 1
                _rec("PREFIX")

            cut_pos = np.asarray(self.data.site_xpos[self._ee_site_id], dtype=np.float64).copy()
            cut_yaw = self._current_world_ee_yaw()
            cut_grip = float(self.data.qpos[self._finger_qadr[0]])
            if len(ee_loc) >= 2:
                last_vel = (np.asarray(ee_loc[-1]) - np.asarray(ee_loc[-2])) / max(dt_future, 1e-6)
            else:
                last_vel = np.zeros(3, dtype=np.float64)

            pacing_profile = tp.pacing_profile if tp is not None else "uniform"
            active_win = tp.active_phase_window if tp is not None else None
            pacing_meta: dict[str, Any] = {"profile": "uniform", "window": [0.0, 1.0], "gamma": 1.0}
            step_results_loc: list[dict[str, Any]] = []
            step_cache: dict[str, Any] = {}
            cur_step_idx = 0
            step_cut_pos = cut_pos.copy()
            step_cut_yaw = cut_yaw
            step_cut_grip = cut_grip

            for k in range(1, n_future + 1):
                u_raw = k / float(n_future)
                u_prog, pacing_meta = self._compute_pacing_warp(
                    u_raw, pacing_profile, active_win, prefix_actions, prefix_pacing, future_duration_sec=dur
                )
                t_after = k * dt_future
                if steps:
                    si = len(steps) - 1
                    for idx_b, (b_lo, b_hi) in enumerate(step_bounds):
                        if u_prog <= b_hi + 1e-9:
                            si = idx_b
                            break
                    while cur_step_idx < si:
                        prev_st = steps[cur_step_idx]
                        self._active_step_override = prev_st
                        step_results_loc.append(
                            {
                                "step_index": cur_step_idx,
                                "label": prev_st.label or prev_st.skill_type,
                                "skill_type": prev_st.skill_type,
                                "target_object": self._resolve_step_target_name(prev_st) if prev_st.skill_type not in ("close_drawer", "open_drawer", "retract", "wait") else None,
                                "success": bool(self._is_step_success(prev_st)),
                            }
                        )
                        cur_step_idx += 1
                        step_cache = {}
                        step_cut_pos = np.asarray(self.data.site_xpos[self._ee_site_id], dtype=np.float64).copy()
                        step_cut_yaw = self._current_world_ee_yaw()
                        step_cut_grip = float(self.data.qpos[self._finger_qadr[0]])
                    st_cur = steps[cur_step_idx]
                    b_lo, b_hi = step_bounds[cur_step_idx]
                    u_local = float(np.clip((u_prog - b_lo) / max(b_hi - b_lo, 1e-6), 0.0, 1.0))
                    self._active_step_override = st_cur
                    tgt_p, tgt_y, tgt_g, ph = self._compute_closed_loop_command(
                        u_local, step_cut_pos, step_cut_yaw, step_cut_grip, last_vel, t_after, step_cache, step_override=st_cur
                    )
                    if len(steps) > 1:
                        ph = f"S{cur_step_idx + 1}:{ph}"
                else:
                    self._active_step_override = None
                    tgt_p, tgt_y, tgt_g, ph = self._compute_closed_loop_command(
                        u_prog, cut_pos, cut_yaw, cut_grip, last_vel, t_after, step_cache
                    )
                self._set_cartesian_ctrl(tgt_p, tgt_y, tgt_g)
                for _ in range(substeps_future):
                    mujoco.mj_step(self.model, self.data)
                p = self.max_penetration()
                worst_p = max(worst_p, p)
                fin_ok = bool(np.all(np.isfinite(self.data.qpos)) and np.all(np.isfinite(self.data.qvel)))
                if p > 0.012 or not fin_ok:
                    vsteps += 1
                if audit_clip and (k % sample_stride == 0 or k == n_future):
                    clip_samples.append(self.audit_visual_interpenetration(time_s=t_after))
                _rec(ph)

            if steps:
                while cur_step_idx < len(steps):
                    st_fin = steps[cur_step_idx]
                    self._active_step_override = st_fin
                    step_results_loc.append(
                        {
                            "step_index": cur_step_idx,
                            "label": st_fin.label or st_fin.skill_type,
                            "skill_type": st_fin.skill_type,
                            "target_object": self._resolve_step_target_name(st_fin) if st_fin.skill_type not in ("close_drawer", "open_drawer", "retract", "wait") else None,
                            "success": bool(self._is_step_success(st_fin)),
                        }
                    )
                    cur_step_idx += 1
            self._active_step_override = None
            self._step_results = list(step_results_loc)

            if audit_clip and clip_samples:
                init_aud = clip_samples[0]
                max_tbl = max(float(s["max_table_clip_mm"]) for s in clip_samples)
                max_obj = max(float(s["max_object_clip_mm"]) for s in clip_samples)
                max_arm = max(float(s.get("max_arm_clip_mm", 0.0)) for s in clip_samples)
                peak_all = max(float(s["peak_rollout_visual_clip_mm"]) for s in clip_samples)
                worst_s = max(clip_samples, key=lambda s: float(s["peak_rollout_visual_clip_mm"]))
                dedup: dict[tuple[str, str], dict[str, Any]] = {}
                for s in clip_samples:
                    for cp in s.get("clip_pairs", []):
                        key = (str(cp["geom_a"]), str(cp["geom_b"]))
                        if key not in dedup or float(cp["overlap_mm"]) > float(dedup[key]["overlap_mm"]):
                            dedup[key] = cp
                merged_pairs = sorted(dedup.values(), key=lambda d: float(d["overlap_mm"]), reverse=True)[:12]
                vclip_merged = {
                    "max_table_clip_mm": round(max_tbl, 2),
                    "max_object_clip_mm": round(max_obj, 2),
                    "max_arm_clip_mm": round(max_arm, 2),
                    "max_initial_visual_clip_mm": round(float(init_aud["max_initial_visual_clip_mm"]), 2),
                    "peak_rollout_visual_clip_mm": round(peak_all, 2),
                    "max_visual_clip_mm": round(peak_all, 2),
                    "worst_time_s": round(float(worst_s.get("worst_time_s", 0.0)), 2),
                    "passed": all(bool(s["passed"]) for s in clip_samples),
                    "clip_pairs": merged_pairs,
                }
            else:
                vclip_merged = {
                    "max_table_clip_mm": 0.0,
                    "max_object_clip_mm": 0.0,
                    "max_arm_clip_mm": 0.0,
                    "max_initial_visual_clip_mm": 0.0,
                    "peak_rollout_visual_clip_mm": 0.0,
                    "max_visual_clip_mm": 0.0,
                    "worst_time_s": 0.0,
                    "passed": True,
                    "clip_pairs": [],
                }
            return frames_loc, phases_loc, ee_loc, obj_loc, dq_loc, init_p, worst_p, vsteps, step_results_loc, pacing_meta, vclip_merged

        renderer = mujoco.Renderer(self.model, height=h, width=w) if render else None
        try:
            (
                frames,
                phases,
                ee_pos,
                obj_pos,
                dq_hist,
                init_pen,
                worst_pen,
                viol_steps,
                step_results,
                pacing_used,
                visual_clip_audit,
            ) = _run_once(renderer, audit_clip=True)
        finally:
            if renderer is not None:
                renderer.close()

        task_success = self.is_task_success()
        final_reward = self.compute_reward()
        end_state_audit = self.audit_end_state_semantics()
        tname = self._resolve_target_name()
        target_disp = 0.0
        final_target_to_goal = 0.0
        if tname is not None and obj_pos.get(tname):
            p0 = np.asarray(obj_pos[tname][0], dtype=np.float64)
            p1 = np.asarray(obj_pos[tname][-1], dtype=np.float64)
            target_disp = float(np.linalg.norm(p1 - p0))
            final_target_to_goal = float(np.linalg.norm(p1[:2] - self._resolve_goal_pos()[:2]))
        drawer_disp = abs(dq_hist[-1] - dq_hist[0]) if dq_hist else 0.0

        # Capture final qpos BEFORE optional replay check (do NOT silently reset self.data!)
        qpos_ref = self.data.qpos.copy()
        replay_max_diff = 0.0
        if check_replay:
            _run_once(None, audit_clip=False)
            replay_max_diff = float(np.max(np.abs(self.data.qpos - qpos_ref))) if qpos_ref.size else 0.0

        return {
            "frames": frames,
            "phase_labels": phases,
            "ee_positions": ee_pos,
            "object_positions": obj_pos,
            "drawer_qpos_history": dq_hist,
            "task_success": task_success,
            "final_reward": round(final_reward, 4),
            "target_object": tname,
            "target_displacement_m": round(target_disp, 4),
            "final_target_to_goal_xy_m": round(final_target_to_goal, 4),
            "drawer_displacement_m": round(drawer_disp, 4),
            "initial_max_penetration": init_pen,
            "max_penetration": worst_pen,
            "constraint_violation_rate": viol_steps / max(1, len(ee_pos) - 1),
            "replay_max_diff": replay_max_diff,
            "step_results": step_results,
            "pacing_used": pacing_used,
            "visual_clip_audit": visual_clip_audit,
            "end_state_audit": end_state_audit,
            "complexity": scene_complexity_metrics(self.spec, self.mjcf_xml),
        }

    def verify_rl_training_readiness(self, *, n_seeds: int = 5) -> dict[str, Any]:
        """Verify that this generated world is directly usable as a deterministic, leak-free RL task."""
        reasons: list[str] = []
        # 1. Leak-free low-dim observation
        self.reset(0)
        obs0 = self.get_rl_observation()
        obs_dim = sum(len(v) for v in obs0.values())
        obs_clean = set(obs0.keys()).isdisjoint(set(FORBIDDEN_OBS_FIELDS))
        if not obs_clean:
            reasons.append("forbidden_observation_leakage")

        # 2. Multi-seed deterministic replay
        worst_det = 0.0
        rng_acts = [np.sin(np.arange(4) + 0.3 * i) * 0.4 for i in range(12)]
        for s in range(n_seeds):
            self.reset(s)
            for a in rng_acts:
                self.step_rl_action(a)
            ref = self.data.qpos.copy()
            self.reset(s)
            for a in rng_acts:
                self.step_rl_action(a)
            worst_det = max(worst_det, float(np.max(np.abs(self.data.qpos - ref))) if ref.size else 0.0)
        if worst_det >= 1e-12:
            reasons.append(f"nondeterministic_replay:{worst_det:.2e}")

        # 3. Random policy non-triviality check
        rng = np.random.default_rng(42)
        self.reset(0)
        init_success = self.is_task_success()
        rand_success = init_success
        rand_rew = self.compute_reward()
        for _ in range(25):
            _o, rand_rew, succ, _info = self.step_rl_action(rng.uniform(-1.0, 1.0, size=4))
            rand_success = rand_success or succ
        if init_success:
            reasons.append("trivial_already_solved_at_t0")

        # 4. Autonomous closed-loop expert solvability
        expert = self.rollout_autonomous_task([], future_fps=10.0, render=False, check_replay=False)
        exp_succ = bool(expert["task_success"])
        exp_rew = float(expert["final_reward"])
        if not exp_succ:
            reasons.append("expert_failed_to_solve_task")
        if float(expert["constraint_violation_rate"]) > 0.05:
            reasons.append(f"high_violation_rate:{expert['constraint_violation_rate']:.3f}")

        return {
            "ready_for_rl": len(reasons) == 0,
            "determinism_max_diff": worst_det,
            "obs_leakage_clean": obs_clean,
            "obs_dim": obs_dim,
            "action_dim": 6 if self._is_articulated else 4,
            "kinematics_mode": self.spec.robot.kinematics_mode,
            "fixed_base_anchor": list(self._base_pos) if self._is_articulated else None,
            "init_success": init_success,
            "random_success": rand_success,
            "random_final_reward": round(float(rand_rew), 4),
            "expert_success": exp_succ,
            "expert_final_reward": round(exp_rew, 4),
            "expert_violation_rate": round(float(expert["constraint_violation_rate"]), 4),
            "reasons": reasons,
        }
