"""Fixed EWR Pydantic v2 schema with strict physical and anti-leakage validation."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FORBIDDEN_OBS_FIELDS: frozenset[str] = frozenset(
    {
        "object_id",
        "world_template_id",
        "is_success",
        "is_failure",
        "task_id",
        "ewr_hash",
        "seed",
        "template",
        "source_video",
        "video_id",
        "intent_prompt",
    }
)

FORBIDDEN_OBS_SUBSTRINGS: tuple[str, ...] = (
    "object_id",
    "world_template_id",
    "is_success",
)

ALLOWED_OBS_FIELDS: frozenset[str] = frozenset(
    {
        "ee_pos",
        "ee_vel",
        "gripper_width",
        "target_pos",
        "target_vel",
        "goal_delta",
        "joint_pos",
        "joint_vel",
        "contact_force",
        "task_phase",
    }
)

_SHAPE_DIM_COUNT: dict[str, int] = {
    "box": 3,
    "sphere": 1,
    "cylinder": 2,
    "capsule": 2,
}


def _validate_friction_tuple(
    v: tuple[float, float, float],
) -> tuple[float, float, float]:
    sliding, torsional, rolling = v
    if not (0.0 < sliding <= 2.0):
        raise ValueError(f"sliding friction must be in (0, 2.0], got {sliding}")
    if torsional < 0.0 or rolling < 0.0:
        raise ValueError(f"torsional/rolling friction must be >= 0, got {v}")
    if not all(math.isfinite(x) for x in v):
        raise ValueError(f"friction values must be finite, got {v}")
    return v


def _validate_finite_vec3(v: tuple[float, float, float], name: str) -> tuple[float, float, float]:
    if not all(math.isfinite(x) for x in v):
        raise ValueError(f"{name} must contain finite floats, got {v}")
    return v


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TableEntity(_StrictModel):
    name: str = Field(default="table", min_length=1)
    size: tuple[float, float, float] = (0.45, 0.45, 0.04)
    top_z: float = 0.0
    friction: tuple[float, float, float] = (0.6, 0.005, 0.0001)
    rgba: tuple[float, float, float, float] = (0.76, 0.70, 0.60, 1.0)

    @field_validator("size")
    @classmethod
    def _check_size(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        _validate_finite_vec3(v, "table.size")
        if any(x <= 0.0 for x in v):
            raise ValueError(f"table size dimensions must be > 0, got {v}")
        return v

    @field_validator("top_z")
    @classmethod
    def _check_top_z(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError(f"table.top_z must be finite, got {v}")
        return v

    @field_validator("friction")
    @classmethod
    def _check_friction(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        return _validate_friction_tuple(v)


class AgentEntity(_StrictModel):
    name: str = Field(default="agent", min_length=1)
    kind: Literal["cartesian_pusher", "cartesian_gripper"] = "cartesian_pusher"
    init_pos: tuple[float, float, float] = (-0.12, 0.0, 0.03)
    init_gripper: float = Field(default=0.035, ge=0.0, le=0.08)
    workspace_min: tuple[float, float, float] = (-0.30, -0.30, 0.012)
    workspace_max: tuple[float, float, float] = (0.30, 0.30, 0.30)
    max_step_delta: float = Field(default=0.025, gt=0.0, le=0.1)

    @field_validator("init_pos", "workspace_min", "workspace_max")
    @classmethod
    def _check_vec3(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        return _validate_finite_vec3(v, "agent vector")

    @model_validator(mode="after")
    def _check_workspace(self) -> AgentEntity:
        for i, axis in enumerate(("x", "y", "z")):
            if self.workspace_min[i] >= self.workspace_max[i]:
                raise ValueError(
                    f"workspace_min[{axis}]={self.workspace_min[i]} must be < workspace_max[{axis}]={self.workspace_max[i]}"
                )
        return self


class RigidObject(_StrictModel):
    name: str = Field(min_length=1)
    shape: Literal["box", "sphere", "cylinder", "capsule"] = "box"
    size: list[float]
    mass: float = Field(default=0.25, gt=0.0, le=50.0)
    friction: tuple[float, float, float] = (0.5, 0.005, 0.0001)
    init_pos: tuple[float, float, float]
    init_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    movable: bool = True
    rgba: tuple[float, float, float, float] = (0.20, 0.55, 0.85, 1.0)

    @field_validator("size")
    @classmethod
    def _check_size_positive(cls, v: list[float]) -> list[float]:
        if not v or any((not math.isfinite(x) or x <= 0.0) for x in v):
            raise ValueError(f"object size values must all be finite and > 0, got {v}")
        return v

    @field_validator("friction")
    @classmethod
    def _check_friction(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        return _validate_friction_tuple(v)

    @field_validator("init_pos")
    @classmethod
    def _check_init_pos(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        return _validate_finite_vec3(v, "object.init_pos")

    @field_validator("init_quat")
    @classmethod
    def _check_quat(cls, v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        if not all(math.isfinite(x) for x in v):
            raise ValueError(f"init_quat must be finite, got {v}")
        if sum(x * x for x in v) <= 1e-12:
            raise ValueError(f"init_quat must have non-zero norm, got {v}")
        return v

    @model_validator(mode="after")
    def _check_shape_dim_count(self) -> RigidObject:
        expected = _SHAPE_DIM_COUNT[self.shape]
        if len(self.size) != expected:
            raise ValueError(
                f"shape '{self.shape}' requires {expected} size params, got {len(self.size)}: {self.size}"
            )
        return self


class ArticulatedFixture(_StrictModel):
    name: str = Field(min_length=1)
    kind: Literal["drawer"] = "drawer"
    base_pos: tuple[float, float, float]
    box_size: tuple[float, float, float] = (0.11, 0.12, 0.045)
    wall_thickness: float = Field(default=0.01, gt=0.0, le=0.05)
    slide_axis: tuple[float, float, float] = (0.0, -1.0, 0.0)
    slide_range: tuple[float, float] = (0.0, 0.20)
    init_qpos: float = 0.0
    damping: float = Field(default=2.0, ge=0.0, le=100.0)
    mass: float = Field(default=0.6, gt=0.0, le=50.0)
    friction: tuple[float, float, float] = (0.4, 0.005, 0.0001)
    rgba: tuple[float, float, float, float] = (0.65, 0.45, 0.28, 1.0)

    @field_validator("base_pos", "slide_axis")
    @classmethod
    def _check_vec3(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        return _validate_finite_vec3(v, "fixture vector")

    @field_validator("box_size")
    @classmethod
    def _check_box_size(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        _validate_finite_vec3(v, "fixture.box_size")
        if any(x <= 0.0 for x in v):
            raise ValueError(f"fixture box_size must be > 0, got {v}")
        return v

    @field_validator("friction")
    @classmethod
    def _check_friction(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        return _validate_friction_tuple(v)

    @model_validator(mode="after")
    def _check_slide_params(self) -> ArticulatedFixture:
        if sum(x * x for x in self.slide_axis) <= 1e-12:
            raise ValueError(f"slide_axis must be non-zero, got {self.slide_axis}")
        lo, hi = self.slide_range
        if lo >= hi:
            raise ValueError(f"slide_range[0]={lo} must be < slide_range[1]={hi}")
        if not (lo <= self.init_qpos <= hi):
            raise ValueError(f"init_qpos={self.init_qpos} must lie in slide_range={self.slide_range}")
        return self


class EntitiesConfig(_StrictModel):
    table: TableEntity = Field(default_factory=TableEntity)
    agent: AgentEntity = Field(default_factory=AgentEntity)
    objects: list[RigidObject] = Field(default_factory=list)
    fixtures: list[ArticulatedFixture] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_unique_names(self) -> EntitiesConfig:
        names = [obj.name for obj in self.objects] + [fix.name for fix in self.fixtures]
        if len(names) != len(set(names)):
            raise ValueError(f"entity names must be unique across objects and fixtures, got {names}")
        if not self.objects and not self.fixtures:
            raise ValueError("entities must contain at least one object or fixture")
        return self


class SpatialRelation(_StrictModel):
    subject: str = Field(min_length=1)
    predicate: Literal["on", "in_front_of", "near", "inside"] = "on"
    object: str = Field(min_length=1)
    min_clearance: float = Field(default=0.0, ge=0.0, le=1.0)


class DynamicsConfig(_StrictModel):
    timestep: float = Field(default=0.002, ge=0.0005, le=0.02)
    frame_skip: int = Field(default=10, ge=1, le=50)
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    integrator: Literal["implicitfast", "Euler", "RK4"] = "implicitfast"
    solver_iterations: int = Field(default=50, ge=10, le=300)
    contact_damping_ratio: float = Field(default=1.0, gt=0.0, le=20.0)

    @field_validator("gravity")
    @classmethod
    def _check_gravity(cls, v: tuple[float, float, float]) -> tuple[float, float, float]:
        return _validate_finite_vec3(v, "gravity")


class TaskStage(_StrictModel):
    """Single stage specification inside a multi-stage or composite task."""

    stage_id: str = Field(min_length=1)
    action_type: Literal["push", "pick_place", "drawer"]
    target_entity: str = Field(min_length=1)
    goal_pos: tuple[float, float, float] | None = None
    goal_joint_pos: float | None = None
    goal_direction: Literal["ge", "le", "abs"] = "abs"
    goal_tolerance: float = Field(default=0.035, gt=0.0, le=0.15)
    description: str = ""

    @field_validator("goal_pos")
    @classmethod
    def _check_stage_goal_pos(
        cls, v: tuple[float, float, float] | None
    ) -> tuple[float, float, float] | None:
        if v is not None:
            _validate_finite_vec3(v, "stage.goal_pos")
        return v


class VideoConditioningMeta(_StrictModel):
    """Real-video prefix & intent metadata attached to TaskConfig (never exposed to policy obs)."""

    video_id: str = Field(min_length=1)
    video_path: str | None = None
    video_sha256: str | None = None
    prefix_frames: int = Field(default=6, ge=2, le=18000)
    cut_frame: int | None = Field(default=None, ge=0)
    intent_prompt: str = Field(default="", max_length=500)
    sol_source_dir: str | None = None


class TaskConfig(_StrictModel):
    task_id: str = Field(min_length=1)
    template: Literal["push", "pick_place", "drawer", "composite"]
    description: str = Field(min_length=1)
    target_entity: str = Field(min_length=1)
    goal_pos: tuple[float, float, float] | None = None
    goal_joint_pos: float | None = None
    goal_tolerance: float = Field(default=0.035, gt=0.0, le=0.15)
    max_steps: int = Field(default=150, ge=10, le=1000)
    reward_type: Literal["dense", "sparse"] = "dense"
    success_bonus: float = Field(default=10.0, gt=0.0, le=1000.0)
    stages: list[TaskStage] = Field(default_factory=list)
    source_video: VideoConditioningMeta | None = None

    @field_validator("goal_pos")
    @classmethod
    def _check_goal_pos(
        cls, v: tuple[float, float, float] | None
    ) -> tuple[float, float, float] | None:
        if v is not None:
            _validate_finite_vec3(v, "task.goal_pos")
        return v


class ObservationConfig(_StrictModel):
    fields: list[str] = Field(
        default_factory=lambda: ["ee_pos", "ee_vel", "target_pos", "goal_delta"],
        min_length=1,
    )
    include_images: Literal[False] = False

    @field_validator("fields")
    @classmethod
    def _check_no_leakage(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("observation.fields must be non-empty")
        for field in v:
            lowered = field.strip().lower()
            if lowered in FORBIDDEN_OBS_FIELDS or any(
                sub in lowered for sub in FORBIDDEN_OBS_SUBSTRINGS
            ):
                raise ValueError(f"forbidden leakage field in observation.fields: '{field}'")
            if field not in ALLOWED_OBS_FIELDS:
                raise ValueError(
                    f"unsupported observation field '{field}'; allowed: {sorted(ALLOWED_OBS_FIELDS)}"
                )
        if len(v) != len(set(v)):
            raise ValueError(f"duplicate fields in observation.fields: {v}")
        return v


class RandomizationConfig(_StrictModel):
    object_pos_noise_xy: float = Field(default=0.005, ge=0.0, le=0.1)
    goal_pos_noise_xy: float = Field(default=0.0, ge=0.0, le=0.1)
    mass_scale_range: tuple[float, float] = (0.9, 1.1)
    friction_scale_range: tuple[float, float] = (0.9, 1.1)

    @field_validator("mass_scale_range", "friction_scale_range")
    @classmethod
    def _check_scale_range(cls, v: tuple[float, float]) -> tuple[float, float]:
        lo, hi = v
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"scale range must be finite, got {v}")
        if lo <= 0.0 or hi > 5.0 or lo > hi:
            raise ValueError(f"scale range must satisfy 0 < lo <= hi <= 5.0, got {v}")
        return v


class EWR(_StrictModel):
    """Fixed 6-field Executable World Representation contract."""

    entities: EntitiesConfig
    relations: list[SpatialRelation] = Field(default_factory=list)
    dynamics: DynamicsConfig = Field(default_factory=DynamicsConfig)
    task: TaskConfig
    observation: ObservationConfig = Field(default_factory=ObservationConfig)
    randomization: RandomizationConfig = Field(default_factory=RandomizationConfig)

    @model_validator(mode="after")
    def _check_task_bindings(self) -> EWR:
        object_names = {o.name for o in self.entities.objects}
        fixture_names = {f.name for f in self.entities.fixtures}

        if self.task.template == "composite" or self.task.stages:
            if self.task.template == "composite" and not self.task.stages:
                raise ValueError("task.stages must be non-empty when task.template == 'composite'")
            for stage in self.task.stages:
                if stage.action_type in ("push", "pick_place"):
                    if stage.target_entity not in object_names:
                        raise ValueError(
                            f"stage '{stage.stage_id}' target_entity '{stage.target_entity}' must exist in entities.objects"
                        )
                    if stage.goal_pos is None:
                        raise ValueError(
                            f"stage '{stage.stage_id}' requires goal_pos for action_type '{stage.action_type}'"
                        )
                elif stage.action_type == "drawer":
                    if stage.target_entity not in fixture_names:
                        raise ValueError(
                            f"stage '{stage.stage_id}' target_entity '{stage.target_entity}' must exist in entities.fixtures"
                        )
                    if stage.goal_joint_pos is None:
                        raise ValueError(
                            f"stage '{stage.stage_id}' requires goal_joint_pos for action_type 'drawer'"
                        )
                    fixture = next(
                        f for f in self.entities.fixtures if f.name == stage.target_entity
                    )
                    lo, hi = fixture.slide_range
                    if not (lo <= stage.goal_joint_pos <= hi):
                        raise ValueError(
                            f"stage '{stage.stage_id}' goal_joint_pos={stage.goal_joint_pos} must lie in slide_range={fixture.slide_range}"
                        )
            return self

        if self.task.template in ("push", "pick_place"):
            if self.task.target_entity not in object_names:
                raise ValueError(
                    f"task.target_entity '{self.task.target_entity}' must exist in entities.objects"
                )
            if self.task.goal_pos is None:
                raise ValueError(f"task.goal_pos is required for template '{self.task.template}'")
        elif self.task.template == "drawer":
            if self.task.target_entity not in fixture_names:
                raise ValueError(
                    f"task.target_entity '{self.task.target_entity}' must exist in entities.fixtures"
                )
            if self.task.goal_joint_pos is None:
                raise ValueError("task.goal_joint_pos is required for template 'drawer'")
            fixture = next(f for f in self.entities.fixtures if f.name == self.task.target_entity)
            lo, hi = fixture.slide_range
            if not (lo <= self.task.goal_joint_pos <= hi):
                raise ValueError(
                    f"task.goal_joint_pos={self.task.goal_joint_pos} must lie in slide_range={fixture.slide_range}"
                )
        return self
