"""Pydantic v2 dataset schemas, physical anti-leakage boundaries, and Stage 2 contracts."""

from __future__ import annotations

import math
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ewr.schema import ALLOWED_OBS_FIELDS, FORBIDDEN_OBS_FIELDS, FORBIDDEN_OBS_SUBSTRINGS

DatasetSource = Literal["droid", "robonet", "oxe", "synthetic"]
SplitName = Literal["dev", "val", "test"]
TaskFamily = Literal["push", "pick_place", "drawer", "other"]


def _is_hidden_gt_path(path_str: str | None) -> bool:
    if not path_str:
        return False
    norm = path_str.replace("\\", "/").lower()
    parts = [p for p in PurePosixPath(norm).parts if p]
    if any(p == "hidden_gt" or "hidden_gt" in p for p in parts):
        return True
    win_parts = [p for p in PureWindowsPath(path_str.lower()).parts if p]
    return any(p == "hidden_gt" or "hidden_gt" in p for p in win_parts)


def _check_finite_matrix(matrix: list[list[float]], rows: int, cols: int, name: str) -> None:
    if len(matrix) != rows:
        raise ValueError(f"{name} must have {rows} rows, got {len(matrix)}")
    for r_idx, row in enumerate(matrix):
        if len(row) != cols:
            raise ValueError(f"{name}[{r_idx}] must have {cols} columns, got {len(row)}")
        if not all(math.isfinite(float(x)) for x in row):
            raise ValueError(f"{name}[{r_idx}] must contain finite floats")


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CameraCalibration(_StrictModel):
    """Camera intrinsics/extrinsics or MuJoCo lookat parameters."""

    calibrated: bool = False
    camera_name: str = Field(default="default", min_length=1)
    intrinsics: list[list[float]] | None = None
    extrinsics: list[list[float]] | None = None
    width: int | None = Field(default=None, ge=1)
    height: int | None = Field(default=None, ge=1)
    fovy: float | None = Field(default=None, gt=0.0, lt=180.0)
    azimuth: float | None = None
    elevation: float | None = None
    distance: float | None = Field(default=None, gt=0.0)
    target: tuple[float, float, float] | None = None

    @field_validator("intrinsics")
    @classmethod
    def _validate_intrinsics(cls, v: list[list[float]] | None) -> list[list[float]] | None:
        if v is not None:
            _check_finite_matrix(v, 3, 3, "camera_calibration.intrinsics")
        return v

    @field_validator("extrinsics")
    @classmethod
    def _validate_extrinsics(cls, v: list[list[float]] | None) -> list[list[float]] | None:
        if v is not None:
            _check_finite_matrix(v, 4, 4, "camera_calibration.extrinsics")
        return v

    @field_validator("target")
    @classmethod
    def _validate_target(
        cls, v: tuple[float, float, float] | None
    ) -> tuple[float, float, float] | None:
        if v is not None and not all(math.isfinite(x) for x in v):
            raise ValueError(f"camera_calibration.target must be finite, got {v}")
        return v

    @model_validator(mode="after")
    def _validate_calibration_completeness(self) -> CameraCalibration:
        if self.calibrated:
            has_mat = self.intrinsics is not None and self.extrinsics is not None
            has_lookat = all(
                x is not None
                for x in (self.fovy, self.azimuth, self.elevation, self.distance, self.target)
            )
            if not (has_mat or has_lookat):
                raise ValueError(
                    "calibrated=True requires either (intrinsics & extrinsics) or "
                    "(fovy, azimuth, elevation, distance, target)"
                )
        return self


class ActionConditionSequence(_StrictModel):
    """Normalized action-condition sequence allowed as agent/execution input."""

    fps: float = Field(default=10.0, gt=0.0)
    action_dim: int = Field(ge=1)
    action_space: str = Field(default="cartesian_delta_gripper", min_length=1)
    timestamps: list[float] = Field(default_factory=list)
    actions: list[list[float]] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_sequence(self) -> ActionConditionSequence:
        if len(self.timestamps) != len(self.actions):
            raise ValueError(
                f"timestamps length ({len(self.timestamps)}) must match actions length ({len(self.actions)})"
            )
        for i, t in enumerate(self.timestamps):
            if not math.isfinite(t):
                raise ValueError(f"timestamps[{i}] must be finite")
            if i > 0 and t < self.timestamps[i - 1]:
                raise ValueError(f"timestamps must be non-decreasing at index {i}")
        for i, row in enumerate(self.actions):
            if len(row) != self.action_dim:
                raise ValueError(
                    f"actions[{i}] length ({len(row)}) does not match action_dim ({self.action_dim})"
                )
            if not all(math.isfinite(float(x)) for x in row):
                raise ValueError(f"actions[{i}] must contain finite floats")
        return self


class ContactEvent(_StrictModel):
    """Evaluator contact event tuple."""

    timestamp: float
    body_a: str = Field(min_length=1)
    body_b: str = Field(min_length=1)
    normal_force: float = Field(ge=0.0)

    @field_validator("timestamp", "normal_force")
    @classmethod
    def _check_finite(cls, v: float) -> float:
        if not math.isfinite(v):
            raise ValueError(f"ContactEvent numeric value must be finite, got {v}")
        return v


class HiddenGTStates(_StrictModel):
    """Hidden ground-truth rollout states readable ONLY by evaluator modules."""

    fps: float = Field(default=10.0, gt=0.0)
    timestamps: list[float] = Field(default_factory=list)
    ee_positions: list[list[float]] = Field(default_factory=list)
    ee_velocities: list[list[float]] = Field(default_factory=list)
    object_positions: dict[str, list[list[float]]] = Field(default_factory=dict)
    object_velocities: dict[str, list[list[float]]] = Field(default_factory=dict)
    is_3d: bool = True
    contact_events: list[ContactEvent] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_lengths(self) -> HiddenGTStates:
        n = len(self.timestamps)
        if self.ee_positions and len(self.ee_positions) != n:
            raise ValueError(f"ee_positions length ({len(self.ee_positions)}) != timestamps ({n})")
        if self.ee_velocities and len(self.ee_velocities) != n:
            raise ValueError(f"ee_velocities length ({len(self.ee_velocities)}) != timestamps ({n})")
        for name, seq in self.object_positions.items():
            if len(seq) != n:
                raise ValueError(f"object_positions[{name}] length ({len(seq)}) != timestamps ({n})")
        for name, seq in self.object_velocities.items():
            if len(seq) != n:
                raise ValueError(f"object_velocities[{name}] length ({len(seq)}) != timestamps ({n})")
        return self


class AgentInputBundle(_StrictModel):
    """Strictly sanitized input payload permitted to enter Agent/Harness prompts."""

    sample_id: str = Field(min_length=1)
    dataset_source: DatasetSource
    robot_type: str = Field(min_length=1)
    task_family: TaskFamily
    prefix_video_path: str = Field(min_length=1)
    intent_text: str = Field(default="", max_length=500)
    action_condition_path: str | None = None
    camera_calibration: CameraCalibration = Field(default_factory=CameraCalibration)
    fps: float = Field(default=10.0, gt=0.0)
    t0_frame: int = Field(default=0, ge=0)
    prefix_frames: int = Field(default=6, ge=2, le=18000)
    horizon_frames: int = Field(default=10, ge=1, le=18000)

    @field_validator("prefix_video_path", "action_condition_path")
    @classmethod
    def _reject_hidden_gt(cls, v: str | None) -> str | None:
        if _is_hidden_gt_path(v):
            raise ValueError(f"AgentInputBundle path must NOT reference hidden_gt: '{v}'")
        return v


class VideoBenchmarkSample(_StrictModel):
    """Unified Stage 1 video benchmark sample with physically isolated input vs hidden_gt paths."""

    sample_id: str = Field(min_length=1)
    dataset_source: DatasetSource
    split: SplitName
    source_episode_group: str = Field(min_length=1)
    robot_type: str = Field(min_length=1)
    task_family: TaskFamily

    # Physically isolated agent inputs (ONLY these may enter Agent/Harness).
    prefix_video_path: str = Field(min_length=1)
    intent_text: str = Field(default="", max_length=500)
    action_condition_path: str | None = None
    camera_calibration: CameraCalibration = Field(default_factory=CameraCalibration)

    # Physically isolated hidden ground truth (evaluator-only).
    hidden_gt_video_path: str | None = None
    hidden_gt_states_path: str | None = None

    # Temporal alignment metadata.
    fps: float = Field(default=10.0, gt=0.0)
    t0_frame: int = Field(default=0, ge=0)
    prefix_frames: int = Field(default=6, ge=2, le=18000)
    horizon_frames: int = Field(default=10, ge=1, le=18000)

    @field_validator("prefix_video_path", "action_condition_path")
    @classmethod
    def _validate_agent_paths_clean(cls, v: str | None) -> str | None:
        if _is_hidden_gt_path(v):
            raise ValueError(f"Agent input path must NOT point into hidden_gt: '{v}'")
        return v

    def to_agent_input(self) -> AgentInputBundle:
        """Return a strictly stripped AgentInputBundle with zero hidden_gt fields."""
        return AgentInputBundle(
            sample_id=self.sample_id,
            dataset_source=self.dataset_source,
            robot_type=self.robot_type,
            task_family=self.task_family,
            prefix_video_path=self.prefix_video_path,
            intent_text=self.intent_text,
            action_condition_path=self.action_condition_path,
            camera_calibration=self.camera_calibration,
            fps=self.fps,
            t0_frame=self.t0_frame,
            prefix_frames=self.prefix_frames,
            horizon_frames=self.horizon_frames,
        )


class DatasetSplitManifest(_StrictModel):
    """Lightweight version-controlled manifest listing split samples and metadata."""

    version: int = 1
    dataset_name: str = Field(min_length=1)
    split: Literal["dev", "val", "test", "all"]
    seed: int = 42
    samples: list[VideoBenchmarkSample] = Field(default_factory=list)


class DistributionBounds(_StrictModel):
    """Parameter ranges for Stage 2 training vs held-out unseen reference evaluation."""

    object_pos_xy_min: tuple[float, float] = (-0.08, -0.08)
    object_pos_xy_max: tuple[float, float] = (0.08, 0.08)
    goal_pos_xy_min: tuple[float, float] = (0.08, -0.08)
    goal_pos_xy_max: tuple[float, float] = (0.18, 0.08)
    mass_scale_range: tuple[float, float] = (0.9, 1.1)
    friction_scale_range: tuple[float, float] = (0.9, 1.1)
    layout_distractor_count_range: tuple[int, int] = (0, 0)

    @model_validator(mode="after")
    def _validate_bounds(self) -> DistributionBounds:
        for i, ax in enumerate(("x", "y")):
            if self.object_pos_xy_min[i] > self.object_pos_xy_max[i]:
                raise ValueError(f"object_pos_xy_min[{ax}] > max")
            if self.goal_pos_xy_min[i] > self.goal_pos_xy_max[i]:
                raise ValueError(f"goal_pos_xy_min[{ax}] > max")
        if self.mass_scale_range[0] <= 0.0 or self.mass_scale_range[0] > self.mass_scale_range[1]:
            raise ValueError(f"invalid mass_scale_range: {self.mass_scale_range}")
        if (
            self.friction_scale_range[0] <= 0.0
            or self.friction_scale_range[0] > self.friction_scale_range[1]
        ):
            raise ValueError(f"invalid friction_scale_range: {self.friction_scale_range}")
        if (
            self.layout_distractor_count_range[0] < 0
            or self.layout_distractor_count_range[0] > self.layout_distractor_count_range[1]
        ):
            raise ValueError(
                f"invalid layout_distractor_count_range: {self.layout_distractor_count_range}"
            )
        return self


class Stage2TaskContract(_StrictModel):
    """Contract saved to benchmarks/stage2_tasks/<task_name>.yaml."""

    task_name: str = Field(min_length=1)
    source_benchmark: str = Field(default="robomimic", min_length=1)
    mapped_ewr_template: Literal["push", "pick_place", "drawer"]
    robot_type: str = Field(default="cartesian_gripper", min_length=1)
    obs_whitelist: list[str] = Field(min_length=1)
    action_dim: int = Field(default=4, ge=3, le=12)
    action_bounds: tuple[float, float] = (-1.0, 1.0)
    demo_budget: int = Field(default=20, ge=1)
    train_env_steps: int = Field(default=2000, ge=10)
    train_seeds: list[int] = Field(min_length=1)
    eval_seeds: list[int] = Field(min_length=1)
    max_steps: int = Field(default=160, ge=10, le=1000)
    train_distribution: DistributionBounds = Field(default_factory=DistributionBounds)
    heldout_unseen_distribution: DistributionBounds = Field(default_factory=DistributionBounds)
    source_hdf5_stats: dict[str, Any] = Field(default_factory=dict)

    @field_validator("obs_whitelist")
    @classmethod
    def _validate_obs_whitelist(cls, v: list[str]) -> list[str]:
        for field in v:
            lowered = field.strip().lower()
            if lowered in FORBIDDEN_OBS_FIELDS or any(
                sub in lowered for sub in FORBIDDEN_OBS_SUBSTRINGS
            ):
                raise ValueError(f"forbidden leakage field in obs_whitelist: '{field}'")
            if field not in ALLOWED_OBS_FIELDS:
                raise ValueError(
                    f"unsupported obs_whitelist field '{field}'; allowed={sorted(ALLOWED_OBS_FIELDS)}"
                )
        if len(v) != len(set(v)):
            raise ValueError(f"duplicate entries in obs_whitelist: {v}")
        return v

    @model_validator(mode="after")
    def _validate_seed_disjointness(self) -> Stage2TaskContract:
        overlap = sorted(set(self.train_seeds) & set(self.eval_seeds))
        if overlap:
            raise ValueError(f"train_seeds and eval_seeds must be disjoint, overlap={overlap}")
        if self.action_bounds[0] >= self.action_bounds[1]:
            raise ValueError(f"invalid action_bounds: {self.action_bounds}")
        return self


def resolve_sample_path(path_str: str | None, base_dir: Path | None = None) -> Path | None:
    """Resolve a manifest path relative to base_dir when not absolute."""
    if not path_str:
        return None
    p = Path(path_str)
    if p.is_absolute() or base_dir is None:
        return p
    return (base_dir / p).resolve()
