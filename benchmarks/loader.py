"""Load YAML/JSON task specifications from benchmarks/tasks, selection_tasks, and hidden_tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field


class StageSpec(BaseModel):
    """Single stage inside a multi-stage or composite task."""

    model_config = ConfigDict(extra="forbid")

    stage_id: str = Field(min_length=1)
    action_type: Literal["push", "pick_place", "drawer"]
    target_entity: str = Field(min_length=1)
    goal_pos: tuple[float, float, float] | None = None
    goal_joint_pos: float | None = None
    goal_direction: Literal["ge", "le", "abs"] = "abs"
    goal_tolerance: float = 0.035
    description: str = ""


class TaskSpec(BaseModel):
    """Structured task specification consumed by Harness v0/v1 and Model Adapters."""

    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1)
    template: Literal["push", "pick_place", "drawer", "composite"]
    category: Literal[
        "create",
        "fix_clipping",
        "fix_unreachable",
        "fix_invalid_physics",
        "fix_handle_out",
        "fix_obs_leakage",
        "fix_trivial_goal",
        "multistage",
        "composite",
    ] = "create"
    split: Literal["smoke", "selection", "regression", "hidden"] = "smoke"
    description: str = Field(min_length=1)
    target_entity: str = Field(min_length=1)
    init_pos: tuple[float, float, float] | None = None
    goal_pos: tuple[float, float, float] | None = None
    goal_joint_pos: float | None = None
    goal_tolerance: float = 0.035
    max_steps: int = 150
    workspace_min: tuple[float, float, float] = (-0.30, -0.30, 0.012)
    workspace_max: tuple[float, float, float] = (0.30, 0.30, 0.30)
    object_size: list[float] | None = None
    object_shape: Literal["box", "sphere", "cylinder"] = "box"
    fixture_spec: dict[str, Any] | None = None
    extra_objects: list[dict[str, Any]] | None = None
    physics_overrides: dict[str, Any] | None = None
    stages: list[StageSpec] | None = None
    fault_hint: str | None = None


BENCHMARKS_ROOT = Path(__file__).resolve().parent
DEFAULT_TASKS_DIR = BENCHMARKS_ROOT / "tasks"
SELECTION_TASKS_DIR = BENCHMARKS_ROOT / "selection_tasks"
HIDDEN_TASKS_DIR = BENCHMARKS_ROOT / "hidden_tasks"


def load_task(path: Path) -> TaskSpec:
    """Load a single YAML or JSON task spec."""
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        data = json.loads(text)
    else:
        data = yaml.safe_load(text)
    return TaskSpec.model_validate(data)


def load_all_tasks(tasks_dir: Path | None = None) -> list[TaskSpec]:
    """Load all benchmark task specs sorted by filename."""
    directory = tasks_dir or DEFAULT_TASKS_DIR
    files = sorted(
        p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in {".yaml", ".yml", ".json"}
    )
    return [load_task(p) for p in files]


def load_selection_tasks(include_hidden: bool = False) -> list[TaskSpec]:
    """Load the 15 public selection tasks (and optionally the 3 locked hidden composite tasks)."""
    tasks = load_all_tasks(SELECTION_TASKS_DIR)
    if include_hidden:
        tasks.extend(load_all_tasks(HIDDEN_TASKS_DIR))
    return tasks
