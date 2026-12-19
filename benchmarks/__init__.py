"""Benchmark task specification loader."""

from benchmarks.loader import (
    HIDDEN_TASKS_DIR,
    SELECTION_TASKS_DIR,
    StageSpec,
    TaskSpec,
    load_all_tasks,
    load_selection_tasks,
    load_task,
)
from benchmarks.video_tasks import (
    VIDEO_MANIFESTS_DIR,
    VideoTaskSpec,
    infer_template_from_intent,
    load_intent20_video_tasks,
    load_video_task_file,
    make_custom_video_task,
)

__all__ = [
    "HIDDEN_TASKS_DIR",
    "SELECTION_TASKS_DIR",
    "StageSpec",
    "TaskSpec",
    "VIDEO_MANIFESTS_DIR",
    "VideoTaskSpec",
    "infer_template_from_intent",
    "load_all_tasks",
    "load_intent20_video_tasks",
    "load_selection_tasks",
    "load_task",
    "load_video_task_file",
    "make_custom_video_task",
]