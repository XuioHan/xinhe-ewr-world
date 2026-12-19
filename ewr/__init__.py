"""Executable World Representation (EWR) fixed contract package."""

from __future__ import annotations

from typing import Any

from ewr.schema import (
    ALLOWED_OBS_FIELDS,
    FORBIDDEN_OBS_FIELDS,
    FORBIDDEN_OBS_SUBSTRINGS,
    AgentEntity,
    ArticulatedFixture,
    DynamicsConfig,
    EWR,
    EntitiesConfig,
    ObservationConfig,
    RandomizationConfig,
    RigidObject,
    SpatialRelation,
    TableEntity,
    TaskConfig,
    TaskStage,
    VideoConditioningMeta,
)
from ewr.serialization import ewr_from_json, ewr_hash, ewr_json_schema, ewr_to_json

__all__ = [
    "ALLOWED_OBS_FIELDS",
    "FORBIDDEN_OBS_FIELDS",
    "FORBIDDEN_OBS_SUBSTRINGS",
    "AgentEntity",
    "ArticulatedFixture",
    "DynamicsConfig",
    "EWR",
    "EntitiesConfig",
    "ObservationConfig",
    "RandomizationConfig",
    "RigidObject",
    "SpatialRelation",
    "TableEntity",
    "TaskConfig",
    "TaskStage",
    "VideoConditioningMeta",
    "build_ewr_from_video_task_spec",
    "encode_real_video_prefix",
    "ewr_from_json",
    "ewr_hash",
    "ewr_json_schema",
    "ewr_to_json",
    "infer_intent_direction_xy",
    "sol_episode_to_ewr",
    "sol_model_to_ewr",
]

_BRIDGE_EXPORTS = {
    "build_ewr_from_video_task_spec",
    "encode_real_video_prefix",
    "infer_intent_direction_xy",
    "sol_episode_to_ewr",
    "sol_model_to_ewr",
}


def __getattr__(name: str) -> Any:
    if name in _BRIDGE_EXPORTS:
        from ewr import video_bridge as _vb

        return getattr(_vb, name)
    raise AttributeError(f"module 'ewr' has no attribute {name!r}")
