"""Shared policy and environment protocol contracts for Stage 2 Group A vs Group B."""

from __future__ import annotations

from typing import Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ewr.schema import ALLOWED_OBS_FIELDS, FORBIDDEN_OBS_FIELDS, FORBIDDEN_OBS_SUBSTRINGS

TrainingGroup = Literal["group_a_generated_world", "group_b_reference_world"]


class PolicyProtocol(Protocol):
    """Minimal policy contract shared by BC, heuristic, and future PPO/SAC policies."""

    policy_id: str
    training_group: TrainingGroup

    def reset(self) -> None: ...

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray: ...


class Stage2TrainingProtocol(BaseModel):
    """Frozen protocol guaranteeing apples-to-apples Group A vs Group B comparisons."""

    model_config = ConfigDict(extra="forbid")

    group: TrainingGroup
    task_name: str = Field(min_length=1)
    robot_type: str = Field(min_length=1)
    obs_fields: list[str] = Field(min_length=1)
    action_dim: int = Field(default=4, ge=3, le=12)
    demo_budget: int = Field(default=20, ge=1)
    train_env_steps: int = Field(default=2000, ge=10)
    train_seeds: list[int] = Field(min_length=1)
    eval_seeds: list[int] = Field(min_length=1)

    @field_validator("obs_fields")
    @classmethod
    def _validate_obs_fields(cls, v: list[str]) -> list[str]:
        for field in v:
            low = field.strip().lower()
            if low in FORBIDDEN_OBS_FIELDS or any(sub in low for sub in FORBIDDEN_OBS_SUBSTRINGS):
                raise ValueError(f"forbidden leakage field in Stage2 obs_fields: '{field}'")
            if field not in ALLOWED_OBS_FIELDS:
                raise ValueError(
                    f"unsupported obs field '{field}'; allowed={sorted(ALLOWED_OBS_FIELDS)}"
                )
        if len(v) != len(set(v)):
            raise ValueError(f"duplicate entries in obs_fields: {v}")
        return v

    @model_validator(mode="after")
    def _validate_seed_disjointness(self) -> Stage2TrainingProtocol:
        overlap = sorted(set(self.train_seeds) & set(self.eval_seeds))
        if overlap:
            raise ValueError(f"train_seeds and eval_seeds must be disjoint, overlap={overlap}")
        return self


def assert_protocols_compatible(
    proto_a: Stage2TrainingProtocol,
    proto_b: Stage2TrainingProtocol,
) -> None:
    """Enforce strictly matched task, robot, obs/action space, budget, and eval seeds."""
    checks = [
        ("task_name", proto_a.task_name, proto_b.task_name),
        ("robot_type", proto_a.robot_type, proto_b.robot_type),
        ("obs_fields", proto_a.obs_fields, proto_b.obs_fields),
        ("action_dim", proto_a.action_dim, proto_b.action_dim),
        ("demo_budget", proto_a.demo_budget, proto_b.demo_budget),
        ("train_env_steps", proto_a.train_env_steps, proto_b.train_env_steps),
        ("eval_seeds", sorted(proto_a.eval_seeds), sorted(proto_b.eval_seeds)),
    ]
    for name, va, vb in checks:
        if va != vb:
            raise ValueError(
                f"Stage 2 protocol mismatch on '{name}': group_a={va} vs group_b={vb}"
            )


def flatten_obs(obs: dict[str, np.ndarray], obs_fields: list[str]) -> np.ndarray:
    """Deterministically concatenate whitelisted observation fields into a 1D float64 vector."""
    parts: list[np.ndarray] = []
    for field in obs_fields:
        if field in FORBIDDEN_OBS_FIELDS:
            raise RuntimeError(f"Attempted to flatten forbidden leakage field '{field}'")
        arr = np.asarray(obs[field], dtype=np.float64).reshape(-1)
        parts.append(arr)
    return np.concatenate(parts, axis=0) if parts else np.zeros(0, dtype=np.float64)
