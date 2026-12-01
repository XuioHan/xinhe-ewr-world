"""Structured error diagnoser mapping validation failures to actionable repair hints."""

from __future__ import annotations

from typing import Any

from validators.types import ErrorCategory


_CATEGORY_DEFAULTS: dict[ErrorCategory, str] = {
    "schema": "Ensure JSON matches the 6-field EWR schema (entities, relations, dynamics, task, observation, randomization) with positive masses/sizes and valid task bindings.",
    "compile": "Fix MJCF compilation errors: verify unique entity names, valid joint/geom parameters, and finite numeric coordinates.",
    "numerical": "Eliminate NaN/Inf values and ensure deterministic reset(seed) + mj_step replay without unseeded randomness.",
    "geometry": "Resolve initial penetrations (> 2 mm) by raising objects above table.top_z + half_height, and place all objects, handles, and goal_pos inside [workspace_min, workspace_max].",
    "dynamics": "Stabilize physics rollout: reduce timestep, increase damping/solver_iterations, or fix contact collisions causing velocity/acceleration spikes.",
    "reward": "Remove any forbidden leakage keys (object_id, world_template_id, is_success, etc.) from observation.fields and align reward/success_bonus with is_success().",
    "unsolvable": "Ensure task is reachable within max_steps and goal_tolerance without being trivially solved by random actions.",
}


def build_repair_hints(
    category: ErrorCategory,
    message: str,
    details: dict[str, Any] | None = None,
) -> list[str]:
    """Produce concise, structured repair hints for a diagnosed failure."""
    hints: list[str] = [_CATEGORY_DEFAULTS[category]]
    details = details or {}

    if category == "geometry":
        if "penetration_objects" in details:
            for item in details["penetration_objects"]:
                hints.append(
                    f"Raise object '{item['name']}' init_pos[2] from {item['current_z']:.4f} to >= {item['min_valid_z']:.4f}."
                )
        if "out_of_workspace" in details:
            for item in details["out_of_workspace"]:
                hints.append(
                    f"Relocate '{item['field']}' from {item['pos']} into workspace [{item['workspace_min']}, {item['workspace_max']}]."
                )
    elif category == "schema":
        hints.append(f"Schema validation detail: {message}")
    elif category == "unsolvable":
        if "expert_success_rate" in details:
            hints.append(
                f"Expert success rate was {details['expert_success_rate']:.2f} (required 1.0); check goal distance, obstacles, or max_steps."
            )
        if "random_success_rate" in details:
            hints.append(
                f"Random success rate was {details['random_success_rate']:.2f} (must be <= 0.4); ensure goal is not already satisfied at reset."
            )

    return hints
