"""7-layer automatic validation pipeline for EWR worlds."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from ewr.schema import EWR, FORBIDDEN_OBS_FIELDS, FORBIDDEN_OBS_SUBSTRINGS, RigidObject
from sim.policies import RandomPolicy, make_expert_policy
from sim.world import MuJoCoWorld
from validators.diagnoser import build_repair_hints
from validators.types import ErrorCategory, LayerResult, ValidationReport

MAX_INITIAL_PENETRATION_M = 0.002  # 2 mm strict ceiling
MAX_REPLAY_DIFF = 1e-12
MAX_RANDOM_SUCCESS_RATE = 0.40
MIN_EXPERT_SUCCESS_RATE = 1.00


def _fail_report(
    layers: list[LayerResult],
    layer: str,
    category: ErrorCategory,
    message: str,
    details: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> ValidationReport:
    details = details or {}
    layers.append(
        LayerResult(
            layer=layer,
            passed=False,
            category=category,
            message=message,
            details=details,
        )
    )
    return ValidationReport(
        passed=False,
        failed_layer=layer,
        error_category=category,
        layers=layers,
        repair_hints=build_repair_hints(category, message, details),
        metrics=metrics or {},
    )


def _object_half_z(obj: RigidObject) -> float:
    quat = np.asarray(obj.init_quat, dtype=np.float64)
    norm = float(np.linalg.norm(quat))
    if norm > 1e-12:
        quat = quat / norm
    else:
        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rot = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot, quat)
    z_axis = rot.reshape(3, 3)[2]
    if obj.shape == "box":
        return float(np.abs(z_axis) @ np.asarray(obj.size, dtype=np.float64))
    radius = float(obj.size[0])
    if obj.shape == "sphere":
        return radius
    half_length = float(obj.size[1])
    cap = radius if obj.shape == "capsule" else radius * float(np.hypot(z_axis[0], z_axis[1]))
    return float(abs(z_axis[2]) * half_length + cap)


def _in_box(
    pos: tuple[float, float, float] | np.ndarray,
    wmin: tuple[float, float, float],
    wmax: tuple[float, float, float],
) -> bool:
    return all(wmin[i] <= float(pos[i]) <= wmax[i] for i in range(3))


def validate_ewr(
    raw_ewr: EWR | dict[str, Any] | str,
    *,
    replay_seeds: int = 5,
    replay_steps: int = 50,
) -> ValidationReport:
    """Run all 7 validation layers strictly and return a structured ValidationReport."""
    layers: list[LayerResult] = []
    metrics: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Layer 1: Program layer (Schema + MJCF Compile + Model Load)
    # ------------------------------------------------------------------
    try:
        if isinstance(raw_ewr, EWR):
            ewr = raw_ewr
        elif isinstance(raw_ewr, str):
            ewr = EWR.model_validate_json(raw_ewr)
        else:
            ewr = EWR.model_validate(raw_ewr)
    except Exception as exc:
        return _fail_report(
            layers,
            "program",
            "schema",
            f"EWR schema validation failed: {exc}",
        )

    try:
        world = MuJoCoWorld(ewr, apply_randomization=False)
    except Exception as exc:
        return _fail_report(
            layers,
            "program",
            "compile",
            f"MJCF compile/load failed: {exc}",
        )

    layers.append(
        LayerResult(
            layer="program",
            passed=True,
            message="Schema validated and MJCF compiled cleanly.",
            details={"nq": int(world.model.nq), "nv": int(world.model.nv), "nu": int(world.model.nu)},
        )
    )

    # ------------------------------------------------------------------
    # Layer 2: State layer (Required fields + finite numerics)
    # ------------------------------------------------------------------
    try:
        state = world.reset(0)
        required_keys = {
            "qpos",
            "qvel",
            "qacc",
            "time",
            "step_count",
            "ee_pos",
            "object_positions",
            "fixture_qpos",
            "contact_count",
            "max_penetration",
        }
        missing = sorted(required_keys - set(state.keys()))
        if missing:
            return _fail_report(
                layers,
                "state",
                "numerical",
                f"Missing required state fields: {missing}",
                {"missing": missing},
            )
        for arr_key in ("qpos", "qvel", "qacc", "ee_pos"):
            arr = np.asarray(state[arr_key], dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                return _fail_report(
                    layers,
                    "state",
                    "numerical",
                    f"Non-finite values in state['{arr_key}']",
                )
    except Exception as exc:
        return _fail_report(
            layers,
            "state",
            "numerical",
            f"State extraction failed at reset(0): {exc}",
        )

    layers.append(
        LayerResult(
            layer="state",
            passed=True,
            message="State fields complete and finite.",
        )
    )

    # ------------------------------------------------------------------
    # Layer 3: Geometry layer (No clipping/penetration + workspace reachability)
    # ------------------------------------------------------------------
    max_pen = float(state["max_penetration"])
    metrics["initial_max_penetration"] = max_pen
    penetration_objects: list[dict[str, Any]] = []
    table_top = ewr.entities.table.top_z

    for obj in ewr.entities.objects:
        hz = _object_half_z(obj)
        min_valid_z = table_top + hz
        if float(obj.init_pos[2]) < min_valid_z - MAX_INITIAL_PENETRATION_M:
            penetration_objects.append(
                {
                    "name": obj.name,
                    "current_z": float(obj.init_pos[2]),
                    "min_valid_z": float(min_valid_z),
                }
            )

    if max_pen > MAX_INITIAL_PENETRATION_M or penetration_objects:
        return _fail_report(
            layers,
            "geometry",
            "geometry",
            f"Initial penetration detected: max_penetration={max_pen:.6f}m (limit {MAX_INITIAL_PENETRATION_M:.4f}m).",
            {
                "max_penetration": max_pen,
                "penetration_objects": penetration_objects,
            },
            metrics=metrics,
        )

    wmin = ewr.entities.agent.workspace_min
    wmax = ewr.entities.agent.workspace_max
    out_of_workspace: list[dict[str, Any]] = []

    if not _in_box(ewr.entities.agent.init_pos, wmin, wmax):
        out_of_workspace.append(
            {
                "field": "agent.init_pos",
                "pos": list(ewr.entities.agent.init_pos),
                "workspace_min": list(wmin),
                "workspace_max": list(wmax),
            }
        )
    for obj in ewr.entities.objects:
        if not _in_box(obj.init_pos, wmin, wmax):
            out_of_workspace.append(
                {
                    "field": f"objects[{obj.name}].init_pos",
                    "pos": list(obj.init_pos),
                    "workspace_min": list(wmin),
                    "workspace_max": list(wmax),
                }
            )
    if ewr.task.goal_pos is not None and not _in_box(ewr.task.goal_pos, wmin, wmax):
        out_of_workspace.append(
            {
                "field": "task.goal_pos",
                "pos": list(ewr.task.goal_pos),
                "workspace_min": list(wmin),
                "workspace_max": list(wmax),
            }
        )
    for stage in ewr.task.stages:
        if stage.goal_pos is not None and not _in_box(stage.goal_pos, wmin, wmax):
            out_of_workspace.append(
                {
                    "field": f"task.stages[{stage.stage_id}].goal_pos",
                    "pos": list(stage.goal_pos),
                    "workspace_min": list(wmin),
                    "workspace_max": list(wmax),
                }
            )
    for fix in ewr.entities.fixtures:
        handle_sid = int(world.model.site(f"site_{fix.name}_handle").id)
        handle_init = world.data.site_xpos[handle_sid].copy()
        if not _in_box(handle_init, wmin, wmax):
            out_of_workspace.append(
                {
                    "field": f"fixtures[{fix.name}].handle_init",
                    "pos": handle_init.tolist(),
                    "workspace_min": list(wmin),
                    "workspace_max": list(wmax),
                }
            )
        goal_j_candidates: list[tuple[str, float]] = []
        if ewr.task.goal_joint_pos is not None:
            goal_j_candidates.append((f"fixtures[{fix.name}].handle_goal", float(ewr.task.goal_joint_pos)))
        for stage in ewr.task.stages:
            if stage.action_type == "drawer" and stage.target_entity == fix.name and stage.goal_joint_pos is not None:
                goal_j_candidates.append(
                    (f"task.stages[{stage.stage_id}].handle_goal", float(stage.goal_joint_pos))
                )
        for field_label, gj in goal_j_candidates:
            axis = np.array(fix.slide_axis, dtype=np.float64)
            axis = axis / max(float(np.linalg.norm(axis)), 1e-8)
            handle_goal = handle_init + axis * gj
            if not _in_box(handle_goal, wmin, wmax):
                out_of_workspace.append(
                    {
                        "field": field_label,
                        "pos": handle_goal.tolist(),
                        "workspace_min": list(wmin),
                        "workspace_max": list(wmax),
                    }
                )

    if out_of_workspace:
        return _fail_report(
            layers,
            "geometry",
            "geometry",
            f"Out-of-workspace geometry detected for {[x['field'] for x in out_of_workspace]}.",
            {"out_of_workspace": out_of_workspace},
            metrics=metrics,
        )

    layers.append(
        LayerResult(
            layer="geometry",
            passed=True,
            message="No initial clipping and all targets lie inside workspace.",
            details={"max_penetration": max_pen},
        )
    )

    # ------------------------------------------------------------------
    # Layer 4: Dynamics layer (50-step stability under zero + random actions)
    # ------------------------------------------------------------------
    for mode, pol in (("zero", None), ("random", RandomPolicy(seed=42))):
        world.reset(0)
        for step_idx in range(50):
            act = np.zeros(4, dtype=np.float64) if pol is None else pol.act({})
            world.step(act)
            ok, violations = world.check_invariants()
            if not ok:
                return _fail_report(
                    layers,
                    "dynamics",
                    "dynamics",
                    f"Invariant failure during {mode} rollout at step {step_idx}: {violations}",
                    {"mode": mode, "step": step_idx, "violations": violations},
                    metrics=metrics,
                )

    layers.append(
        LayerResult(
            layer="dynamics",
            passed=True,
            message="Zero and random 50-step rollouts satisfy all physical invariants.",
        )
    )

    # ------------------------------------------------------------------
    # Layer 5: Replay layer (Deterministic replay < 1e-12)
    # ------------------------------------------------------------------
    max_qpos_diff = 0.0
    max_qvel_diff = 0.0
    for seed in range(replay_seeds):
        rng = np.random.default_rng(1000 + seed)
        actions = rng.uniform(-1.0, 1.0, size=(replay_steps, 4))
        trace_a = world.replay({"seed": seed, "actions": actions})
        trace_b = world.replay(
            {
                "seed": seed,
                "actions": actions,
                "qpos_traj": trace_a["qpos_traj"],
                "qvel_traj": trace_a["qvel_traj"],
            }
        )
        max_qpos_diff = max(max_qpos_diff, float(trace_b["max_qpos_diff"]))
        max_qvel_diff = max(max_qvel_diff, float(trace_b["max_qvel_diff"]))

    metrics["replay_max_qpos_diff"] = max_qpos_diff
    metrics["replay_max_qvel_diff"] = max_qvel_diff
    if max_qpos_diff >= MAX_REPLAY_DIFF or max_qvel_diff >= MAX_REPLAY_DIFF:
        return _fail_report(
            layers,
            "replay",
            "numerical",
            f"Non-deterministic replay: max_qpos_diff={max_qpos_diff:.3e}, max_qvel_diff={max_qvel_diff:.3e}",
            {"max_qpos_diff": max_qpos_diff, "max_qvel_diff": max_qvel_diff},
            metrics=metrics,
        )

    layers.append(
        LayerResult(
            layer="replay",
            passed=True,
            message=f"Deterministic replay verified across {replay_seeds} seeds x {replay_steps} steps.",
            details={"max_qpos_diff": max_qpos_diff, "max_qvel_diff": max_qvel_diff},
        )
    )

    # ------------------------------------------------------------------
    # Layer 6: Reward & Anti-Leakage layer
    # ------------------------------------------------------------------
    world.reset(0)
    obs0 = world.get_policy_observation()
    leaked_keys = [
        k
        for k in obs0.keys()
        if k.lower() in FORBIDDEN_OBS_FIELDS
        or any(sub in k.lower() for sub in FORBIDDEN_OBS_SUBSTRINGS)
    ]
    if leaked_keys or set(obs0.keys()) != set(ewr.observation.fields):
        return _fail_report(
            layers,
            "reward",
            "reward",
            f"Observation leakage or field mismatch: keys={list(obs0.keys())}, leaked={leaked_keys}",
            {"leaked_keys": leaked_keys, "obs_keys": list(obs0.keys())},
            metrics=metrics,
        )

    for k, arr in obs0.items():
        if not isinstance(arr, np.ndarray) or not np.all(np.isfinite(arr)):
            return _fail_report(
                layers,
                "reward",
                "reward",
                f"Observation field '{k}' must be a finite numpy array.",
                metrics=metrics,
            )

    if world.is_success():
        return _fail_report(
            layers,
            "reward",
            "reward",
            "Task is already marked as success immediately at reset(0) before any action.",
            metrics=metrics,
        )

    # Verify step reward consistency with no-op baseline vs expert success.
    _, idle_reward, _, _, _ = world.step(np.zeros(4, dtype=np.float64))
    if not np.isfinite(idle_reward):
        return _fail_report(
            layers,
            "reward",
            "reward",
            f"Non-finite reward observed: {idle_reward}",
            metrics=metrics,
        )

    layers.append(
        LayerResult(
            layer="reward",
            passed=True,
            message="Zero observation leakage and finite, consistent reward structure.",
            details={"obs_fields": list(obs0.keys()), "idle_reward": float(idle_reward)},
        )
    )

    # ------------------------------------------------------------------
    # Layer 7: Task Solvability layer (Random <= 0.4, Expert == 1.0)
    # ------------------------------------------------------------------
    random_successes = 0
    random_episodes = 5
    for seed in range(random_episodes):
        world.reset(seed)
        rpol = RandomPolicy(seed=100 + seed)
        obs = world.get_policy_observation()
        for _ in range(ewr.task.max_steps):
            obs, _, term, trunc, info = world.step(rpol.act(obs))
            if info["is_success"]:
                random_successes += 1
                break
            if term or trunc:
                break

    random_rate = random_successes / random_episodes
    metrics["random_success_rate"] = random_rate
    if random_rate > MAX_RANDOM_SUCCESS_RATE:
        return _fail_report(
            layers,
            "solvability",
            "unsolvable",
            f"Random policy success rate too high ({random_rate:.2f} > {MAX_RANDOM_SUCCESS_RATE:.2f}); task may be trivial or reward-hacking.",
            {"random_success_rate": random_rate},
            metrics=metrics,
        )

    expert_successes = 0
    expert_episodes = 3
    expert_steps_list: list[int] = []
    success_step_reward: float | None = None
    for seed in range(expert_episodes):
        world.reset(seed)
        expert = make_expert_policy(ewr)
        expert.reset()
        obs = world.get_policy_observation()
        for step_idx in range(ewr.task.max_steps):
            obs, rew, term, trunc, info = world.step(expert.act(obs))
            if info["is_success"]:
                expert_successes += 1
                expert_steps_list.append(step_idx + 1)
                success_step_reward = float(rew)
                break
            if term or trunc:
                break

    expert_rate = expert_successes / expert_episodes
    metrics["expert_success_rate"] = expert_rate
    metrics["expert_mean_steps"] = (
        float(np.mean(expert_steps_list)) if expert_steps_list else None
    )

    if expert_rate < MIN_EXPERT_SUCCESS_RATE:
        return _fail_report(
            layers,
            "solvability",
            "unsolvable",
            f"Scripted expert achieved {expert_rate:.2f} < {MIN_EXPERT_SUCCESS_RATE:.2f} success rate.",
            {"expert_success_rate": expert_rate, "random_success_rate": random_rate},
            metrics=metrics,
        )

    if success_step_reward is not None and success_step_reward <= idle_reward:
        return _fail_report(
            layers,
            "reward",
            "reward",
            f"Success reward ({success_step_reward:.3f}) did not exceed idle reward ({idle_reward:.3f}).",
            metrics=metrics,
        )

    layers.append(
        LayerResult(
            layer="solvability",
            passed=True,
            message=f"Random success={random_rate:.2f}, Expert success={expert_rate:.2f}.",
            details={
                "random_success_rate": random_rate,
                "expert_success_rate": expert_rate,
                "expert_mean_steps": metrics["expert_mean_steps"],
            },
        )
    )

    return ValidationReport(
        passed=True,
        layers=layers,
        metrics=metrics,
    )
