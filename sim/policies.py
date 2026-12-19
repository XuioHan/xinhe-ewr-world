"""Random and scripted expert policies for task solvability verification."""

from __future__ import annotations

import numpy as np

from ewr.schema import EWR, RigidObject, TaskStage


class RandomPolicy:
    """Deterministic uniform random policy in [-1, 1]^4."""

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def reset(self) -> None:
        pass

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return self._rng.uniform(-1.0, 1.0, size=4).astype(np.float64)


class ScriptedExpertPolicy:
    """Closed-loop scripted expert supporting single-stage and multi-stage/composite tasks."""

    def __init__(self, ewr: EWR) -> None:
        self.ewr = ewr
        self.max_delta = ewr.entities.agent.max_step_delta
        self.template = ewr.task.template
        self._obj_by_name: dict[str, RigidObject] = {o.name: o for o in ewr.entities.objects}
        self._fix_by_name = {f.name: f for f in ewr.entities.fixtures}
        self._phase = 0
        self._hold_steps = 0
        self._last_stage_idx = 0
        self._retract_steps = 0

    def reset(self) -> None:
        self._phase = 0
        self._hold_steps = 0
        self._last_stage_idx = 0
        self._retract_steps = 0

    def _move_towards(
        self,
        ee_pos: np.ndarray,
        target: np.ndarray,
        grip: float = 1.0,
        gain: float = 1.0,
        ee_vel: np.ndarray | None = None,
    ) -> np.ndarray:
        pred_pos = ee_pos + 0.035 * ee_vel if ee_vel is not None else ee_pos
        delta = (target - pred_pos) / max(self.max_delta, 1e-6)
        delta = np.clip(delta * gain, -1.0, 1.0)
        return np.array([delta[0], delta[1], delta[2], grip], dtype=np.float64)

    def _active_params(
        self, obs: dict[str, np.ndarray]
    ) -> tuple[str, str, str, float, tuple[float, float, float] | None, float]:
        if self.ewr.task.stages:
            stage_idx = int(obs["task_phase"][0]) if "task_phase" in obs else 0
            if stage_idx != self._last_stage_idx:
                self._last_stage_idx = stage_idx
                self._phase = 0
                self._hold_steps = 0
                self._retract_steps = 6
            idx = min(stage_idx, len(self.ewr.task.stages) - 1)
            st: TaskStage = self.ewr.task.stages[idx]
            return (
                st.action_type,
                st.target_entity,
                st.goal_direction,
                float(st.goal_joint_pos or 0.0),
                st.goal_pos,
                st.goal_tolerance,
            )
        return (
            self.template,
            self.ewr.task.target_entity,
            "ge",
            float(self.ewr.task.goal_joint_pos or 0.0),
            self.ewr.task.goal_pos,
            self.ewr.task.goal_tolerance,
        )

    def _object_xy_half(self, entity_name: str) -> float:
        obj = self._obj_by_name.get(entity_name)
        if obj is None:
            return 0.025
        if obj.shape == "box":
            return max(float(obj.size[0]), float(obj.size[1]))
        if obj.shape == "capsule":
            return max(float(obj.size[0]), float(obj.size[1]))
        return float(obj.size[0])

    def _max_static_obstacle_top_z(self) -> float:
        top_z = 0.0
        for obj in self.ewr.entities.objects:
            if not obj.movable:
                if obj.shape == "box":
                    hz = float(obj.size[2])
                elif obj.shape == "sphere":
                    hz = float(obj.size[0])
                elif obj.shape == "capsule":
                    hz = float(obj.size[0]) + float(obj.size[1])
                else:
                    hz = float(obj.size[1])
                top_z = max(top_z, float(obj.init_pos[2]) + hz)
        return top_z

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        ee_pos = np.asarray(obs["ee_pos"], dtype=np.float64)
        ee_vel = (
            np.asarray(obs["ee_vel"], dtype=np.float64)
            if "ee_vel" in obs
            else np.zeros(3, dtype=np.float64)
        )
        target_pos = np.asarray(obs["target_pos"], dtype=np.float64)
        goal_delta = np.asarray(obs["goal_delta"], dtype=np.float64)

        action_type, entity_name, goal_dir, goal_j, _, _ = self._active_params(obs)

        if self._retract_steps > 0:
            self._retract_steps -= 1
            safe_wp = np.array([ee_pos[0], ee_pos[1], 0.125], dtype=np.float64)
            return self._move_towards(ee_pos, safe_wp, grip=1.0, ee_vel=ee_vel)

        if action_type == "push":
            goal_pos = target_pos + goal_delta
            push_dir = goal_pos[:2] - target_pos[:2]
            dist = float(np.linalg.norm(push_dir))
            if dist < 1e-6:
                return np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float64)
            unit_dir = push_dir / dist
            half_xy = self._object_xy_half(entity_name)
            behind_offset = half_xy + 0.028
            behind_xy = target_pos[:2] - unit_dir * behind_offset
            push_z = max(float(target_pos[2]), 0.022)
            ws_max_z = float(self.ewr.entities.agent.workspace_max[2]) - 0.02
            safe_z = min(ws_max_z, max(push_z + 0.07, 0.10, self._max_static_obstacle_top_z() + 0.05))
            grip_cmd = -1.0 if self.ewr.entities.agent.kind == "cartesian_gripper" else 0.0

            if self._phase == 0:
                xy_err = float(np.linalg.norm(ee_pos[:2] - behind_xy))
                if xy_err > 0.03:
                    wp = np.array([behind_xy[0], behind_xy[1], safe_z], dtype=np.float64)
                    return self._move_towards(ee_pos, wp, grip=grip_cmd, ee_vel=ee_vel)
                wp = np.array([behind_xy[0], behind_xy[1], push_z], dtype=np.float64)
                if np.linalg.norm(ee_pos - wp) < 0.015:
                    self._phase = 1
                return self._move_towards(ee_pos, wp, grip=grip_cmd, ee_vel=ee_vel)

            rel_xy = ee_pos[:2] - target_pos[:2]
            lateral_err = abs(float(unit_dir[0] * rel_xy[1] - unit_dir[1] * rel_xy[0]))
            if lateral_err > max(0.028, half_xy * 0.85) or float(np.dot(rel_xy, unit_dir)) > 0.0:
                self._phase = 0
                wp = np.array([behind_xy[0], behind_xy[1], safe_z], dtype=np.float64)
                return self._move_towards(ee_pos, wp, grip=grip_cmd, ee_vel=ee_vel)

            push_target = np.array(
                [
                    target_pos[0] + unit_dir[0] * 0.045,
                    target_pos[1] + unit_dir[1] * 0.045,
                    push_z,
                ],
                dtype=np.float64,
            )
            return self._move_towards(ee_pos, push_target, grip=grip_cmd, ee_vel=ee_vel)

        if action_type == "pick_place":
            goal_pos = target_pos + goal_delta
            grasp_z = max(float(target_pos[2]), 0.022) + 0.002
            ws_max_z = float(self.ewr.entities.agent.workspace_max[2]) - 0.02
            lift_z = min(
                ws_max_z,
                max(0.14, self._max_static_obstacle_top_z() + 0.06, float(goal_pos[2]) + 0.06),
            )

            if self._phase == 0:
                wp = np.array([target_pos[0], target_pos[1], lift_z], dtype=np.float64)
                if np.linalg.norm(ee_pos - wp) < 0.012:
                    self._phase = 1
                return self._move_towards(ee_pos, wp, grip=1.0, ee_vel=ee_vel)
            if self._phase == 1:
                wp = np.array([target_pos[0], target_pos[1], grasp_z], dtype=np.float64)
                if np.linalg.norm(ee_pos - wp) < 0.008:
                    self._phase = 2
                    self._hold_steps = 0
                return self._move_towards(ee_pos, wp, grip=1.0, ee_vel=ee_vel)
            if self._phase == 2:
                self._hold_steps += 1
                if self._hold_steps >= 8:
                    self._phase = 3
                wp = np.array([target_pos[0], target_pos[1], grasp_z], dtype=np.float64)
                return self._move_towards(ee_pos, wp, grip=-1.0, ee_vel=ee_vel)
            if self._phase == 3:
                wp = np.array([ee_pos[0], ee_pos[1], lift_z], dtype=np.float64)
                if abs(ee_pos[2] - lift_z) < 0.015:
                    self._phase = 4
                return self._move_towards(ee_pos, wp, grip=-1.0, ee_vel=ee_vel)
            if self._phase == 4:
                wp = np.array([goal_pos[0], goal_pos[1], lift_z], dtype=np.float64)
                if np.linalg.norm(ee_pos[:2] - goal_pos[:2]) < 0.012:
                    self._phase = 5
                return self._move_towards(ee_pos, wp, grip=-1.0, ee_vel=ee_vel)
            if self._phase == 5:
                wp = np.array(
                    [goal_pos[0], goal_pos[1], float(goal_pos[2]) + 0.006], dtype=np.float64
                )
                if np.linalg.norm(ee_pos - wp) < 0.010:
                    self._phase = 6
                    self._hold_steps = 0
                return self._move_towards(ee_pos, wp, grip=-1.0, ee_vel=ee_vel)
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

        # Drawer sub-controller (supports both pull 'ge' and close 'le')
        fix = self._fix_by_name[entity_name]
        axis = np.array(fix.slide_axis, dtype=np.float64)
        axis = axis / max(float(np.linalg.norm(axis)), 1e-8)
        cur_j = float(obs["joint_pos"][0]) if "joint_pos" in obs else 0.0

        if self._phase == 0:
            wp = target_pos + axis * 0.055
            if np.linalg.norm(ee_pos - wp) < 0.015:
                self._phase = 1
            return self._move_towards(ee_pos, wp, grip=1.0, ee_vel=ee_vel)
        if self._phase == 1:
            wp = target_pos.copy()
            if np.linalg.norm(ee_pos - wp) < 0.008:
                self._phase = 2
                self._hold_steps = 0
            return self._move_towards(ee_pos, wp, grip=1.0, ee_vel=ee_vel)
        if self._phase == 2:
            self._hold_steps += 1
            if self._hold_steps >= 8:
                self._phase = 3
            return self._move_towards(ee_pos, target_pos, grip=-1.0, ee_vel=ee_vel)

        if goal_dir == "le":
            rem = max(0.0, cur_j - goal_j + 0.015)
            wp = target_pos - axis * min(rem, 0.06)
        else:
            rem = max(0.0, goal_j - cur_j + 0.015)
            wp = target_pos + axis * min(rem, 0.06)
        return self._move_towards(ee_pos, wp, grip=-1.0, ee_vel=ee_vel)


def make_expert_policy(ewr: EWR) -> ScriptedExpertPolicy:
    """Factory returning a scripted expert policy for the given EWR."""
    return ScriptedExpertPolicy(ewr)
