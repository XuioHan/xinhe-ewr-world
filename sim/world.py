"""MuJoCo world runtime implementing the 7 frozen standard interfaces."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from ewr.schema import EWR, FORBIDDEN_OBS_FIELDS, TaskStage
from sim.compiler import compile_ewr_to_mjcf


class MuJoCoWorld:
    """Deterministic MuJoCo environment compiled from an EWR contract.

    Implements the 7 frozen runtime interfaces:
    1. reset(seed)
    2. step(action)
    3. get_state()
    4. get_policy_observation()
    5. check_invariants()
    6. is_success() / is_failure()
    7. replay(trace)
    """

    def __init__(self, ewr: EWR, *, apply_randomization: bool = False) -> None:
        self.ewr = ewr
        self.apply_randomization = apply_randomization
        self.mjcf_xml = compile_ewr_to_mjcf(ewr)
        self.model = mujoco.MjModel.from_xml_string(self.mjcf_xml)
        self.data = mujoco.MjData(self.model)

        self._base_geom_friction = self.model.geom_friction.copy()
        self._base_body_mass = self.model.body_mass.copy()

        self._ee_joint_qadr = [
            int(self.model.jnt_qposadr[self.model.joint(f"ee_{ax}").id])
            for ax in ("x", "y", "z")
        ]
        self._ee_joint_vadr = [
            int(self.model.jnt_dofadr[self.model.joint(f"ee_{ax}").id])
            for ax in ("x", "y", "z")
        ]
        self._ee_site_id = int(self.model.site("ee_site").id)

        self._has_gripper = ewr.entities.agent.kind == "cartesian_gripper"
        if self._has_gripper:
            self._finger_qadr = [
                int(self.model.jnt_qposadr[self.model.joint("finger_l_joint").id]),
                int(self.model.jnt_qposadr[self.model.joint("finger_r_joint").id]),
            ]
        else:
            self._finger_qadr = []

        self._obj_meta: dict[str, dict[str, Any]] = {}
        for obj in ewr.entities.objects:
            bid = int(self.model.body(f"obj_{obj.name}").id)
            qadr: int | None = None
            vadr: int | None = None
            if obj.movable:
                jid = self.model.joint(f"joint_{obj.name}").id
                qadr = int(self.model.jnt_qposadr[jid])
                vadr = int(self.model.jnt_dofadr[jid])
            self._obj_meta[obj.name] = {
                "body_id": bid,
                "qadr": qadr,
                "vadr": vadr,
                "movable": bool(obj.movable),
            }

        self._fix_meta: dict[str, dict[str, int]] = {}
        for fix in ewr.entities.fixtures:
            jid = self.model.joint(f"joint_{fix.name}").id
            self._fix_meta[fix.name] = {
                "body_id": int(self.model.body(f"fixture_{fix.name}_tray").id),
                "qadr": int(self.model.jnt_qposadr[jid]),
                "vadr": int(self.model.jnt_dofadr[jid]),
                "handle_sid": int(self.model.site(f"site_{fix.name}_handle").id),
            }

        self._target_name = ewr.task.target_entity
        if self._target_name in self._obj_meta:
            self._target_body_id = int(self._obj_meta[self._target_name]["body_id"])  # type: ignore[arg-type]
        elif self._target_name in self._fix_meta:
            self._target_body_id = self._fix_meta[self._target_name]["body_id"]
        else:
            first_obj = next(iter(self._obj_meta.values()), None)
            first_fix = next(iter(self._fix_meta.values()), None)
            self._target_body_id = int((first_obj or first_fix)["body_id"])  # type: ignore[index]

        self._seed: int = 0
        self._step_count: int = 0
        self._stage_idx: int = 0
        self._target_ctrl = np.zeros(self.model.nu, dtype=np.float64)
        self._current_goal_pos = (
            np.array(ewr.task.goal_pos, dtype=np.float64)
            if ewr.task.goal_pos is not None
            else None
        )
        self._prev_dist: float = 0.0

    def _active_stage(self) -> TaskStage | None:
        stages = self.ewr.task.stages
        if not stages:
            return None
        idx = min(self._stage_idx, len(stages) - 1)
        return stages[idx]

    # ------------------------------------------------------------------
    # 1. reset(seed)
    # ------------------------------------------------------------------
    def reset(self, seed: int = 0) -> dict[str, Any]:
        self._seed = int(seed)
        self._step_count = 0
        self._stage_idx = 0
        rng = np.random.default_rng(self._seed)

        mujoco.mj_resetData(self.model, self.data)
        self.model.geom_friction[:] = self._base_geom_friction
        self.model.body_mass[:] = self._base_body_mass

        agent = self.ewr.entities.agent
        init_ee = np.array(agent.init_pos, dtype=np.float64)
        for i, qadr in enumerate(self._ee_joint_qadr):
            self.data.qpos[qadr] = init_ee[i]
        self._target_ctrl[:3] = init_ee

        if self._has_gripper:
            for qadr in self._finger_qadr:
                self.data.qpos[qadr] = agent.init_gripper
            self._target_ctrl[3:5] = agent.init_gripper

        if self.ewr.task.goal_pos is not None:
            self._current_goal_pos = np.array(self.ewr.task.goal_pos, dtype=np.float64)
        else:
            self._current_goal_pos = None

        if self.apply_randomization:
            rand = self.ewr.randomization
            if rand.object_pos_noise_xy > 0.0:
                for meta in self._obj_meta.values():
                    qadr = meta["qadr"]
                    if meta["movable"] and qadr is not None:
                        noise = rng.uniform(-rand.object_pos_noise_xy, rand.object_pos_noise_xy, size=2)
                        self.data.qpos[qadr : qadr + 2] += noise
            if rand.goal_pos_noise_xy > 0.0 and self._current_goal_pos is not None:
                gnoise = rng.uniform(-rand.goal_pos_noise_xy, rand.goal_pos_noise_xy, size=2)
                self._current_goal_pos[:2] += gnoise
            m_scale = rng.uniform(*rand.mass_scale_range)
            f_scale = rng.uniform(*rand.friction_scale_range)
            self.model.body_mass[self._target_body_id] = (
                self._base_body_mass[self._target_body_id] * m_scale
            )
            self.model.geom_friction[:, 0] = self._base_geom_friction[:, 0] * f_scale

        for fix in self.ewr.entities.fixtures:
            self.data.qpos[self._fix_meta[fix.name]["qadr"]] = fix.init_qpos

        self.data.ctrl[:] = self._target_ctrl
        mujoco.mj_forward(self.model, self.data)
        self._prev_dist = self._compute_goal_distance()
        return self.get_state()

    # ------------------------------------------------------------------
    # 2. step(action)
    # ------------------------------------------------------------------
    def step(
        self, action: np.ndarray | list[float]
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        act = np.asarray(action, dtype=np.float64).reshape(-1)
        if act.shape[0] < 3:
            raise ValueError(f"action must have at least 3 dims, got shape {act.shape}")
        act = np.clip(act, -1.0, 1.0)

        agent = self.ewr.entities.agent
        wmin = np.array(agent.workspace_min, dtype=np.float64)
        wmax = np.array(agent.workspace_max, dtype=np.float64)

        self._target_ctrl[:3] = np.clip(
            self._target_ctrl[:3] + act[:3] * agent.max_step_delta, wmin, wmax
        )
        if self._has_gripper:
            grip_cmd = float(act[3]) if act.shape[0] >= 4 else 1.0
            width = 0.002 + 0.5 * (grip_cmd + 1.0) * (0.045 - 0.002)
            self._target_ctrl[3:5] = width

        self.data.ctrl[:] = self._target_ctrl
        for _ in range(self.ewr.dynamics.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._step_count += 1

        stage_advanced = False
        if self.ewr.task.stages:
            ok, _ = self.check_invariants()
            if ok:
                while self._stage_idx < len(self.ewr.task.stages):
                    stage = self.ewr.task.stages[self._stage_idx]
                    if self._is_stage_satisfied(stage):
                        self._stage_idx += 1
                        stage_advanced = True
                    else:
                        break
                if stage_advanced:
                    self._prev_dist = self._compute_goal_distance()

        obs = self.get_policy_observation()
        reward = self._compute_reward(stage_bonus=2.0 if stage_advanced else 0.0)
        success = self.is_success()
        failure = self.is_failure()
        terminated = bool(success or failure)
        truncated = bool((not terminated) and (self._step_count >= self.ewr.task.max_steps))

        info: dict[str, Any] = {
            "step_count": self._step_count,
            "stage_idx": int(self._stage_idx),
            "goal_distance": self._compute_goal_distance(),
            "is_success": success,
            "is_failure": failure,
        }
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------
    # 3. get_state()
    # ------------------------------------------------------------------
    def get_state(self) -> dict[str, Any]:
        obj_positions: dict[str, list[float]] = {}
        for name, meta in self._obj_meta.items():
            bid = int(meta["body_id"])  # type: ignore[arg-type]
            obj_positions[name] = self.data.xpos[bid].copy().tolist()

        fix_qpos: dict[str, float] = {}
        for name, meta in self._fix_meta.items():
            fix_qpos[name] = float(self.data.qpos[meta["qadr"]])

        ncon = int(self.data.ncon)
        max_pen = 0.0
        for i in range(ncon):
            dist = float(self.data.contact[i].dist)
            if dist < 0.0:
                max_pen = max(max_pen, -dist)

        return {
            "qpos": self.data.qpos.copy(),
            "qvel": self.data.qvel.copy(),
            "qacc": self.data.qacc.copy(),
            "time": float(self.data.time),
            "step_count": int(self._step_count),
            "stage_idx": int(self._stage_idx),
            "ee_pos": self.data.site_xpos[self._ee_site_id].copy(),
            "object_positions": obj_positions,
            "fixture_qpos": fix_qpos,
            "contact_count": ncon,
            "max_penetration": max_pen,
        }

    # ------------------------------------------------------------------
    # 4. get_policy_observation()  [ZERO STATE LEAKAGE]
    # ------------------------------------------------------------------
    def get_policy_observation(self) -> dict[str, np.ndarray]:
        ee_pos = self.data.site_xpos[self._ee_site_id].astype(np.float64).copy()
        ee_vel = np.array(
            [float(self.data.qvel[v]) for v in self._ee_joint_vadr],
            dtype=np.float64,
        )

        active_stage = self._active_stage()
        if active_stage is not None:
            tname = active_stage.target_entity
            is_obj = active_stage.action_type in ("push", "pick_place")
        else:
            tname = self._target_name
            is_obj = self.ewr.task.template in ("push", "pick_place")

        if is_obj:
            meta = self._obj_meta[tname]
            target_pos = self.data.xpos[int(meta["body_id"])].astype(np.float64).copy()  # type: ignore[arg-type]
            vadr = meta["vadr"]
            if vadr is not None:
                target_vel = self.data.qvel[vadr : vadr + 3].astype(np.float64).copy()
            else:
                target_vel = np.zeros(3, dtype=np.float64)
            goal_ref = (
                np.array(active_stage.goal_pos, dtype=np.float64)
                if active_stage is not None and active_stage.goal_pos is not None
                else (
                    self._current_goal_pos
                    if self._current_goal_pos is not None
                    else target_pos
                )
            )
            goal_delta = (goal_ref - target_pos).astype(np.float64)
            joint_pos = np.array([0.0], dtype=np.float64)
            joint_vel = np.array([0.0], dtype=np.float64)
        else:
            fmeta = self._fix_meta[tname]
            target_pos = self.data.site_xpos[fmeta["handle_sid"]].astype(np.float64).copy()
            jval = float(self.data.qpos[fmeta["qadr"]])
            jvel = float(self.data.qvel[fmeta["vadr"]])
            target_vel = np.array([0.0, 0.0, 0.0], dtype=np.float64)
            goal_j = float(
                active_stage.goal_joint_pos
                if active_stage is not None and active_stage.goal_joint_pos is not None
                else (self.ewr.task.goal_joint_pos or 0.0)
            )
            goal_delta = np.array([goal_j - jval, 0.0, 0.0], dtype=np.float64)
            joint_pos = np.array([jval], dtype=np.float64)
            joint_vel = np.array([jvel], dtype=np.float64)

        if self._has_gripper:
            grip_w = np.array(
                [float(self.data.qpos[q]) for q in self._finger_qadr],
                dtype=np.float64,
            )
        else:
            grip_w = np.array([0.0, 0.0], dtype=np.float64)

        contact_force = np.array([float(self.data.ncon)], dtype=np.float64)
        task_phase = np.array([float(self._stage_idx)], dtype=np.float64)

        available: dict[str, np.ndarray] = {
            "ee_pos": ee_pos,
            "ee_vel": ee_vel,
            "gripper_width": grip_w,
            "target_pos": target_pos,
            "target_vel": target_vel,
            "goal_delta": goal_delta,
            "joint_pos": joint_pos,
            "joint_vel": joint_vel,
            "contact_force": contact_force,
            "task_phase": task_phase,
        }

        obs: dict[str, np.ndarray] = {}
        for field in self.ewr.observation.fields:
            if field in FORBIDDEN_OBS_FIELDS:
                raise RuntimeError(f"Attempted observation leakage of field '{field}'")
            obs[field] = available[field]
        return obs

    # ------------------------------------------------------------------
    # 5. check_invariants()
    # ------------------------------------------------------------------
    def check_invariants(self) -> tuple[bool, list[str]]:
        violations: list[str] = []

        if not np.all(np.isfinite(self.data.qpos)):
            violations.append("non-finite qpos detected")
        if not np.all(np.isfinite(self.data.qvel)):
            violations.append("non-finite qvel detected")
        if not np.all(np.isfinite(self.data.qacc)):
            violations.append("non-finite qacc detected")

        if violations:
            return False, violations

        max_vel = float(np.max(np.abs(self.data.qvel))) if self.data.qvel.size else 0.0
        if max_vel > 20.0:
            violations.append(f"velocity explosion: max(|qvel|)={max_vel:.3f} > 20.0")

        max_acc = float(np.max(np.abs(self.data.qacc))) if self.data.qacc.size else 0.0
        if max_acc > 5000.0:
            violations.append(f"acceleration explosion: max(|qacc|)={max_acc:.3f} > 5000.0")

        if int(self.data.ncon) > 200:
            violations.append(f"excessive contact count: ncon={int(self.data.ncon)} > 200")

        table_top = self.ewr.entities.table.top_z
        for name, meta in self._obj_meta.items():
            pos = self.data.xpos[int(meta["body_id"])]  # type: ignore[arg-type]
            if float(pos[2]) < table_top - 0.15:
                violations.append(
                    f"object '{name}' fell below table: z={pos[2]:.4f} < {table_top - 0.15:.4f}"
                )

        ee_pos = self.data.site_xpos[self._ee_site_id]
        wmin = np.array(self.ewr.entities.agent.workspace_min, dtype=np.float64) - 0.05
        wmax = np.array(self.ewr.entities.agent.workspace_max, dtype=np.float64) + 0.05
        if np.any(ee_pos < wmin) or np.any(ee_pos > wmax):
            violations.append(f"agent ee_pos {ee_pos.tolist()} escaped workspace bounds")

        return len(violations) == 0, violations

    # ------------------------------------------------------------------
    # 6. is_success() / is_failure()
    # ------------------------------------------------------------------
    def _stage_distance(self, stage: TaskStage) -> float:
        if stage.action_type in ("push", "pick_place"):
            bid = int(self._obj_meta[stage.target_entity]["body_id"])  # type: ignore[arg-type]
            pos = self.data.xpos[bid]
            goal = np.array(stage.goal_pos, dtype=np.float64)
            if stage.action_type == "push":
                return float(np.linalg.norm(pos[:2] - goal[:2]))
            return float(np.linalg.norm(pos - goal))
        jval = float(self.data.qpos[self._fix_meta[stage.target_entity]["qadr"]])
        goal_j = float(stage.goal_joint_pos or 0.0)
        return abs(jval - goal_j)

    def _is_stage_satisfied(self, stage: TaskStage) -> bool:
        if stage.action_type in ("push", "pick_place"):
            return self._stage_distance(stage) <= stage.goal_tolerance
        jval = float(self.data.qpos[self._fix_meta[stage.target_entity]["qadr"]])
        goal_j = float(stage.goal_joint_pos or 0.0)
        if stage.goal_direction == "ge":
            return jval >= (goal_j - stage.goal_tolerance)
        if stage.goal_direction == "le":
            return jval <= (goal_j + stage.goal_tolerance)
        return abs(jval - goal_j) <= stage.goal_tolerance

    def _compute_goal_distance(self) -> float:
        active_stage = self._active_stage()
        if active_stage is not None:
            return self._stage_distance(active_stage)
        if self.ewr.task.template in ("push", "pick_place"):
            pos = self.data.xpos[self._target_body_id]
            goal = self._current_goal_pos
            if goal is None:
                return 0.0
            if self.ewr.task.template == "push":
                return float(np.linalg.norm(pos[:2] - goal[:2]))
            return float(np.linalg.norm(pos - goal))
        jval = float(self.data.qpos[self._fix_meta[self._target_name]["qadr"]])
        goal_j = float(self.ewr.task.goal_joint_pos or 0.0)
        return abs(jval - goal_j)

    def is_success(self) -> bool:
        ok, _ = self.check_invariants()
        if not ok:
            return False
        if self.ewr.task.stages:
            return self._stage_idx >= len(self.ewr.task.stages)
        dist = self._compute_goal_distance()
        if self.ewr.task.template == "drawer":
            jval = float(self.data.qpos[self._fix_meta[self._target_name]["qadr"]])
            goal_j = float(self.ewr.task.goal_joint_pos or 0.0)
            return jval >= (goal_j - self.ewr.task.goal_tolerance)
        return dist <= self.ewr.task.goal_tolerance

    def is_failure(self) -> bool:
        ok, _ = self.check_invariants()
        return not ok

    def _compute_reward(self, *, stage_bonus: float = 0.0) -> float:
        dist = self._compute_goal_distance()
        success = self.is_success()
        if self.ewr.task.reward_type == "sparse":
            reward = self.ewr.task.success_bonus if success else -0.05
        else:
            progress = self._prev_dist - dist
            reward = 2.0 * progress - 0.1 * dist - 0.01 + stage_bonus
            if success:
                reward += self.ewr.task.success_bonus
        self._prev_dist = dist
        return float(reward)

    # ------------------------------------------------------------------
    # 7. replay(trace)
    # ------------------------------------------------------------------
    def replay(self, trace: dict[str, Any]) -> dict[str, Any]:
        seed = int(trace["seed"])
        actions = trace["actions"]
        self.reset(seed)

        qpos_traj = [self.data.qpos.copy()]
        qvel_traj = [self.data.qvel.copy()]
        rewards: list[float] = []
        last_info: dict[str, Any] = {}

        for act in actions:
            _, rew, _, _, info = self.step(act)
            qpos_traj.append(self.data.qpos.copy())
            qvel_traj.append(self.data.qvel.copy())
            rewards.append(float(rew))
            last_info = info

        qpos_arr = np.stack(qpos_traj, axis=0)
        qvel_arr = np.stack(qvel_traj, axis=0)

        result: dict[str, Any] = {
            "seed": seed,
            "steps": len(actions),
            "qpos_traj": qpos_arr,
            "qvel_traj": qvel_arr,
            "rewards": rewards,
            "success": self.is_success(),
            "failure": self.is_failure(),
            "last_info": last_info,
        }

        if "qpos_traj" in trace and "qvel_traj" in trace:
            ref_qpos = np.asarray(trace["qpos_traj"], dtype=np.float64)
            ref_qvel = np.asarray(trace["qvel_traj"], dtype=np.float64)
            result["max_qpos_diff"] = float(np.max(np.abs(qpos_arr - ref_qpos)))
            result["max_qvel_diff"] = float(np.max(np.abs(qvel_arr - ref_qvel)))

        return result
