"""Independent held-out reference environment for Stage 2 unseen-condition evaluation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from benchmarks.dataset_schema import Stage2TaskContract
from ewr.schema import EWR, FORBIDDEN_OBS_FIELDS, ObservationConfig
from sim.templates import build_drawer_ewr, build_pick_place_ewr, build_push_ewr
from sim.world import MuJoCoWorld


class HeldoutReferenceEnv:
    """Independent MuJoCo evaluation env sampling unseen pose, layout, mass, and friction."""

    def __init__(self, contract: Stage2TaskContract) -> None:
        self.contract = contract
        self._train_seed_set = set(int(s) for s in contract.train_seeds)
        self._world: MuJoCoWorld | None = None
        self._last_params: dict[str, Any] = {}
        self.ewr: EWR | None = None

    @classmethod
    def from_yaml(cls, task_yaml_path: Path | str) -> HeldoutReferenceEnv:
        p = Path(task_yaml_path)
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
        contract = Stage2TaskContract.model_validate(raw)
        return cls(contract)

    def _build_unseen_ewr(self, seed: int) -> tuple[EWR, dict[str, Any]]:
        rng = np.random.default_rng(int(seed))
        dist = self.contract.heldout_unseen_distribution

        obj_x = float(rng.uniform(dist.object_pos_xy_min[0], dist.object_pos_xy_max[0]))
        obj_y = float(rng.uniform(dist.object_pos_xy_min[1], dist.object_pos_xy_max[1]))
        goal_x = float(rng.uniform(dist.goal_pos_xy_min[0], dist.goal_pos_xy_max[0]))
        goal_y = float(rng.uniform(dist.goal_pos_xy_min[1], dist.goal_pos_xy_max[1]))

        # Guarantee non-trivial displacement between start and goal inside workspace.
        if math.hypot(goal_x - obj_x, goal_y - obj_y) < 0.08:
            goal_x = float(np.clip(obj_x + 0.12, -0.22, 0.22))
            goal_y = float(np.clip(obj_y, -0.18, 0.18))

        mass_scale = float(rng.uniform(*dist.mass_scale_range))
        friction_scale = float(rng.uniform(*dist.friction_scale_range))

        tmpl = self.contract.mapped_ewr_template
        if tmpl == "push":
            ewr = build_push_ewr(
                task_id=f"heldout_{self.contract.task_name}_{seed}",
                init_pos=(obj_x, obj_y, 0.025),
                goal_pos=(goal_x, goal_y, 0.025),
                max_steps=self.contract.max_steps,
                mass=0.22 * mass_scale,
                friction=(min(2.0, 0.35 * friction_scale), 0.004, 0.0001),
            )
        elif tmpl == "pick_place":
            ewr = build_pick_place_ewr(
                task_id=f"heldout_{self.contract.task_name}_{seed}",
                init_pos=(obj_x, obj_y, 0.022),
                goal_pos=(goal_x, goal_y, 0.022),
                max_steps=self.contract.max_steps,
                mass=0.18 * mass_scale,
                friction=(min(2.0, 1.2 * friction_scale), 0.01, 0.001),
            )
        else:
            ewr = build_drawer_ewr(
                task_id=f"heldout_{self.contract.task_name}_{seed}",
                max_steps=self.contract.max_steps,
                mass=0.60 * mass_scale,
                damping=2.0 * friction_scale,
            )

        # Enforce strictly whitelisted observation fields.
        ewr = ewr.model_copy(
            update={
                "observation": ObservationConfig(
                    fields=list(self.contract.obs_whitelist),
                    include_images=False,
                )
            }
        )
        params = {
            "seed": int(seed),
            "object_xy": [obj_x, obj_y],
            "goal_xy": [goal_x, goal_y],
            "mass_scale": mass_scale,
            "friction_scale": friction_scale,
        }
        return ewr, params

    def _sanitize_obs(self, obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        clean: dict[str, np.ndarray] = {}
        for k in self.contract.obs_whitelist:
            if k in FORBIDDEN_OBS_FIELDS:
                raise RuntimeError(f"Attempted forbidden observation leakage: '{k}'")
            clean[k] = np.asarray(obs[k], dtype=np.float64).copy()
        return clean

    @property
    def sampled_params(self) -> dict[str, Any]:
        return dict(self._last_params)

    def reset(self, seed: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if int(seed) in self._train_seed_set:
            raise ValueError(
                f"Seed {seed} belongs to train_seeds and is FORBIDDEN in HeldoutReferenceEnv!"
            )
        ewr, params = self._build_unseen_ewr(int(seed))
        self.ewr = ewr
        self._last_params = params
        self._world = MuJoCoWorld(ewr, apply_randomization=False)
        self._world.reset(int(seed))
        obs = self._sanitize_obs(self._world.get_policy_observation())
        return obs, {"sampled_params": params}

    def step(
        self, action: np.ndarray | list[float]
    ) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, Any]]:
        if self._world is None:
            raise RuntimeError("Call reset(seed) before step(action).")
        obs, reward, terminated, truncated, info = self._world.step(action)
        return self._sanitize_obs(obs), float(reward), bool(terminated), bool(truncated), info
