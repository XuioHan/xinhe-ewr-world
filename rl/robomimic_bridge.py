"""Robomimic-compatible trajectory export (lazy h5py + NPZ/JSONL fallback) & offline policies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from ewr.schema import EWR
from rl.interfaces import TrainingGroup, flatten_obs
from sim.policies import make_expert_policy
from sim.world import MuJoCoWorld


def _lazy_import_h5py() -> Any | None:
    try:
        import h5py  # type: ignore[import-not-found]

        return h5py
    except ImportError:
        return None


def collect_world_trajectories(
    ewr: EWR,
    policy: Any,
    *,
    seeds: list[int],
    max_steps: int | None = None,
) -> list[dict[str, Any]]:
    """Collect structured low-dim state trajectories from a MuJoCoWorld."""
    world = MuJoCoWorld(ewr, apply_randomization=False)
    obs_fields = list(ewr.observation.fields)
    step_cap = int(max_steps or ewr.task.max_steps)

    trajectories: list[dict[str, Any]] = []
    for seed in seeds:
        world.reset(int(seed))
        if hasattr(policy, "reset"):
            policy.reset()
        obs_list: list[np.ndarray] = []
        act_list: list[np.ndarray] = []
        rew_list: list[float] = []
        done_list: list[bool] = []

        obs = world.get_policy_observation()
        for _ in range(step_cap):
            flat_o = flatten_obs(obs, obs_fields)
            act = np.asarray(policy.act(obs), dtype=np.float64).reshape(-1)
            next_obs, rew, term, trunc, _info = world.step(act)
            obs_list.append(flat_o)
            act_list.append(act)
            rew_list.append(float(rew))
            done_list.append(bool(term or trunc))
            obs = next_obs
            if term or trunc:
                break

        trajectories.append(
            {
                "seed": int(seed),
                "obs_fields": obs_fields,
                "obs": np.stack(obs_list, axis=0) if obs_list else np.zeros((0, 0), dtype=np.float64),
                "actions": np.stack(act_list, axis=0) if act_list else np.zeros((0, 4), dtype=np.float64),
                "rewards": np.asarray(rew_list, dtype=np.float64),
                "dones": np.asarray(done_list, dtype=bool),
                "success": bool(world.is_success()),
            }
        )
    return trajectories


def export_trajectories_robomimic(
    trajectories: list[dict[str, Any]],
    output_path: Path | str,
    *,
    env_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Export trajectories in robomimic HDF5 format when h5py exists, else NPZ + JSONL fallback."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    h5py = _lazy_import_h5py()
    meta = dict(env_meta or {})

    if h5py is not None and target.suffix.lower() in (".hdf5", ".h5"):
        with h5py.File(target, "w") as hf:
            data_grp = hf.create_group("data")
            data_grp.attrs["env_args"] = json.dumps(meta)
            data_grp.attrs["total"] = sum(int(t["actions"].shape[0]) for t in trajectories)
            for idx, traj in enumerate(trajectories):
                dgrp = data_grp.create_group(f"demo_{idx}")
                dgrp.attrs["num_samples"] = int(traj["actions"].shape[0])
                dgrp.attrs["seed"] = int(traj["seed"])
                dgrp.attrs["success"] = bool(traj["success"])
                ogrp = dgrp.create_group("obs")
                ogrp.create_dataset("state", data=np.asarray(traj["obs"], dtype=np.float32))
                dgrp.create_dataset("actions", data=np.asarray(traj["actions"], dtype=np.float32))
                dgrp.create_dataset("rewards", data=np.asarray(traj["rewards"], dtype=np.float32))
                dgrp.create_dataset("dones", data=np.asarray(traj["dones"], dtype=np.int8))
        return {
            "format": "robomimic_hdf5",
            "path": str(target),
            "demo_count": len(trajectories),
            "fallback": False,
        }

    # Graceful offline fallback (NPZ + JSONL sidecar).
    npz_path = target.with_suffix(".npz")
    jsonl_path = target.with_suffix(".jsonl")
    arrays: dict[str, np.ndarray] = {}
    with jsonl_path.open("w", encoding="utf-8") as jf:
        header = {
            "type": "meta",
            "env_meta": meta,
            "demo_count": len(trajectories),
            "h5py_available": h5py is not None,
            "note": (
                "Install optional package `uv pip install h5py` to emit native robomimic HDF5."
                if h5py is None
                else "Non-HDF5 extension requested; saved portable NPZ + JSONL."
            ),
        }
        jf.write(json.dumps(header, ensure_ascii=False) + "\n")
        for idx, traj in enumerate(trajectories):
            prefix = f"demo_{idx}"
            arrays[f"{prefix}_obs"] = np.asarray(traj["obs"], dtype=np.float32)
            arrays[f"{prefix}_actions"] = np.asarray(traj["actions"], dtype=np.float32)
            arrays[f"{prefix}_rewards"] = np.asarray(traj["rewards"], dtype=np.float32)
            arrays[f"{prefix}_dones"] = np.asarray(traj["dones"], dtype=bool)
            jf.write(
                json.dumps(
                    {
                        "demo_id": prefix,
                        "seed": int(traj["seed"]),
                        "obs_fields": list(traj.get("obs_fields", [])),
                        "num_samples": int(traj["actions"].shape[0]),
                        "success": bool(traj["success"]),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    np.savez_compressed(npz_path, **arrays)
    return {
        "format": "npz_jsonl_fallback",
        "path": str(npz_path),
        "jsonl_path": str(jsonl_path),
        "demo_count": len(trajectories),
        "fallback": True,
        "hint": "Install `uv pip install h5py` for native robomimic HDF5 export.",
    }


def load_exported_trajectories(path: Path | str) -> list[dict[str, Any]]:
    """Reload trajectories from either robomimic HDF5 or NPZ+JSONL fallback."""
    p = Path(path)
    h5py = _lazy_import_h5py()
    if h5py is not None and p.suffix.lower() in (".hdf5", ".h5") and p.is_file():
        out: list[dict[str, Any]] = []
        with h5py.File(p, "r") as hf:
            data_grp = hf["data"]
            for key in sorted(data_grp.keys()):
                d = data_grp[key]
                out.append(
                    {
                        "seed": int(d.attrs.get("seed", 0)),
                        "obs": np.asarray(d["obs"]["state"][:], dtype=np.float64),
                        "actions": np.asarray(d["actions"][:], dtype=np.float64),
                        "rewards": np.asarray(d["rewards"][:], dtype=np.float64),
                        "dones": np.asarray(d["dones"][:], dtype=bool),
                        "success": bool(d.attrs.get("success", False)),
                    }
                )
        return out

    npz_path = p if p.suffix.lower() == ".npz" else p.with_suffix(".npz")
    jsonl_path = npz_path.with_suffix(".jsonl")
    meta_by_id: dict[str, dict[str, Any]] = {}
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if "demo_id" in row:
                meta_by_id[row["demo_id"]] = row

    data = np.load(npz_path)
    demo_ids = sorted({k.rsplit("_", 1)[0] for k in data.files if k.endswith("_actions")})
    out = []
    for did in demo_ids:
        row = meta_by_id.get(did, {})
        out.append(
            {
                "seed": int(row.get("seed", 0)),
                "obs_fields": list(row.get("obs_fields", [])),
                "obs": np.asarray(data[f"{did}_obs"], dtype=np.float64),
                "actions": np.asarray(data[f"{did}_actions"], dtype=np.float64),
                "rewards": np.asarray(data[f"{did}_rewards"], dtype=np.float64),
                "dones": np.asarray(data[f"{did}_dones"], dtype=bool),
                "success": bool(row.get("success", False)),
            }
        )
    return out


class OfflineLinearBCPolicy:
    """Lightweight pure-numpy ridge-regression Behavior Cloning placeholder policy."""

    def __init__(
        self,
        obs_fields: list[str],
        *,
        policy_id: str = "offline_linear_bc",
        training_group: TrainingGroup = "group_a_generated_world",
        l2_reg: float = 1e-2,
    ) -> None:
        self.policy_id = policy_id
        self.training_group: TrainingGroup = training_group
        self.obs_fields = list(obs_fields)
        self.l2_reg = float(l2_reg)
        self._weights: np.ndarray | None = None
        self._bias: np.ndarray | None = None

    def fit(self, trajectories: list[dict[str, Any]]) -> None:
        xs = [np.asarray(t["obs"], dtype=np.float64) for t in trajectories if len(t["obs"]) > 0]
        ys = [np.asarray(t["actions"], dtype=np.float64) for t in trajectories if len(t["actions"]) > 0]
        if not xs or not ys:
            raise ValueError("Cannot fit OfflineLinearBCPolicy on empty trajectories.")
        X = np.concatenate(xs, axis=0)
        Y = np.concatenate(ys, axis=0)
        Xb = np.concatenate([X, np.ones((X.shape[0], 1), dtype=np.float64)], axis=1)
        reg = self.l2_reg * np.eye(Xb.shape[1], dtype=np.float64)
        reg[-1, -1] = 0.0
        sol = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ Y)
        self._weights = sol[:-1]
        self._bias = sol[-1]

    def reset(self) -> None:
        pass

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if self._weights is None or self._bias is None:
            raise RuntimeError("OfflineLinearBCPolicy must be fitted before calling act().")
        x = flatten_obs(obs, self.obs_fields)
        pred = x @ self._weights + self._bias
        return np.clip(pred, -1.0, 1.0).astype(np.float64)


class OfflineHeuristicPlaceholderPolicy:
    """Closed-loop heuristic placeholder wrapped with configurable action noise for offline benchmarking."""

    def __init__(
        self,
        ewr: EWR,
        *,
        policy_id: str = "heuristic_placeholder",
        training_group: TrainingGroup = "group_a_generated_world",
        noise_std: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.policy_id = policy_id
        self.training_group: TrainingGroup = training_group
        self._inner = make_expert_policy(ewr)
        self._noise_std = float(noise_std)
        self._rng = np.random.default_rng(seed)

    def reset(self) -> None:
        self._inner.reset()

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        base = self._inner.act(obs)
        if self._noise_std > 0.0:
            base = base + self._rng.normal(0.0, self._noise_std, size=base.shape)
        return np.clip(base, -1.0, 1.0).astype(np.float64)
