"""Stage 2 pure-NumPy MLP Behavior Cloning trainer, real robomimic HDF5 loader, and budget sweeps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from benchmarks.preregistration import PreregistrationConfig
from ewr.schema import FORBIDDEN_OBS_FIELDS, FORBIDDEN_OBS_SUBSTRINGS
from rl.heldout_env import HeldoutReferenceEnv
from rl.interfaces import Stage2TrainingProtocol, TrainingGroup, flatten_obs


def _lazy_h5py() -> Any | None:
    try:
        import h5py  # type: ignore[import-not-found]

        return h5py
    except ImportError:
        return None


def load_robomimic_hdf5_demos(
    hdf5_path: Path | str,
    *,
    max_demos: int = 20,
    obs_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Load real robomimic low-dim HDF5 demonstrations with strict anti-leakage key filtering."""
    h5py = _lazy_h5py()
    if h5py is None:
        raise RuntimeError("Optional package 'h5py' is required to read robomimic HDF5 files (`uv pip install h5py`).")

    p = Path(hdf5_path)
    if not p.is_file():
        raise FileNotFoundError(f"Robomimic HDF5 file not found: {p}")

    default_keys = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]
    trajectories: list[dict[str, Any]] = []
    chosen_keys: list[str] = []

    with h5py.File(p, "r") as hf:
        data_grp = hf["data"]
        demo_names = sorted(
            data_grp.keys(),
            key=lambda k: int(k.split("_")[-1]) if k.split("_")[-1].isdigit() else 0,
        )[:max_demos]
        if not demo_names:
            raise ValueError(f"No demos found under data/ in {p}")

        avail = sorted(data_grp[demo_names[0]]["obs"].keys())
        requested = obs_keys or [k for k in default_keys if k in avail] or avail
        for k in requested:
            low = k.lower()
            if low in FORBIDDEN_OBS_FIELDS or any(sub in low for sub in FORBIDDEN_OBS_SUBSTRINGS):
                raise ValueError(f"Forbidden leakage key '{k}' requested from robomimic HDF5")
            if k not in avail:
                raise KeyError(f"Requested obs key '{k}' not found in {p}; available={avail}")
        chosen_keys = list(requested)

        for idx, dname in enumerate(demo_names):
            d = data_grp[dname]
            parts = [np.asarray(d["obs"][k][:], dtype=np.float64) for k in chosen_keys]
            parts = [arr.reshape(arr.shape[0], -1) for arr in parts]
            obs_mat = np.concatenate(parts, axis=1)
            actions = np.asarray(d["actions"][:], dtype=np.float64)
            rewards = np.asarray(d["rewards"][:], dtype=np.float64) if "rewards" in d else np.zeros(len(actions))
            dones = np.asarray(d["dones"][:], dtype=bool) if "dones" in d else np.zeros(len(actions), dtype=bool)
            trajectories.append(
                {
                    "demo_id": dname,
                    "seed": idx,
                    "obs_fields": chosen_keys,
                    "obs": obs_mat,
                    "actions": actions,
                    "rewards": rewards,
                    "dones": dones,
                    "success": bool(np.max(rewards) > 0.0) if rewards.size else True,
                }
            )

    return {
        "hdf5_path": str(p),
        "obs_keys": chosen_keys,
        "obs_dim": int(trajectories[0]["obs"].shape[1]),
        "action_dim": int(trajectories[0]["actions"].shape[1]),
        "num_demos": len(trajectories),
        "total_steps": sum(int(t["actions"].shape[0]) for t in trajectories),
        "trajectories": trajectories,
    }


class OfflineMLPBehaviorCloningPolicy:
    """Fast CPU-only 2-layer tanh MLP Behavior Cloning policy trained via Adam in pure NumPy."""

    def __init__(
        self,
        obs_fields: list[str],
        *,
        hidden_dim: int = 64,
        policy_id: str = "offline_mlp_bc",
        training_group: TrainingGroup = "group_a_generated_world",
        seed: int = 42,
    ) -> None:
        self.policy_id = policy_id
        self.training_group: TrainingGroup = training_group
        self.obs_fields = list(obs_fields)
        self.hidden_dim = int(hidden_dim)
        self.seed = int(seed)

        self._mean: np.ndarray | None = None
        self._std: np.ndarray | None = None
        self._params: dict[str, np.ndarray] = {}
        self.train_history: dict[str, Any] = {}

    def _init_weights(self, in_dim: int, out_dim: int) -> None:
        rng = np.random.default_rng(self.seed)
        h = self.hidden_dim
        self._params = {
            "W1": rng.normal(0.0, np.sqrt(2.0 / (in_dim + h)), size=(in_dim, h)),
            "b1": np.zeros(h, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(2.0 / (h + h)), size=(h, h)),
            "b2": np.zeros(h, dtype=np.float64),
            "W3": rng.normal(0.0, np.sqrt(2.0 / (h + out_dim)), size=(h, out_dim)),
            "b3": np.zeros(out_dim, dtype=np.float64),
        }

    def _forward_batch(self, Xn: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        z1 = Xn @ self._params["W1"] + self._params["b1"]
        a1 = np.tanh(z1)
        z2 = a1 @ self._params["W2"] + self._params["b2"]
        a2 = np.tanh(z2)
        out = np.tanh(a2 @ self._params["W3"] + self._params["b3"])
        return out, {"Xn": Xn, "a1": a1, "a2": a2, "out": out}

    def fit(
        self,
        trajectories: list[dict[str, Any]],
        *,
        epochs: int = 80,
        lr: float = 5e-3,
        batch_size: int = 64,
        val_ratio: float = 0.2,
        weight_decay: float = 1e-4,
    ) -> dict[str, Any]:
        xs = [np.asarray(t["obs"], dtype=np.float64) for t in trajectories if len(t["obs"]) > 0]
        ys = [np.asarray(t["actions"], dtype=np.float64) for t in trajectories if len(t["actions"]) > 0]
        if not xs or not ys:
            raise ValueError("Cannot fit OfflineMLPBehaviorCloningPolicy on empty trajectories.")

        X = np.concatenate(xs, axis=0)
        Y = np.clip(np.concatenate(ys, axis=0), -1.0, 1.0)
        n = X.shape[0]
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(n)
        n_val = max(1, int(round(n * val_ratio))) if n >= 5 else 0
        val_idx = perm[:n_val]
        tr_idx = perm[n_val:] if n_val < n else perm

        X_tr, Y_tr = X[tr_idx], Y[tr_idx]
        X_val, Y_val = (X[val_idx], Y[val_idx]) if n_val > 0 else (X_tr, Y_tr)

        self._mean = np.mean(X_tr, axis=0)
        self._std = np.std(X_tr, axis=0) + 1e-6
        Xn_tr = (X_tr - self._mean) / self._std
        Xn_val = (X_val - self._mean) / self._std

        self._init_weights(X.shape[1], Y.shape[1])
        m = {k: np.zeros_like(v) for k, v in self._params.items()}
        v = {k: np.zeros_like(val) for k, val in self._params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        init_pred_val, _ = self._forward_batch(Xn_val)
        initial_val_mse = float(np.mean((init_pred_val - Y_val) ** 2))

        final_train_mse = initial_val_mse
        for _ep in range(epochs):
            order = rng.permutation(Xn_tr.shape[0])
            for start in range(0, Xn_tr.shape[0], batch_size):
                idx = order[start : start + batch_size]
                xb = Xn_tr[idx]
                yb = Y_tr[idx]
                bs = float(xb.shape[0])

                pred, cache = self._forward_batch(xb)
                diff = pred - yb
                final_train_mse = float(np.mean(diff * diff))
                d_out = (2.0 / (bs * yb.shape[1])) * diff * (1.0 - pred * pred)

                grads: dict[str, np.ndarray] = {}
                grads["W3"] = cache["a2"].T @ d_out + weight_decay * self._params["W3"]
                grads["b3"] = np.sum(d_out, axis=0)

                d_a2 = d_out @ self._params["W3"].T
                d_z2 = d_a2 * (1.0 - cache["a2"] * cache["a2"])
                grads["W2"] = cache["a1"].T @ d_z2 + weight_decay * self._params["W2"]
                grads["b2"] = np.sum(d_z2, axis=0)

                d_a1 = d_z2 @ self._params["W2"].T
                d_z1 = d_a1 * (1.0 - cache["a1"] * cache["a1"])
                grads["W1"] = cache["Xn"].T @ d_z1 + weight_decay * self._params["W1"]
                grads["b1"] = np.sum(d_z1, axis=0)

                step += 1
                bc1 = 1.0 - beta1**step
                bc2 = 1.0 - beta2**step
                for k in self._params:
                    m[k] = beta1 * m[k] + (1.0 - beta1) * grads[k]
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (grads[k] * grads[k])
                    self._params[k] -= lr * (m[k] / bc1) / (np.sqrt(v[k] / bc2) + eps)

        final_pred_val, _ = self._forward_batch(Xn_val)
        final_val_mse = float(np.mean((final_pred_val - Y_val) ** 2))

        self.train_history = {
            "num_samples": int(n),
            "train_samples": int(Xn_tr.shape[0]),
            "val_samples": int(Xn_val.shape[0]),
            "epochs": int(epochs),
            "initial_val_mse": initial_val_mse,
            "final_train_mse": final_train_mse,
            "final_val_mse": final_val_mse,
        }
        return dict(self.train_history)

    def reset(self) -> None:
        pass

    def act_vector(self, flat_obs: np.ndarray) -> np.ndarray:
        if self._mean is None or self._std is None or not self._params:
            raise RuntimeError("OfflineMLPBehaviorCloningPolicy must be fitted before act().")
        xn = ((np.asarray(flat_obs, dtype=np.float64).reshape(1, -1)) - self._mean) / self._std
        out, _ = self._forward_batch(xn)
        return np.clip(out[0], -1.0, 1.0).astype(np.float64)

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        return self.act_vector(flatten_obs(obs, self.obs_fields))

    def save(self, path_prefix: Path | str) -> Path:
        p = Path(path_prefix).with_suffix(".npz")
        p.parent.mkdir(parents=True, exist_ok=True)
        arrays = {"mean": self._mean, "std": self._std, **self._params}
        np.savez_compressed(p, **arrays)
        meta = {
            "policy_id": self.policy_id,
            "training_group": self.training_group,
            "obs_fields": self.obs_fields,
            "hidden_dim": self.hidden_dim,
            "seed": self.seed,
            "train_history": self.train_history,
        }
        p.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return p

    @classmethod
    def load(cls, path_prefix: Path | str) -> OfflineMLPBehaviorCloningPolicy:
        p = Path(path_prefix).with_suffix(".npz")
        meta = json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
        pol = cls(
            obs_fields=meta["obs_fields"],
            hidden_dim=meta["hidden_dim"],
            policy_id=meta["policy_id"],
            training_group=meta["training_group"],
            seed=meta["seed"],
        )
        data = np.load(p)
        pol._mean = np.asarray(data["mean"], dtype=np.float64)
        pol._std = np.asarray(data["std"], dtype=np.float64)
        pol._params = {k: np.asarray(data[k], dtype=np.float64) for k in ("W1", "b1", "W2", "b2", "W3", "b3")}
        pol.train_history = meta.get("train_history", {})
        return pol


class DemoBudgetSweepResult(BaseModel):
    """Multi-budget data-efficiency sweep automating both Stage 2 preregistered metrics."""

    model_config = ConfigDict(extra="forbid")

    task_name: str
    demo_budgets: list[int]
    group_a_success_by_budget: dict[int, float]
    group_b_success_by_budget: dict[int, float]
    target_success_rate: float
    group_a_min_demos_for_target: int | None = None
    group_b_min_demos_for_target: int | None = None
    verdict_fixed_budget: dict[str, Any] = Field(default_factory=dict)
    verdict_data_reduction: dict[str, Any] = Field(default_factory=dict)


def run_demo_budget_sweep(
    *,
    env: HeldoutReferenceEnv,
    prereg: PreregistrationConfig,
    group_a_policy_fn: Any,
    group_b_policy_fn: Any,
    demo_budgets: list[int] = [2, 5, 10],
    eval_seeds: list[int] | None = None,
) -> DemoBudgetSweepResult:
    """Sweep demo_budgets and compute both success_gain_at_fixed_budget and data_reduction_at_target_success."""
    from rl.benchmark_runner import compare_stage2_groups, evaluate_policy_on_heldout

    seeds = list(eval_seeds or env.contract.eval_seeds)
    ga_rates: dict[int, float] = {}
    gb_rates: dict[int, float] = {}
    last_rep_a = None
    last_rep_b = None

    for b in sorted(demo_budgets):
        pol_a = group_a_policy_fn(b)
        pol_b = group_b_policy_fn(b)
        rep_a = evaluate_policy_on_heldout(
            env,
            pol_a,
            eval_seeds=seeds,
            demo_budget=b,
            train_env_steps=env.contract.train_env_steps,
            bootstrap_resamples=300,
        )
        rep_b = evaluate_policy_on_heldout(
            env,
            pol_b,
            eval_seeds=seeds,
            demo_budget=b,
            train_env_steps=env.contract.train_env_steps,
            bootstrap_resamples=300,
        )
        ga_rates[b] = rep_a.success_rate
        gb_rates[b] = rep_b.success_rate
        last_rep_a, last_rep_b = rep_a, rep_b

    target = prereg.stage2_target_success_rate
    min_a = next((b for b in sorted(demo_budgets) if ga_rates[b] >= target - 1e-12), None)
    min_b = next((b for b in sorted(demo_budgets) if gb_rates[b] >= target - 1e-12), None)

    max_b = max(demo_budgets)
    proto_a = Stage2TrainingProtocol(
        group="group_a_generated_world",
        task_name=env.contract.task_name,
        robot_type=env.contract.robot_type,
        obs_fields=list(env.contract.obs_whitelist),
        action_dim=env.contract.action_dim,
        demo_budget=max_b,
        train_env_steps=env.contract.train_env_steps,
        train_seeds=list(env.contract.train_seeds),
        eval_seeds=seeds,
    )
    proto_b = proto_a.model_copy(update={"group": "group_b_reference_world"})

    assert last_rep_a is not None and last_rep_b is not None
    v_fixed = compare_stage2_groups(
        last_rep_a,
        last_rep_b,
        prereg=prereg.model_copy(update={"stage2_primary_metric": "success_gain_at_fixed_budget"}),
        protocol_a=proto_a,
        protocol_b=proto_b,
    )
    v_red = compare_stage2_groups(
        last_rep_a,
        last_rep_b,
        prereg=prereg.model_copy(update={"stage2_primary_metric": "data_reduction_at_target_success"}),
        protocol_a=proto_a,
        protocol_b=proto_b,
        group_a_demos_for_target=min_a,
        group_b_demos_for_target=min_b,
    )

    return DemoBudgetSweepResult(
        task_name=env.contract.task_name,
        demo_budgets=sorted(demo_budgets),
        group_a_success_by_budget=ga_rates,
        group_b_success_by_budget=gb_rates,
        target_success_rate=target,
        group_a_min_demos_for_target=min_a,
        group_b_min_demos_for_target=min_b,
        verdict_fixed_budget=v_fixed.model_dump(mode="json"),
        verdict_data_reduction=v_red.model_dump(mode="json"),
    )
