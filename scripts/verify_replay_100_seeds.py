"""100-seed deterministic replay stress test across all validated worlds."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from ewr.serialization import ewr_from_json
from sim.policies import make_expert_policy
from sim.world import MuJoCoWorld

DEFAULT_WORLD_DIRS = ("world_bank", "world_bank_hard", "world_bank_hidden")


def discover_world_paths(
    world_dirs: tuple[str | Path, ...] | list[str | Path] = DEFAULT_WORLD_DIRS,
    *,
    root_dir: Path | None = None,
    max_worlds: int | None = None,
) -> list[Path]:
    """Find all ewr.json files across specified world bank directories."""
    base = Path(root_dir) if root_dir is not None else ROOT_DIR
    found: list[Path] = []
    for wd in world_dirs:
        wpath = Path(wd)
        if not wpath.is_absolute():
            wpath = base / wpath
        if not wpath.exists():
            continue
        for sub in sorted(wpath.iterdir()):
            ewr_file = sub / "ewr.json"
            if sub.is_dir() and ewr_file.exists():
                found.append(ewr_file)
    if max_worlds is not None:
        return found[:max_worlds]
    return found


def verify_worlds_replay(
    world_paths: list[Path],
    *,
    num_seeds: int = 100,
    steps: int = 50,
    atol: float = 1e-12,
) -> dict[str, Any]:
    """Run num_seeds deterministic replay verification on each world and aggregate metrics."""
    t0 = time.perf_counter()
    world_reports: list[dict[str, Any]] = []
    total_trials = 0
    consistent_trials = 0
    global_max_qpos_diff = 0.0
    global_max_qvel_diff = 0.0

    for ewr_path in world_paths:
        ewr = ewr_from_json(ewr_path.read_text(encoding="utf-8"))
        world = MuJoCoWorld(ewr, apply_randomization=True)
        world_ok = 0
        w_max_qpos = 0.0
        w_max_qvel = 0.0
        discrete_mismatches = 0

        rollout_steps = min(steps, ewr.task.max_steps)

        for seed in range(num_seeds):
            world.reset(seed)
            expert = make_expert_policy(ewr)
            expert.reset()

            actions: list[np.ndarray] = []
            qpos_traj = [world.data.qpos.copy()]
            qvel_traj = [world.data.qvel.copy()]
            obs = world.get_policy_observation()
            last_stage_idx = 0

            for _ in range(rollout_steps):
                act = expert.act(obs)
                actions.append(act.copy())
                obs, _, _, _, info = world.step(act)
                qpos_traj.append(world.data.qpos.copy())
                qvel_traj.append(world.data.qvel.copy())
                last_stage_idx = int(info.get("stage_idx", 0))

            ref_success = world.is_success()
            ref_qpos = np.stack(qpos_traj, axis=0)
            ref_qvel = np.stack(qvel_traj, axis=0)

            rep = world.replay(
                {
                    "seed": seed,
                    "actions": actions,
                    "qpos_traj": ref_qpos,
                    "qvel_traj": ref_qvel,
                }
            )
            qpos_diff = float(rep["max_qpos_diff"])
            qvel_diff = float(rep["max_qvel_diff"])
            rep_stage_idx = int(rep["last_info"].get("stage_idx", 0)) if actions else 0
            discrete_ok = (bool(rep["success"]) == bool(ref_success)) and (
                rep_stage_idx == last_stage_idx
            )
            if not discrete_ok:
                discrete_mismatches += 1

            w_max_qpos = max(w_max_qpos, qpos_diff)
            w_max_qvel = max(w_max_qvel, qvel_diff)
            total_trials += 1

            if qpos_diff < atol and qvel_diff < atol and discrete_ok:
                consistent_trials += 1
                world_ok += 1

        global_max_qpos_diff = max(global_max_qpos_diff, w_max_qpos)
        global_max_qvel_diff = max(global_max_qvel_diff, w_max_qvel)

        world_reports.append(
            {
                "task_id": ewr.task.task_id,
                "template": ewr.task.template,
                "ewr_path": str(ewr_path),
                "seeds": num_seeds,
                "consistent_seeds": world_ok,
                "consistency_rate": world_ok / num_seeds if num_seeds else 0.0,
                "max_qpos_diff": w_max_qpos,
                "max_qvel_diff": w_max_qvel,
                "discrete_mismatches": discrete_mismatches,
            }
        )

    elapsed = time.perf_counter() - t0
    overall_rate = consistent_trials / total_trials if total_trials else 0.0
    return {
        "num_worlds": len(world_paths),
        "num_seeds_per_world": num_seeds,
        "steps_per_trial": steps,
        "atol": atol,
        "total_trials": total_trials,
        "consistent_trials": consistent_trials,
        "overall_consistency_rate": overall_rate,
        "global_max_qpos_diff": global_max_qpos_diff,
        "global_max_qvel_diff": global_max_qvel_diff,
        "elapsed_sec": elapsed,
        "passed_99_pct_threshold": overall_rate >= 0.99 and total_trials > 0,
        "worlds": world_reports,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="100-seed deterministic replay stress test.")
    parser.add_argument("--num-seeds", type=int, default=100)
    parser.add_argument("--max-worlds", type=int, default=None)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT_DIR / "logs" / "replay_100_seeds_report.json",
    )
    args = parser.parse_args()

    paths = discover_world_paths(max_worlds=args.max_worlds)
    report = verify_worlds_replay(paths, num_seeds=args.num_seeds, steps=args.steps)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"=== Replay Stress Test ({report['num_worlds']} worlds x {report['num_seeds_per_world']} seeds) ==="
    )
    print(f"{'Task ID':<26} | {'Consistent':<12} | {'Max qpos diff':<14} | {'Max qvel diff'}")
    print("-" * 78)
    for w in report["worlds"]:
        print(
            f"{w['task_id']:<26} | {w['consistent_seeds']:>3}/{w['seeds']:<8} | "
            f"{w['max_qpos_diff']:<14.3e} | {w['max_qvel_diff']:.3e}"
        )
    print(
        f"\nOverall Consistency: {report['consistent_trials']}/{report['total_trials']} "
        f"({report['overall_consistency_rate']:.2%}) | "
        f"Elapsed: {report['elapsed_sec']:.2f}s | Report: {args.output}"
    )
    return 0 if report["passed_99_pct_threshold"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
