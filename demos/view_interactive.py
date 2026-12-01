"""Interactive MuJoCo 3D viewer launcher for Harness v0/selection/hidden world demos."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import mujoco
import mujoco.viewer

from benchmarks.loader import BENCHMARKS_ROOT, load_all_tasks, load_selection_tasks
from ewr.serialization import ewr_from_json
from sim.policies import make_expert_policy
from sim.templates import build_ewr_from_task_spec
from sim.world import MuJoCoWorld

WORLD_BANK_DIR = ROOT_DIR / "world_bank"
WORLD_BANK_HIDDEN_DIR = ROOT_DIR / "world_bank_hidden"
WORLD_BANK_HARD_DIR = ROOT_DIR / "world_bank_hard"


def _load_ewr_for_viewer(task_id: str, *, faulty: bool) -> object:
    if not faulty:
        for wb in (WORLD_BANK_DIR, WORLD_BANK_HIDDEN_DIR, WORLD_BANK_HARD_DIR):
            saved = wb / task_id / "ewr.json"
            if saved.exists():
                return ewr_from_json(saved.read_text(encoding="utf-8"))

    hard_tasks = load_all_tasks(BENCHMARKS_ROOT / "hard_tasks") if (BENCHMARKS_ROOT / "hard_tasks").exists() else []
    all_specs = {
        t.task_id: t
        for t in (load_all_tasks() + load_selection_tasks(include_hidden=True) + hard_tasks)
    }
    if task_id not in all_specs:
        raise KeyError(f"Unknown task_id '{task_id}'; available: {sorted(all_specs)}")
    return build_ewr_from_task_spec(all_specs[task_id], repaired=not faulty)


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch interactive MuJoCo 3D viewer for a task demo.")
    parser.add_argument(
        "--task",
        default="hidden_drawer_then_place",
        help="Task ID from world_bank/, world_bank_hidden/, or benchmarks/.",
    )
    parser.add_argument("--faulty", action="store_true", help="Load faulty Round-1 EWR instead of WorldBank.")
    parser.add_argument("--loop", action="store_true", help="Loop expert rollout repeatedly.")
    args = parser.parse_args()

    ewr = _load_ewr_for_viewer(args.task, faulty=args.faulty)
    world = MuJoCoWorld(ewr, apply_randomization=False)
    world.reset(0)
    expert = make_expert_policy(ewr)
    expert.reset()

    step_dt = ewr.dynamics.timestep * ewr.dynamics.frame_skip
    with mujoco.viewer.launch_passive(world.model, world.data) as viewer:
        while viewer.is_running():
            obs = world.get_policy_observation()
            act = expert.act(obs)
            _, _, _, trunc, info = world.step(act)
            viewer.sync()
            time.sleep(step_dt)

            if info["is_success"] or trunc:
                time.sleep(1.0)
                if args.loop and viewer.is_running():
                    world.reset(0)
                    expert.reset()
                else:
                    while viewer.is_running():
                        viewer.sync()
                        time.sleep(0.05)
                    break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
