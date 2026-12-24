"""Stage 2 robomimic / MimicGen task contract generator with lazy h5py inspection."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.dataset_schema import DistributionBounds, Stage2TaskContract


def _lazy_import_h5py() -> Any | None:
    try:
        import h5py  # type: ignore[import-not-found]

        return h5py
    except ImportError:
        return None


def _default_contracts() -> list[Stage2TaskContract]:
    return [
        Stage2TaskContract(
            task_name="lift",
            source_benchmark="robomimic",
            mapped_ewr_template="pick_place",
            robot_type="cartesian_gripper",
            obs_whitelist=["ee_pos", "ee_vel", "gripper_width", "target_pos", "goal_delta"],
            action_dim=4,
            action_bounds=(-1.0, 1.0),
            demo_budget=20,
            train_env_steps=2000,
            train_seeds=[0, 1, 2, 3, 4],
            eval_seeds=[100, 101, 102, 103, 104],
            max_steps=160,
            train_distribution=DistributionBounds(
                object_pos_xy_min=(-0.10, -0.04),
                object_pos_xy_max=(-0.05, 0.04),
                goal_pos_xy_min=(0.06, 0.01),
                goal_pos_xy_max=(0.12, 0.07),
                mass_scale_range=(0.90, 1.10),
                friction_scale_range=(0.90, 1.10),
            ),
            heldout_unseen_distribution=DistributionBounds(
                object_pos_xy_min=(-0.13, -0.08),
                object_pos_xy_max=(-0.04, 0.08),
                goal_pos_xy_min=(0.08, -0.06),
                goal_pos_xy_max=(0.16, 0.09),
                mass_scale_range=(0.75, 1.35),
                friction_scale_range=(0.75, 1.35),
                layout_distractor_count_range=(0, 1),
            ),
        ),
        Stage2TaskContract(
            task_name="can",
            source_benchmark="robomimic",
            mapped_ewr_template="pick_place",
            robot_type="cartesian_gripper",
            obs_whitelist=["ee_pos", "ee_vel", "gripper_width", "target_pos", "goal_delta"],
            action_dim=4,
            action_bounds=(-1.0, 1.0),
            demo_budget=20,
            train_env_steps=2000,
            train_seeds=[10, 11, 12, 13, 14],
            eval_seeds=[110, 111, 112, 113, 114],
            max_steps=160,
            train_distribution=DistributionBounds(
                object_pos_xy_min=(-0.10, -0.03),
                object_pos_xy_max=(-0.05, 0.03),
                goal_pos_xy_min=(0.07, 0.02),
                goal_pos_xy_max=(0.13, 0.08),
                mass_scale_range=(0.90, 1.10),
                friction_scale_range=(0.90, 1.10),
            ),
            heldout_unseen_distribution=DistributionBounds(
                object_pos_xy_min=(-0.13, -0.07),
                object_pos_xy_max=(-0.04, 0.07),
                goal_pos_xy_min=(0.08, -0.07),
                goal_pos_xy_max=(0.16, 0.10),
                mass_scale_range=(0.75, 1.35),
                friction_scale_range=(0.75, 1.35),
                layout_distractor_count_range=(0, 1),
            ),
        ),
        Stage2TaskContract(
            task_name="push",
            source_benchmark="mimicgen",
            mapped_ewr_template="push",
            robot_type="cartesian_pusher",
            obs_whitelist=["ee_pos", "ee_vel", "target_pos", "target_vel", "goal_delta"],
            action_dim=4,
            action_bounds=(-1.0, 1.0),
            demo_budget=20,
            train_env_steps=2000,
            train_seeds=[20, 21, 22, 23, 24],
            eval_seeds=[120, 121, 122, 123, 124],
            max_steps=140,
            train_distribution=DistributionBounds(
                object_pos_xy_min=(-0.03, -0.03),
                object_pos_xy_max=(0.03, 0.03),
                goal_pos_xy_min=(0.11, -0.03),
                goal_pos_xy_max=(0.16, 0.03),
                mass_scale_range=(0.90, 1.10),
                friction_scale_range=(0.90, 1.10),
            ),
            heldout_unseen_distribution=DistributionBounds(
                object_pos_xy_min=(-0.05, -0.06),
                object_pos_xy_max=(0.04, 0.06),
                goal_pos_xy_min=(0.11, -0.07),
                goal_pos_xy_max=(0.18, 0.07),
                mass_scale_range=(0.80, 1.30),
                friction_scale_range=(0.80, 1.30),
                layout_distractor_count_range=(0, 1),
            ),
        ),
        Stage2TaskContract(
            task_name="pick_place",
            source_benchmark="mimicgen",
            mapped_ewr_template="pick_place",
            robot_type="cartesian_gripper",
            obs_whitelist=["ee_pos", "ee_vel", "gripper_width", "target_pos", "goal_delta"],
            action_dim=4,
            action_bounds=(-1.0, 1.0),
            demo_budget=20,
            train_env_steps=2000,
            train_seeds=[30, 31, 32, 33, 34],
            eval_seeds=[130, 131, 132, 133, 134],
            max_steps=160,
            train_distribution=DistributionBounds(
                object_pos_xy_min=(-0.10, -0.04),
                object_pos_xy_max=(-0.05, 0.04),
                goal_pos_xy_min=(0.07, 0.02),
                goal_pos_xy_max=(0.13, 0.08),
                mass_scale_range=(0.90, 1.10),
                friction_scale_range=(0.90, 1.10),
            ),
            heldout_unseen_distribution=DistributionBounds(
                object_pos_xy_min=(-0.13, -0.07),
                object_pos_xy_max=(-0.04, 0.07),
                goal_pos_xy_min=(0.08, -0.07),
                goal_pos_xy_max=(0.16, 0.09),
                mass_scale_range=(0.75, 1.35),
                friction_scale_range=(0.75, 1.35),
                layout_distractor_count_range=(0, 1),
            ),
        ),
    ]


def _inspect_robomimic_hdf5(source_dir: Path | None, limit: int) -> dict[str, dict[str, Any]]:
    if source_dir is None or not source_dir.exists():
        return {}
    h5_files = sorted(list(source_dir.rglob("*.hdf5")) + list(source_dir.rglob("*.h5")))[:limit]
    if not h5_files:
        return {}
    h5py = _lazy_import_h5py()
    if h5py is None:
        print(
            f"[prepare_robomimic_stage2] Found {len(h5_files)} HDF5 file(s), but optional package "
            "'h5py' is not installed. Run `uv pip install h5py` when reading real robomimic/MimicGen HDF5; "
            "falling back to offline task contract defaults."
        )
        return {}

    stats_by_task: dict[str, dict[str, Any]] = {}
    for fpath in h5_files:
        with h5py.File(fpath, "r") as hf:
            data_grp = hf.get("data")
            demo_keys = sorted(data_grp.keys()) if data_grp is not None else []
            num_demos = len(demo_keys)
            action_dim = None
            if demo_keys and "actions" in data_grp[demo_keys[0]]:
                action_dim = int(data_grp[demo_keys[0]]["actions"].shape[-1])
            stats_by_task[fpath.stem.lower()] = {
                "file": str(fpath),
                "num_demos": num_demos,
                "action_dim": action_dim,
            }
    return stats_by_task


def prepare_robomimic_stage2(
    *,
    source_dir: Path | None = None,
    output_dir: Path = Path("benchmarks/stage2_tasks"),
    limit: int = 30,
    download_sample: bool = False,
    dry_run: bool = False,
) -> list[Path]:
    if download_sample:
        print(
            "[prepare_robomimic_stage2] --download-sample is disabled in offline mode; "
            "emitting validated YAML task contracts under benchmarks/stage2_tasks/."
        )

    h5_stats = _inspect_robomimic_hdf5(source_dir, limit)
    contracts = _default_contracts()
    if dry_run:
        print(
            f"[prepare_robomimic_stage2] DRY-RUN: would write {len(contracts)} contract(s) "
            f"to {output_dir} (inspected {len(h5_stats)} HDF5 file(s))."
        )
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for contract in contracts:
        matched_stats = next(
            (v for k, v in h5_stats.items() if contract.task_name in k),
            {"offline_default": True, "source_dir": str(source_dir) if source_dir else None},
        )
        final_contract = contract.model_copy(update={"source_hdf5_stats": matched_stats})
        out_path = output_dir / f"{final_contract.task_name}.yaml"
        out_path.write_text(
            yaml.safe_dump(final_contract.model_dump(mode="json"), sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        written.append(out_path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate Stage 2 robomimic/MimicGen task YAML contracts."
    )
    parser.add_argument("--source-dir", type=Path, default=Path("data_raw/robomimic"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/stage2_tasks"))
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--download-sample", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    written = prepare_robomimic_stage2(
        source_dir=args.source_dir,
        output_dir=args.output_dir,
        limit=args.limit,
        download_sample=args.download_sample,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        print(f"[prepare_robomimic_stage2] wrote {len(written)} task YAML(s) -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
