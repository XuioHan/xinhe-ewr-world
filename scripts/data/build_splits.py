"""Deterministic group-stratified split builder (dev 60% / val 20% / test 20%)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.dataset_schema import DatasetSplitManifest, SplitName, VideoBenchmarkSample
from benchmarks.preregistration import (
    DEFAULT_PREREG_PATH,
    SplitHashEntry,
    compute_file_sha256,
    load_preregistration,
    save_preregistration,
)


def _assign_groups_to_splits(
    groups: list[str],
    *,
    dev_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict[str, SplitName]:
    ordered = sorted(set(groups))
    rng = random.Random(seed)
    rng.shuffle(ordered)
    n = len(ordered)
    if n == 0:
        return {}
    if n == 1:
        return {ordered[0]: "dev"}
    if n == 2:
        return {ordered[0]: "dev", ordered[1]: "test"}

    n_val = max(1, round(n * val_ratio))
    n_test = max(1, round(n * (1.0 - dev_ratio - val_ratio)))
    if n_val + n_test >= n:
        n_val = 1
        n_test = 1
    n_dev = n - n_val - n_test

    mapping: dict[str, SplitName] = {}
    for g in ordered[:n_dev]:
        mapping[g] = "dev"
    for g in ordered[n_dev : n_dev + n_val]:
        mapping[g] = "val"
    for g in ordered[n_dev + n_val :]:
        mapping[g] = "test"
    return mapping


def build_splits(
    samples: list[VideoBenchmarkSample],
    *,
    dataset_name: str = "stage1_unified",
    output_dir: Path = Path("benchmarks/video_manifests"),
    prereg_path: Path | None = DEFAULT_PREREG_PATH,
    dev_ratio: float = 0.6,
    val_ratio: float = 0.2,
    seed: int = 42,
    update_preregistration: bool = False,
    base_dir: Path | None = REPO_ROOT,
) -> dict[SplitName, Path]:
    """Split samples strictly by source_episode_group with zero cross-split leakage."""
    if not (0.0 < dev_ratio < 1.0 and 0.0 < val_ratio < 1.0 and dev_ratio + val_ratio < 1.0):
        raise ValueError(f"Invalid split ratios: dev={dev_ratio}, val={val_ratio}")

    # Stratify by task_family at the group level (each group gets its majority task_family).
    group_tasks: dict[str, list[str]] = defaultdict(list)
    for s in samples:
        group_tasks[s.source_episode_group].append(s.task_family)

    strata: dict[str, list[str]] = defaultdict(list)
    for gid, fams in sorted(group_tasks.items()):
        majority_fam = max(set(fams), key=lambda f: (fams.count(f), f))
        strata[majority_fam].append(gid)

    group_to_split: dict[str, SplitName] = {}
    all_groups = sorted(group_tasks.keys())
    if len(all_groups) >= 3 and all(len(glist) >= 3 for glist in strata.values()):
        for idx, (fam, glist) in enumerate(sorted(strata.items())):
            sub_map = _assign_groups_to_splits(
                glist, dev_ratio=dev_ratio, val_ratio=val_ratio, seed=seed + idx
            )
            group_to_split.update(sub_map)
    else:
        group_to_split = _assign_groups_to_splits(
            all_groups, dev_ratio=dev_ratio, val_ratio=val_ratio, seed=seed
        )

    buckets: dict[SplitName, list[VideoBenchmarkSample]] = {"dev": [], "val": [], "test": []}
    for s in samples:
        assigned = group_to_split[s.source_episode_group]
        buckets[assigned].append(s.model_copy(update={"split": assigned}))

    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[SplitName, Path] = {}
    for split_name in ("dev", "val", "test"):
        mpath = output_dir / f"{dataset_name}_{split_name}.json"
        manifest = DatasetSplitManifest(
            dataset_name=dataset_name,
            split=split_name,  # type: ignore[arg-type]
            seed=seed,
            samples=sorted(buckets[split_name], key=lambda item: item.sample_id),  # type: ignore[index]
        )
        mpath.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        written[split_name] = mpath  # type: ignore[index]

    if update_preregistration and prereg_path is not None:
        cfg = load_preregistration(prereg_path)
        locked = dict(cfg.locked_splits)
        for split_name, mpath in written.items():
            try:
                rel_path = mpath.resolve().relative_to(Path(base_dir).resolve()).as_posix() if base_dir else str(mpath.resolve())
            except ValueError:
                rel_path = str(mpath.resolve())
            split_samples = buckets[split_name]
            locked[f"{dataset_name}_{split_name}"] = SplitHashEntry(
                manifest_path=rel_path,
                sha256=compute_file_sha256(mpath),
                sample_count=len(split_samples),
                group_count=len({s.source_episode_group for s in split_samples}),
            )
        save_preregistration(cfg.model_copy(update={"locked_splits": locked}), prereg_path)

    return written


def _load_samples_from_manifests(paths: list[Path]) -> list[VideoBenchmarkSample]:
    samples: list[VideoBenchmarkSample] = []
    for p in paths:
        if not p.is_file():
            continue
        raw: Any = json.loads(p.read_text(encoding="utf-8"))
        manifest = DatasetSplitManifest.model_validate(raw)
        samples.extend(manifest.samples)
    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Build deterministic group-stratified splits.")
    parser.add_argument("--input-manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--dataset-name", type=str, default="stage1_unified")
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/video_manifests"))
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREG_PATH)
    parser.add_argument("--dev-ratio", type=float, default=0.6)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--update-preregistration", action="store_true")
    args = parser.parse_args()

    samples = _load_samples_from_manifests(args.input_manifests)
    written = build_splits(
        samples,
        dataset_name=args.dataset_name,
        output_dir=args.output_dir,
        prereg_path=args.preregistration,
        dev_ratio=args.dev_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        update_preregistration=args.update_preregistration,
    )
    summary = {k: str(v) for k, v in written.items()}
    print(json.dumps({"dataset_name": args.dataset_name, "samples": len(samples), "manifests": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
