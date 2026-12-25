"""Summarize Stage 1 split manifests and Stage 2 task contracts into docs/reports/DATASET_REPORT.md."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.dataset_schema import (
    ActionConditionSequence,
    DatasetSplitManifest,
    Stage2TaskContract,
    resolve_sample_path,
)


def summarize_datasets(
    manifest_paths: list[Path],
    *,
    stage2_dir: Path = Path("benchmarks/stage2_tasks"),
    report_out: Path = Path("docs/reports/DATASET_REPORT.md"),
    base_dir: Path | None = REPO_ROOT,
) -> str:
    split_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    robot_counts: Counter[str] = Counter()
    family_counts: Counter[str] = Counter()
    groups_all: set[str] = set()
    calibrated_count = 0
    action_dims: Counter[int] = Counter()
    durations_s: list[float] = []
    total_samples = 0

    for mpath in manifest_paths:
        if not mpath.is_file():
            continue
        manifest = DatasetSplitManifest.model_validate_json(mpath.read_text(encoding="utf-8"))
        for s in manifest.samples:
            total_samples += 1
            split_counts[s.split] += 1
            source_counts[s.dataset_source] += 1
            robot_counts[s.robot_type] += 1
            family_counts[s.task_family] += 1
            groups_all.add(s.source_episode_group)
            if s.camera_calibration.calibrated:
                calibrated_count += 1
            durations_s.append((s.prefix_frames + s.horizon_frames) / s.fps)
            if s.action_condition_path:
                apath = resolve_sample_path(s.action_condition_path, base_dir)
                if apath and apath.is_file():
                    seq = ActionConditionSequence.model_validate_json(
                        apath.read_text(encoding="utf-8")
                    )
                    action_dims[seq.action_dim] += 1

    stage2_contracts: list[Stage2TaskContract] = []
    if stage2_dir.is_dir():
        for ypath in sorted(stage2_dir.glob("*.yaml")):
            raw = yaml.safe_load(ypath.read_text(encoding="utf-8"))
            stage2_contracts.append(Stage2TaskContract.model_validate(raw))

    calib_rate = (calibrated_count / total_samples) if total_samples else 0.0
    mean_dur = (sum(durations_s) / len(durations_s)) if durations_s else 0.0

    lines = [
        "# Dataset Summary Report (Auto-Generated)",
        "",
        "## Stage 1 Video Prefix & Ground-Truth Isolation Summary",
        "",
        f"- **Total samples**: `{total_samples}`",
        f"- **Unique `source_episode_group`s**: `{len(groups_all)}`",
        f"- **Camera calibration coverage**: `{calibrated_count}/{total_samples}` (`{calib_rate:.1%}`)",
        f"- **Mean clip duration (prefix + horizon)**: `{mean_dur:.2f}s`",
        f"- **Action dimensions**: `{dict(sorted(action_dims.items())) or 'none'}`",
        "",
        "### Distribution by Split",
        "",
        "| Split | Count |",
        "| --- | ---: |",
    ]
    for k in ("dev", "val", "test"):
        lines.append(f"| `{k}` | {split_counts.get(k, 0)} |")

    lines.extend(["", "### Distribution by Dataset Source", "", "| Source | Count |", "| --- | ---: |"])
    for k, v in sorted(source_counts.items()):
        lines.append(f"| `{k}` | {v} |")

    lines.extend(["", "### Distribution by Robot Type", "", "| Robot | Count |", "| --- | ---: |"])
    for k, v in sorted(robot_counts.items()):
        lines.append(f"| `{k}` | {v} |")

    lines.extend(["", "### Distribution by Task Family", "", "| Task Family | Count |", "| --- | ---: |"])
    for k, v in sorted(family_counts.items()):
        lines.append(f"| `{k}` | {v} |")

    lines.extend(
        [
            "",
            "## Stage 2 Task Contracts (`benchmarks/stage2_tasks/`)",
            "",
            "| Task | Benchmark | Mapped EWR Template | Robot | Action Dim | Demo Budget | Obs Whitelist |",
            "| --- | --- | --- | --- | ---: | ---: | --- |",
        ]
    )
    for c in stage2_contracts:
        lines.append(
            f"| `{c.task_name}` | `{c.source_benchmark}` | `{c.mapped_ewr_template}` | "
            f"`{c.robot_type}` | {c.action_dim} | {c.demo_budget} | `{', '.join(c.obs_whitelist)}` |"
        )

    md = "\n".join(lines) + "\n"
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(md, encoding="utf-8")
    return md


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize Stage 1 & Stage 2 datasets to Markdown.")
    parser.add_argument("--manifests", nargs="*", type=Path, default=None)
    parser.add_argument("--stage2-dir", type=Path, default=Path("benchmarks/stage2_tasks"))
    parser.add_argument("--report-out", type=Path, default=Path("docs/reports/DATASET_REPORT.md"))
    args = parser.parse_args()

    manifests = args.manifests
    if not manifests:
        mdir = Path("benchmarks/video_manifests")
        manifests = sorted(mdir.glob("offline_stage1_*.json"))

    summarize_datasets(manifests, stage2_dir=args.stage2_dir, report_out=args.report_out)
    print(f"[summarize_datasets] wrote report -> {args.report_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
