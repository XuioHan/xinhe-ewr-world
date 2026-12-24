"""5-gate hard validator for Stage 1 dataset splits, isolation, and preregistration."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.dataset_schema import (
    ActionConditionSequence,
    DatasetSplitManifest,
    VideoBenchmarkSample,
    _is_hidden_gt_path,
    resolve_sample_path,
)
from benchmarks.preregistration import DEFAULT_PREREG_PATH, verify_preregistration
from scripts.data.video_slicer import count_video_frames


def validate_dataset_splits(
    manifest_paths: list[Path],
    *,
    prereg_path: Path = DEFAULT_PREREG_PATH,
    base_dir: Path | None = REPO_ROOT,
    check_video_frames: bool = True,
) -> dict[str, Any]:
    """Run all 5 hard anti-leakage & integrity checks on split manifests."""
    checks: dict[str, dict[str, Any]] = {
        "zero_group_leakage": {"passed": True, "errors": []},
        "prefix_frame_ceiling": {"passed": True, "errors": []},
        "hidden_gt_isolation": {"passed": True, "errors": []},
        "schema_action_camera_integrity": {"passed": True, "errors": []},
        "preregistration_hash_match": {"passed": True, "errors": []},
    }

    samples_by_split: dict[str, list[VideoBenchmarkSample]] = defaultdict(list)
    raw_samples_count = 0

    for mpath in manifest_paths:
        if not mpath.is_file():
            checks["schema_action_camera_integrity"]["errors"].append(
                f"manifest not found: {mpath}"
            )
            continue
        try:
            raw = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as exc:
            checks["schema_action_camera_integrity"]["errors"].append(
                f"invalid JSON in {mpath}: {exc}"
            )
            continue

        raw_list = raw.get("samples", []) if isinstance(raw, dict) else []
        for idx, item in enumerate(raw_list):
            raw_samples_count += 1
            # Gate 3 pre-check on raw dict before pydantic blocks it.
            if isinstance(item, dict):
                for fld in ("prefix_video_path", "action_condition_path"):
                    pval = item.get(fld)
                    if _is_hidden_gt_path(pval if isinstance(pval, str) else None):
                        checks["hidden_gt_isolation"]["errors"].append(
                            f"{mpath.name}[{idx}] ({item.get('sample_id')}): '{fld}' references hidden_gt: {pval}"
                        )
            try:
                sample = VideoBenchmarkSample.model_validate(item)
            except Exception as exc:
                checks["schema_action_camera_integrity"]["errors"].append(
                    f"{mpath.name}[{idx}]: schema validation failed: {exc}"
                )
                continue

            # Confirm split manifest consistency if manifest declares a concrete split.
            split_label = raw.get("split") if isinstance(raw, dict) else None
            if split_label in ("dev", "val", "test"):
                samples_by_split[split_label].append(sample)
            else:
                samples_by_split[sample.split].append(sample)

            # Gate 3: AgentInputBundle must contain zero hidden_gt fields or paths.
            try:
                bundle = sample.to_agent_input()
                bdump = bundle.model_dump(mode="json")
                if any("hidden_gt" in k for k in bdump.keys()):
                    checks["hidden_gt_isolation"]["errors"].append(
                        f"{sample.sample_id}: AgentInputBundle leaked hidden_gt key"
                    )
            except Exception as exc:
                checks["hidden_gt_isolation"]["errors"].append(
                    f"{sample.sample_id}: hidden_gt isolation failed: {exc}"
                )

            # Gate 4: Validate action_condition JSON if present.
            if sample.action_condition_path:
                apath = resolve_sample_path(sample.action_condition_path, base_dir)
                if apath is None or not apath.is_file():
                    checks["schema_action_camera_integrity"]["errors"].append(
                        f"{sample.sample_id}: action_condition_path missing: {sample.action_condition_path}"
                    )
                else:
                    try:
                        ActionConditionSequence.model_validate_json(
                            apath.read_text(encoding="utf-8")
                        )
                    except Exception as exc:
                        checks["schema_action_camera_integrity"]["errors"].append(
                            f"{sample.sample_id}: invalid action_condition JSON: {exc}"
                        )

            # Gate 2: Physical prefix.mp4 frame count <= prefix_frames.
            if check_video_frames:
                vpath = resolve_sample_path(sample.prefix_video_path, base_dir)
                if vpath is None or not vpath.is_file():
                    checks["prefix_frame_ceiling"]["errors"].append(
                        f"{sample.sample_id}: prefix video missing: {sample.prefix_video_path}"
                    )
                else:
                    try:
                        actual_frames = count_video_frames(vpath)
                        if actual_frames > sample.prefix_frames:
                            checks["prefix_frame_ceiling"]["errors"].append(
                                f"{sample.sample_id}: prefix video has {actual_frames} frames > "
                                f"allowed prefix_frames={sample.prefix_frames}"
                            )
                    except Exception as exc:
                        checks["prefix_frame_ceiling"]["errors"].append(
                            f"{sample.sample_id}: failed to count frames for {vpath}: {exc}"
                        )

    # Gate 1: Zero source_episode_group overlap across splits.
    group_splits: dict[str, set[str]] = defaultdict(set)
    for split_name, items in samples_by_split.items():
        for s in items:
            group_splits[s.source_episode_group].add(split_name)
    for gid, sp_set in sorted(group_splits.items()):
        if len(sp_set) > 1:
            checks["zero_group_leakage"]["errors"].append(
                f"source_episode_group '{gid}' leaked across splits: {sorted(sp_set)}"
            )

    # Gate 5: preregistration SHA-256 verification.
    ok_prereg, prereg_errors = verify_preregistration(prereg_path, base_dir=base_dir)
    if not ok_prereg:
        checks["preregistration_hash_match"]["errors"].extend(prereg_errors)

    for info in checks.values():
        info["passed"] = len(info["errors"]) == 0

    all_passed = all(info["passed"] for info in checks.values())
    return {
        "passed": all_passed,
        "total_samples": raw_samples_count,
        "manifests": [str(p) for p in manifest_paths],
        "checks": checks,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate Stage 1 dataset splits (5 hard gates).")
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREG_PATH)
    parser.add_argument("--skip-frame-count", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    report = validate_dataset_splits(
        args.manifests,
        prereg_path=args.preregistration,
        check_video_frames=not args.skip_frame_count,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text, encoding="utf-8")
    print(text)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
