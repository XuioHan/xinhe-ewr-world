"""On-demand DROID tabletop subset adapter with physical prefix/hidden_gt isolation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.dataset_schema import (
    ActionConditionSequence,
    CameraCalibration,
    DatasetSplitManifest,
    HiddenGTStates,
    VideoBenchmarkSample,
)
from benchmarks.preregistration import DEFAULT_PREREG_PATH, load_preregistration
from scripts.data.video_slicer import slice_video_prefix_and_gt


def _infer_task_family(intent_text: str, explicit: str | None = None) -> str:
    if explicit in ("push", "pick_place", "drawer", "other"):
        return explicit
    low = intent_text.lower()
    if any(k in low for k in ("drawer", "抽屉", "pull open", "拉开")):
        return "drawer"
    if any(k in low for k in ("pick", "place", "grasp", "lift", "抓取", "拿起", "放")):
        return "pick_place"
    if any(k in low for k in ("push", "slide", "推")):
        return "push"
    return "other"


def _maybe_hint_download(sample_mode: bool, limit: int) -> None:
    if not sample_mode:
        return
    try:
        import huggingface_hub  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        print(
            "[prepare_droid] Optional package 'huggingface_hub' is not installed. "
            "To fetch a small DROID sample subset later, run: "
            "`uv pip install huggingface_hub` and pass `--source-dir <local_dir> --limit "
            f"{limit}`. No full TB download was attempted."
        )
        return
    print(
        "[prepare_droid] --download-sample detected; automatic remote download is disabled "
        "in offline mode to prevent unintended network/bandwidth usage. Place a sampled DROID "
        f"subset (<= {limit} episodes) under --source-dir and re-run."
    )


def _discover_episode_dirs(source_dir: Path, limit: int) -> list[Path]:
    if not source_dir.exists():
        return []
    candidates: list[Path] = []
    for p in sorted(source_dir.rglob("*.mp4")):
        if p.name in ("prefix.mp4", "future_gt.mp4"):
            continue
        ep_dir = p.parent
        if ep_dir not in candidates:
            candidates.append(ep_dir)
    return candidates[:limit]


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _rel_or_abs(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def prepare_droid(
    *,
    source_dir: Path,
    output_root: Path = Path("data_prepared/stage1"),
    prereg_path: Path = DEFAULT_PREREG_PATH,
    manifest_out: Path | None = None,
    limit: int = 30,
    download_sample: bool = False,
    dry_run: bool = False,
) -> list[VideoBenchmarkSample]:
    _maybe_hint_download(download_sample, limit)
    prereg = load_preregistration(prereg_path)
    ep_dirs = _discover_episode_dirs(source_dir, limit)
    if dry_run:
        print(
            f"[prepare_droid] DRY-RUN: found {len(ep_dirs)} episode(s) under {source_dir} "
            f"(limit={limit}, fps={prereg.fps}, prefix={prereg.prefix_frames}, horizon={prereg.horizon_frames})"
        )
        return []

    samples: list[VideoBenchmarkSample] = []
    for ep_dir in ep_dirs:
        meta = _load_json(ep_dir / "metadata.json") or _load_json(ep_dir / "episode_meta.json") or {}
        mp4s = sorted(p for p in ep_dir.glob("*.mp4") if p.name not in ("prefix.mp4", "future_gt.mp4"))
        if not mp4s:
            continue
        src_video = ep_dir / "exterior_1.mp4"
        if not src_video.is_file():
            src_video = mp4s[0]

        sample_id = str(meta.get("sample_id") or ep_dir.name)
        building = str(meta.get("building") or "default_building")
        scene_id = str(meta.get("scene_id") or "scene_0")
        raw_ep_id = str(meta.get("raw_episode_id") or sample_id)
        group_id = str(
            meta.get("source_episode_group") or f"droid::{building}::{scene_id}::{raw_ep_id}"
        )
        robot_type = str(meta.get("robot_type") or "franka_droid")
        intent_text = str(meta.get("intent_text") or meta.get("language_instruction") or "")
        task_family = _infer_task_family(intent_text, meta.get("task_family"))

        calib_raw = _load_json(ep_dir / "camera_calibration.json") or meta.get("camera_calibration")
        if isinstance(calib_raw, dict):
            camera_calib = CameraCalibration.model_validate(calib_raw)
        else:
            camera_calib = CameraCalibration(calibrated=False, camera_name="exterior_1")

        sliced = slice_video_prefix_and_gt(
            src_video,
            dataset="droid",
            sample_id=sample_id,
            output_root=output_root,
            fps=prereg.fps,
            t0_frame=int(meta.get("t0_frame", prereg.t0_frame)),
            prefix_frames=prereg.prefix_frames,
            horizon_frames=prereg.horizon_frames,
        )

        # Agent-visible action condition copy (never placed in hidden_gt).
        action_out_path: Path | None = None
        raw_actions = _load_json(ep_dir / "actions.json")
        if raw_actions is not None:
            seq = ActionConditionSequence.model_validate(raw_actions)
            action_out_path = output_root / "inputs" / "droid" / sample_id / "action_condition.json"
            action_out_path.parent.mkdir(parents=True, exist_ok=True)
            action_out_path.write_text(seq.model_dump_json(indent=2), encoding="utf-8")

        # Evaluator-only hidden GT states copy (strictly inside hidden_gt/).
        gt_states_out_path: Path | None = None
        raw_gt = _load_json(ep_dir / "gt_states.json")
        if raw_gt is not None:
            gt_obj = HiddenGTStates.model_validate(raw_gt)
            gt_states_out_path = output_root / "hidden_gt" / "droid" / sample_id / "gt_states.json"
            gt_states_out_path.parent.mkdir(parents=True, exist_ok=True)
            gt_states_out_path.write_text(gt_obj.model_dump_json(indent=2), encoding="utf-8")

        sample = VideoBenchmarkSample(
            sample_id=sample_id,
            dataset_source="droid",
            split="dev",
            source_episode_group=group_id,
            robot_type=robot_type,
            task_family=task_family,  # type: ignore[arg-type]
            prefix_video_path=_rel_or_abs(Path(sliced["prefix_video_path"]), REPO_ROOT),
            intent_text=intent_text,
            action_condition_path=(
                _rel_or_abs(action_out_path, REPO_ROOT) if action_out_path is not None else None
            ),
            camera_calibration=camera_calib,
            hidden_gt_video_path=(
                _rel_or_abs(Path(sliced["hidden_gt_video_path"]), REPO_ROOT)
                if sliced["hidden_gt_video_path"]
                else None
            ),
            hidden_gt_states_path=(
                _rel_or_abs(gt_states_out_path, REPO_ROOT) if gt_states_out_path is not None else None
            ),
            fps=prereg.fps,
            t0_frame=int(meta.get("t0_frame", prereg.t0_frame)),
            prefix_frames=prereg.prefix_frames,
            horizon_frames=prereg.horizon_frames,
        )
        samples.append(sample)

    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest = DatasetSplitManifest(
            dataset_name="droid",
            split="all",
            seed=42,
            samples=samples,
        )
        manifest_out.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare DROID tabletop subset with prefix isolation.")
    parser.add_argument("--source-dir", type=Path, default=Path("data_raw/droid"))
    parser.add_argument("--output-root", type=Path, default=Path("data_prepared/stage1"))
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREG_PATH)
    parser.add_argument("--manifest-out", type=Path, default=Path("data_prepared/stage1/droid_all.json"))
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--download-sample", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    samples = prepare_droid(
        source_dir=args.source_dir,
        output_root=args.output_root,
        prereg_path=args.preregistration,
        manifest_out=None if args.dry_run else args.manifest_out,
        limit=args.limit,
        download_sample=args.download_sample,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        print(f"[prepare_droid] prepared {len(samples)} sample(s) -> {args.manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
