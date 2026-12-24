"""On-demand Open X-Embodiment (OXE) tabletop subset adapter."""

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

SUPPORTED_OXE_SUBSETS = ("bridge", "fractal20220817_data", "kuka")


def _rel_or_abs(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _maybe_hint_download(subset: str, sample_mode: bool, limit: int) -> None:
    if not sample_mode:
        return
    print(
        f"[prepare_oxe] --download-sample for subset '{subset}' (limit={limit}): "
        "remote RLDS/TFRecord streaming is disabled in offline CPU mode. "
        "Pre-extract small episodes (MP4 + metadata.json + actions.json) into --source-dir."
    )


def prepare_oxe(
    *,
    source_dir: Path,
    subset: str = "bridge",
    output_root: Path = Path("data_prepared/stage1"),
    prereg_path: Path = DEFAULT_PREREG_PATH,
    manifest_out: Path | None = None,
    limit: int = 30,
    download_sample: bool = False,
    dry_run: bool = False,
) -> list[VideoBenchmarkSample]:
    _maybe_hint_download(subset, download_sample, limit)
    prereg = load_preregistration(prereg_path)

    subset_dir = source_dir / subset if (source_dir / subset).is_dir() else source_dir
    ep_dirs: list[Path] = []
    tfrecords: list[Path] = []
    if subset_dir.exists():
        tfrecords = sorted(subset_dir.rglob("*.tfrecord*"))
        for mp4 in sorted(subset_dir.rglob("*.mp4")):
            if mp4.name in ("prefix.mp4", "future_gt.mp4"):
                continue
            if mp4.parent not in ep_dirs:
                ep_dirs.append(mp4.parent)
    ep_dirs = ep_dirs[:limit]

    if tfrecords and not ep_dirs:
        print(
            f"[prepare_oxe] Found {len(tfrecords)} TFRecord/RLDS shard(s) under {subset_dir}, "
            "but heavy tensorflow/rlds dependencies are intentionally not installed in this CPU environment. "
            "Convert <=30 episodes to MP4 + JSON first or pass pre-extracted episode folders."
        )

    if dry_run:
        print(
            f"[prepare_oxe] DRY-RUN: subset={subset}, found {len(ep_dirs)} MP4 episode(s) "
            f"and {len(tfrecords)} TFRecord shard(s) under {subset_dir} (limit={limit})."
        )
        return []

    samples: list[VideoBenchmarkSample] = []
    for ep_dir in ep_dirs:
        meta = _load_json(ep_dir / "metadata.json") or {}
        mp4s = sorted(p for p in ep_dir.glob("*.mp4") if p.name not in ("prefix.mp4", "future_gt.mp4"))
        if not mp4s:
            continue
        src_video = mp4s[0]

        sample_id = str(meta.get("sample_id") or ep_dir.name)
        scene_id = str(meta.get("scene_id") or meta.get("episode_id") or sample_id)
        group_id = str(meta.get("source_episode_group") or f"oxe::{subset}::{scene_id}")
        robot_type = str(meta.get("robot_type") or ("widowx_250" if subset == "bridge" else subset))
        intent_text = str(meta.get("intent_text") or meta.get("language_instruction") or "")
        task_family = str(meta.get("task_family") or "pick_place")
        if task_family not in ("push", "pick_place", "drawer", "other"):
            task_family = "other"

        calib_raw = _load_json(ep_dir / "camera_calibration.json") or meta.get("camera_calibration")
        camera_calib = (
            CameraCalibration.model_validate(calib_raw)
            if isinstance(calib_raw, dict)
            else CameraCalibration(calibrated=False, camera_name=f"oxe_{subset}")
        )

        sliced = slice_video_prefix_and_gt(
            src_video,
            dataset="oxe",
            sample_id=sample_id,
            output_root=output_root,
            fps=prereg.fps,
            t0_frame=int(meta.get("t0_frame", prereg.t0_frame)),
            prefix_frames=prereg.prefix_frames,
            horizon_frames=prereg.horizon_frames,
        )

        action_out_path: Path | None = None
        raw_actions = _load_json(ep_dir / "actions.json")
        if raw_actions is not None:
            seq = ActionConditionSequence.model_validate(raw_actions)
            action_out_path = output_root / "inputs" / "oxe" / sample_id / "action_condition.json"
            action_out_path.parent.mkdir(parents=True, exist_ok=True)
            action_out_path.write_text(seq.model_dump_json(indent=2), encoding="utf-8")

        gt_states_out_path: Path | None = None
        raw_gt = _load_json(ep_dir / "gt_states.json")
        if raw_gt is not None:
            gt_obj = HiddenGTStates.model_validate(raw_gt)
            gt_states_out_path = output_root / "hidden_gt" / "oxe" / sample_id / "gt_states.json"
            gt_states_out_path.parent.mkdir(parents=True, exist_ok=True)
            gt_states_out_path.write_text(gt_obj.model_dump_json(indent=2), encoding="utf-8")

        samples.append(
            VideoBenchmarkSample(
                sample_id=sample_id,
                dataset_source="oxe",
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
        )

    if manifest_out is not None:
        manifest_out.parent.mkdir(parents=True, exist_ok=True)
        manifest = DatasetSplitManifest(
            dataset_name=f"oxe_{subset}",
            split="all",
            seed=42,
            samples=samples,
        )
        manifest_out.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare OXE tabletop subset with prefix isolation.")
    parser.add_argument("--source-dir", type=Path, default=Path("data_raw/oxe"))
    parser.add_argument("--subset", type=str, default="bridge", help=f"e.g. {', '.join(SUPPORTED_OXE_SUBSETS)}")
    parser.add_argument("--output-root", type=Path, default=Path("data_prepared/stage1"))
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREG_PATH)
    parser.add_argument("--manifest-out", type=Path, default=Path("data_prepared/stage1/oxe_all.json"))
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--download-sample", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    samples = prepare_oxe(
        source_dir=args.source_dir,
        subset=args.subset,
        output_root=args.output_root,
        prereg_path=args.preregistration,
        manifest_out=None if args.dry_run else args.manifest_out,
        limit=args.limit,
        download_sample=args.download_sample,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        print(f"[prepare_oxe] prepared {len(samples)} sample(s) -> {args.manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
