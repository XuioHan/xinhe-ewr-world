"""On-demand RoboNet adapter with lazy h5py import and offline MP4 fallback."""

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


def _lazy_import_h5py() -> Any | None:
    try:
        import h5py  # type: ignore[import-not-found]

        return h5py
    except ImportError:
        return None


def _rel_or_abs(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _maybe_hint_download(sample_mode: bool, limit: int) -> None:
    if not sample_mode:
        return
    try:
        import huggingface_hub  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        print(
            "[prepare_robonet] Optional package 'huggingface_hub' is not installed. "
            "No remote download performed; provide pre-extracted episodes under --source-dir "
            f"(limit={limit})."
        )
        return
    print(
        "[prepare_robonet] --download-sample is a no-op in offline mode; "
        f"place sampled RoboNet HDF5/MP4 files (<= {limit}) under --source-dir."
    )


def _inspect_hdf5_files(source_dir: Path, limit: int) -> list[dict[str, Any]]:
    h5_files = sorted(list(source_dir.rglob("*.hdf5")) + list(source_dir.rglob("*.h5")))[:limit]
    if not h5_files:
        return []
    h5py = _lazy_import_h5py()
    if h5py is None:
        print(
            f"[prepare_robonet] Found {len(h5_files)} HDF5 file(s), but optional package "
            "'h5py' is not installed. Install with `uv pip install h5py` to parse raw RoboNet HDF5, "
            "or provide pre-extracted MP4 + JSON episodes for offline processing."
        )
        return []

    records: list[dict[str, Any]] = []
    for fpath in h5_files:
        with h5py.File(fpath, "r") as hf:
            robot_type = str(hf.attrs.get("robot", "unknown_robot"))
            actions = hf["actions"][:].tolist() if "actions" in hf else []
            records.append(
                {
                    "sample_id": fpath.stem,
                    "path": str(fpath),
                    "robot_type": robot_type,
                    "num_actions": len(actions),
                }
            )
    return records


def prepare_robonet(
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

    ep_dirs: list[Path] = []
    if source_dir.exists():
        for mp4 in sorted(source_dir.rglob("*.mp4")):
            if mp4.name in ("prefix.mp4", "future_gt.mp4"):
                continue
            if mp4.parent not in ep_dirs:
                ep_dirs.append(mp4.parent)
    ep_dirs = ep_dirs[:limit]

    if dry_run:
        h5_info = _inspect_hdf5_files(source_dir, limit) if source_dir.exists() else []
        print(
            f"[prepare_robonet] DRY-RUN: found {len(ep_dirs)} MP4 episode dir(s) and "
            f"{len(h5_info)} parsed HDF5 record(s) under {source_dir} (limit={limit})."
        )
        return []

    # Trigger friendly h5py warning if only HDF5 files are present.
    if not ep_dirs and source_dir.exists():
        _inspect_hdf5_files(source_dir, limit)

    samples: list[VideoBenchmarkSample] = []
    for ep_dir in ep_dirs:
        meta = _load_json(ep_dir / "metadata.json") or _load_json(ep_dir / "split.json") or {}
        mp4s = sorted(p for p in ep_dir.glob("*.mp4") if p.name not in ("prefix.mp4", "future_gt.mp4"))
        if not mp4s:
            continue
        src_video = ep_dir / "full.mp4" if (ep_dir / "full.mp4").is_file() else mp4s[0]

        sample_id = str(meta.get("sample_id") or meta.get("id") or ep_dir.name)
        robot_type = str(meta.get("robot_type") or sample_id.split("_traj")[0] or "unknown_robot")
        batch = str(meta.get("batch") or meta.get("collection_batch") or "batch_0")
        table_id = str(meta.get("table_id") or "table_0")
        group_id = str(
            meta.get("source_episode_group") or f"robonet::{batch}::{table_id}::{robot_type}"
        )
        intent_text = str(meta.get("intent_text") or meta.get("instruction") or "")
        task_family = str(meta.get("task_family") or "push")
        if task_family not in ("push", "pick_place", "drawer", "other"):
            task_family = "push"

        calib_raw = _load_json(ep_dir / "camera_calibration.json") or meta.get("camera_calibration")
        camera_calib = (
            CameraCalibration.model_validate(calib_raw)
            if isinstance(calib_raw, dict)
            else CameraCalibration(calibrated=False, camera_name="robonet_cam")
        )

        sliced = slice_video_prefix_and_gt(
            src_video,
            dataset="robonet",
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
            action_out_path = output_root / "inputs" / "robonet" / sample_id / "action_condition.json"
            action_out_path.parent.mkdir(parents=True, exist_ok=True)
            action_out_path.write_text(seq.model_dump_json(indent=2), encoding="utf-8")

        gt_states_out_path: Path | None = None
        raw_gt = _load_json(ep_dir / "gt_states.json")
        if raw_gt is not None:
            gt_obj = HiddenGTStates.model_validate(raw_gt)
            gt_states_out_path = output_root / "hidden_gt" / "robonet" / sample_id / "gt_states.json"
            gt_states_out_path.parent.mkdir(parents=True, exist_ok=True)
            gt_states_out_path.write_text(gt_obj.model_dump_json(indent=2), encoding="utf-8")

        samples.append(
            VideoBenchmarkSample(
                sample_id=sample_id,
                dataset_source="robonet",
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
            dataset_name="robonet",
            split="all",
            seed=42,
            samples=samples,
        )
        manifest_out.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")

    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare RoboNet subset with lazy h5py & prefix isolation.")
    parser.add_argument("--source-dir", type=Path, default=Path("data_raw/robonet"))
    parser.add_argument("--output-root", type=Path, default=Path("data_prepared/stage1"))
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREG_PATH)
    parser.add_argument("--manifest-out", type=Path, default=Path("data_prepared/stage1/robonet_all.json"))
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--download-sample", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    samples = prepare_robonet(
        source_dir=args.source_dir,
        output_root=args.output_root,
        prereg_path=args.preregistration,
        manifest_out=None if args.dry_run else args.manifest_out,
        limit=args.limit,
        download_sample=args.download_sample,
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        print(f"[prepare_robonet] prepared {len(samples)} sample(s) -> {args.manifest_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
