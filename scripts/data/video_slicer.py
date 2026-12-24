"""Physical video resampling and strict prefix/hidden_gt slicing tool."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from imageio_ffmpeg import get_ffmpeg_exe

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def count_video_frames(video_path: Path | str) -> int:
    """Count exact decoded video frames via FFmpeg showinfo."""
    p = Path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f"Video file not found: {p}")
    cmd = [
        get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        "-xerror",
        "-i",
        str(p.resolve()),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "showinfo",
        "-fps_mode",
        "passthrough",
        "-f",
        "null",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=120)
    if proc.returncode != 0:
        err = proc.stderr.decode(errors="replace")[-600:]
        raise RuntimeError(f"FFmpeg frame count failed for {p}: {err}")
    matches = re.findall(rb"\bn:\s*\d+\s+pts:\s*-?\d+", proc.stderr)
    return len(matches)


def _encode_slice(
    source_video: Path,
    output_path: Path,
    *,
    fps: float,
    start_frame: int,
    num_frames: int,
    overwrite: bool = True,
) -> None:
    if num_frames <= 0:
        raise ValueError(f"num_frames must be > 0, got {num_frames}")
    if start_frame < 0:
        raise ValueError(f"start_frame must be >= 0, got {start_frame}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Slice already exists: {output_path}")

    end_frame = start_frame + num_frames
    vf = (
        f"fps={fps:.6f},"
        f"trim=start_frame={start_frame}:end_frame={end_frame},"
        "setpts=PTS-STARTPTS,"
        "scale=trunc(iw/2)*2:trunc(ih/2)*2"
    )
    cmd = [
        get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-xerror",
        "-y" if overwrite else "-n",
        "-i",
        str(source_video.resolve()),
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        vf,
        "-frames:v",
        str(num_frames),
        "-r",
        f"{fps:.6f}",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path.resolve()),
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=120)
    if proc.returncode != 0:
        err = proc.stderr.decode(errors="replace")[-600:]
        raise RuntimeError(f"FFmpeg slice failed ({source_video} -> {output_path}): {err}")


def slice_video_prefix_and_gt(
    source_video: Path | str,
    *,
    dataset: str,
    sample_id: str,
    output_root: Path | str = Path("data_prepared/stage1"),
    fps: float = 10.0,
    t0_frame: int = 0,
    prefix_frames: int = 6,
    horizon_frames: int = 10,
    overwrite: bool = True,
) -> dict[str, Any]:
    """Resample video to fps and physically isolate prefix.mp4 vs future_gt.mp4."""
    src = Path(source_video)
    if not src.is_file():
        raise FileNotFoundError(f"Source video not found: {src}")

    root = Path(output_root)
    prefix_path = root / "inputs" / dataset / sample_id / "prefix.mp4"
    gt_path = root / "hidden_gt" / dataset / sample_id / "future_gt.mp4"

    _encode_slice(
        src,
        prefix_path,
        fps=fps,
        start_frame=t0_frame,
        num_frames=prefix_frames,
        overwrite=overwrite,
    )
    actual_prefix_frames = count_video_frames(prefix_path)
    if actual_prefix_frames != prefix_frames:
        prefix_path.unlink(missing_ok=True)
        raise ValueError(
            f"Prefix frame truncation assertion failed for {sample_id}: "
            f"actual_prefix_frames={actual_prefix_frames} != expected={prefix_frames}"
        )

    gt_start = t0_frame + prefix_frames
    actual_gt_frames = 0
    gt_path_str: str | None = None
    if horizon_frames > 0:
        _encode_slice(
            src,
            gt_path,
            fps=fps,
            start_frame=gt_start,
            num_frames=horizon_frames,
            overwrite=overwrite,
        )
        actual_gt_frames = count_video_frames(gt_path)
        if actual_gt_frames <= 0:
            gt_path.unlink(missing_ok=True)
            raise ValueError(f"Hidden GT video has 0 frames for {sample_id} starting at {gt_start}")
        gt_path_str = str(gt_path)

    return {
        "sample_id": sample_id,
        "dataset": dataset,
        "prefix_video_path": str(prefix_path),
        "hidden_gt_video_path": gt_path_str,
        "actual_prefix_frames": actual_prefix_frames,
        "actual_gt_frames": actual_gt_frames,
        "fps": fps,
        "t0_frame": t0_frame,
        "prefix_frames": prefix_frames,
        "horizon_frames": horizon_frames,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Physically slice a video into isolated prefix.mp4 and future_gt.mp4."
    )
    parser.add_argument("--source-video", required=True, type=Path)
    parser.add_argument("--dataset", required=True, type=str)
    parser.add_argument("--sample-id", required=True, type=str)
    parser.add_argument("--output-root", type=Path, default=Path("data_prepared/stage1"))
    parser.add_argument("--fps", type=float, default=10.0)
    parser.add_argument("--t0-frame", type=int, default=0)
    parser.add_argument("--prefix-frames", type=int, default=6)
    parser.add_argument("--horizon-frames", type=int, default=10)
    parser.add_argument("--no-overwrite", action="store_true")
    args = parser.parse_args()

    result = slice_video_prefix_and_gt(
        args.source_video,
        dataset=args.dataset,
        sample_id=args.sample_id,
        output_root=args.output_root,
        fps=args.fps,
        t0_frame=args.t0_frame,
        prefix_frames=args.prefix_frames,
        horizon_frames=args.horizon_frames,
        overwrite=not args.no_overwrite,
    )
    import json

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
