"""Post-hoc comparison. This module does not call the prediction model."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image, ImageDraw

from .media import decode, mp4_writer, timestamps


def extract(path, folder, start, stop, width, height):
    folder.mkdir()
    filters = (f"trim=start_frame={start}:end_frame={stop},"
               f"scale={width}:{height}:force_original_aspect_ratio=decrease,"
               f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2")
    decode(path, filters, ["-q:v", "2", str(folder / "%06d.jpg")])
    files = sorted(folder.glob("*.jpg"))
    if len(files) != stop-start:
        raise ValueError("Frame count mismatch in comparison.")
    return files


def compare(run, reference, full_video, gt_speed=None, first_t=None, destination=None):
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    source = report["source"]
    times = timestamps(reference)
    if full_video:
        if "prefix_frames" not in source:
            raise ValueError("Full video comparison requires a prefix-based prediction.")
        start = source["prefix_frames"]
        if start >= len(times) or abs(times[start-1]-source["last_pts_seconds"]) > 0.001:
            raise ValueError("Full video must include the same prefix and additional frames.")
        gt = (times[start:] - times[start-1]) * source["input_speed"]
    else:
        start = 0
        speed = gt_speed if gt_speed is not None else source.get("input_speed", 1)
        if not 0.01 <= speed <= 8:
            raise ValueError("Invalid ground truth playback speed.")
        if first_t is None:
            if len(times) < 2:
                raise ValueError("Specify --first-t for a single-frame continuation.")
            first_t = (times[1]-times[0]) * speed
        if not 0 <= first_t <= report["horizon"]:
            raise ValueError("First ground truth frame must be within the prediction.")
        gt = times * speed + first_t

    future = np.linspace(0, report["horizon"], report["frames"]+1)[1:]
    indices = np.flatnonzero((future >= gt[0]-1e-6) & (future <= gt[-1]+1e-6))
    if not len(indices):
        raise ValueError("No overlapping frame times. Check cut, horizon and speeds.")
    # Nearest frame boundaries in physical time, also valid for variable-rate sources.
    match = np.searchsorted((gt[1:]+gt[:-1])/2, future[indices])
    width, height = report["width"], report["height"]
    out = (destination or run) / "comparison.mp4"
    if out.exists():
        raise ValueError(f"Output already exists: {out}")
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        folder = Path(tmp)
        left = extract(run / "prediction.mp4", folder / "pred", indices[0], indices[-1]+1, width, height)
        right = extract(reference, folder / "gt", start+match[0], start+match[-1]+1, width, height)
        target = folder / out.name
        label = "MOCK" if report["adapter"] == "mock" else "PREDICTION"
        with mp4_writer(target, width*2, height+28, report["fps"]) as stream:
            for filename, index, ref in zip(left, indices, match):
                canvas = Image.new("RGB", (2*width, height+28), "#182333")
                with Image.open(filename) as img, Image.open(right[ref-match[0]]) as truth:
                    canvas.paste(img, (0, 28))
                    canvas.paste(truth, (width, 28))
                draw = ImageDraw.Draw(canvas)
                draw.text((8, 7), f"{label}   {future[index]:.3f}s")
                draw.text((width+8, 7), f"GROUND TRUTH   {gt[ref]:.3f}s")
                stream.write(canvas.tobytes())
        if len(timestamps(target)) != len(indices):
            raise RuntimeError("Incomplete comparison video.")
        target.rename(out)
    print(f"Compared {len(indices)}/{len(future)} frames within GT time range -> {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    files = parser.add_mutually_exclusive_group(required=True)
    files.add_argument("--video", type=Path, help="Original video, including the prefix")
    files.add_argument("--gt", type=Path, help="Held-out suffix only")
    parser.add_argument("--gt-speed", type=float, help="Suffix playback multiplier")
    parser.add_argument("--first-t", type=float, help="Physical time of the first suffix frame")
    args = parser.parse_args()
    if args.video and (args.gt_speed is not None or args.first_t is not None):
        parser.error("--gt-speed and --first-t only apply to --gt.")
    compare(args.run, args.video or args.gt, bool(args.video), args.gt_speed, args.first_t)
