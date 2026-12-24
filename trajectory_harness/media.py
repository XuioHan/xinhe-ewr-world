"""Local FFmpeg decoding with an explicit prefix boundary and source timestamps."""
import base64
import io
import re
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe
import numpy as np
from PIL import Image


def decode(path: Path, filters: str, output: list[str], level="error"):
    if not path.is_file():
        raise ValueError(f"Video not found: {path}")
    proc = subprocess.run(
        [get_ffmpeg_exe(), "-nostdin", "-hide_banner", "-loglevel", level, "-xerror",
         "-protocol_whitelist", "file,pipe", "-i", str(path.resolve()), "-map", "0:v:0",
         "-an", "-vf", filters, "-fps_mode", "passthrough", *output],
        capture_output=True, timeout=120,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace")[-600:])
    return proc


def timestamps(path: Path, count: int | None = None) -> np.ndarray:
    limit = count if count is not None else 18001
    # Limit output too, so FFmpeg stops decoding after reaching the prefix boundary.
    proc = decode(path, f"trim=end_frame={limit},settb=AVTB,showinfo",
                  ["-frames:v", str(limit), "-f", "null", "-"], "info")
    ticks = re.findall(rb"\bn:\s*\d+\s+pts:\s*(-?\d+)\s+pts_time:", proc.stderr)
    times = np.array(ticks, dtype=np.int64)
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError("Video must have increasing presentation timestamps.")
    if len(times) > 18000 or (count is not None and len(times) != count):
        raise ValueError("Check video length and --prefix-frames (max 18000 frames).")
    return (times - times[0]) / 1_000_000


def prefix_content(
    path: Path,
    count: int | None,
    samples: int,
    speed: float,
    *,
    max_edge: int = 640,
):
    times = timestamps(path, count)
    indices = np.unique(np.linspace(0, len(times)-1, min(samples, len(times))).round().astype(int))
    selection = "+".join(f"eq(n,{i})" for i in indices)
    edge = max(64, int(max_edge))
    filters = (f"trim=end_frame={len(times)},select='{selection}',"
               f"scale=w='min({edge},iw)':h='min({edge},ih)':force_original_aspect_ratio=decrease")
    blocks, records = [], []
    with tempfile.TemporaryDirectory() as folder:
        decode(path, filters, ["-frames:v", str(len(indices)), "-q:v", "3",
                               str(Path(folder) / "%03d.jpg")])
        images = sorted(Path(folder).glob("*.jpg"))
        if len(images) != len(indices):
            raise ValueError("Decoded prefix frame count mismatch.")
        for index, image in zip(indices, images):
            relative = float((times[index] - times[-1]) * speed)
            records.append({"frame": int(index), "t": relative})
            jpeg = image.read_bytes()
            url = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")
            blocks.extend([{"type": "text", "text": f"t={relative:.8f} physical seconds"},
                           {"type": "image_url", "image_url": {"url": url}}])
    with Image.open(io.BytesIO(jpeg)) as img:
        width, height = img.size
    return blocks, records, float(times[-1]), width / height, jpeg


@contextmanager
def mp4_writer(path: Path, width: int, height: int, fps: float):
    command = [get_ffmpeg_exe(), "-nostdin", "-v", "error", "-n", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", f"{fps:.10f}",
               "-i", "pipe:0", "-an", "-c:v", "libx264", "-crf", "18",
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors) as proc:
            try:
                yield proc.stdin
            finally:
                try:
                    proc.stdin.close()
                except BrokenPipeError:
                    pass
                if proc.wait() != 0:
                    errors.seek(0)
                    raise RuntimeError(errors.read().decode(errors="replace")[-600:])
