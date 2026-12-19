"""Fixed-camera sparse feature tracks. Coordinates use the resized image in pixels."""
from dataclasses import dataclass
from functools import lru_cache
import io
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

from .media import decode, timestamps


@dataclass
class Observation:
    frames: np.ndarray
    times: np.ndarray
    xy: np.ndarray        # [time, query, xy], NaN after a rejected match


def read_clip(path, width=192, height=None):
    ts = timestamps(path)
    # A bounded, deliberately small tracker for the downloaded RoboNet split clips.
    if len(ts) > 600:
        raise ValueError("Clip exceeds 600 frames. Supply a trimmed episode.")
    if height is None:
        first = decode(path, "select='eq(n,0)'", ["-frames:v", "1", "-c:v", "png", "-f", "image2pipe", "-"])
        with Image.open(io.BytesIO(first.stdout)) as img:
            height = 2 * round(width * img.height / img.width / 2)
    if not 16 <= height <= 768:
        raise ValueError("Unsupported tracker frame height.")
    raw = decode(path, f"scale={width}:{height}", ["-pix_fmt", "rgb24", "-f", "rawvideo", "-"]).stdout
    return np.frombuffer(raw, np.uint8).reshape(len(ts), height, width, 3), ts


def grayscale(frames):
    return frames.astype(np.float32) @ np.array([.299, .587, .114], dtype=np.float32)


def match(a, b, point, radius=10, half=4, min_score=.73, min_margin=0.):
    x, y = np.rint(point).astype(int)
    h, w = a.shape
    if not (half <= x < w-half and half <= y < h-half):
        return None
    pattern = a[y-half:y+half+1, x-half:x+half+1]
    template = pattern - pattern.mean()
    energy = (template**2).sum()
    if energy < pattern.size * 5**2:
        return None
    x0, x1 = max(half, x-radius), min(w-half-1, x+radius)
    y0, y1 = max(half, y-radius), min(h-half-1, y+radius)
    patches = sliding_window_view(b[y0-half:y1+half+1, x0-half:x1+half+1], pattern.shape)
    centered = patches - patches.mean(axis=(-1, -2), keepdims=True)
    norm = np.sqrt((centered**2).sum(axis=(-1, -2)) * energy)
    scores = (centered * template).sum(axis=(-1, -2)) / np.maximum(norm, 1e-6)
    j, i = np.unravel_index(np.argmax(scores), scores.shape)
    peak = scores[j, i]
    if peak < min_score:
        return None
    if min_margin:
        # Treat the same local peak as one candidate; compare to distinct locations.
        scores[max(0,j-2):j+3, max(0,i-2):i+3] = -np.inf
        if peak - scores.max() < min_margin:
            return None
    return np.array([x0+i, y0+j], dtype=float)


def track(gray, seeds, *, wide_search=False):
    result = np.full((len(gray), len(seeds), 2), np.nan)
    result[0] = seeds
    for t in range(1, len(gray)):
        for k in np.flatnonzero(np.isfinite(result[t-1, :, 0])):
            prev = result[t-1, k]
            searches = ((10, .73, 0.), (22, .85, .07)) if wide_search else ((10, .73, 0.),)
            for radius, threshold, margin in searches:
                args = dict(radius=radius, min_score=threshold, min_margin=margin)
                nxt = match(gray[t-1], gray[t], prev, **args)
                back = None if nxt is None else match(gray[t], gray[t-1], nxt, **args)
                if back is not None and np.linalg.norm(prev-back) <= 1.5:
                    result[t, k] = nxt
                    break
    return result


def observe(path: Path):
    return observe_frames(*read_clip(path))


def observe_frames(frames, ts):
    if len(ts) < 2:
        raise ValueError("Motion estimation requires at least two prefix frames.")
    gray = grayscale(frames)
    h, w = gray.shape[1:]
    # Rank textured sites by recent image change, then suppress neighboring sites.
    candidates = []
    delta = np.abs(gray[-1] - gray[-2])
    for y in range(6, h-6, 5):
        for x in range(6, w-6, 5):
            patch = gray[-1, y-4:y+5, x-4:x+5]
            texture = patch.std()
            if texture >= 8:
                change = delta[y-4:y+5, x-4:x+5].mean()
                candidates.append((float(change + .08*texture), x, y))
    seeds = []
    for _, x, y in sorted(candidates, reverse=True):
        if all(np.hypot(x-a, y-b) >= 16 for a, b in seeds):
            seeds.append((x, y))
            if len(seeds) == 6:
                break
    if not seeds:
        raise ValueError("No textured query points in last prefix frame.")
    xy = track(gray[::-1], seeds, wide_search=True)[::-1]
    return Observation(frames, ts-ts[-1], xy)


def velocities(obs, window):
    recent = obs.xy[-(window+1):]
    times = obs.times[-(window+1):]
    result = np.zeros_like(recent[-1])
    for k in range(recent.shape[1]):
        keep = np.isfinite(recent[:, k, 0])
        if keep.sum() >= 2:
            t = times[keep] - times[keep].mean()
            result[k] = (t @ recent[keep, k]) / np.dot(t, t)
    return result


@lru_cache(maxsize=1)
def _load_model(checkpoint, device):
    from cotracker.predictor import CoTrackerPredictor
    return CoTrackerPredictor(checkpoint=checkpoint, offline=True, v2=False, window_len=60).to(device).eval()


def cotracker_reference(frames, seeds, checkpoint):
    """Run the upstream, locally installed CoTracker3 offline predictor."""
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = _load_model(str(checkpoint), device)
    video = torch.from_numpy(frames.copy()).permute(0, 3, 1, 2)[None].to(device).float()
    queries = np.column_stack([np.zeros(len(seeds)), seeds])
    q = torch.as_tensor(queries, device=device, dtype=torch.float32)[None]
    with torch.inference_mode():
        positions, visible = model(video, queries=q)
    xy = positions[0].cpu().numpy().copy()
    xy[visible[0].cpu().numpy().reshape(xy.shape[:2]) <= .5] = np.nan
    return xy


