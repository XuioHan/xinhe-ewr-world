"""Fixed, retrospective two-cut diagnostic. All frame indices are zero-based."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json

import numpy as np

from .media import decode, timestamps


CUTS = {
    "stanford_fetch_traj2935": (6, 8),
    "stanford_fetch_traj466": (5, 7),
    "stanford_franka_traj4800": (14, 17),
}


def cutpoint_rows(data):
    rows = []
    for source, cuts in CUTS.items():
        path = data / source / "full.mp4"
        pts = timestamps(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for label, cut in zip(("before", "after"), cuts):
            start, end = cut - 5, cut + 5
            if start < 0 or end >= len(pts) or not np.allclose(np.diff(pts[start:end+1]), .1):
                raise ValueError(f"Expected six observed and five future frames at 10 Hz: {source}")
            rows.append(dict(id=f"{source}_{label}", source=source, sha256=digest,
                             split="train", prefix_frames=6, start=start, cut=cut, end=end,
                             cut_time_s=float(pts[cut]), ground_truth_first_t=.1, ground_truth_last_t=.5))
    return rows


def prepare_clips(data, target, rows):
    target.mkdir(parents=True, exist_ok=True)
    for row in rows:
        dest = target / row["id"]
        if dest.exists():
            if json.loads((dest/"split.json").read_text(encoding="utf8")) != row:
                raise ValueError(f"Cutpoint split mismatch: {dest}")
            for filename, count in (("prefix.mp4",6),("ground_truth.mp4",5)):
                timestamps(dest/filename,count)
            continue
        source = data / row["source"] / "full.mp4"
        with TemporaryDirectory(dir=target) as tmp:
            stage = Path(tmp)/"split"
            stage.mkdir()
            for filename, start, stop in (("prefix.mp4",row["start"],row["cut"]+1),
                                           ("ground_truth.mp4",row["cut"]+1,row["end"]+1)):
                decode(source, f"trim=start_frame={start}:end_frame={stop},setpts=PTS-STARTPTS",
                       ["-c:v","libx264","-crf","0",str(stage/filename)])
                if not np.allclose(timestamps(stage/filename), np.arange(stop-start)*.1):
                    raise ValueError(f"Timing mismatch for {dest.name}/{filename}")
            (stage/"split.json").write_text(json.dumps(row, indent=2), encoding="utf8")
            stage.rename(dest)
