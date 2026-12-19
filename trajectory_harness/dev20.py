"""Frozen, non-overlapping Sol development sample. Selection never uses suffix pixels."""
import hashlib
import json
from pathlib import Path
import random
from collections import Counter

import numpy as np
from .media import timestamps

MANIFEST_DIR = Path(__file__).resolve().parent.parent / "benchmarks" / "video_manifests"
FILE = MANIFEST_DIR / "dev20.json"
SEED = 20261214
COUNTS = {"stanford_fetch":15,"stanford_franka":5}


def sample(pool, excluded):
    candidates = {x["id"]:x for x in pool if x["split"]=="train" and x["id"] not in excluded}
    rng = random.Random(SEED)
    names=[]
    for robot,count in COUNTS.items():
        names.extend(rng.sample(sorted(k for k in candidates if k.startswith(robot+"_traj")),count))
    rng.shuffle(names)
    return [candidates[k] for k in names]


def rows(data, manifest=FILE):
    config=json.loads(manifest.read_text(encoding="utf8"))
    picked=config["selected"]
    names=[r["id"] for r in picked]
    if (len(set(names))!=20 or set(names).intersection(config["excluded"])
            or Counter(n.split("_traj")[0] for n in names)!=COUNTS
            or len(set(r["sha256"] for r in picked))!=20):
        raise ValueError("Need 20 distinct, non-overlapping development clips")
    result=[]
    for row in picked:
        name=row["id"]
        folder=data/name
        meta=json.loads((folder/"split.json").read_text(encoding="utf8"))
        source=folder/"full.mp4"
        digest=hashlib.sha256(source.read_bytes()).hexdigest()
        cut=row["prefix_frames"]-1
        pts=timestamps(source)
        start,end=cut-5,cut+5
        if (row["split"]!="train" or meta["id"]!=name or meta["prefix_frames"]!=cut+1
                or digest!=row["sha256"] or start<0 or end>=len(pts)
                or not np.allclose(np.diff(pts[start:end+1]),.1)):
            raise ValueError(f"Changed source or invalid split for {name}")
        result.append(dict(id=name,source=name,sha256=digest,split="train",prefix_frames=6,
                           start=start,cut=cut,end=end,cut_time_s=float(pts[cut]),
                           ground_truth_first_t=.1,ground_truth_last_t=.5))
    return result

