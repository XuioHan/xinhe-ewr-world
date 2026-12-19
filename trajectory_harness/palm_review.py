"""Evaluation only. Frozen estimates of the image-space palm, independent of predictions."""
from pathlib import Path
import numpy as np
from .experiment import load
from .landmarks import measure
from .forecast import save_json


LABELS = Path(__file__).resolve().parent.parent / "benchmarks" / "video_manifests" / "dev20_palm.json"


def palm_review(folder,row,auto,labels=LABELS):
    if not labels.is_file():
        return None
    entry=load(labels)["episodes"].get(row["id"])
    if not entry:
        return None
    if row["sha256"]!=entry["sha256"] or row["cut"]!=entry["cut"]:
        raise ValueError("Manual labels do not match the source or cut")
    times=np.asarray(auto["times_s"])
    if len(times)!=6 or not np.allclose(times,np.arange(6)*.1):
        raise ValueError("Manual evaluation requires 10Hz and five future frames")
    w,h=entry["size"]
    def array(items):
        return np.array([v if v is not None else [np.nan,np.nan] for v in items],float)
    ref=array(entry["palm"])
    if ref.shape!=(6,2) or not np.isfinite(ref[0]).all():
        raise ValueError("Bad manual reference")
    landmark=auto["reference"][auto["palm"]]
    scores={}
    for name,track in landmark["predicted"].items():
        scores[name]=measure(array(track),ref,times,w,h)
    scores["stationary"]=measure(np.tile(ref[0],(len(ref),1)),ref,times,w,h)
    scores["tracker"]=measure(array(landmark["reference"]),ref,times,w,h)
    result=dict(source="manual_estimate_nonblind",palm=entry["palm"],times_s=times.tolist(),runs=scores)
    save_json(folder/"palm_review.json",result)
    return result

