"""Isolated video ingress and post-forecast scoring."""
import json

import numpy as np
from .evaluation import metrics, reference, track_video
from .schema import Trajectory
from .forecast import project_tracks, save_json
from .tracking import observe



def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def inputs(root, row):
    folder = root/row["id"]
    info = load(folder/"split.json")
    if info["id"] != row["id"] or info["prefix_frames"] != row["prefix_frames"]:
        raise ValueError(f"Manifest and split disagree: {folder}")
    obs = observe(folder/"prefix.mp4")
    if len(obs.times) != info["prefix_frames"]:
        raise ValueError(f"Prefix frame count mismatch: {folder}")
    # The requested output length and first suffix offset are timing metadata.
    return obs, float(info["ground_truth_last_t"]), float(info["ground_truth_first_t"]), folder/"ground_truth.mp4"


def score_run(run, query_body_map, obs, ts, truth, frames, destination):
    h, w = obs.frames.shape[1:3]
    scene = Trajectory.model_validate(load(run/"ewr.json"))
    xy = project_tracks(scene,query_body_map,obs.xy[-1], ts, w, h)
    with np.load(run/"palm_trace.npz") as trace:
        playback = trace["times"]
    projected = project_tracks(scene,query_body_map,obs.xy[-1],playback,w,h)
    np.savez_compressed(destination/"queries.npz",times=playback,predicted_xy=projected,
                        prefix_t=obs.times,prefix_xy=obs.xy)
    score = metrics(xy,truth,obs.xy[-1],w,h)
    score["status"] = "ok" if score["visible"] else "no_visible_reference"
    stationary = np.broadcast_to(obs.xy[-1],truth.shape)
    score["stationary_ade_256px"] = metrics(stationary,truth,obs.xy[-1],w,h)["ade_256px"]
    save_json(destination/"scores.json",score)
    track_video(destination,frames,ts,truth,xy,load(run/"report.json")["speed"])
    return score
