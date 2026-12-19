"""The predictor receives only an Observation, a requested horizon and a frozen policy."""
import base64
from dataclasses import dataclass
import io
import json

import mujoco
import numpy as np
from PIL import Image, ImageDraw


from .replay import positions, quaternion


from .tracking import velocities



@dataclass(frozen=True)
class Policy:
    window: int = 2
    gain: float = 0.0
    samples: int = 8
    sampling: str = "uniform"

    def __post_init__(self):
        if type(self.window) is not int or not 1 <= self.window <= 10 or not 0 <= self.gain <= 2:
            raise ValueError("Expected window 1..10 and gain 0..2.")
        if type(self.samples) is not int or not 2 <= self.samples <= 12 or self.sampling not in ("uniform","recent"):
            raise ValueError("Expected 2..12 sampled frames and uniform/recent sampling.")


def messages(obs, horizon, policy, guide, *, motion_only=False, anchor=None):
    h, w = obs.frames.shape[1:3]
    last = obs.xy[-1]
    content = [{"type": "text", "text": f"Time span requested {horizon:.8g} s. Image {w}x{h}."}]
    grid = np.linspace(0,1,min(policy.samples,len(obs.times)))
    if policy.sampling == "recent":
        grid = 1-(1-grid)**2
    for i in np.unique((grid*(len(obs.times)-1)).round().astype(int)):
        img = Image.fromarray(obs.frames[i])
        draw = ImageDraw.Draw(img)
        if anchor is not None and i==len(obs.times)-3:
            x,y=anchor
            draw.ellipse((x-5,y-5,x+5,y+5),outline="cyan",width=2)
        for k, (x, y) in enumerate([] if motion_only else obs.xy[i], 1):
            if np.isfinite([x, y]).all():
                draw.ellipse((x-2,y-2,x+2,y+2), outline="yellow")
                draw.text((min(w-9,x+2), max(0,y-11)), str(k), fill="white", stroke_width=1, stroke_fill="black")
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=93)
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        content.extend([{"type":"text", "text":f"t={obs.times[i]:.4f} s"},
                        {"type":"image_url", "image_url":{"url":url}}])
    if motion_only:
        return [{"role":"system","content":guide},{"role":"user","content":content}]
    cues = {"query_xy": last.tolist()}
    if policy.gain:
        recent = obs.xy[-(policy.window+1):]
        support = np.isfinite(recent).all(axis=2).sum(axis=0)
        measured = velocities(obs, policy.window)
        cues["observations_per_query"] = support.tolist()
        cues["measured_velocity_px_per_s"] = [
            v.round(2).tolist() if n >= 2 else None for v,n in zip(measured,support)]
        cues["velocity_prior_gain"] = policy.gain
        cues["prior_velocity_px_per_s"] = [
            (v * policy.gain).round(2).tolist() if n >= 2 else None for v,n in zip(measured,support)]
        cues["observed_positions_oldest_first"] = [
            [p.tolist() if np.isfinite(p).all() else None for p in row] for row in recent]
        cues["observed_times_s"] = obs.times[-len(recent):].round(4).tolist()
    content.append({"type":"text", "text":json.dumps(cues)})
    return [{"role":"system","content":guide},{"role":"user","content":content}]


def project_tracks(scene, query_body_map, anchors, times, width, height):
    """Lift each observed pixel to its assigned body's initial depth, then carry it rigidly."""
    cam = scene.camera
    az, el = np.deg2rad([cam.azimuth, cam.elevation])
    look = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    right = np.array([np.sin(az), -np.cos(az), 0])
    up = np.cross(right, look)
    eye = np.array(cam.target) - cam.distance*look
    basis = np.column_stack([right, -up, look])
    focal = height / (2*np.tan(np.deg2rad(cam.fovy/2)))
    center = (np.array([width,height])-1)/2
    lookup = {b.name:i for i,b in enumerate(scene.bodies)}
    if len(query_body_map) != len(anchors) or any(n != "floor" and n not in lookup for n in query_body_map):
        raise ValueError("Map every numbered point, in order, to an existing body name or floor.")
    if "floor" in lookup:
        raise ValueError("Body name floor is reserved for background.")
    pose = positions(scene, times).reshape(len(times), -1, 7)
    tracks = np.broadcast_to(anchors, (len(times), *anchors.shape)).copy()
    for k, name in enumerate(query_body_map):
        if name == "floor":
            continue
        i = lookup[name]
        initial = scene.bodies[i].poses[0]
        depth = np.dot(np.array(initial.xyz)-eye, look)
        if depth <= 1e-6:
            raise ValueError(f"Query {k+1} assigned behind the camera.")
        ray = basis @ np.r_[(anchors[k]-center)/focal, 1.]
        start_mat = np.empty(9)
        mujoco.mju_quat2Mat(start_mat, quaternion(initial.rpy))
        local = start_mat.reshape(3,3).T @ (eye+ray*depth-np.array(initial.xyz))
        for t, row in enumerate(pose[:,i]):
            rotation = np.empty(9)
            mujoco.mju_quat2Mat(rotation, row[3:])
            point = (row[:3]+rotation.reshape(3,3)@local-eye) @ basis
            if point[2] <= 1e-6:
                raise ValueError(f"Tracked query {k+1} passes behind the camera.")
            tracks[t,k] = center + focal*point[:2]/point[2]
    return tracks


def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class PredictionFailure(ValueError):
    pass


