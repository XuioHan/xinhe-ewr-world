"""Compile whitelisted primitives, check sampled contacts, and replay predicted poses."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from PIL import Image

from .schema import Trajectory
from .media import mp4_writer, timestamps


def numbers(values):
    return " ".join(str(float(v)) for v in values)


def quaternion(degrees):
    result = np.empty(4)
    mujoco.mju_euler2Quat(result, np.deg2rad(degrees), "XYZ")
    return result


def vertical_extent(body):
    """Distance from center to lowest point at the initial orientation."""
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quaternion(body.poses[0].rpy))
    z = rotation.reshape(3, 3)[2]
    if body.shape == "box":
        return float(np.abs(z) @ body.size)
    radius = body.size[0]
    if body.shape == "sphere":
        return radius
    half_length = body.size[1]
    cap = radius if body.shape == "capsule" else radius * np.hypot(*z[:2])
    return float(abs(z[2]) * half_length + cap)


def flush_support(body):
    """A named, fixed slab with its horizontal top coincident with the existing support."""
    if (body.shape != "box" or len(body.poses) != 1 or
            body.name.lower() not in {"table", "tabletop", "tray", "work_surface"}):
        return False
    pose = body.poses[0]
    return (all(abs(a) < 1e-8 for a in pose.rpy[:2])
            and min(body.size[:2]) > body.size[2]
            and abs(pose.xyz[2] + body.size[2]) < 1e-6)


def compile_scene(scene: Trajectory, width: int, height: int):
    root = ET.Element("mujoco", model="trajectory")
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth=str(width), offheight=str(height))
    ET.SubElement(visual, "map", znear="0.001", zfar="100")
    ET.SubElement(visual, "headlight", ambient=".4 .4 .4", diffuse=".45 .45 .45")
    world = ET.SubElement(root, "worldbody")
    cam = scene.camera
    az, el = np.deg2rad([cam.azimuth, cam.elevation])
    look = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    right = np.array([np.sin(az), -np.cos(az), 0])
    up = np.cross(right, look)
    eye = np.array(cam.target) - cam.distance * look
    if eye[2] <= 0:
        raise ValueError("Camera must be above z=0.")
    ET.SubElement(root, "statistic", extent=str(cam.distance), center=numbers(cam.target))
    ET.SubElement(world, "camera", name="view", pos=numbers(eye),
                  xyaxes=numbers([*right, *up]), fovy=str(cam.fovy))
    light_pos = np.array(cam.target) + cam.distance * np.array([-0.4, -0.2, 3])
    ET.SubElement(world, "light", pos=numbers(light_pos), dir=".4 .2 -3",
                  cutoff="40", diffuse=".6 .6 .6", attenuation="1 0 0")
    ET.SubElement(world, "geom", name="floor", type="plane", size="0 0 0.1",
                  rgba=numbers([*scene.floor_color, 1]))
    for body in scene.bodies:
        start = body.poses[0]
        node = ET.SubElement(world, "body", name="proxy_"+body.name, pos=numbers(start.xyz),
                             quat=numbers(quaternion(start.rpy)))
        ET.SubElement(node, "freejoint")
        ET.SubElement(node, "geom", type=body.shape, size=numbers(body.size),
                      mass="1", rgba=numbers([*body.color, 1]))
    slabs = [body for body in scene.bodies if flush_support(body)]
    if slabs:
        contacts = ET.SubElement(root, "contact")
        for body in slabs:
            ET.SubElement(contacts, "exclude", body1="world", body2="proxy_" + body.name)
    return ET.tostring(root, encoding="unicode")


def positions(scene, times):
    tracks = []
    for body in scene.bodies:
        knots = [pose.t for pose in body.poses]
        values = np.array([(*pose.xyz, *pose.rpy) for pose in body.poses])
        columns = [np.interp(times, knots, column) for column in values.T]
        xyz = np.column_stack(columns[:3])
        rotations = [quaternion(row) for row in np.column_stack(columns[3:])]
        tracks.append(np.column_stack((xyz, rotations)))
    return np.concatenate(tracks, axis=1)


def prepare(scene, horizon, frames, width, height):
    scene.check_horizon(horizon)
    xml = compile_scene(scene, width, height)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    times = np.linspace(0, horizon, frames+1)
    knots = [p.t for body in scene.bodies for p in body.poses]
    checked = np.unique(np.concatenate([times, knots]))
    qpos = positions(scene, checked)
    max_overlap = 0.0
    vertical = np.tan(np.deg2rad(scene.camera.fovy / 2))
    for t, row in zip(checked, qpos):
        data.qpos[:] = row
        mujoco.mj_forward(model, data)
        coords = (data.xpos[1:] - data.cam_xpos[0]) @ data.cam_xmat[0].reshape(3,3)
        x, y, z = coords.T
        visible = ((z < 0) & (abs(y) < -z*vertical) & (abs(x) < -z*vertical*width/height))
        if not visible.any():
            raise ValueError(f"No body center in camera view at t={t:.4f}.")
        for contact in data.contact:
            if 0 in (contact.geom1, contact.geom2):
                if contact.dist < -0.002:
                    body = scene.bodies[max(contact.geom1, contact.geom2)-1]
                    raise ValueError(f"{body.name} penetrates floor by {-contact.dist:.4f} m at t={t:.4f}")
            else:
                max_overlap = max(max_overlap, -float(contact.dist))
    diagnostics = {"checked_times": len(checked), "max_proxy_overlap_m": max_overlap,
                   "coplanar_supports": [b.name for b in scene.bodies if flush_support(b)]}
    return model, xml, times, qpos[np.searchsorted(checked, times)], diagnostics


def render(folder: Path, prepared, width, height, fps):
    model, xml, times, qpos, diagnostics = prepared
    data = mujoco.MjData(model)
    video = folder / "prediction.mp4"
    with mujoco.Renderer(model, height=height, width=width) as renderer:
        with mp4_writer(video, width, height, fps) as stream:
            for t, row in zip(times, qpos):
                data.qpos[:] = row
                data.time = t
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera="view")
                rgb = renderer.render()
                if t == 0:
                    Image.fromarray(rgb).save(folder / "initial.png")
                else:
                    stream.write(rgb.tobytes())
    if len(timestamps(video)) != len(times)-1:
        raise RuntimeError("Incomplete encoded prediction.")
    (folder / "model.xml").write_text(xml, encoding="utf-8")
    np.savez_compressed(folder / "trace.npz", t=times, qpos=qpos)
    return diagnostics
