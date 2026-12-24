"""Fetch small real samples (5-10 episodes each) of DROID, RoboNet, and robomimic Lift/Can.

Uses lightweight HTTP streaming / Range requests (zero TB-scale downloads, zero TensorFlow):
- DROID: `lerobot/droid_100` (v2.1 per-episode MP4 + Parquet, ~1-3 MB/episode)
- RoboNet: `lerobot-raw/robo_net_raw` (streamed TFRecord prefix decoded in pure Python)
- robomimic: `robomimic/robomimic_datasets` (`v1.5/{lift,can}/ph/low_dim_v15.hdf5`)
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import sys
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.dataset_schema import ActionConditionSequence, HiddenGTStates
from benchmarks.preregistration import DEFAULT_PREREG_PATH, load_preregistration
from trajectory_harness.media import mp4_writer

DROID_BASE = "https://huggingface.co/datasets/lerobot/droid_100/resolve/v2.1"
ROBONET_TFRECORD_URL = (
    "https://huggingface.co/datasets/lerobot-raw/robo_net_raw/resolve/main/"
    "robo_net-train.tfrecord-00000-of-01024"
)
OXE_TFRECORD_URLS = {
    "bridge": (
        "https://huggingface.co/datasets/lerobot-raw/bridge_openx_raw/resolve/main/"
        "bridge-test.tfrecord-00000-of-00512"
    ),
    "fractal20220817_data": (
        "https://huggingface.co/datasets/lerobot-raw/fractal20220817_data_raw/resolve/main/"
        "fractal20220817_data-train.tfrecord-00000-of-01024"
    ),
}
ROBOMIMIC_BASE = "https://huggingface.co/datasets/robomimic/robomimic_datasets/resolve/main/v1.5"


# ---------------------------------------------------------------------------
# Pure-Python Protobuf wire decoder for tf.train.Example (zero TensorFlow)
# ---------------------------------------------------------------------------
def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7


def _iter_fields(buf: memoryview):
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, wire_type, val
        elif wire_type == 1:
            val = bytes(buf[pos : pos + 8])
            pos += 8
            yield field_num, wire_type, val
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            val = buf[pos : pos + length]
            pos += length
            yield field_num, wire_type, val
        elif wire_type == 5:
            val = bytes(buf[pos : pos + 4])
            pos += 4
            yield field_num, wire_type, val
        else:
            raise ValueError(f"Unsupported protobuf wire_type={wire_type}")


def _parse_feature(buf: memoryview) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fnum, wtype, val in _iter_fields(buf):
        if fnum == 1 and wtype == 2:  # BytesList
            items = [bytes(v) for fn, wt, v in _iter_fields(val) if fn == 1 and wt == 2]
            out["bytes"] = items
        elif fnum == 2 and wtype == 2:  # FloatList
            floats: list[float] = []
            for fn, wt, v in _iter_fields(val):
                if fn == 1 and wt == 2:
                    cnt = len(v) // 4
                    floats.extend(struct.unpack(f"<{cnt}f", bytes(v)))
                elif fn == 1 and wt == 5:
                    floats.append(struct.unpack("<f", v)[0])
            out["floats"] = floats
        elif fnum == 3 and wtype == 2:  # Int64List
            ints: list[int] = []
            for fn, wt, v in _iter_fields(val):
                if fn == 1 and wt == 2:
                    p = 0
                    while p < len(v):
                        iv, p = _read_varint(v, p)
                        ints.append(iv)
                elif fn == 1 and wt == 0:
                    ints.append(int(v))
            out["ints"] = ints
    return out


def parse_tf_example(payload: bytes) -> dict[str, dict[str, Any]]:
    """Decode a serialized tf.train.Example protobuf into {feature_name: parsed_list}."""
    mv = memoryview(payload)
    features: dict[str, dict[str, Any]] = {}
    for fnum, wtype, val in _iter_fields(mv):
        if fnum == 1 and wtype == 2:  # Features
            for e_fn, e_wt, entry in _iter_fields(val):
                if e_fn == 1 and e_wt == 2:  # map entry
                    key = ""
                    feat: dict[str, Any] = {}
                    for m_fn, m_wt, m_val in _iter_fields(entry):
                        if m_fn == 1 and m_wt == 2:
                            key = bytes(m_val).decode("utf-8", errors="replace")
                        elif m_fn == 2 and m_wt == 2:
                            feat = _parse_feature(m_val)
                    if key:
                        features[key] = feat
    return features


def _download_file(client: httpx.Client, url: str, dest: Path, *, overwrite: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not overwrite:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1 << 17):
                fh.write(chunk)
    tmp.replace(dest)
    return dest


def _infer_task_family(text: str) -> str:
    low = text.lower()
    if any(k in low for k in ("drawer", "open", "close", "cabinet", "pull")):
        return "drawer"
    if any(k in low for k in ("pick", "place", "put", "lift", "grasp", "take", "move", "stack")):
        return "pick_place"
    if any(k in low for k in ("push", "slide", "wipe", "sweep")):
        return "push"
    return "other"


# ---------------------------------------------------------------------------
# 1. Fetch DROID real episodes (lerobot/droid_100 v2.1)
# ---------------------------------------------------------------------------
def fetch_droid_samples(
    client: httpx.Client,
    *,
    dest_root: Path,
    count: int = 8,
    fps_target: float = 10.0,
    prefix_frames: int = 6,
    horizon_frames: int = 10,
) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    meta_dir = dest_root / "_meta"
    info_path = _download_file(client, f"{DROID_BASE}/meta/info.json", meta_dir / "info.json")
    tasks_path = _download_file(client, f"{DROID_BASE}/meta/tasks.jsonl", meta_dir / "tasks.jsonl")
    eps_path = _download_file(client, f"{DROID_BASE}/meta/episodes.jsonl", meta_dir / "episodes.jsonl")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    src_fps = float(info.get("fps", 15.0))
    task_map: dict[int, str] = {}
    for line in tasks_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            task_map[int(row["task_index"])] = str(row["task"])

    episodes: list[dict[str, Any]] = [
        json.loads(line)
        for line in eps_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    min_src_frames = int(np.ceil((prefix_frames + horizon_frames + 2) * (src_fps / fps_target)))

    fetched: list[dict[str, Any]] = []
    for ep in episodes:
        if len(fetched) >= count:
            break
        ep_idx = int(ep["episode_index"])
        ep_len = int(ep["length"])
        if ep_len < min_src_frames:
            continue

        sid = f"droid_real_{ep_idx:04d}"
        ep_dir = dest_root / sid
        ep_dir.mkdir(parents=True, exist_ok=True)

        pq_url = f"{DROID_BASE}/data/chunk-000/episode_{ep_idx:06d}.parquet"
        vid_url = (
            f"{DROID_BASE}/videos/chunk-000/"
            f"observation.images.exterior_image_1_left/episode_{ep_idx:06d}.mp4"
        )
        pq_file = _download_file(client, pq_url, ep_dir / "episode.parquet")
        vid_file = _download_file(client, vid_url, ep_dir / "exterior_1.mp4")

        table = pq.read_table(pq_file)
        cols = set(table.column_names)
        raw_actions = table["action"].to_pylist() if "action" in cols else []
        raw_states = table["observation.state"].to_pylist() if "observation.state" in cols else []
        raw_ts = table["timestamp"].to_pylist() if "timestamp" in cols else []

        # Resample actions & states onto the preregistered fps_target grid.
        total_out = prefix_frames + horizon_frames
        sample_indices = [
            min(len(raw_actions) - 1, int(round(k * (src_fps / fps_target))))
            for k in range(total_out)
        ] if raw_actions else []

        actions_grid = [
            [float(x) for x in raw_actions[idx]] for idx in sample_indices
        ]
        action_dim = len(actions_grid[0]) if actions_grid else 7
        action_seq = ActionConditionSequence(
            fps=fps_target,
            action_dim=action_dim,
            action_space="droid_cartesian_or_joint_action",
            timestamps=[round(k / fps_target, 6) for k in range(len(actions_grid))],
            actions=actions_grid,
        )
        (ep_dir / "actions.json").write_text(action_seq.model_dump_json(indent=2), encoding="utf-8")

        # Extract post-cut future EE/state trajectory as HiddenGTStates.
        if raw_states and len(raw_states[0]) >= 3:
            fut_indices = sample_indices[prefix_frames : prefix_frames + horizon_frames]
            ee_pos = [[float(raw_states[idx][j]) for j in range(3)] for idx in fut_indices]
            ee_vel = []
            for j in range(len(ee_pos)):
                if j == 0:
                    ee_vel.append([0.0, 0.0, 0.0])
                else:
                    ee_vel.append(
                        [round((ee_pos[j][c] - ee_pos[j - 1][c]) * fps_target, 6) for c in range(3)]
                    )
            gt_states = HiddenGTStates(
                fps=fps_target,
                timestamps=[round(k / fps_target, 6) for k in range(len(ee_pos))],
                ee_positions=ee_pos,
                ee_velocities=ee_vel,
                object_positions={},
                object_velocities={},
                is_3d=True,
                contact_events=[],
            )
            (ep_dir / "gt_states.json").write_text(gt_states.model_dump_json(indent=2), encoding="utf-8")

        ep_tasks = ep.get("tasks") or []
        if ep_tasks:
            intent_text = str(ep_tasks[0])
        elif "task_index" in cols and len(table["task_index"]) > 0:
            intent_text = task_map.get(int(table["task_index"][0].as_py()), "")
        else:
            intent_text = ""

        meta = {
            "sample_id": sid,
            "building": "droid_100",
            "scene_id": f"task_{ep.get('task_index', ep_idx)}",
            "raw_episode_id": f"episode_{ep_idx:06d}",
            "source_episode_group": f"droid::droid_100::ep_{ep_idx:04d}",
            "robot_type": "franka_droid",
            "task_family": _infer_task_family(intent_text),
            "intent_text": intent_text,
            "src_fps": src_fps,
            "src_frames": ep_len,
            "source_dataset": "lerobot/droid_100@v2.1",
        }
        (ep_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        fetched.append(
            {
                "sample_id": sid,
                "frames": ep_len,
                "action_dim": action_dim,
                "intent_text": intent_text,
                "video_kb": round(vid_file.stat().st_size / 1024, 1),
            }
        )
        print(f"  [DROID] {sid}: {ep_len} frames @ {src_fps}fps, {fetched[-1]['video_kb']} KB | {intent_text[:60]}")

    return fetched


# ---------------------------------------------------------------------------
# 2. Fetch RoboNet real episodes via Range-streamed TFRecord prefix
# ---------------------------------------------------------------------------
def fetch_robonet_samples(
    client: httpx.Client,
    *,
    dest_root: Path,
    count: int = 8,
    fps_target: float = 10.0,
    prefix_frames: int = 6,
    horizon_frames: int = 10,
) -> list[dict[str, Any]]:
    dest_root.mkdir(parents=True, exist_ok=True)
    min_frames = prefix_frames + horizon_frames + 1
    fetched: list[dict[str, Any]] = []

    buf = bytearray()
    with client.stream("GET", ROBONET_TFRECORD_URL) as resp:
        resp.raise_for_status()
        it = resp.iter_bytes(chunk_size=1 << 17)
        rec_idx = 0
        while len(fetched) < count:
            # Ensure we have the 12-byte TFRecord header.
            while len(buf) < 12:
                buf.extend(next(it))
            rec_len = struct.unpack("<Q", buf[:8])[0]
            needed = 12 + rec_len + 4
            while len(buf) < needed:
                buf.extend(next(it))
            payload = bytes(buf[12 : 12 + rec_len])
            del buf[:needed]

            feats = parse_tf_example(payload)
            img_list = feats.get("steps/observation/image", {}).get("bytes", [])
            if len(img_list) < min_frames:
                rec_idx += 1
                continue

            robot_bytes = feats.get("episode_metadata/robot", {}).get("bytes", [b"unknown"])
            robot_type = robot_bytes[0].decode("utf-8", errors="replace").strip() or "robonet_arm"
            fpath_bytes = feats.get("episode_metadata/file_path", {}).get("bytes", [b""])
            orig_file = fpath_bytes[0].decode("utf-8", errors="replace").strip()
            lang_bytes = feats.get("steps/language_instruction", {}).get("bytes", [])
            lang_text = (
                lang_bytes[0].decode("utf-8", errors="replace").strip() if lang_bytes else ""
            )

            sid = f"robonet_real_{rec_idx:04d}_{robot_type}"
            ep_dir = dest_root / sid
            ep_dir.mkdir(parents=True, exist_ok=True)

            # Decode JPEGs and write full.mp4 at fps_target.
            first_im = Image.open(io.BytesIO(img_list[0])).convert("RGB")
            w, h = first_im.size
            # Ensure even dims for libx264.
            w_even, h_even = (w // 2) * 2, (h // 2) * 2
            mp4_path = ep_dir / "full.mp4"
            if mp4_path.exists():
                mp4_path.unlink()
            with mp4_writer(mp4_path, w_even, h_even, fps_target) as stream:
                for raw_jpg in img_list:
                    im = Image.open(io.BytesIO(raw_jpg)).convert("RGB")
                    if im.size != (w_even, h_even):
                        im = im.resize((w_even, h_even))
                    stream.write(np.asarray(im, dtype=np.uint8).tobytes())

            # Actions: flat float list of shape (T, 5).
            raw_act = feats.get("steps/action", {}).get("floats", [])
            T = len(img_list)
            act_dim = len(raw_act) // T if (T > 0 and len(raw_act) >= T) else 0
            if act_dim >= 1:
                actions_mat = [
                    [float(raw_act[t * act_dim + d]) for d in range(act_dim)]
                    for t in range(min(T, prefix_frames + horizon_frames))
                ]
                aseq = ActionConditionSequence(
                    fps=fps_target,
                    action_dim=act_dim,
                    action_space="robonet_eef_delta_rot_grip",
                    timestamps=[round(t / fps_target, 6) for t in range(len(actions_mat))],
                    actions=actions_mat,
                )
                (ep_dir / "actions.json").write_text(aseq.model_dump_json(indent=2), encoding="utf-8")

            # States: flat float list of shape (T, S) -> post-cut future EE 3D trajectory.
            raw_state = feats.get("steps/observation/state", {}).get("floats", [])
            s_dim = len(raw_state) // T if (T > 0 and len(raw_state) >= T) else 0
            if s_dim >= 3:
                fut_end = min(T, prefix_frames + horizon_frames)
                ee_pos = [
                    [float(raw_state[t * s_dim + d]) for d in range(3)]
                    for t in range(prefix_frames, fut_end)
                ]
                ee_vel = []
                for j in range(len(ee_pos)):
                    if j == 0:
                        ee_vel.append([0.0, 0.0, 0.0])
                    else:
                        ee_vel.append(
                            [round((ee_pos[j][c] - ee_pos[j - 1][c]) * fps_target, 6) for c in range(3)]
                        )
                gt_states = HiddenGTStates(
                    fps=fps_target,
                    timestamps=[round(k / fps_target, 6) for k in range(len(ee_pos))],
                    ee_positions=ee_pos,
                    ee_velocities=ee_vel,
                    object_positions={},
                    object_velocities={},
                    is_3d=True,
                    contact_events=[],
                )
                (ep_dir / "gt_states.json").write_text(gt_states.model_dump_json(indent=2), encoding="utf-8")

            orig_stem = Path(orig_file).stem if orig_file else f"rec_{rec_idx:04d}"
            meta = {
                "sample_id": sid,
                "robot_type": robot_type,
                "batch": orig_stem.split("_")[0] if "_" in orig_stem else "shard0",
                "table_id": f"ep_{rec_idx:04d}",
                "source_episode_group": f"robonet::{robot_type}::{orig_stem}",
                "task_family": "push",
                "intent_text": lang_text or f"Tabletop manipulation with {robot_type} arm.",
                "orig_file_path": orig_file,
                "num_frames": T,
                "source_dataset": "lerobot-raw/robo_net_raw",
            }
            (ep_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            fetched.append(
                {
                    "sample_id": sid,
                    "robot": robot_type,
                    "frames": T,
                    "action_dim": act_dim,
                    "state_dim": s_dim,
                    "video_kb": round(mp4_path.stat().st_size / 1024, 1),
                }
            )
            print(f"  [RoboNet] {sid}: {T} frames ({w_even}x{h_even}), act_dim={act_dim}, state_dim={s_dim}, {fetched[-1]['video_kb']} KB")
            rec_idx += 1

    return fetched


# ---------------------------------------------------------------------------
# 2b. Fetch OXE real episodes (bridge / fractal20220817_data) via TFRecord stream
# ---------------------------------------------------------------------------
def fetch_oxe_samples(
    client: httpx.Client,
    *,
    dest_root: Path,
    subset: str = "bridge",
    count: int = 4,
    fps_target: float = 10.0,
    prefix_frames: int = 6,
    horizon_frames: int = 10,
) -> list[dict[str, Any]]:
    if count <= 0:
        return []
    url = OXE_TFRECORD_URLS.get(subset)
    if url is None:
        raise ValueError(f"Unsupported OXE subset '{subset}'; choose from {sorted(OXE_TFRECORD_URLS)}")

    sub_root = dest_root / subset
    sub_root.mkdir(parents=True, exist_ok=True)
    min_frames = prefix_frames + horizon_frames + 1
    fetched: list[dict[str, Any]] = []

    buf = bytearray()
    with client.stream("GET", url) as resp:
        resp.raise_for_status()
        it = resp.iter_bytes(chunk_size=1 << 17)
        rec_idx = 0
        while len(fetched) < count:
            while len(buf) < 12:
                buf.extend(next(it))
            rec_len = struct.unpack("<Q", buf[:8])[0]
            needed = 12 + rec_len + 4
            while len(buf) < needed:
                buf.extend(next(it))
            payload = bytes(buf[12 : 12 + rec_len])
            del buf[:needed]

            feats = parse_tf_example(payload)
            img_list = feats.get("steps/observation/image", {}).get("bytes", [])
            if len(img_list) < min_frames:
                rec_idx += 1
                continue

            lang_bytes = feats.get("steps/observation/natural_language_instruction", {}).get("bytes", [])
            intent_text = lang_bytes[0].decode("utf-8", errors="replace").strip() if lang_bytes else ""

            sid = f"oxe_{subset}_{rec_idx:04d}"
            ep_dir = sub_root / sid
            ep_dir.mkdir(parents=True, exist_ok=True)

            first_im = Image.open(io.BytesIO(img_list[0])).convert("RGB")
            w, h = first_im.size
            w_even, h_even = (w // 2) * 2, (h // 2) * 2
            mp4_path = ep_dir / "video.mp4"
            if mp4_path.exists():
                mp4_path.unlink()
            with mp4_writer(mp4_path, w_even, h_even, fps_target) as stream:
                for raw_jpg in img_list:
                    im = Image.open(io.BytesIO(raw_jpg)).convert("RGB")
                    if im.size != (w_even, h_even):
                        im = im.resize((w_even, h_even))
                    stream.write(np.asarray(im, dtype=np.uint8).tobytes())

            T = len(img_list)
            wv = feats.get("steps/action/world_vector", {}).get("floats", [])
            rd = feats.get("steps/action/rotation_delta", {}).get("floats", [])
            if subset == "bridge":
                gr_raw = feats.get("steps/action/open_gripper", {}).get("ints", [])
                gr = [float(x) for x in gr_raw]
                robot_type = "widowx_250"
                state_raw = feats.get("steps/observation/state", {}).get("floats", [])
                state_dim = 7
                env_tag = f"bridge_ep_{rec_idx:04d}"
            else:
                gr = feats.get("steps/action/gripper_closedness_action", {}).get("floats", [])
                robot_type = "google_robot"
                state_raw = feats.get("steps/observation/base_pose_tool_reached", {}).get("floats", [])
                state_dim = 7
                loc_b = feats.get("attributes/location_name", {}).get("bytes", [b"loc0"])
                env_b = feats.get("attributes/env_name", {}).get("bytes", [b"env0"])
                env_tag = (
                    f"{loc_b[0].decode('utf-8', errors='replace')}_"
                    f"{env_b[0].decode('utf-8', errors='replace')}_ep_{rec_idx:04d}"
                )

            n_steps = min(T, prefix_frames + horizon_frames)
            actions_mat: list[list[float]] = []
            for t in range(n_steps):
                v3 = [float(wv[t * 3 + d]) for d in range(3)] if len(wv) >= (t + 1) * 3 else [0.0, 0.0, 0.0]
                r3 = [float(rd[t * 3 + d]) for d in range(3)] if len(rd) >= (t + 1) * 3 else [0.0, 0.0, 0.0]
                g1 = [float(gr[t])] if len(gr) > t else [0.0]
                actions_mat.append(v3 + r3 + g1)

            aseq = ActionConditionSequence(
                fps=fps_target,
                action_dim=7,
                action_space=f"oxe_{subset}_7d",
                timestamps=[round(t / fps_target, 6) for t in range(len(actions_mat))],
                actions=actions_mat,
            )
            (ep_dir / "actions.json").write_text(aseq.model_dump_json(indent=2), encoding="utf-8")

            if len(state_raw) >= min_frames * state_dim:
                fut_end = min(T, prefix_frames + horizon_frames)
                ee_pos = [
                    [float(state_raw[t * state_dim + d]) for d in range(3)]
                    for t in range(prefix_frames, fut_end)
                ]
                ee_vel = []
                for j in range(len(ee_pos)):
                    if j == 0:
                        ee_vel.append([0.0, 0.0, 0.0])
                    else:
                        ee_vel.append(
                            [round((ee_pos[j][c] - ee_pos[j - 1][c]) * fps_target, 6) for c in range(3)]
                        )
                gt_states = HiddenGTStates(
                    fps=fps_target,
                    timestamps=[round(k / fps_target, 6) for k in range(len(ee_pos))],
                    ee_positions=ee_pos,
                    ee_velocities=ee_vel,
                    object_positions={},
                    object_velocities={},
                    is_3d=True,
                    contact_events=[],
                )
                (ep_dir / "gt_states.json").write_text(gt_states.model_dump_json(indent=2), encoding="utf-8")

            meta = {
                "sample_id": sid,
                "scene_id": env_tag,
                "source_episode_group": f"oxe::{subset}::{env_tag}",
                "robot_type": robot_type,
                "task_family": _infer_task_family(intent_text),
                "intent_text": intent_text or f"OXE {subset} tabletop manipulation.",
                "num_frames": T,
                "source_dataset": f"lerobot-raw/{subset}",
            }
            (ep_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            fetched.append(
                {
                    "sample_id": sid,
                    "subset": subset,
                    "robot": robot_type,
                    "frames": T,
                    "intent_text": intent_text,
                    "video_kb": round(mp4_path.stat().st_size / 1024, 1),
                }
            )
            print(f"  [OXE:{subset}] {sid}: {T} frames ({w_even}x{h_even}), {fetched[-1]['video_kb']} KB | {intent_text[:55]}")
            rec_idx += 1

    return fetched


# ---------------------------------------------------------------------------
# 3. Fetch robomimic Lift & Can low_dim_v15.hdf5 (and optional 10-demo slice)
# ---------------------------------------------------------------------------
def fetch_robomimic_samples(
    client: httpx.Client,
    *,
    dest_root: Path,
    tasks: list[str],
    demo_slice: int = 10,
) -> list[dict[str, Any]]:
    import h5py

    dest_root.mkdir(parents=True, exist_ok=True)
    fetched: list[dict[str, Any]] = []
    for task in tasks:
        url = f"{ROBOMIMIC_BASE}/{task}/ph/low_dim_v15.hdf5"
        full_path = dest_root / f"{task}_ph_low_dim_v15.hdf5"
        print(f"  [robomimic] Downloading {task} from {url} ...")
        _download_file(client, url, full_path)

        # Inspect & create a compact N-demo slice alongside the full low_dim HDF5.
        slice_path = dest_root / f"{task}_ph_sample{demo_slice}.hdf5"
        with h5py.File(full_path, "r") as src:
            data_grp = src["data"]
            demo_keys = sorted(data_grp.keys(), key=lambda k: int(k.split("_")[-1]) if k.split("_")[-1].isdigit() else 0)
            chosen = demo_keys[:demo_slice]
            act_dim = int(data_grp[chosen[0]]["actions"].shape[-1])
            obs_keys = sorted(data_grp[chosen[0]]["obs"].keys())
            with h5py.File(slice_path, "w") as dst:
                dst_data = dst.create_group("data")
                for attr_k, attr_v in data_grp.attrs.items():
                    dst_data.attrs[attr_k] = attr_v
                for dk in chosen:
                    src.copy(f"data/{dk}", dst_data, name=dk)

            fetched.append(
                {
                    "task": task,
                    "full_hdf5": str(full_path),
                    "full_mb": round(full_path.stat().st_size / (1024 * 1024), 2),
                    "total_demos": len(demo_keys),
                    "slice_hdf5": str(slice_path),
                    "slice_demos": len(chosen),
                    "action_dim": act_dim,
                    "obs_keys": obs_keys,
                }
            )
            print(
                f"  [robomimic] {task}: {len(demo_keys)} total demos ({fetched[-1]['full_mb']} MB), "
                f"action_dim={act_dim}, obs_keys={obs_keys[:6]}... -> sliced {len(chosen)} demos"
            )
    return fetched


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch small real samples of DROID, RoboNet, and robomimic.")
    parser.add_argument("--raw-root", type=Path, default=Path("data_raw"))
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREG_PATH)
    parser.add_argument("--droid-count", type=int, default=8)
    parser.add_argument("--robonet-count", type=int, default=8)
    parser.add_argument("--oxe-bridge-count", type=int, default=4)
    parser.add_argument("--oxe-fractal-count", type=int, default=4)
    parser.add_argument("--robomimic-tasks", nargs="*", default=["lift", "can"])
    parser.add_argument("--robomimic-demos", type=int, default=10)
    args = parser.parse_args()

    prereg = load_preregistration(args.preregistration)
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        droid_res = []
        if args.droid_count > 0:
            print(f"=== Fetching {args.droid_count} real DROID episodes ===")
            droid_res = fetch_droid_samples(
                client,
                dest_root=args.raw_root / "droid",
                count=args.droid_count,
                fps_target=prereg.fps,
                prefix_frames=prereg.prefix_frames,
                horizon_frames=prereg.horizon_frames,
            )
        robonet_res = []
        if args.robonet_count > 0:
            print(f"\n=== Fetching {args.robonet_count} real RoboNet episodes ===")
            robonet_res = fetch_robonet_samples(
                client,
                dest_root=args.raw_root / "robonet",
                count=args.robonet_count,
                fps_target=prereg.fps,
                prefix_frames=prereg.prefix_frames,
                horizon_frames=prereg.horizon_frames,
            )
        oxe_res = []
        if args.oxe_bridge_count > 0:
            print(f"\n=== Fetching {args.oxe_bridge_count} real OXE (bridge) episodes ===")
            oxe_res.extend(
                fetch_oxe_samples(
                    client,
                    dest_root=args.raw_root / "oxe",
                    subset="bridge",
                    count=args.oxe_bridge_count,
                    fps_target=prereg.fps,
                    prefix_frames=prereg.prefix_frames,
                    horizon_frames=prereg.horizon_frames,
                )
            )
        if args.oxe_fractal_count > 0:
            print(f"\n=== Fetching {args.oxe_fractal_count} real OXE (fractal20220817_data) episodes ===")
            oxe_res.extend(
                fetch_oxe_samples(
                    client,
                    dest_root=args.raw_root / "oxe",
                    subset="fractal20220817_data",
                    count=args.oxe_fractal_count,
                    fps_target=prereg.fps,
                    prefix_frames=prereg.prefix_frames,
                    horizon_frames=prereg.horizon_frames,
                )
            )
        rm_res = []
        if args.robomimic_tasks:
            print(f"\n=== Fetching real robomimic tasks: {args.robomimic_tasks} ===")
            rm_res = fetch_robomimic_samples(
                client,
                dest_root=args.raw_root / "robomimic",
                tasks=args.robomimic_tasks,
                demo_slice=args.robomimic_demos,
            )

    summary = {"droid": droid_res, "robonet": robonet_res, "oxe": oxe_res, "robomimic": rm_res}
    out_summary = args.raw_root / "fetch_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved fetch summary -> {out_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
