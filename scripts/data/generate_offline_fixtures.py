"""Generate tiny offline Stage 1 & Stage 2 fixtures using sim/ + imageio-ffmpeg (0 API, 0 downloads)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.dataset_schema import (
    ActionConditionSequence,
    CameraCalibration,
    ContactEvent,
    DatasetSplitManifest,
    HiddenGTStates,
    VideoBenchmarkSample,
)
from benchmarks.preregistration import DEFAULT_PREREG_PATH, load_preregistration
from scripts.data.build_splits import build_splits
from scripts.data.prepare_droid import prepare_droid
from scripts.data.prepare_oxe import prepare_oxe
from scripts.data.prepare_robomimic_stage2 import prepare_robomimic_stage2
from scripts.data.prepare_robonet import prepare_robonet
from sim.policies import make_expert_policy
from sim.templates import build_pick_place_ewr, build_push_ewr
from sim.world import MuJoCoWorld
from trajectory_harness.media import mp4_writer


def _render_state_frame(
    ee_pos: np.ndarray,
    obj_pos: np.ndarray,
    goal_pos: np.ndarray,
    *,
    width: int = 128,
    height: int = 128,
) -> np.ndarray:
    """Fast headless top-down RGB frame projection from MuJoCo world coordinates."""
    img = np.full((height, width, 3), (212, 206, 194), dtype=np.uint8)
    # Subtle tabletop grid lines.
    img[::16, :] = (196, 190, 178)
    img[:, ::16] = (196, 190, 178)

    def to_px(xyz: np.ndarray) -> tuple[int, int]:
        u = int(np.clip((float(xyz[0]) + 0.30) / 0.60 * (width - 1), 6, width - 7))
        v = int(np.clip((0.30 - float(xyz[1])) / 0.60 * (height - 1), 6, height - 7))
        return u, v

    def draw_sq(u: int, v: int, r: int, color: tuple[int, int, int]) -> None:
        img[max(0, v - r) : min(height, v + r), max(0, u - r) : min(width, u + r)] = color

    gu, gv = to_px(goal_pos)
    draw_sq(gu, gv, 8, (50, 190, 80))
    ou, ov = to_px(obj_pos)
    draw_sq(ou, ov, 7, (55, 135, 225))
    eu, ev = to_px(ee_pos)
    draw_sq(eu, ev, 5, (225, 70, 55))
    return img


def _rollout_episode(
    ewr,
    *,
    seed: int,
    total_frames: int,
    prefix_frames: int,
    fps: float,
    video_path: Path,
) -> tuple[ActionConditionSequence, HiddenGTStates]:
    world = MuJoCoWorld(ewr, apply_randomization=False)
    world.reset(seed)
    expert = make_expert_policy(ewr)
    expert.reset()

    target_name = ewr.task.target_entity
    goal_pos = np.asarray(ewr.task.goal_pos or (0.14, 0.0, 0.025), dtype=np.float64)

    actions: list[list[float]] = []
    timestamps: list[float] = []
    gt_timestamps: list[float] = []
    ee_positions: list[list[float]] = []
    ee_velocities: list[list[float]] = []
    obj_positions: list[list[float]] = []
    obj_velocities: list[list[float]] = []
    contact_events: list[ContactEvent] = []

    last_contact_t = -10.0
    video_path.parent.mkdir(parents=True, exist_ok=True)
    with mp4_writer(video_path, 128, 128, fps) as stream:
        for frame_idx in range(total_frames):
            t = frame_idx / fps
            st = world.get_state()
            ee_p = np.asarray(st["ee_pos"], dtype=np.float64)
            obj_p = np.asarray(st["object_positions"][target_name], dtype=np.float64)
            stream.write(_render_state_frame(ee_p, obj_p, goal_pos).tobytes())

            obs = world.get_policy_observation()
            act = expert.act(obs)
            actions.append([float(x) for x in act])
            timestamps.append(round(t, 6))

            world.step(act)
            st_after = world.get_state()
            ee_after = np.asarray(st_after["ee_pos"], dtype=np.float64)
            obj_after = np.asarray(st_after["object_positions"][target_name], dtype=np.float64)

            if frame_idx >= prefix_frames:
                gt_t = round((frame_idx - prefix_frames) / fps, 6)
                gt_timestamps.append(gt_t)
                ee_positions.append(ee_after.tolist())
                ee_velocities.append(((ee_after - ee_p) * fps).tolist())
                obj_positions.append(obj_after.tolist())
                obj_velocities.append(((obj_after - obj_p) * fps).tolist())

                # Detect contact force events using MuJoCo native contact buffer.
                for ci in range(int(world.data.ncon)):
                    con = world.data.contact[ci]
                    force = np.zeros(6, dtype=np.float64)
                    mujoco.mj_contactForce(world.model, world.data, ci, force)
                    nf = float(abs(force[0]))
                    ba = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_BODY, int(world.model.geom_bodyid[con.geom1])) or "world"
                    bb = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_BODY, int(world.model.geom_bodyid[con.geom2])) or "world"
                    if nf >= 0.05 and ("obj_" in ba or "obj_" in bb) and ("ee_" in ba or "ee_" in bb or "finger_" in ba or "finger_" in bb):
                        if gt_t - last_contact_t >= 0.15:
                            contact_events.append(
                                ContactEvent(timestamp=gt_t, body_a=ba, body_b=bb, normal_force=nf)
                            )
                            last_contact_t = gt_t
                            break

    action_seq = ActionConditionSequence(
        fps=fps,
        action_dim=4,
        action_space="cartesian_delta_gripper",
        timestamps=timestamps,
        actions=actions,
    )
    gt_states = HiddenGTStates(
        fps=fps,
        timestamps=gt_timestamps,
        ee_positions=ee_positions,
        ee_velocities=ee_velocities,
        object_positions={target_name: obj_positions},
        object_velocities={target_name: obj_velocities},
        is_3d=True,
        contact_events=contact_events,
    )
    return action_seq, gt_states


def _write_raw_episode(
    ep_dir: Path,
    *,
    video_name: str,
    metadata: dict[str, Any],
    ewr,
    seed: int,
    total_frames: int,
    prefix_frames: int,
    fps: float,
    calibrated: bool,
) -> None:
    ep_dir.mkdir(parents=True, exist_ok=True)
    action_seq, gt_states = _rollout_episode(
        ewr,
        seed=seed,
        total_frames=total_frames,
        prefix_frames=prefix_frames,
        fps=fps,
        video_path=ep_dir / video_name,
    )
    (ep_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (ep_dir / "actions.json").write_text(action_seq.model_dump_json(indent=2), encoding="utf-8")
    (ep_dir / "gt_states.json").write_text(gt_states.model_dump_json(indent=2), encoding="utf-8")
    if calibrated:
        calib = CameraCalibration(
            calibrated=True,
            camera_name="exterior_1",
            width=128,
            height=128,
            fovy=45.0,
            azimuth=90.0,
            elevation=-45.0,
            distance=0.8,
            target=(0.0, 0.0, 0.05),
        )
        (ep_dir / "camera_calibration.json").write_text(calib.model_dump_json(indent=2), encoding="utf-8")


def generate_offline_fixtures(
    *,
    raw_root: Path = Path("data_raw/offline_fixtures"),
    prepared_root: Path = Path("data_prepared/stage1"),
    manifests_dir: Path = Path("benchmarks/video_manifests"),
    stage2_tasks_dir: Path = Path("benchmarks/stage2_tasks"),
    prereg_path: Path = DEFAULT_PREREG_PATH,
    dataset_name: str = "offline_stage1",
    update_preregistration: bool = True,
) -> dict[str, Any]:
    """Generate positive multi-dataset Stage 1 fixtures, Stage 2 task YAMLs, and negative cases."""
    prereg = load_preregistration(prereg_path)
    total_frames = prereg.prefix_frames + prereg.horizon_frames + 2

    # 1. DROID (3 distinct groups, calibrated, mix of push & pick_place)
    for i in range(3):
        sid = f"droid_ep_{i:02d}"
        is_pick = i == 1
        ewr = build_pick_place_ewr(task_id=sid) if is_pick else build_push_ewr(task_id=sid)
        _write_raw_episode(
            raw_root / "droid" / sid,
            video_name="exterior_1.mp4",
            metadata={
                "sample_id": sid,
                "building": f"lab_{i}",
                "scene_id": f"table_{i}",
                "raw_episode_id": f"raw_{i}",
                "robot_type": "franka_droid",
                "task_family": "pick_place" if is_pick else "push",
                "intent_text": (
                    "Pick up the cube and place it in the target zone."
                    if is_pick
                    else "Push the wooden block to the right target zone."
                ),
            },
            ewr=ewr,
            seed=i,
            total_frames=total_frames,
            prefix_frames=prereg.prefix_frames,
            fps=prereg.fps,
            calibrated=True,
        )

    # 2. RoboNet (2 distinct groups, uncalibrated, push)
    for i in range(2):
        sid = f"robonet_ep_{i:02d}"
        ewr = build_push_ewr(task_id=sid, goal_pos=(0.13 + 0.01 * i, 0.0, 0.025))
        _write_raw_episode(
            raw_root / "robonet" / sid,
            video_name="full.mp4",
            metadata={
                "sample_id": sid,
                "batch": f"b_{i}",
                "table_id": f"t_{i}",
                "robot_type": "stanford_fetch" if i == 0 else "stanford_franka",
                "task_family": "push",
                "intent_text": "机械臂把桌面物体向右推。",
            },
            ewr=ewr,
            seed=10 + i,
            total_frames=total_frames,
            prefix_frames=prereg.prefix_frames,
            fps=prereg.fps,
            calibrated=False,
        )

    # 3. OXE bridge (1 distinct group, calibrated=False, pick_place)
    sid_oxe = "oxe_bridge_ep_00"
    _write_raw_episode(
        raw_root / "oxe" / "bridge" / sid_oxe,
        video_name="video.mp4",
        metadata={
            "sample_id": sid_oxe,
            "scene_id": "bridge_scene_0",
            "robot_type": "widowx_250",
            "task_family": "pick_place",
            "intent_text": "Lift the orange cube and move it onto the goal.",
        },
        ewr=build_pick_place_ewr(task_id=sid_oxe),
        seed=20,
        total_frames=total_frames,
        prefix_frames=prereg.prefix_frames,
        fps=prereg.fps,
        calibrated=False,
    )

    # Run all 4 prepare adapters.
    droid_samples = prepare_droid(
        source_dir=raw_root / "droid",
        output_root=prepared_root,
        prereg_path=prereg_path,
        manifest_out=prepared_root / "droid_all.json",
    )
    robonet_samples = prepare_robonet(
        source_dir=raw_root / "robonet",
        output_root=prepared_root,
        prereg_path=prereg_path,
        manifest_out=prepared_root / "robonet_all.json",
    )
    oxe_samples = prepare_oxe(
        source_dir=raw_root / "oxe",
        subset="bridge",
        output_root=prepared_root,
        prereg_path=prereg_path,
        manifest_out=prepared_root / "oxe_all.json",
    )
    stage2_yamls = prepare_robomimic_stage2(source_dir=raw_root / "robomimic", output_dir=stage2_tasks_dir)

    all_samples = droid_samples + robonet_samples + oxe_samples
    split_paths = build_splits(
        all_samples,
        dataset_name=dataset_name,
        output_dir=manifests_dir,
        prereg_path=prereg_path,
        seed=42,
        update_preregistration=update_preregistration,
    )

    # 4. Negative test fixtures (stored under prepared_root/negative_cases/, NOT locked in prereg).
    neg_dir = prepared_root / "negative_cases"
    neg_dir.mkdir(parents=True, exist_ok=True)
    # (a) Cross-split group leakage
    s_a = all_samples[0].model_copy(update={"sample_id": "leak_a", "split": "dev"})
    s_b = all_samples[1].model_copy(
        update={
            "sample_id": "leak_b",
            "split": "test",
            "source_episode_group": s_a.source_episode_group,
        }
    )
    neg_group_path = neg_dir / "neg_cross_group_leak.json"
    neg_group_path.write_text(
        DatasetSplitManifest(dataset_name="neg_group", split="all", samples=[s_a, s_b]).model_dump_json(indent=2),
        encoding="utf-8",
    )

    # (b) Prefix over-frame leakage (points prefix_video_path at raw un-sliced full video).
    raw_full_video = raw_root / "droid" / "droid_ep_00" / "exterior_1.mp4"
    s_over = all_samples[0].model_copy(
        update={"sample_id": "overframe_a", "prefix_video_path": str(raw_full_video.resolve())}
    )
    neg_over_path = neg_dir / "neg_prefix_overframe.json"
    neg_over_path.write_text(
        DatasetSplitManifest(dataset_name="neg_over", split="all", samples=[s_over]).model_dump_json(indent=2),
        encoding="utf-8",
    )

    # (c) hidden_gt path leakage in raw manifest JSON.
    bad_raw_item = all_samples[0].model_dump(mode="json")
    bad_raw_item["sample_id"] = "hidden_leak_a"
    bad_raw_item["prefix_video_path"] = bad_raw_item["hidden_gt_video_path"]
    neg_hidden_path = neg_dir / "neg_hidden_gt_leak.json"
    neg_hidden_path.write_text(
        json.dumps({"version": 1, "dataset_name": "neg_hidden", "split": "all", "seed": 42, "samples": [bad_raw_item]}, indent=2),
        encoding="utf-8",
    )

    return {
        "total_samples": len(all_samples),
        "splits": {k: str(v) for k, v in split_paths.items()},
        "stage2_tasks": [str(p) for p in stage2_yamls],
        "negative_cases": {
            "cross_group_leak": str(neg_group_path),
            "prefix_overframe": str(neg_over_path),
            "hidden_gt_leak": str(neg_hidden_path),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate offline Stage 1 & Stage 2 fixtures.")
    parser.add_argument("--raw-root", type=Path, default=Path("data_raw/offline_fixtures"))
    parser.add_argument("--prepared-root", type=Path, default=Path("data_prepared/stage1"))
    parser.add_argument("--manifests-dir", type=Path, default=Path("benchmarks/video_manifests"))
    parser.add_argument("--stage2-tasks-dir", type=Path, default=Path("benchmarks/stage2_tasks"))
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREG_PATH)
    parser.add_argument("--dataset-name", type=str, default="offline_stage1")
    parser.add_argument("--no-update-prereg", action="store_true")
    args = parser.parse_args()

    result = generate_offline_fixtures(
        raw_root=args.raw_root,
        prepared_root=args.prepared_root,
        manifests_dir=args.manifests_dir,
        stage2_tasks_dir=args.stage2_tasks_dir,
        prereg_path=args.preregistration,
        dataset_name=args.dataset_name,
        update_preregistration=not args.no_update_prereg,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
