"""Stage 1 unified evaluator comparing predicted rollouts against isolated hidden_gt."""

from __future__ import annotations

import io
import math
import subprocess
from pathlib import Path
from typing import Any, Literal

import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field

from benchmarks.dataset_schema import (
    ContactEvent,
    HiddenGTStates,
    VideoBenchmarkSample,
    resolve_sample_path,
)
from benchmarks.preregistration import PreregistrationConfig
from sim.execution_modes import RolloutContactEvent, UnifiedRolloutRecord

PositionSpace = Literal["3d_metric", "normalized_2d"]
ComparisonType = Literal["harness_ab", "engine_ab"]


class SampleEvalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sample_id: str
    dataset_source: str
    task_family: str
    mode: str
    position_space: PositionSpace
    aligned_steps: int
    ee_pos_rmse: float
    target_pos_rmse: float
    ee_endpoint_error: float
    target_endpoint_error: float
    ee_vel_rmse: float
    target_vel_rmse: float
    contact_event_time_error_ms: float
    event_order_consistency: float
    gt_contact_count: int
    pred_contact_count: int
    constraint_violation_rate: float
    penetration_rate: float
    out_of_bounds_rate: float
    divergence_rate: float


class BatchEvalSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    sample_count: int
    position_spaces: dict[str, int]
    mean_ee_pos_rmse: float
    mean_target_pos_rmse: float
    mean_ee_endpoint_error: float
    mean_target_endpoint_error: float
    mean_ee_vel_rmse: float
    mean_target_vel_rmse: float
    mean_contact_event_time_error_ms: float
    mean_event_order_consistency: float
    mean_constraint_violation_rate: float
    mean_penetration_rate: float
    mean_out_of_bounds_rate: float
    mean_divergence_rate: float
    per_sample: list[SampleEvalResult] = Field(default_factory=list)


class ComparisonReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comparison_type: ComparisonType
    group_a: BatchEvalSummary
    group_b: BatchEvalSummary
    deltas_b_minus_a: dict[str, float]


def _rmse(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.size == 0 or gt.size == 0:
        return 0.0
    diff = pred - gt
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def _endpoint_err(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.size == 0 or gt.size == 0:
        return 0.0
    return float(np.linalg.norm(pred[-1] - gt[-1]))


def _normalize_2d(arr: np.ndarray, scale: float = 0.60) -> np.ndarray:
    if arr.size == 0:
        return arr
    xy = arr[:, :2] if arr.shape[1] >= 2 else arr
    return xy / max(scale, 1e-6)


def _dedup_events(
    events: list[tuple[float, str]],
    min_gap_s: float,
) -> list[tuple[float, str]]:
    ordered = sorted(events, key=lambda x: x[0])
    out: list[tuple[float, str]] = []
    for t, label in ordered:
        if not out or (t - out[-1][0]) >= min_gap_s or label != out[-1][1]:
            out.append((t, label))
    return out


def _canonical_pair(body_a: str, body_b: str) -> str:
    def norm(name: str) -> str:
        low = name.lower()
        if any(tok in low for tok in ("ee_", "finger_", "pusher", "gripper", "palm")):
            return "agent"
        if low.startswith("obj_") or "block" in low or "cube" in low or "toy" in low:
            return "object"
        if "table" in low:
            return "table"
        if "fixture" in low or "drawer" in low:
            return "fixture"
        return low

    pair = sorted((norm(body_a), norm(body_b)))
    return f"{pair[0]}<->{pair[1]}"


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            if a[i - 1] == b[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def _score_contacts(
    gt_events: list[ContactEvent],
    pred_events: list[RolloutContactEvent],
    *,
    time_offset_s: float,
    normal_force_threshold: float,
    tolerance_ms: float,
    min_gap_s: float,
) -> tuple[float, float, int, int]:
    gt_filtered = _dedup_events(
        [
            (float(e.timestamp), _canonical_pair(e.body_a, e.body_b))
            for e in gt_events
            if e.normal_force >= normal_force_threshold
        ],
        min_gap_s,
    )
    pred_filtered = _dedup_events(
        [
            (float(e.timestamp) - time_offset_s, _canonical_pair(e.body_a, e.body_b))
            for e in pred_events
            if e.normal_force >= normal_force_threshold and (float(e.timestamp) - time_offset_s) >= -1e-6
        ],
        min_gap_s,
    )
    if not gt_filtered and not pred_filtered:
        return 0.0, 1.0, 0, 0
    if not gt_filtered or not pred_filtered:
        return float(tolerance_ms), 0.0, len(gt_filtered), len(pred_filtered)

    used_pred: set[int] = set()
    errs_ms: list[float] = []
    for gt_t, gt_lbl in gt_filtered:
        best_idx = None
        best_err = float("inf")
        for idx, (p_t, p_lbl) in enumerate(pred_filtered):
            if idx in used_pred:
                continue
            if p_lbl != gt_lbl:
                continue
            err = abs(p_t - gt_t) * 1000.0
            if err < best_err:
                best_err = err
                best_idx = idx
        if best_idx is not None and best_err <= tolerance_ms:
            used_pred.add(best_idx)
            errs_ms.append(best_err)
        else:
            errs_ms.append(float(tolerance_ms))

    gt_labels = [lbl for _, lbl in gt_filtered]
    pred_labels = [lbl for _, lbl in pred_filtered]
    lcs = _lcs_length(gt_labels, pred_labels)
    consistency = lcs / max(len(gt_labels), len(pred_labels))
    return float(np.mean(errs_ms)), float(consistency), len(gt_filtered), len(pred_filtered)


def extract_video_motion_proxy(
    video_path: Path | str,
    *,
    fps: float = 10.0,
    max_frames: int = 10,
) -> HiddenGTStates:
    """Extract normalized 2D motion-centroid trajectory from a video-only hidden_gt clip."""
    p = Path(video_path)
    cmd = [
        get_ffmpeg_exe(),
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(p.resolve()),
        "-an",
        "-vf",
        f"fps={fps:.4f},scale=64:64",
        "-frames:v",
        str(max_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=60)
    if proc.returncode != 0 or not proc.stdout:
        return HiddenGTStates(
            fps=fps,
            timestamps=[round(i / fps, 6) for i in range(max_frames)],
            is_3d=False,
        )

    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    frame_bytes = 64 * 64 * 3
    n_frames = min(max_frames, len(raw) // frame_bytes)
    if n_frames <= 0:
        return HiddenGTStates(fps=fps, timestamps=[], is_3d=False)

    frames = raw[: n_frames * frame_bytes].reshape(n_frames, 64, 64, 3).astype(np.float64)
    ys, xs = np.mgrid[0:64, 0:64]
    centroids: list[list[float]] = []
    for i in range(n_frames):
        ref = frames[i - 1] if i > 0 else frames[min(1, n_frames - 1)]
        diff = np.mean(np.abs(frames[i] - ref), axis=-1)
        weight = np.maximum(diff - float(np.mean(diff)), 0.0)
        total = float(np.sum(weight))
        if total > 1e-6:
            cx = float(np.sum(xs * weight) / total) / 63.0
            cy = float(np.sum(ys * weight) / total) / 63.0
        else:
            cx, cy = 0.5, 0.5
        centroids.append([cx - 0.5, 0.5 - cy])

    vels: list[list[float]] = [[0.0, 0.0]]
    for i in range(1, n_frames):
        vels.append(
            [(centroids[i][0] - centroids[i - 1][0]) * fps, (centroids[i][1] - centroids[i - 1][1]) * fps]
        )

    return HiddenGTStates(
        fps=fps,
        timestamps=[round(i / fps, 6) for i in range(n_frames)],
        ee_positions=centroids,
        ee_velocities=vels,
        object_positions={},
        object_velocities={},
        is_3d=False,
        contact_events=[],
    )


def summarize_by_dataset_source(batch: BatchEvalSummary) -> dict[str, dict[str, float]]:
    """Aggregate key Stage 1 metrics grouped by dataset_source (droid/robonet/oxe/synthetic)."""
    buckets: dict[str, list[SampleEvalResult]] = {}
    for item in batch.per_sample:
        buckets.setdefault(item.dataset_source, []).append(item)
    summary: dict[str, dict[str, float]] = {}
    for src, items in sorted(buckets.items()):
        summary[src] = {
            "count": float(len(items)),
            "ee_pos_rmse": float(np.mean([x.ee_pos_rmse for x in items])),
            "contact_event_time_error_ms": float(np.mean([x.contact_event_time_error_ms for x in items])),
            "constraint_violation_rate": float(np.mean([x.constraint_violation_rate for x in items])),
        }
    return summary


def evaluate_sample(
    sample: VideoBenchmarkSample,
    rollout: UnifiedRolloutRecord,
    prereg: PreregistrationConfig,
    *,
    base_dir: Path | None = None,
) -> SampleEvalResult:
    """Score one rollout strictly against sample's isolated hidden_gt_states_path (or video proxy)."""
    gt_path = resolve_sample_path(sample.hidden_gt_states_path, base_dir)
    if gt_path is not None and gt_path.is_file():
        gt = HiddenGTStates.model_validate_json(gt_path.read_text(encoding="utf-8"))
    else:
        gt_vid = resolve_sample_path(sample.hidden_gt_video_path, base_dir)
        if gt_vid is not None and gt_vid.is_file():
            gt = extract_video_motion_proxy(gt_vid, fps=sample.fps, max_frames=sample.horizon_frames)
        else:
            gt = HiddenGTStates(
                fps=sample.fps,
                timestamps=[i / sample.fps for i in range(sample.horizon_frames)],
                ee_positions=[],
                ee_velocities=[],
                object_positions={},
                object_velocities={},
                is_3d=False,
                contact_events=[],
            )

    gt_len = len(gt.timestamps)
    pred_len = len(rollout.timestamps)

    # Align horizon window: if rollout ran over full clip (prefix + horizon), slice post-cut.
    if gt_len > 0 and pred_len >= sample.prefix_frames + gt_len:
        start_idx = sample.prefix_frames
    else:
        start_idx = 0
    aligned = max(0, min(gt_len, pred_len - start_idx))
    time_offset_s = rollout.timestamps[start_idx] if start_idx < pred_len else 0.0

    use_3d = (
        gt.is_3d
        and sample.camera_calibration.calibrated
        and bool(gt.ee_positions)
        and len(gt.ee_positions[0]) == 3
    )
    pos_space: PositionSpace = "3d_metric" if use_3d else "normalized_2d"

    if aligned > 0 and gt.ee_positions:
        p_ee = np.asarray(rollout.ee_positions[start_idx : start_idx + aligned], dtype=np.float64)
        g_ee = np.asarray(gt.ee_positions[:aligned], dtype=np.float64)
        p_ee_v = np.asarray(rollout.ee_velocities[start_idx : start_idx + aligned], dtype=np.float64)
        g_ee_v = (
            np.asarray(gt.ee_velocities[:aligned], dtype=np.float64)
            if gt.ee_velocities
            else np.zeros_like(g_ee)
        )
        if not use_3d:
            p_ee = _normalize_2d(p_ee)
            g_ee = _normalize_2d(g_ee)
            p_ee_v = _normalize_2d(p_ee_v)
            g_ee_v = _normalize_2d(g_ee_v)
        ee_rmse = _rmse(p_ee, g_ee)
        ee_ep = _endpoint_err(p_ee, g_ee)
        ee_v_rmse = _rmse(p_ee_v, g_ee_v)
    else:
        ee_rmse = ee_ep = ee_v_rmse = 0.0

    # Target object matching: prefer identical name, else first available object in each dict.
    gt_obj_key = next(iter(gt.object_positions.keys()), None)
    pred_obj_key = (
        gt_obj_key
        if (gt_obj_key is not None and gt_obj_key in rollout.object_positions)
        else next(iter(rollout.object_positions.keys()), None)
    )
    if aligned > 0 and gt_obj_key is not None and pred_obj_key is not None:
        p_obj = np.asarray(
            rollout.object_positions[pred_obj_key][start_idx : start_idx + aligned],
            dtype=np.float64,
        )
        g_obj = np.asarray(gt.object_positions[gt_obj_key][:aligned], dtype=np.float64)
        p_obj_v = np.asarray(
            rollout.object_velocities[pred_obj_key][start_idx : start_idx + aligned],
            dtype=np.float64,
        )
        g_obj_v = (
            np.asarray(gt.object_velocities[gt_obj_key][:aligned], dtype=np.float64)
            if gt_obj_key in gt.object_velocities
            else np.zeros_like(g_obj)
        )
        if not use_3d:
            p_obj = _normalize_2d(p_obj)
            g_obj = _normalize_2d(g_obj)
            p_obj_v = _normalize_2d(p_obj_v)
            g_obj_v = _normalize_2d(g_obj_v)
        obj_rmse = _rmse(p_obj, g_obj)
        obj_ep = _endpoint_err(p_obj, g_obj)
        obj_v_rmse = _rmse(p_obj_v, g_obj_v)
    else:
        obj_rmse = obj_ep = obj_v_rmse = 0.0

    contact_err_ms, order_cons, gt_cnt, pred_cnt = _score_contacts(
        gt.contact_events,
        rollout.contact_events,
        time_offset_s=time_offset_s,
        normal_force_threshold=prereg.contact_eval.normal_force_threshold,
        tolerance_ms=prereg.contact_eval.event_time_tolerance_ms,
        min_gap_s=prereg.contact_eval.min_event_gap_s,
    )

    return SampleEvalResult(
        sample_id=sample.sample_id,
        dataset_source=sample.dataset_source,
        task_family=sample.task_family,
        mode=rollout.mode,
        position_space=pos_space,
        aligned_steps=aligned,
        ee_pos_rmse=ee_rmse,
        target_pos_rmse=obj_rmse,
        ee_endpoint_error=ee_ep,
        target_endpoint_error=obj_ep,
        ee_vel_rmse=ee_v_rmse,
        target_vel_rmse=obj_v_rmse,
        contact_event_time_error_ms=contact_err_ms,
        event_order_consistency=order_cons,
        gt_contact_count=gt_cnt,
        pred_contact_count=pred_cnt,
        constraint_violation_rate=rollout.constraint_violation_rate,
        penetration_rate=rollout.penetration_rate,
        out_of_bounds_rate=rollout.out_of_bounds_rate,
        divergence_rate=rollout.divergence_rate,
    )


def evaluate_batch(
    samples: list[VideoBenchmarkSample],
    rollouts_by_id: dict[str, UnifiedRolloutRecord],
    prereg: PreregistrationConfig,
    *,
    label: str,
    base_dir: Path | None = None,
) -> BatchEvalSummary:
    results: list[SampleEvalResult] = []
    spaces: dict[str, int] = {}
    for s in samples:
        if s.sample_id not in rollouts_by_id:
            continue
        res = evaluate_sample(s, rollouts_by_id[s.sample_id], prereg, base_dir=base_dir)
        results.append(res)
        spaces[res.position_space] = spaces.get(res.position_space, 0) + 1

    def avg(attr: str) -> float:
        vals = [float(getattr(r, attr)) for r in results]
        return float(np.mean(vals)) if vals else 0.0

    return BatchEvalSummary(
        label=label,
        sample_count=len(results),
        position_spaces=spaces,
        mean_ee_pos_rmse=avg("ee_pos_rmse"),
        mean_target_pos_rmse=avg("target_pos_rmse"),
        mean_ee_endpoint_error=avg("ee_endpoint_error"),
        mean_target_endpoint_error=avg("target_endpoint_error"),
        mean_ee_vel_rmse=avg("ee_vel_rmse"),
        mean_target_vel_rmse=avg("target_vel_rmse"),
        mean_contact_event_time_error_ms=avg("contact_event_time_error_ms"),
        mean_event_order_consistency=avg("event_order_consistency"),
        mean_constraint_violation_rate=avg("constraint_violation_rate"),
        mean_penetration_rate=avg("penetration_rate"),
        mean_out_of_bounds_rate=avg("out_of_bounds_rate"),
        mean_divergence_rate=avg("divergence_rate"),
        per_sample=results,
    )


def build_comparison_report(
    group_a: BatchEvalSummary,
    group_b: BatchEvalSummary,
    *,
    comparison_type: ComparisonType,
) -> ComparisonReport:
    keys = (
        "mean_ee_pos_rmse",
        "mean_target_pos_rmse",
        "mean_ee_endpoint_error",
        "mean_target_endpoint_error",
        "mean_ee_vel_rmse",
        "mean_target_vel_rmse",
        "mean_contact_event_time_error_ms",
        "mean_event_order_consistency",
        "mean_constraint_violation_rate",
        "mean_penetration_rate",
        "mean_out_of_bounds_rate",
        "mean_divergence_rate",
    )
    deltas = {k: float(getattr(group_b, k) - getattr(group_a, k)) for k in keys}
    return ComparisonReport(
        comparison_type=comparison_type,
        group_a=group_a,
        group_b=group_b,
        deltas_b_minus_a=deltas,
    )


def render_comparison_markdown(report: ComparisonReport) -> str:
    title = (
        "Fixed Harness vs Evolved Harness"
        if report.comparison_type == "harness_ab"
        else "Animation Engine vs Physics Engine"
    )
    a = report.group_a
    b = report.group_b
    d = report.deltas_b_minus_a
    rows = [
        ("EE Position RMSE", a.mean_ee_pos_rmse, b.mean_ee_pos_rmse, d["mean_ee_pos_rmse"], ".4f"),
        ("Target Position RMSE", a.mean_target_pos_rmse, b.mean_target_pos_rmse, d["mean_target_pos_rmse"], ".4f"),
        ("EE Endpoint Error", a.mean_ee_endpoint_error, b.mean_ee_endpoint_error, d["mean_ee_endpoint_error"], ".4f"),
        ("Target Endpoint Error", a.mean_target_endpoint_error, b.mean_target_endpoint_error, d["mean_target_endpoint_error"], ".4f"),
        ("EE Velocity RMSE", a.mean_ee_vel_rmse, b.mean_ee_vel_rmse, d["mean_ee_vel_rmse"], ".4f"),
        ("Target Velocity RMSE", a.mean_target_vel_rmse, b.mean_target_vel_rmse, d["mean_target_vel_rmse"], ".4f"),
        ("Contact Event Time Error (ms)", a.mean_contact_event_time_error_ms, b.mean_contact_event_time_error_ms, d["mean_contact_event_time_error_ms"], ".2f"),
        ("Event Order Consistency", a.mean_event_order_consistency, b.mean_event_order_consistency, d["mean_event_order_consistency"], ".3f"),
        ("Constraint Violation Rate", a.mean_constraint_violation_rate, b.mean_constraint_violation_rate, d["mean_constraint_violation_rate"], ".4f"),
        ("Penetration Rate", a.mean_penetration_rate, b.mean_penetration_rate, d["mean_penetration_rate"], ".4f"),
        ("Out-of-Bounds Rate", a.mean_out_of_bounds_rate, b.mean_out_of_bounds_rate, d["mean_out_of_bounds_rate"], ".4f"),
        ("Divergence Rate", a.mean_divergence_rate, b.mean_divergence_rate, d["mean_divergence_rate"], ".4f"),
    ]
    lines = [
        f"# Stage 1 Comparison Report: {title}",
        "",
        f"- **Samples evaluated**: Group A `{a.sample_count}`, Group B `{b.sample_count}`",
        f"- **Position spaces (A / B)**: `{a.position_spaces}` / `{b.position_spaces}`",
        "",
        f"| Metric | {a.label} | {b.label} | Delta (B - A) |",
        "| --- | ---: | ---: | ---: |",
    ]
    for label, va, vb, vd, fmt in rows:
        lines.append(f"| {label} | {va:{fmt}} | {vb:{fmt}} | {vd:+{fmt}} |")

    src_a = summarize_by_dataset_source(a)
    src_b = summarize_by_dataset_source(b)
    all_srcs = sorted(set(src_a.keys()) | set(src_b.keys()))
    if len(all_srcs) > 1:
        lines.extend(
            [
                "",
                "### Breakdown by Dataset Source",
                "",
                f"| Source | Count | {a.label} EE RMSE | {b.label} EE RMSE | {a.label} Violation | {b.label} Violation |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for src in all_srcs:
            ma = src_a.get(src, {"count": 0, "ee_pos_rmse": 0.0, "constraint_violation_rate": 0.0})
            mb = src_b.get(src, {"count": 0, "ee_pos_rmse": 0.0, "constraint_violation_rate": 0.0})
            lines.append(
                f"| `{src}` | {int(mb['count'] or ma['count'])} | {ma['ee_pos_rmse']:.4f} | "
                f"{mb['ee_pos_rmse']:.4f} | {ma['constraint_violation_rate']:.4f} | {mb['constraint_violation_rate']:.4f} |"
            )

    return "\n".join(lines) + "\n"
