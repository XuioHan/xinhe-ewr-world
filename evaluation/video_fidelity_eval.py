"""Real-video visual, motion, relative-trajectory, and anti-toy complexity fidelity evaluator."""

from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image
from pydantic import BaseModel, ConfigDict


def _box_filter_2d(img: np.ndarray, size: int = 7) -> np.ndarray:
    """Pure-NumPy fast 2D mean box filter using integral image with reflect padding."""
    r = size // 2
    padded = np.pad(img.astype(np.float64), ((r, r), (r, r)), mode="reflect")
    h, w = img.shape
    cs = np.zeros((padded.shape[0] + 1, padded.shape[1] + 1), dtype=np.float64)
    cs[1:, 1:] = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    k = 2 * r + 1
    total = cs[k : k + h, k : k + w] - cs[:h, k : k + w] - cs[k : k + h, :w] + cs[:h, :w]
    return total / float(k * k)


class VisualPairMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    frame_count: int
    mean_ssim: float
    mean_rgb_mae: float
    quadrant_color_corr: float
    motion_centroid_err_norm: float
    motion_region_iou: float
    real_motion_vector_xy: tuple[float, float]
    sim_motion_vector_xy: tuple[float, float]
    worst_quadrants: list[str]


class VideoFidelityReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    passed: bool
    reasons: list[str]
    prefix_metrics: VisualPairMetrics
    suffix_metrics: VisualPairMetrics | None = None
    relative_ee_xy_rmse: float | None = None
    complexity: dict[str, Any]
    initial_max_penetration: float
    max_penetration: float
    constraint_violation_rate: float
    replay_max_diff: float


def _resize_rgb_f32(frames: list[np.ndarray] | np.ndarray, size_hw: tuple[int, int] = (144, 192)) -> np.ndarray:
    h, w = size_hw
    arr_list: list[np.ndarray] = []
    for f in frames:
        im = Image.fromarray(np.asarray(f, dtype=np.uint8))
        if im.size != (w, h):
            im = im.resize((w, h), Image.Resampling.BILINEAR)
        arr_list.append(np.asarray(im, dtype=np.float32) / 255.0)
    return np.stack(arr_list, axis=0)


def _frame_ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Fast windowed SSIM on RGB images converted to luminance [0, 1]."""
    la = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    lb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    mu_a = _box_filter_2d(la, size=7)
    mu_b = _box_filter_2d(lb, size=7)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b
    sig_a2 = np.maximum(0.0, _box_filter_2d(la * la, size=7) - mu_a2)
    sig_b2 = np.maximum(0.0, _box_filter_2d(lb * lb, size=7) - mu_b2)
    sig_ab = _box_filter_2d(la * lb, size=7) - mu_ab
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / np.maximum(den, 1e-8)))


def _quadrant_color_metrics(real_f: np.ndarray, sim_f: np.ndarray, grid: int = 4) -> tuple[float, list[str]]:
    """Compare mean RGB across a 4x4 spatial grid to measure object color & placement alignment."""
    n, h, w, _ = real_f.shape
    rm = real_f.mean(axis=0)
    sm = sim_f.mean(axis=0)
    ch, cw = h // grid, w // grid
    rv: list[float] = []
    sv: list[float] = []
    cell_errs: list[tuple[float, str]] = []
    for r in range(grid):
        for c in range(grid):
            rc = rm[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw].mean(axis=(0, 1))
            sc = sm[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw].mean(axis=(0, 1))
            rv.extend(rc.tolist())
            sv.extend(sc.tolist())
            err = float(np.mean(np.abs(rc - sc)))
            vtag = f"r{r}c{c}(real={np.round(rc,2).tolist()},sim={np.round(sc,2).tolist()},mae={err:.2f})"
            cell_errs.append((err, vtag))
    a = np.asarray(rv, dtype=np.float64)
    b = np.asarray(sv, dtype=np.float64)
    corr = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))
    worst = [lbl for _, lbl in sorted(cell_errs, key=lambda x: x[0], reverse=True)[:4]]
    return corr, worst


def _motion_centroids(clip: np.ndarray) -> tuple[list[tuple[float, float]], list[np.ndarray]]:
    """Return per-step normalized (x, y) motion centroids and binary active masks."""
    t, h, w, _ = clip.shape
    ys, xs = np.mgrid[0:h, 0:w]
    cents: list[tuple[float, float]] = []
    masks: list[np.ndarray] = []
    for i in range(1, t):
        diff = np.mean(np.abs(clip[i] - clip[i - 1]), axis=-1)
        thr = max(0.035, float(np.percentile(diff, 88)))
        mask = diff >= thr
        masks.append(mask)
        wmap = np.where(mask, diff, 0.0)
        tot = float(wmap.sum())
        if tot > 1e-5:
            cx = float((xs * wmap).sum() / tot) / max(1, w - 1)
            cy = float((ys * wmap).sum() / tot) / max(1, h - 1)
        else:
            cx, cy = 0.5, 0.5
        cents.append((cx, cy))
    return cents, masks


def evaluate_video_pair(
    real_frames: list[np.ndarray] | np.ndarray,
    sim_frames: list[np.ndarray] | np.ndarray,
    *,
    size_hw: tuple[int, int] = (144, 192),
) -> VisualPairMetrics:
    n = min(len(real_frames), len(sim_frames))
    if n <= 0:
        raise ValueError("evaluate_video_pair requires at least 1 overlapping frame")
    rf = _resize_rgb_f32(real_frames[:n], size_hw=size_hw)
    sf = _resize_rgb_f32(sim_frames[:n], size_hw=size_hw)

    ssims = [_frame_ssim(rf[i], sf[i]) for i in range(n)]
    mae = float(np.mean(np.abs(rf - sf)))
    qcorr, worst_q = _quadrant_color_metrics(rf, sf, grid=4)

    if n >= 2:
        rc, rmasks = _motion_centroids(rf)
        sc, smasks = _motion_centroids(sf)
        c_errs = [float(np.hypot(a[0] - b[0], a[1] - b[1])) for a, b in zip(rc, sc)]
        ious = []
        for rm, sm in zip(rmasks, smasks):
            union = float(np.logical_or(rm, sm).sum())
            inter = float(np.logical_and(rm, sm).sum())
            ious.append(inter / union if union > 0 else 1.0)
        rv_xy = (round(rc[-1][0] - rc[0][0], 4), round(rc[-1][1] - rc[0][1], 4))
        sv_xy = (round(sc[-1][0] - sc[0][0], 4), round(sc[-1][1] - sc[0][1], 4))
        mc_err = float(np.sqrt(np.mean(np.square(c_errs))))
        m_iou = float(np.mean(ious))
    else:
        rv_xy = (0.0, 0.0)
        sv_xy = (0.0, 0.0)
        mc_err = 0.0
        m_iou = 0.0

    return VisualPairMetrics(
        frame_count=n,
        mean_ssim=float(np.mean(ssims)),
        mean_rgb_mae=mae,
        quadrant_color_corr=qcorr,
        motion_centroid_err_norm=mc_err,
        motion_region_iou=m_iou,
        real_motion_vector_xy=rv_xy,
        sim_motion_vector_xy=sv_xy,
        worst_quadrants=worst_q,
    )


def evaluate_relative_xy_trajectory(
    gt_ee_xyz: list[list[float]],
    sim_ee_xyz: list[list[float]],
) -> float | None:
    """Origin-aligned relative XY trajectory RMSE (ignores constant frame offset & z noise)."""
    n = min(len(gt_ee_xyz), len(sim_ee_xyz))
    if n < 2:
        return None
    g = np.asarray(gt_ee_xyz[:n], dtype=np.float64)[:, :2]
    s = np.asarray(sim_ee_xyz[:n], dtype=np.float64)[:, :2]
    g_rel = g - g[0]
    s_rel = s - s[0]
    diff = s_rel - g_rel
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def evaluate_hf_fidelity_gate(
    *,
    label: str,
    prefix_metrics: VisualPairMetrics,
    suffix_metrics: VisualPairMetrics | None,
    relative_ee_xy_rmse: float | None,
    complexity: dict[str, Any],
    initial_max_penetration: float,
    max_penetration: float,
    constraint_violation_rate: float,
    replay_max_diff: float,
    min_robot_geoms: int = 12,
    min_enclosure_geoms: int = 4,
    min_mean_parts: float = 2.5,
    min_total_geoms: int = 28,
    min_suffix_ssim: float = 0.30,
    min_suffix_color_corr: float = 0.85,
) -> VideoFidelityReport:
    """Strict anti-toy + physics + real-video visual/motion fidelity gate."""
    reasons: list[str] = []
    if int(complexity.get("robot_geom_count", 0)) < min_robot_geoms:
        reasons.append(
            f"toy robot: robot_geom_count={complexity.get('robot_geom_count', 0)} (< {min_robot_geoms})"
        )
    if int(complexity.get("enclosure_geom_count", 0)) < min_enclosure_geoms:
        reasons.append(
            f"missing bin/table enclosure: enclosure_geom_count={complexity.get('enclosure_geom_count', 0)} (< {min_enclosure_geoms})"
        )
    if float(complexity.get("mean_parts_per_object", 0.0)) < min_mean_parts:
        reasons.append(
            f"oversimplified single-box objects: mean_parts_per_object={float(complexity.get('mean_parts_per_object', 0.0)):.2f} (< {min_mean_parts})"
        )
    if int(complexity.get("total_scene_geoms", 0)) < min_total_geoms:
        reasons.append(
            f"low scene richness: total_scene_geoms={complexity.get('total_scene_geoms', 0)} (< {min_total_geoms})"
        )
    if initial_max_penetration > 0.002:
        reasons.append(f"initial penetration {initial_max_penetration*1000:.1f}mm (> 2.0mm)")
    if constraint_violation_rate > 0.02:
        reasons.append(f"constraint_violation_rate {constraint_violation_rate:.4f} (> 0.02)")
    if replay_max_diff >= 1e-9:
        reasons.append(f"replay non-determinism max_diff={replay_max_diff:.2e}")
    if suffix_metrics is not None:
        if suffix_metrics.mean_ssim < min_suffix_ssim:
            reasons.append(f"held-out suffix SSIM {suffix_metrics.mean_ssim:.3f} (< {min_suffix_ssim})")
        if suffix_metrics.quadrant_color_corr < min_suffix_color_corr:
            reasons.append(
                f"held-out suffix 4x4 color corr {suffix_metrics.quadrant_color_corr:.3f} (< {min_suffix_color_corr})"
            )

    return VideoFidelityReport(
        label=label,
        passed=(len(reasons) == 0),
        reasons=reasons,
        prefix_metrics=prefix_metrics,
        suffix_metrics=suffix_metrics,
        relative_ee_xy_rmse=relative_ee_xy_rmse,
        complexity=complexity,
        initial_max_penetration=initial_max_penetration,
        max_penetration=max_penetration,
        constraint_violation_rate=constraint_violation_rate,
        replay_max_diff=replay_max_diff,
    )
