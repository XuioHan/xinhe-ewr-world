"""Hardened Future-World Judge (H10_HF): dynamic foreground fidelity, temporal kinematics,
perturbed-init physics robustness, anti-reward-hacking audits, and composite grading.

Strictly post-hoc evaluation module — NEVER imported by prompt builders or prefix loops
for future-frame access. Perturbed-init physics robustness (`verify_perturbed_robustness`)
uses ONLY MuJoCo forward physics (ZERO future frames) so it CAN be used inside prefix loops.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict

from evaluation.video_fidelity_eval import (
    VisualPairMetrics,
    _box_filter_2d,
    _resize_rgb_f32,
    evaluate_video_pair,
)
from harness.hf_constants import (
    JUDGE_ANTI_CHEAT_TOLERANCE_MAX_M,
    MAX_INIT_PENETRATION_MM,
    MAX_PEAK_FUTURE_PENETRATION_MM,
    MIN_DR_SUCCESS_RATE,
    MIN_DRAWER_DISPLACEMENT_M,
    MIN_INIT_GAP_M,
    MIN_LIFT_DISPLACEMENT_M,
    MIN_TARGET_DISPLACEMENT_M,
)
from sim.high_fidelity import HighFidelitySceneSpec, HighFidelityWorld


class DynamicVisualMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    full_ssim: float
    full_color_corr: float
    full_rgb_mae: float
    foreground_ssim: float
    foreground_rgb_mae: float
    edge_structure_corr: float = 0.0
    color_hist_similarity: float = 0.0
    end_state_ssim: float = 0.0
    end_state_color_corr: float = 0.0
    end_state_edge_corr: float = 0.0
    swept_activity_iou: float
    quartile_centroid_rmse: float
    worst_quartile_centroid_err: float
    motion_direction_cosine: float
    temporal_energy_corr: float
    real_active_pixel_ratio: float
    sim_active_pixel_ratio: float


class PhysicsRobustnessMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    nominal_task_success: bool
    perturbed_trials: int
    perturbed_success_count: int
    perturbed_success_rate: float
    rl_ready: bool
    replay_max_diff: float
    initial_penetration_mm: float
    peak_future_penetration_mm: float
    constraint_violation_rate: float
    end_object_speed_mps: float
    max_abs_qvel: float
    nontrivial_displacement_ok: bool
    tolerance_not_inflated_ok: bool
    nontrivial_init_gap_ok: bool
    end_state_settled_ok: bool
    initial_visual_clip_mm: float = 0.0
    peak_rollout_visual_clip_mm: float = 0.0
    visual_clip_passed: bool = True
    end_state_semantics_ok: bool = True
    semantic_anomalies: list[str] = []
    anti_cheat_passed: bool
    anti_cheat_failures: list[str]


class FutureWorldJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    grade: str  # S | A | B | C | FAIL
    composite_score: float  # 0..100
    visual_dynamics_score: float  # 0..100
    real_video_grounding_score: float = 0.0  # 0..100
    physics_robustness_score: float  # 0..100
    semantic_complexity_score: float  # 0..100
    passed_strict_gate: bool
    hard_gate_failures: list[str]
    grounding_gate_failures: list[str] = []
    soft_warnings: list[str]
    robot_match: bool | None = None
    skill_match: bool | None = None
    scene_archetype_match: bool | None = None
    dynamic_visual: DynamicVisualMetrics
    physics_robustness: PhysicsRobustnessMetrics
    complexity: dict[str, Any]


def compute_sobel_edge_map(img_rgb_f32: np.ndarray) -> np.ndarray:
    """Compute smoothed Sobel edge-magnitude map on a float32 [0,1] RGB image (pure NumPy)."""
    gray = 0.299 * img_rgb_f32[..., 0] + 0.587 * img_rgb_f32[..., 1] + 0.114 * img_rgb_f32[..., 2]
    p = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    mag = np.sqrt(gx * gx + gy * gy + 1e-12)
    # Mild 3x3 smoothing makes contour correlation tolerant to 2-3px alignment shift while punishing wrong angles/objects
    return _box_filter_2d(mag, size=3)


def compute_edge_structure_corr(a_f32: np.ndarray, b_f32: np.ndarray) -> float:
    """Pearson correlation of Sobel structural edge maps between two [0,1] RGB frames."""
    ea = compute_sobel_edge_map(a_f32)
    eb = compute_sobel_edge_map(b_f32)
    za = ea - float(np.mean(ea))
    zb = eb - float(np.mean(eb))
    denom = float(np.linalg.norm(za) * np.linalg.norm(zb))
    if denom <= 1e-8:
        return 0.0
    return float(np.clip(np.sum(za * zb) / denom, -1.0, 1.0))


def compute_color_hist_similarity(a_f32: np.ndarray, b_f32: np.ndarray, bins: int = 16) -> float:
    """Global + 2x2 spatial RGB Bhattacharyya histogram overlap in [0, 1]."""
    def _bhatt_rgb(x: np.ndarray, y: np.ndarray) -> float:
        sims = []
        for ch in range(3):
            hx, _ = np.histogram(x[..., ch], bins=bins, range=(0.0, 1.0))
            hy, _ = np.histogram(y[..., ch], bins=bins, range=(0.0, 1.0))
            px = hx.astype(np.float64) / max(1.0, float(hx.sum()))
            py = hy.astype(np.float64) / max(1.0, float(hy.sum()))
            sims.append(float(np.sum(np.sqrt(px * py))))
        return float(np.mean(sims))

    g_sim = _bhatt_rgb(a_f32, b_f32)
    h, w, _ = a_f32.shape
    hm, wm = max(1, h // 2), max(1, w // 2)
    q_sims = [
        _bhatt_rgb(a_f32[:hm, :wm], b_f32[:hm, :wm]),
        _bhatt_rgb(a_f32[:hm, wm:], b_f32[:hm, wm:]),
        _bhatt_rgb(a_f32[hm:, :wm], b_f32[hm:, :wm]),
        _bhatt_rgb(a_f32[hm:, wm:], b_f32[hm:, wm:]),
    ]
    return float(np.clip(0.50 * g_sim + 0.50 * float(np.mean(q_sims)), 0.0, 1.0))


def _masked_ssim(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    """Windowed SSIM averaged strictly over active foreground pixels (immune to static background padding)."""
    la = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    lb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
    mu_a = _box_filter_2d(la, size=7)
    mu_b = _box_filter_2d(lb, size=7)
    sig_a2 = np.maximum(0.0, _box_filter_2d(la * la, size=7) - mu_a * mu_a)
    sig_b2 = np.maximum(0.0, _box_filter_2d(lb * lb, size=7) - mu_b * mu_b)
    sig_ab = _box_filter_2d(la * lb, size=7) - mu_a * mu_b
    c1, c2 = 0.01**2, 0.03**2
    ssim_map = ((2.0 * mu_a * mu_b + c1) * (2.0 * sig_ab + c2)) / np.maximum(
        (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a2 + sig_b2 + c2), 1e-8
    )
    if int(np.sum(mask)) < 16:
        return float(np.mean(ssim_map))
    return float(np.mean(ssim_map[mask]))


def evaluate_dynamic_visual_future(
    real_future_frames: list[np.ndarray] | np.ndarray,
    sim_future_frames: list[np.ndarray] | np.ndarray,
    *,
    real_anchor_frame: np.ndarray | None = None,
    sim_anchor_frame: np.ndarray | None = None,
    size_hw: tuple[int, int] = (144, 192),
) -> DynamicVisualMetrics:
    """Hardened visual & temporal-dynamics evaluator isolating foreground motion from static background."""
    n = min(len(real_future_frames), len(sim_future_frames))
    if n < 2:
        raise ValueError("evaluate_dynamic_visual_future requires at least 2 future frames")
    rf = _resize_rgb_f32(real_future_frames[:n], size_hw=size_hw)
    sf = _resize_rgb_f32(sim_future_frames[:n], size_hw=size_hw)
    base_m: VisualPairMetrics = evaluate_video_pair(real_future_frames[:n], sim_future_frames[:n], size_hw=size_hw)

    r_ref = _resize_rgb_f32([real_anchor_frame], size_hw=size_hw)[0] if real_anchor_frame is not None else rf[0]
    s_ref = _resize_rgb_f32([sim_anchor_frame], size_hw=size_hw)[0] if sim_anchor_frame is not None else sf[0]

    # Cumulative foreground change maps relative to t_cut anchor
    r_chg = np.max(np.mean(np.abs(rf - r_ref[None, ...]), axis=-1), axis=0)
    s_chg = np.max(np.mean(np.abs(sf - s_ref[None, ...]), axis=-1), axis=0)
    r_thr = max(0.055, float(np.percentile(r_chg, 84)))
    s_thr = max(0.055, float(np.percentile(s_chg, 84)))
    m_real = r_chg >= r_thr
    m_sim = s_chg >= s_thr
    m_union = np.logical_or(m_real, m_sim)
    union_cnt = float(np.sum(m_union))
    inter_cnt = float(np.sum(np.logical_and(m_real, m_sim)))
    swept_iou = (inter_cnt / union_cnt) if union_cnt > 1e-6 else 0.0

    # Foreground-only SSIM, RGB MAE, Sobel edge structure correlation, and color histogram overlap
    pick = sorted(set(int(round(x)) for x in np.linspace(0, n - 1, min(n, 12))))
    fg_ssims = [_masked_ssim(rf[i], sf[i], m_union) for i in pick]
    edge_corrs = [compute_edge_structure_corr(rf[i], sf[i]) for i in pick]
    hist_sims = [compute_color_hist_similarity(rf[i], sf[i]) for i in pick]
    if int(np.sum(m_union)) >= 16:
        fg_mae = float(np.mean([np.mean(np.abs(rf[i][m_union] - sf[i][m_union])) for i in pick]))
    else:
        fg_mae = float(base_m.mean_rgb_mae)

    # Strict End-State Visual Match (final real frame vs final autonomous simulated frame!)
    end_pair = evaluate_video_pair([real_future_frames[n - 1]], [sim_future_frames[n - 1]], size_hw=size_hw)
    end_ssim = float(end_pair.mean_ssim)
    end_cc = float(end_pair.quadrant_color_corr)
    end_edge = compute_edge_structure_corr(rf[-1], sf[-1])

    # 4-quartile temporal motion centroid trajectory + net displacement direction cosine
    h, w = size_hw
    ys, xs = np.mgrid[0:h, 0:w]
    xn = xs / max(1.0, float(w - 1))
    yn = ys / max(1.0, float(h - 1))

    def _seg_centroid(clip: np.ndarray, ref: np.ndarray, lo: int, hi: int) -> np.ndarray:
        seg = clip[lo:hi]
        if len(seg) == 0:
            return np.array([0.5, 0.5], dtype=np.float64)
        dmap = np.mean(np.abs(seg - ref[None, ...]), axis=(0, 3))
        thr = max(0.035, float(np.percentile(dmap, 88)))
        wmap = np.where(dmap >= thr, dmap, 0.0)
        tot = float(np.sum(wmap))
        if tot <= 1e-6:
            return np.array([0.5, 0.5], dtype=np.float64)
        return np.array([float(np.sum(wmap * xn) / tot), float(np.sum(wmap * yn) / tot)], dtype=np.float64)

    edges = [int(round(x)) for x in np.linspace(0, n, 5)]
    r_q: list[np.ndarray] = []
    s_q: list[np.ndarray] = []
    q_errs: list[float] = []
    for qi in range(4):
        lo = min(n - 1, edges[qi])
        hi = max(lo + 1, min(n, edges[qi + 1]))
        rc = _seg_centroid(rf, r_ref, lo, hi)
        sc = _seg_centroid(sf, s_ref, lo, hi)
        r_q.append(rc)
        s_q.append(sc)
        q_errs.append(float(np.linalg.norm(rc - sc)))

    rv = r_q[-1] - r_q[0]
    sv = s_q[-1] - s_q[0]
    rn, sn = float(np.linalg.norm(rv)), float(np.linalg.norm(sv))
    if rn > 0.015 and sn > 0.015:
        dir_cos = float(np.clip(np.dot(rv, sv) / (rn * sn), -1.0, 1.0))
    elif rn <= 0.015 and sn <= 0.015:
        dir_cos = 0.5
    else:
        dir_cos = 0.0

    # Temporal motion energy profile correlation
    r_eng = np.mean(np.abs(rf[1:] - rf[:-1]), axis=(1, 2, 3))
    s_eng = np.mean(np.abs(sf[1:] - sf[:-1]), axis=(1, 2, 3))
    if len(r_eng) >= 4:
        k_win = np.ones(min(3, len(r_eng)), dtype=np.float64)
        k_win /= k_win.sum()
        r_sm = np.convolve(r_eng, k_win, mode="same")
        s_sm = np.convolve(s_eng, k_win, mode="same")
        rc_z = r_sm - float(np.mean(r_sm))
        sc_z = s_sm - float(np.mean(s_sm))
        denom = float(np.linalg.norm(rc_z) * np.linalg.norm(sc_z))
        temp_corr = float(np.clip(np.dot(rc_z, sc_z) / denom, -1.0, 1.0)) if denom > 1e-8 else 0.0
    else:
        temp_corr = 0.0

    return DynamicVisualMetrics(
        full_ssim=round(float(base_m.mean_ssim), 4),
        full_color_corr=round(float(base_m.quadrant_color_corr), 4),
        full_rgb_mae=round(float(base_m.mean_rgb_mae), 4),
        foreground_ssim=round(float(np.mean(fg_ssims)), 4),
        foreground_rgb_mae=round(fg_mae, 4),
        edge_structure_corr=round(float(np.mean(edge_corrs)), 4),
        color_hist_similarity=round(float(np.mean(hist_sims)), 4),
        end_state_ssim=round(end_ssim, 4),
        end_state_color_corr=round(end_cc, 4),
        end_state_edge_corr=round(end_edge, 4),
        swept_activity_iou=round(float(swept_iou), 4),
        quartile_centroid_rmse=round(float(np.sqrt(np.mean(np.square(q_errs)))), 4),
        worst_quartile_centroid_err=round(float(max(q_errs)), 4),
        motion_direction_cosine=round(dir_cos, 4),
        temporal_energy_corr=round(temp_corr, 4),
        real_active_pixel_ratio=round(float(np.mean(m_real)), 4),
        sim_active_pixel_ratio=round(float(np.mean(m_sim)), 4),
    )


def verify_perturbed_robustness(
    spec: HighFidelitySceneSpec,
    *,
    prefix_actions: list[list[float]] | None = None,
    future_duration_sec: float | None = None,
    n_trials: int = 5,
    seed: int = 101,
) -> dict[str, Any]:
    """Domain-randomization robustness audit across perturbed initial poses, mass & friction (ZERO future frames!)."""
    rng = np.random.default_rng(seed)
    tp = spec.task_program
    dur = float(future_duration_sec if future_duration_sec is not None else (tp.horizon_sec if tp is not None else 3.0))
    # Cap simulation horizon at 5.0s for fast DR trials while keeping exact controller phase pacing
    eval_dur = min(dur, 4.5)
    p_acts = prefix_actions or []

    successes = 0
    trial_logs: list[dict[str, Any]] = []
    base_world = HighFidelityWorld(spec)
    tname = base_world._resolve_target_name()

    for ti in range(n_trials):
        p_spec = copy.deepcopy(spec)
        dx = float(rng.uniform(-0.012, 0.012))
        dy = float(rng.uniform(-0.012, 0.012))
        dyaw = float(rng.uniform(-12.0, 12.0))
        mass_scale = float(rng.uniform(0.88, 1.12))
        fric_scale = float(rng.uniform(0.85, 1.15))

        has_drawer_step = tp is not None and (
            tp.skill_type in ("close_drawer", "open_drawer")
            or any(st.skill_type in ("close_drawer", "open_drawer") for st in tp.skill_steps)
        )
        if has_drawer_step and p_spec.drawer_cabinet is not None:
            dq_jit = float(rng.uniform(-0.015, 0.015))
            lo, hi = p_spec.drawer_cabinet.slide_range
            p_spec.drawer_cabinet.init_qpos = float(np.clip(p_spec.drawer_cabinet.init_qpos + dq_jit, max(lo + 0.05, 0.08), hi - 0.005))
        elif tname is not None:
            for o in p_spec.objects:
                if o.name == tname and o.movable:
                    nx, ny = float(o.init_pos[0]) + dx, float(o.init_pos[1]) + dy
                    # If target starts inside a hollow container, keep jitter inside cavity so we don't spawn inside wall!
                    for c in p_spec.containers:
                        d0 = math.hypot(float(o.init_pos[0]) - float(c.init_pos[0]), float(o.init_pos[1]) - float(c.init_pos[1]))
                        inner_r = float(c.outer_radius - c.wall_thickness)
                        if d0 < inner_r:
                            dn = math.hypot(nx - float(c.init_pos[0]), ny - float(c.init_pos[1]))
                            max_r = max(0.005, inner_r - 0.016)
                            if dn > max_r and dn > 1e-6:
                                nx = float(c.init_pos[0]) + (nx - float(c.init_pos[0])) * (max_r / dn)
                                ny = float(c.init_pos[1]) + (ny - float(c.init_pos[1])) * (max_r / dn)
                    o.init_pos = (nx, ny, float(o.init_pos[2]))
                    o.init_euler_deg = (
                        float(o.init_euler_deg[0]),
                        float(o.init_euler_deg[1]),
                        float(o.init_euler_deg[2]) + dyaw,
                    )
                    o.mass = float(np.clip(o.mass * mass_scale, 0.08, 10.0))
                    o.friction = (
                        float(np.clip(o.friction[0] * fric_scale, 0.25, 2.0)),
                        float(o.friction[1]),
                        float(o.friction[2]),
                    )
                    break

        w_t = HighFidelityWorld(p_spec)
        out_t = w_t.rollout_autonomous_task(p_acts, future_duration_sec=eval_dur, future_fps=10.0, render=False, check_replay=False)
        ok = bool(out_t["task_success"]) and float(out_t["constraint_violation_rate"]) <= 0.05
        if ok:
            successes += 1
        trial_logs.append(
            {
                "trial": ti,
                "success": ok,
                "disp_m": float(out_t["target_displacement_m"]),
                "drw_disp_m": float(out_t["drawer_displacement_m"]),
                "max_pen_mm": round(float(out_t["max_penetration"]) * 1000.0, 2),
            }
        )

    return {
        "n_trials": n_trials,
        "success_count": successes,
        "success_rate": round(successes / max(1, n_trials), 4),
        "trials": trial_logs,
    }


def judge_future_world(
    *,
    label: str,
    spec: HighFidelitySceneSpec,
    real_future_frames: list[np.ndarray] | np.ndarray,
    sim_future_frames: list[np.ndarray] | np.ndarray,
    auto_out: dict[str, Any],
    rl_readiness: dict[str, Any],
    prefix_actions: list[list[float]] | None = None,
    real_anchor_frame: np.ndarray | None = None,
    sim_anchor_frame: np.ndarray | None = None,
    expected_robot: str | None = None,
    expected_skill: str | tuple[str, ...] | list[str] | None = None,
    expected_scene_style: str | None = None,
    n_robustness_trials: int = 5,
    perturbed_result: dict[str, Any] | None = None,
) -> FutureWorldJudgment:
    """Run the hardened H10_HF future-world evaluation suite and issue a strict S/A/B/C/FAIL verdict."""
    dyn = evaluate_dynamic_visual_future(
        real_future_frames,
        sim_future_frames,
        real_anchor_frame=real_anchor_frame,
        sim_anchor_frame=sim_anchor_frame,
    )

    world = HighFidelityWorld(spec)
    world.reset(0)
    tp = spec.task_program
    tname = world._resolve_target_name()

    # Anti-cheat & non-triviality checks
    anti_cheat_failures: list[str] = []
    tol_ok = True
    if tp is not None and tp.skill_type in ("pick_and_place", "push_object"):
        if float(tp.goal_tolerance) > JUDGE_ANTI_CHEAT_TOLERANCE_MAX_M:
            tol_ok = False
            anti_cheat_failures.append(f"inflated_goal_tolerance:{tp.goal_tolerance:.3f}m>{JUDGE_ANTI_CHEAT_TOLERANCE_MAX_M:.3f}m")
    if tp is not None and tp.skill_steps:
        for si, st in enumerate(tp.skill_steps):
            if st.skill_type in ("pick_and_place", "push_object") and st.goal_tolerance is not None:
                if float(st.goal_tolerance) > JUDGE_ANTI_CHEAT_TOLERANCE_MAX_M:
                    tol_ok = False
                    anti_cheat_failures.append(
                        f"inflated_step_{si}_goal_tolerance:{st.goal_tolerance:.3f}m>{JUDGE_ANTI_CHEAT_TOLERANCE_MAX_M:.3f}m"
                    )

    init_gap_ok = True
    if tp is not None:
        if tp.skill_type == "close_drawer":
            if spec.drawer_cabinet is None or float(spec.drawer_cabinet.init_qpos) < 0.095:
                init_gap_ok = False
                anti_cheat_failures.append("trivial_drawer_already_almost_closed")
        elif tp.skill_type in ("pick_and_place", "push_object") and tname is not None:
            t0 = np.asarray(world.data.xpos[world._obj_body_ids[tname]], dtype=np.float64)
            g0 = world._resolve_goal_pos()
            d0 = float(np.linalg.norm(t0[:2] - g0[:2]))
            if d0 < MIN_INIT_GAP_M:
                init_gap_ok = False
                anti_cheat_failures.append(f"trivial_init_gap:{d0:.3f}m<{MIN_INIT_GAP_M:.3f}m")

    disp_ok = True
    if tp is not None:
        if tp.skill_type in ("close_drawer", "open_drawer"):
            if float(auto_out.get("drawer_displacement_m", 0.0)) < MIN_DRAWER_DISPLACEMENT_M:
                disp_ok = False
                anti_cheat_failures.append(f"low_drawer_disp:{auto_out.get('drawer_displacement_m', 0.0):.3f}m")
        elif tp.skill_type == "pick_up":
            if float(auto_out.get("target_displacement_m", 0.0)) < MIN_LIFT_DISPLACEMENT_M:
                disp_ok = False
                anti_cheat_failures.append(f"low_lift_disp:{auto_out.get('target_displacement_m', 0.0):.3f}m")
        else:
            if float(auto_out.get("target_displacement_m", 0.0)) < MIN_TARGET_DISPLACEMENT_M:
                disp_ok = False
                anti_cheat_failures.append(f"low_target_disp:{auto_out.get('target_displacement_m', 0.0):.3f}m")

    # End-state settling speed from last 2 recorded positions (10 fps -> dt=0.1s)
    end_speed = 0.0
    if tname is not None and auto_out.get("object_positions", {}).get(tname):
        pts = auto_out["object_positions"][tname]
        if len(pts) >= 2:
            end_speed = float(np.linalg.norm(np.asarray(pts[-1]) - np.asarray(pts[-2]))) * 10.0
    settled_ok = end_speed <= 0.20
    if not settled_ok:
        anti_cheat_failures.append(f"unsettled_end_speed:{end_speed:.3f}m/s>0.20")

    init_pen_mm = float(auto_out.get("initial_max_penetration", 0.0)) * 1000.0
    peak_pen_mm = float(auto_out.get("max_penetration", 0.0)) * 1000.0
    if init_pen_mm > MAX_INIT_PENETRATION_MM:
        anti_cheat_failures.append(f"init_penetration:{init_pen_mm:.2f}mm>{MAX_INIT_PENETRATION_MM:.1f}mm")
    if peak_pen_mm > MAX_PEAK_FUTURE_PENETRATION_MM:
        anti_cheat_failures.append(f"peak_future_penetration:{peak_pen_mm:.2f}mm>{MAX_PEAK_FUTURE_PENETRATION_MM:.1f}mm")

    # H15_HF Hard Gate 1: Trajectory-wide visual interpenetration audit (structures/walls/arm across t=0..T_end!)
    vclip = auto_out.get("visual_clip_audit")
    if vclip is None:
        vclip = world.audit_visual_interpenetration()
    initial_visual_clip_mm = float(vclip.get("max_initial_visual_clip_mm", vclip.get("max_visual_clip_mm", 0.0)))
    peak_rollout_visual_clip_mm = float(vclip.get("peak_rollout_visual_clip_mm", vclip.get("max_visual_clip_mm", 0.0)))
    visual_clip_ok = bool(vclip.get("passed", True))
    if not visual_clip_ok:
        for cp in list(vclip.get("clip_pairs", []))[:3]:
            t_s = float(cp.get("time_s", 0.0))
            t_tag = f"@t={t_s:.1f}s" if t_s > 0.0 else ""
            anti_cheat_failures.append(
                f"visual_interpenetration:{cp.get('geom_a')}_vs_{cp.get('geom_b')}({float(cp.get('overlap_mm', 0.0)):.1f}mm{t_tag})"
            )
        if not vclip.get("clip_pairs"):
            anti_cheat_failures.append(f"visual_interpenetration:peak={peak_rollout_visual_clip_mm:.1f}mm")

    # H15_HF Hard Gate 2: Semantic end-state audit (catches unstable stacking on bottles/cans, height mismatch, floating!)
    sem_aud = auto_out.get("end_state_audit")
    if sem_aud is None:
        obj_pos_hist = auto_out.get("object_positions") or {}
        end_map = {nm: traj[-1] for nm, traj in obj_pos_hist.items() if traj}
        sem_aud = world.audit_end_state_semantics(end_obj_positions=end_map if end_map else None)
    sem_anoms = list(sem_aud.get("anomalies", []))
    sem_ok = bool(sem_aud.get("passed", True))
    if not sem_ok:
        anti_cheat_failures.extend(sem_anoms)

    rob = perturbed_result if perturbed_result is not None else verify_perturbed_robustness(
        spec,
        prefix_actions=prefix_actions,
        future_duration_sec=len(sim_future_frames) / 10.0,
        n_trials=n_robustness_trials,
    )
    max_qvel = float(np.max(np.abs(world.data.qvel))) if world.data.qvel.size else 0.0

    phys = PhysicsRobustnessMetrics(
        nominal_task_success=bool(auto_out.get("task_success", False)),
        perturbed_trials=int(rob["n_trials"]),
        perturbed_success_count=int(rob["success_count"]),
        perturbed_success_rate=float(rob["success_rate"]),
        rl_ready=bool(rl_readiness.get("ready_for_rl", False)),
        replay_max_diff=float(auto_out.get("replay_max_diff", 1.0)),
        initial_penetration_mm=round(init_pen_mm, 2),
        peak_future_penetration_mm=round(peak_pen_mm, 2),
        constraint_violation_rate=float(auto_out.get("constraint_violation_rate", 1.0)),
        end_object_speed_mps=round(end_speed, 4),
        max_abs_qvel=round(max_qvel, 4),
        nontrivial_displacement_ok=disp_ok,
        tolerance_not_inflated_ok=tol_ok,
        nontrivial_init_gap_ok=init_gap_ok,
        end_state_settled_ok=settled_ok,
        initial_visual_clip_mm=round(initial_visual_clip_mm, 2),
        peak_rollout_visual_clip_mm=round(peak_rollout_visual_clip_mm, 2),
        visual_clip_passed=visual_clip_ok,
        end_state_semantics_ok=sem_ok,
        semantic_anomalies=sem_anoms,
        anti_cheat_passed=(len(anti_cheat_failures) == 0),
        anti_cheat_failures=anti_cheat_failures,
    )

    # --- Compute 3 sub-scores (0..100) + dedicated Real-Video Grounding Score (H11_HF) ---
    # 1. Visual Dynamics & Real-Video Grounding Score (prevents physics-only score padding!)
    dir_norm = 0.5 * (dyn.motion_direction_cosine + 1.0)
    temp_norm = 0.5 * (dyn.temporal_energy_corr + 1.0)
    q_score = max(0.0, 1.0 - dyn.quartile_centroid_rmse * 2.2)
    fg_ssim_norm = float(np.clip(dyn.foreground_ssim / 0.48, 0.0, 1.0))
    full_ssim_norm = float(np.clip(dyn.full_ssim / 0.45, 0.0, 1.0))
    end_ssim_norm = float(np.clip(dyn.end_state_ssim / 0.45, 0.0, 1.0))
    cc_norm = float(np.clip((dyn.full_color_corr - 0.65) / 0.35, 0.0, 1.0))
    edge_norm = float(np.clip(max(0.0, dyn.edge_structure_corr) / 0.42, 0.0, 1.0))
    hist_norm = float(np.clip((dyn.color_hist_similarity - 0.35) / 0.55, 0.0, 1.0))
    iou_norm = float(np.clip(dyn.swept_activity_iou / 0.40, 0.0, 1.0))
    mae_norm = float(np.clip(1.0 - dyn.foreground_rgb_mae * 2.2, 0.0, 1.0))
    vis_score = 100.0 * (
        0.13 * full_ssim_norm
        + 0.16 * fg_ssim_norm
        + 0.14 * edge_norm
        + 0.11 * hist_norm
        + 0.10 * end_ssim_norm
        + 0.08 * cc_norm
        + 0.10 * iou_norm
        + 0.08 * q_score
        + 0.05 * dir_norm
        + 0.02 * temp_norm
        + 0.03 * mae_norm
    )
    grounding_score = 100.0 * (
        0.24 * edge_norm
        + 0.20 * hist_norm
        + 0.20 * end_ssim_norm
        + 0.18 * fg_ssim_norm
        + 0.18 * cc_norm
    )

    # 2. Physics & DR Robustness Score
    pen_score = float(np.clip(1.0 - max(0.0, peak_pen_mm - 1.5) / 8.0, 0.0, 1.0))
    det_score = 1.0 if phys.replay_max_diff < 1e-12 else 0.0
    phys_score = 100.0 * (
        0.20 * float(phys.nominal_task_success)
        + 0.28 * phys.perturbed_success_rate
        + 0.14 * float(phys.rl_ready)
        + 0.10 * float(phys.anti_cheat_passed)
        + 0.08 * float(phys.visual_clip_passed)
        + 0.08 * float(phys.end_state_semantics_ok)
        + 0.06 * pen_score
        + 0.06 * det_score
    )

    # 3. Semantic Alignment & Scene Complexity Score
    comp = auto_out.get("complexity", {})
    geom_norm = float(np.clip(int(comp.get("total_scene_geoms", 0)) / 50.0, 0.0, 1.0))
    parts_norm = float(np.clip(float(comp.get("mean_parts_per_object", 0.0)) / 5.0, 0.0, 1.0))
    robot_match = (spec.robot.robot_style == expected_robot) if expected_robot else None
    if expected_skill is None:
        skill_match = None
    elif isinstance(expected_skill, (tuple, list, set)):
        skill_match = (tp.skill_type in expected_skill) if tp else False
    else:
        skill_match = (tp.skill_type == expected_skill) if tp else False
    scene_archetype_match = (spec.enclosure.scene_style == expected_scene_style) if expected_scene_style else None
    rob_s = 1.0 if (robot_match is None or robot_match) else 0.0
    sk_s = 1.0 if (skill_match is None or skill_match) else 0.0
    arch_s = 1.0 if (scene_archetype_match is None or scene_archetype_match) else 0.0
    sem_score = 100.0 * (0.24 * rob_s + 0.30 * sk_s + 0.16 * arch_s + 0.18 * geom_norm + 0.12 * parts_norm)

    # H11_HF: visual/real-video grounding carries primary weight (45%), preventing physics-only padding!
    composite = 0.45 * vis_score + 0.35 * phys_score + 0.20 * sem_score

    # --- Hard Gates (Physics + Real-Video Grounding) & Warnings ---
    hard_fails: list[str] = []
    grounding_fails: list[str] = []
    warnings: list[str] = []

    # Physics & Solvability Hard Gates
    if not phys.nominal_task_success:
        hard_fails.append("nominal_task_failed")
    if not phys.rl_ready:
        hard_fails.append("rl_readiness_failed")
    if phys.perturbed_success_rate < MIN_DR_SUCCESS_RATE:
        hard_fails.append(f"brittle_physics_dr:{phys.perturbed_success_count}/{phys.perturbed_trials}<{int(MIN_DR_SUCCESS_RATE*100)}%")
    if phys.replay_max_diff >= 1e-9:
        hard_fails.append(f"nondeterministic_replay:{phys.replay_max_diff:.2e}")
    if not phys.anti_cheat_passed:
        hard_fails.extend(phys.anti_cheat_failures)
    if skill_match is False:
        hard_fails.append(f"wrong_predicted_skill:{tp.skill_type if tp else 'none'}!={expected_skill}")
    if int(comp.get("total_scene_geoms", 0)) < 28:
        hard_fails.append(f"toy_scene_geoms:{comp.get('total_scene_geoms', 0)}<28")

    # H11_HF Real-Video Grounding Hard Gates (world MUST visually & structurally match the real video!)
    if scene_archetype_match is False:
        grounding_fails.append(f"hallucinated_scene_archetype:{spec.enclosure.scene_style}!={expected_scene_style}")
    if vis_score < 52.0:
        grounding_fails.append(f"low_visual_dynamics_score:{vis_score:.1f}<52.0")
    if dyn.full_color_corr < 0.85:
        grounding_fails.append(f"poor_color_layout_corr:{dyn.full_color_corr:.3f}<0.85")
    if dyn.full_rgb_mae > 0.28:
        grounding_fails.append(f"high_rgb_mae:{dyn.full_rgb_mae:.3f}>0.28")
    if dyn.edge_structure_corr < 0.14:
        grounding_fails.append(f"poor_edge_structure_corr:{dyn.edge_structure_corr:.3f}<0.14")
    if dyn.end_state_color_corr < 0.82:
        grounding_fails.append(f"poor_end_state_color_corr:{dyn.end_state_color_corr:.3f}<0.82")
    if dyn.swept_activity_iou < 0.10:
        grounding_fails.append(f"low_swept_activity_iou:{dyn.swept_activity_iou:.3f}<0.10")
    if dyn.quartile_centroid_rmse > 0.36:
        grounding_fails.append(f"high_motion_centroid_rmse:{dyn.quartile_centroid_rmse:.3f}>0.36")

    all_hard_fails = hard_fails + grounding_fails

    if dyn.foreground_ssim < 0.22:
        warnings.append(f"low_foreground_ssim:{dyn.foreground_ssim:.3f}")
    if dyn.edge_structure_corr < 0.22:
        warnings.append(f"moderate_edge_structure_corr:{dyn.edge_structure_corr:.3f}")
    if dyn.color_hist_similarity < 0.58:
        warnings.append(f"moderate_color_hist_sim:{dyn.color_hist_similarity:.3f}")
    if dyn.motion_direction_cosine < 0.15:
        warnings.append(f"weak_motion_direction_cos:{dyn.motion_direction_cosine:.3f}")
    if phys.perturbed_success_rate < 1.0:
        warnings.append(f"nonperfect_dr_robustness:{phys.perturbed_success_count}/{phys.perturbed_trials}")
    if robot_match is False:
        warnings.append(f"robot_mismatch:{spec.robot.robot_style}!={expected_robot}")

    # H13_HF: surface relative-proportion warnings without falsely failing physics gates
    from harness.hf_resilience import audit_scene_proportions
    for pw in audit_scene_proportions(spec):
        warnings.append(f"proportion:{pw}")

    passed_strict = len(all_hard_fails) == 0 and composite >= 68.0
    if len(all_hard_fails) > 0 or composite < 58.0:
        grade = "FAIL"
    elif composite >= 82.0 and vis_score >= 70.0 and len(warnings) <= 1:
        grade = "S"
    elif composite >= 74.0 and vis_score >= 60.0:
        grade = "A"
    elif composite >= 66.0:
        grade = "B"
    else:
        grade = "C"

    return FutureWorldJudgment(
        label=label,
        grade=grade,
        composite_score=round(composite, 2),
        visual_dynamics_score=round(vis_score, 2),
        real_video_grounding_score=round(grounding_score, 2),
        physics_robustness_score=round(phys_score, 2),
        semantic_complexity_score=round(sem_score, 2),
        passed_strict_gate=passed_strict,
        hard_gate_failures=all_hard_fails,
        grounding_gate_failures=grounding_fails,
        soft_warnings=warnings,
        robot_match=robot_match,
        skill_match=skill_match,
        scene_archetype_match=scene_archetype_match,
        dynamic_visual=dyn,
        physics_robustness=phys,
        complexity=comp,
    )
