"""Closed-loop multimodal visual-critique General Harness (H13_HF) strictly grounded on prefix frames."""

from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from adapters.base import ModelProviderAdapter
from adapters.json_utils import extract_json_text
from evaluation.future_world_judge import (
    compute_color_hist_similarity,
    compute_edge_structure_corr,
    compute_sobel_edge_map,
    verify_perturbed_robustness,
)
from evaluation.video_fidelity_eval import VisualPairMetrics, evaluate_video_pair
from harness.adaptive_prompt import AdaptivePromptRouter, PromptRoutingDecision
from harness.hf_constants import (
    GOAL_TOLERANCE_DEFAULT_M,
    GOAL_TOLERANCE_MAX_GENERAL_M,
    GOAL_TOLERANCE_MAX_PUSH_M,
    GRIPPER_OPEN_MAX_M,
    GRIPPER_OPEN_MIN_M,
    HARNESS_VERSION,
    MAX_GRASPABLE_MASS_KG,
    MIN_GRASPABLE_MASS_KG,
    PACING_GAMMA_MAX,
    PACING_GAMMA_MIN,
    REALISTIC_BOWL_POT_RADIUS_RANGE_M,
    REALISTIC_CUP_MUG_RADIUS_RANGE_M,
    WORKSPACE_MAX_XYZ,
    WORKSPACE_MIN_XYZ,
)
from harness.hf_resilience import (
    audit_scene_proportions,
    auto_calibrate_spec_on_prefix,
    auto_repair_physical_solvability,
    build_surgical_critique,
    extract_prefix_visual_blueprint,
    resilient_parse_and_repair_spec,
)
from sim.high_fidelity import HighFidelitySceneSpec, HighFidelityWorld, scene_complexity_metrics
from trajectory_harness.tracking import read_clip


def build_hf_system_prompt(autonomous_mode: bool = True) -> str:
    """Single canonical system prompt builder eliminating H6/H8/H9/H11 prompt drift."""
    wmin = list(WORKSPACE_MIN_XYZ)
    wmax = list(WORKSPACE_MAX_XYZ)
    cup_lo, cup_hi = REALISTIC_CUP_MUG_RADIUS_RANGE_M
    bowl_lo, bowl_hi = REALISTIC_BOWL_POT_RADIUS_RANGE_M
    role_line = (
        f"You are an autonomous multimodal 3D robotics MuJoCo digital-twin & future-world predictor ({HARNESS_VERSION}).\n"
        "You receive ONLY real robot video PREFIX frames (0..t_cut; NEVER unseen future frames), deterministic prefix motion cues, "
        "and a selectively routed task cue (0 words to a concise goal anchor).\n"
        if autonomous_mode
        else f"You are an expert multimodal 3D robotics MuJoCo digital-twin & task-world engineer ({HARNESS_VERSION}).\n"
        "Reconstruct a HIGH-FIDELITY 3D MuJoCo scene strictly from the REAL robot video PREFIX frames (0..t_cut), PREFIX raw actions, and task goal.\n"
    )
    prefix_block = (
        '"prefix_analysis":{"inferred_robot_and_mount":"...","inferred_workspace":"...",'
        '"visible_objects":[{"name":"...","approx_image_xy":[0.5,0.5]}],'
        '"autonomous_future_hypothesis":{"inferred_skill":"pick_and_place|pick_up|close_drawer|open_drawer|push_object",'
        '"inferred_target":"...","inferred_destination":"...","rationale_from_prefix_motion":"..."}},'
        if autonomous_mode
        else ""
    )
    return (
        role_line
        + "Reconstruct a REAL-VIDEO-GROUNDED, PHYSICALLY SOLVABLE 3D MuJoCo world matching visual framing, relative object proportions, and autonomous task dynamics:\n"
        "  (A) Embodiment & arm entry edge ('sawyer|franka|widowx|google_robot', 'back_center|back_right|back_left|right_front|top_center' — 'right_front' lower-right foreground e.g. Google Robot, 'back_right'/'back_left' behind table corner e.g. Franka, 'top_center' top edge e.g. WidowX);\n"
        "  (B) Exact workspace archetype ('open_tabletop|drawer_cabinet|enclosed_bin' — NEVER hallucinate a drawer_cabinet unless clearly visible! Use half-extents for drawer_cabinet.size e.g. [0.19,0.14,0.14]), table_shape ('rect|round'), table_yaw_deg, surface_style ('matte|wood_grain|butcher_block|mottled_gray|stovetop'), lighting, camera pose;\n"
        "  (C) Static room backdrop context in structures[] (up to 6 non-colliding box/cylinder props for dividers, side workbenches, shelves, backsplashes, floors);\n"
        "  (D) Hollow open-top containers (pots, bowls, mugs, cups) in containers[] (16-segment hollow cylinder) AND hero objects in objects[] (objects starting inside a container auto-ground on its inner floor);\n"
        "  (E) Purposeful task_program matching the prefix motion & goal cue.\n"
        "Output ONLY valid JSON matching this schema:\n"
        "{" + prefix_block +
        '"world_id":"...","scene_summary":"...",'
        '"robot":{"robot_style":"sawyer|franka|widowx|google_robot",'
        '"arm_mount_side":"back_center|back_right|back_left|right_front|top_center",'
        f'"init_ee_pos":[x,y,z],"init_ee_yaw_deg":0.0,"init_gripper_open":0.035,'
        f'"workspace_min":{json.dumps(wmin)},"workspace_max":{json.dumps(wmax)},'
        '"action_scale_xyz":[1.0,1.0,0.5],"action_axis_map":[1,2,3],"action_yaw_scale":0.6},'
        '"enclosure":{"scene_style":"enclosed_bin|open_tabletop|drawer_cabinet","table_shape":"rect|round",'
        '"surface_style":"matte|wood_grain|butcher_block|mottled_gray|stovetop","table_yaw_deg":0.0,'
        '"mat_size":[0.34,0.28,0.02],"mat_rgba":[r,g,b,1],"wall_rgba":[r,g,b,1],"rim_rgba":[r,g,b,1],'
        '"outer_table_rgba":[r,g,b,1],"sky_rgb":[r,g,b],"ambient_strength":0.44,"use_checker_floor":false,'
        '"wall_height":0.115,"wall_tilt_deg":26.0,"has_corner_tape":false,"has_side_trays":false},'
        '"drawer_cabinet":null,'
        '"containers":[{"name":"bowl","init_pos":[x,y,0.0],"outer_radius":0.056,"wall_thickness":0.005,'
        '"height":0.064,"rgba":[0.85,0.84,0.82,1],"specular":0.45,"shininess":0.45,"has_handles":false,'
        '"handle_length":0.0,"handle_yaw_deg":0.0,"segments":16}],'
        '"structures":[{"name":"back_divider","shape":"box","pos":[-0.28,0.30,0.16],"euler":[0,0,-22],'
        '"size":[0.24,0.015,0.18],"rgba":[0.56,0.44,0.32,1],"specular":0.10,"shininess":0.14}],'
        '"camera":{"pos":[0.0,-0.56,0.42],"lookat":[0.0,0.04,0.04],"fovy":48.0,"width":320,"height":240},'
        '"objects":[{"name":"id","init_pos":[x,y,z],"init_euler_deg":[0,0,0],"mass":0.14,"friction":[0.65,0.01,0.0005],'
        '"movable":true,"parts":[{"name":"p1","shape":"box|sphere|cylinder|capsule|ellipsoid","size":[sx,sy,sz],'
        '"pos":[dx,dy,dz],"euler":[rx,ry,rz],"rgba":[r,g,b,1],"specular":0.20,"shininess":0.25}]}],'
        '"task_program":{"skill_type":"pick_and_place|pick_up|close_drawer|open_drawer|push_object",'
        '"target_object":"exact_obj_name_or_null","destination_object":"exact_container_or_obj_name_or_null",'
        f'"goal_pos":[gx,gy,gz],"lift_z":0.21,"goal_tolerance":{GOAL_TOLERANCE_DEFAULT_M},"horizon_sec":5.0,'
        '"pacing_profile":"auto_prefix","skill_steps":[]},'
        '"future_motion_plan":[{"t_sec":1.0,"ee_pos":[x,y,z],"ee_yaw_deg":0.0,"gripper_open":0.032,"phase_label":"approach"}],'
        '"timestep":0.0015,"frame_skip":10}\n'
        "CANONICAL PHYSICS, REAL-VIDEO GROUNDING & PROPORTION RULES:\n"
        f"1. init_gripper_open in [{GRIPPER_OPEN_MIN_M}, {GRIPPER_OPEN_MAX_M}]m; workspace_min={wmin}, workspace_max={wmax}.\n"
        "2. Match perspective (table_yaw_deg, table_shape='round|rect') and material ('butcher_block'|'wood_grain'|'stovetop'|'matte'); add prominent room backdrop shapes in structures[].\n"
        f"3. REALISTIC RELATIVE PROPORTIONS (NO bloated cups or tiny stubs!): mugs/cups outer_radius in [{cup_lo:.3f}, {cup_hi:.3f}]m; bowls/pots outer_radius in [{bowl_lo:.3f}, {bowl_hi:.3f}]m (wall_thickness<=0.006m); pens/markers full length ~0.10-0.14m (half-len 0.05-0.07m, r=0.006-0.009m); soda cans r=0.026-0.032m, h~0.10-0.12m. Do NOT oversize container mouths!\n"
        f"4. For pick-from-container/into-container tasks: keep target movable=true, mass in [{MIN_GRASPABLE_MASS_KG}, {MAX_GRASPABLE_MASS_KG}], lift_z >= container_height + 0.11m, and place goal_pos cleanly on the destination (goal_tolerance <= {GOAL_TOLERANCE_MAX_GENERAL_M}).\n"
        f"5. For push_object / 'move X near Y': place goal_pos RIGHT BESIDE landmark Y (~0.060m clear, >=0.10m from start) with goal_tolerance <= {GOAL_TOLERANCE_MAX_PUSH_M} so the task genuinely completes!\n"
        "6. Model hero objects with 3-5 crisp sub-parts (total objects <= 6); avoid any overlapping initial objects or structures[] slicing into table_mat. For 'near/beside' tall landmarks (bottle/can), set destination_object=null and tabletop goal_pos (z~0.015m). Include self_audit={t0_clipping_checked, end_state_plausible, detected_issues} when refining. Optional: asset_preset='auto', handle_style='bar_pull|recessed_pull', skill_steps[] for multi-stage chains."
    )


def estimate_prefix_motion_pacing(
    real_prefix: np.ndarray,
    prefix_actions: list[list[float]],
    *,
    prefix_fps: float = 10.0,
    future_duration_sec: float = 3.0,
) -> dict[str, Any]:
    """Deterministically estimate motion rhythm strictly from prefix frames & prefix_actions (ZERO future access!)."""
    _ = (prefix_fps, future_duration_sec)
    arr = np.asarray(real_prefix, dtype=np.float32) / 255.0
    vis_speeds: list[float] = []
    if len(arr) >= 2:
        diffs = np.mean(np.abs(arr[1:] - arr[:-1]), axis=(1, 2, 3))
        vis_speeds = [float(x) for x in diffs]
    act_speeds = [float(np.linalg.norm(a[:3])) for a in prefix_actions if len(a) >= 3]

    # Blend normalized visual & action motion energy trends (last 35% vs first 65%)
    def _end_ratio(seq: list[float], floor: float) -> tuple[float | None, float]:
        if len(seq) < 3:
            return None, (max(seq) if seq else 0.0)
        peak = float(max(seq))
        if peak < floor:
            return None, peak
        split = max(1, int(round(len(seq) * 0.65)))
        early = float(np.mean(seq[:split]))
        late = float(np.mean(seq[split:]))
        ratio = late / max(early, floor * 0.5)
        return ratio, peak

    v_ratio, v_peak = _end_ratio(vis_speeds, floor=0.008)
    a_ratio, a_peak = _end_ratio(act_speeds, floor=0.004)
    ratios = [r for r in (v_ratio, a_ratio) if r is not None]
    motion_norm = round(float(np.clip(max(v_peak / 0.06, a_peak / 0.05), 0.0, 1.0)), 4)

    if not ratios or motion_norm < 0.10:
        # Near-static prefix: arm still needs to initiate motion -> gently back_loaded
        profile = "back_loaded"
        window = [0.05, 0.98]
        gamma = min(PACING_GAMMA_MAX, 1.14)
        end_ratio = 0.0 if motion_norm < 0.10 else 1.0
    else:
        end_ratio = float(np.mean(ratios))
        if end_ratio >= 1.25:
            profile = "front_loaded"
            window = [0.0, 0.90]
            gamma = max(PACING_GAMMA_MIN, round(float(np.clip(1.0 - 0.18 * (end_ratio - 1.0), PACING_GAMMA_MIN, 0.94)), 3))
        elif end_ratio <= 0.72:
            profile = "back_loaded"
            window = [0.04, 0.98]
            gamma = min(PACING_GAMMA_MAX, round(float(np.clip(1.0 + 0.25 * (1.0 - end_ratio), 1.06, PACING_GAMMA_MAX)), 3))
        else:
            profile = "uniform"
            window = [0.0, 1.0]
            gamma = 1.0

    return {
        "prefix_motion_norm": motion_norm,
        "end_speed_ratio": round(float(end_ratio), 4),
        "recommended_pacing_profile": profile,
        "recommended_active_window": window,
        "phase_warp_gamma": round(float(gamma), 3),
    }


_H6_SYSTEM_PROMPT = build_hf_system_prompt(autonomous_mode=False)
_H9_AUTONOMOUS_SYSTEM_PROMPT = build_hf_system_prompt(autonomous_mode=True)


def analyze_prefix_kinematics(
    real_prefix: np.ndarray,
    prefix_actions: list[list[float]],
) -> dict[str, Any]:
    """Deterministic prefix-only visual & kinematic cue extractor (ZERO future leakage!)."""
    arr = np.asarray(real_prefix, dtype=np.float32) / 255.0
    n, h, w, _ = arr.shape
    mean_luma = float(np.mean(arr))
    border_rgb = [
        round(float(np.mean(arr[0, : max(1, h // 8), :, c])), 3)
        for c in range(3)
    ]
    center_rgb = [
        round(float(np.mean(arr[0, h // 3 : 2 * h // 3, w // 3 : 2 * w // 3, c])), 3)
        for c in range(3)
    ]

    motion_start = [0.5, 0.5]
    motion_end = [0.5, 0.5]
    edge_scores = {"top": 0.0, "bottom_right": 0.0, "top_right": 0.0, "top_left": 0.0}
    if n >= 2:
        diffs = np.mean(np.abs(arr[1:] - arr[:-1]), axis=3)  # (n-1, h, w)
        yy, xx = np.mgrid[0:h, 0:w]
        xn = xx / max(1.0, float(w - 1))
        yn = yy / max(1.0, float(h - 1))

        def _centroid(dmap: np.ndarray) -> list[float]:
            thr = float(np.percentile(dmap, 92))
            mask = np.where(dmap >= max(thr, 0.015), dmap, 0.0)
            s = float(np.sum(mask))
            if s <= 1e-6:
                return [0.5, 0.5]
            return [round(float(np.sum(mask * xn) / s), 3), round(float(np.sum(mask * yn) / s), 3)]

        half = max(1, len(diffs) // 2)
        motion_start = _centroid(np.mean(diffs[:half], axis=0))
        motion_end = _centroid(np.mean(diffs[half:], axis=0))
        total_d = np.mean(diffs, axis=0)
        edge_scores["top"] = round(float(np.mean(total_d[: h // 4, w // 4 : 3 * w // 4])), 4)
        edge_scores["top_right"] = round(float(np.mean(total_d[: h // 3, 2 * w // 3 :])), 4)
        edge_scores["top_left"] = round(float(np.mean(total_d[: h // 3, : w // 3])), 4)
        edge_scores["bottom_right"] = round(float(np.mean(total_d[h // 2 :, 2 * w // 3 :])), 4)

    dx_img = round(motion_end[0] - motion_start[0], 3)
    dy_img = round(motion_end[1] - motion_start[1], 3)
    horiz = "right" if dx_img > 0.02 else ("left" if dx_img < -0.02 else "steady-x")
    vert = "down" if dy_img > 0.02 else ("up" if dy_img < -0.02 else "steady-y")
    best_edge = max(edge_scores, key=lambda k: edge_scores[k])

    act_sum = [0.0, 0.0, 0.0]
    grip_vals: list[float] = []
    for a in prefix_actions:
        if len(a) >= 3:
            act_sum[0] += float(a[0])
            act_sum[1] += float(a[1])
            act_sum[2] += float(a[2])
        if len(a) >= 5:
            grip_vals.append(float(a[-1]))
    grip_trend = "unknown"
    if grip_vals:
        if grip_vals[-1] <= 0.35 and grip_vals[0] > 0.35:
            grip_trend = "closing"
        elif grip_vals[-1] <= 0.35:
            grip_trend = "closed"
        else:
            grip_trend = "open"

    pacing = estimate_prefix_motion_pacing(real_prefix, prefix_actions)
    return {
        "mean_luma": round(mean_luma, 3),
        "border_mean_rgb": border_rgb,
        "center_mean_rgb": center_rgb,
        "prefix_motion_start_uv": motion_start,
        "prefix_motion_end_uv": motion_end,
        "prefix_motion_delta_uv": [dx_img, dy_img],
        "prefix_motion_direction_text": f"moving {horiz}, {vert} (du={dx_img:+.3f}, dv={dy_img:+.3f})",
        "most_active_arm_entry_edge": best_edge,
        "edge_activity_scores": edge_scores,
        "prefix_action_sum_xyz": [round(v, 4) for v in act_sum],
        "prefix_gripper_trend": grip_trend,
        "motion_pacing": pacing,
    }


def _extract_h9_hypothesis_and_normalize(raw_text: str) -> tuple[dict[str, Any] | None, str]:
    """Extract optional H9_HF prefix_analysis reasoning block and normalize the remaining scene spec JSON."""
    hyp: dict[str, Any] | None = None
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, dict) and isinstance(parsed.get("prefix_analysis"), dict):
            hyp = dict(parsed["prefix_analysis"])
    except Exception:
        hyp = None
    return hyp, _normalize_hf_spec_json(raw_text)


def _normalize_hf_spec_json(raw_text: str) -> str:
    """Thin delegation wrapper to canonical `resilient_parse_and_repair_spec` (eliminates 185-line duplication!)."""
    spec, _hyp, _fixes, err = resilient_parse_and_repair_spec(raw_text, fallback_world_id="hf_norm")
    if err is None and spec is not None:
        return spec.model_dump_json()
    return raw_text


def _assert_not_hidden_gt(path: Path | str) -> None:
    low = str(path).lower().replace("\\", "/")
    if "hidden_gt" in low or "future_gt" in low or "gt_states" in low:
        raise ValueError(f"ANTI-LEAKAGE VIOLATION: refused hidden_gt path in H6_HF harness: {path}")


def _img_to_b64_jpeg(arr: np.ndarray, *, max_edge: int = 384, quality: int = 85) -> str:
    im = Image.fromarray(np.asarray(arr, dtype=np.uint8))
    w, h = im.size
    if max(w, h) > max_edge:
        scale = max_edge / max(w, h)
        im = im.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_prefix_diagnostic_strip(
    real_prefix: np.ndarray,
    sim_prefix: list[np.ndarray],
    out_path: Path,
    *,
    round_idx: int,
    metrics: VisualPairMetrics,
    edge_corr: float | None = None,
    sim_auto_end_frame: np.ndarray | None = None,
    auto_end_label: str = "",
) -> Path:
    """Create a diagnostic strip (Row 1 Real Prefix | Row 2 Sim Render | Row 3 50/50 Ghost Overlay + Cyan Real / Green Sim Edges; Col 4 SIM-ONLY autonomous end)."""
    n = min(len(real_prefix), len(sim_prefix))
    pick = sorted(set([0, n // 2, n - 1]))
    extra_col = 1 if sim_auto_end_frame is not None else 0
    tw, th = 224, 168
    pad = 8
    hdr = 34
    W = pad * (len(pick) + extra_col + 1) + tw * (len(pick) + extra_col)
    H = hdr + (th + pad) * 3 + 12
    canvas = Image.new("RGB", (W, H), (16, 20, 28))
    draw = ImageDraw.Draw(canvas)
    edge_txt = f" | EdgeCorr={edge_corr:.3f}" if edge_corr is not None else ""
    draw.text(
        (pad, 9),
        f"Round {round_idx} PREFIX Backtest | SSIM={metrics.mean_ssim:.3f}{edge_txt} | "
        f"ColorCorr={metrics.quadrant_color_corr:.3f} | MAE={metrics.mean_rgb_mae:.3f} | "
        f"MotErr={metrics.motion_centroid_err_norm:.3f}",
        fill=(240, 244, 250),
    )
    for col_i, fidx in enumerate(pick):
        x = pad + col_i * (tw + pad)
        r_im = Image.fromarray(np.asarray(real_prefix[fidx], dtype=np.uint8)).resize((tw, th), Image.Resampling.BILINEAR)
        s_im = Image.fromarray(np.asarray(sim_prefix[fidx], dtype=np.uint8)).resize((tw, th), Image.Resampling.BILINEAR)
        r_f = np.asarray(r_im, dtype=np.float32) / 255.0
        s_f = np.asarray(s_im, dtype=np.float32) / 255.0
        # Row 3: 50/50 Alpha-Blend Ghost Overlay + Bright Cyan Real Edges + Bright Green Sim Edges
        ghost = 0.50 * r_f + 0.50 * s_f
        r_edge = compute_sobel_edge_map(r_f)
        s_edge = compute_sobel_edge_map(s_f)
        r_thr = max(0.14, float(np.percentile(r_edge, 87)))
        s_thr = max(0.14, float(np.percentile(s_edge, 87)))
        r_mask = r_edge >= r_thr
        s_mask = s_edge >= s_thr
        ghost[r_mask] = 0.35 * ghost[r_mask] + 0.65 * np.array([0.0, 0.90, 1.0], dtype=np.float32)
        ghost[s_mask] = 0.35 * ghost[s_mask] + 0.65 * np.array([0.22, 1.0, 0.44], dtype=np.float32)
        both = np.logical_and(r_mask, s_mask)
        ghost[both] = np.array([1.0, 1.0, 0.35], dtype=np.float32)  # yellow where real & sim edges lock!
        g_im = Image.fromarray(np.clip(ghost * 255.0, 0, 255).astype(np.uint8))
        for row_i, (im, lbl, col) in enumerate(
            (
                (r_im, f"REAL t={fidx}", (245, 198, 86)),
                (s_im, f"SIM t={fidx}", (98, 214, 152)),
                (g_im, f"GHOST+EDGE t={fidx}", (110, 232, 255)),
            )
        ):
            y = hdr + row_i * (th + pad)
            canvas.paste(im, (x, y))
            draw.rectangle([x + 2, y + 2, x + 122, y + 18], fill=(12, 15, 22))
            draw.text((x + 6, y + 4), lbl, fill=col)
    if sim_auto_end_frame is not None:
        # Pure MuJoCo self-simulation final state (ZERO real future frames!)
        x = pad + len(pick) * (tw + pad)
        y = hdr + (th + pad)
        e_im = Image.fromarray(np.asarray(sim_auto_end_frame, dtype=np.uint8)).resize((tw, th), Image.Resampling.BILINEAR)
        canvas.paste(e_im, (x, y))
        draw.rectangle([x + 2, y + 2, x + tw - 4, y + 18], fill=(12, 15, 22))
        draw.text((x + 6, y + 4), auto_end_label[:28] or "SIM AUTONOMOUS END", fill=(120, 210, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def _prefix_score(
    metrics: VisualPairMetrics,
    initial_pen: float,
    complexity: dict[str, Any],
    *,
    edge_corr: float = 0.0,
    require_arm_geoms: bool = True,
) -> float:
    """Strict prefix-only selection score (higher is better, ZERO suffix access!)."""
    pen_penalty = 5.0 * max(0.0, initial_pen - 0.002) * 10.0
    toy_penalty = 0.0
    if float(complexity.get("mean_parts_per_object", 0.0)) < 2.5:
        toy_penalty += 0.25
    if require_arm_geoms and int(complexity.get("robot_geom_count", 0)) < 12:
        toy_penalty += 0.25
    return (
        0.34 * metrics.mean_ssim
        + 0.20 * max(0.0, edge_corr)
        + 0.26 * max(0.0, metrics.quadrant_color_corr)
        + 0.14 * (1.0 - min(1.0, metrics.motion_centroid_err_norm * 2.0))
        + 0.06 * metrics.motion_region_iou
        - 0.25 * metrics.mean_rgb_mae
        - pen_penalty
        - toy_penalty
    )


def _strip_markdown_fence(text: str) -> str:
    return extract_json_text(text)


def run_h6_hf_prefix_loop(
    *,
    sample_id: str,
    prefix_video_path: Path | str | None,
    action_condition_path: Path | str | None,
    intent_text: str,
    adapter: ModelProviderAdapter,
    work_dir: Path | str,
    prefix_frames_count: int = 6,
    max_rounds: int = 3,
    max_cost_usd: float = 0.50,
    verbose: bool = True,
    scene_style_hint: str | None = None,
    robot_style_hint: str | None = None,
    arm_mount_hint: str | None = None,
    surface_style_hint: str | None = None,
    skill_hint: str | None = None,
    future_duration_sec: float = 3.0,
    prefix_fps: float = 10.0,
    real_prefix_frames: np.ndarray | None = None,
    prefix_actions_override: list[list[float]] | None = None,
    action_space_override: str | None = None,
    enforce_task_solvability: bool = True,
    autonomous_intent_mode: bool = False,
    prompt_granularity: str = "detailed",
    resilience_mode: bool = False,
    playbook_guidance: str | None = None,
    adaptive_router: AdaptivePromptRouter | None = None,
    prompt_tiers: dict[str, str] | None = None,
    system_prompt_addendum: str | None = None,
    prefix_cal_max_evals: int | None = None,
    enable_visual_clip_repair: bool = True,
    critique_extra_directives: str | None = None,
) -> dict[str, Any]:
    """Run closed-loop multimodal visual-critique + physical-solvability reconstruction strictly on prefix frames."""
    if prefix_video_path is not None:
        _assert_not_hidden_gt(prefix_video_path)
    if action_condition_path is not None:
        _assert_not_hidden_gt(action_condition_path)

    out_dir = Path(work_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if real_prefix_frames is not None:
        real_prefix = np.asarray(real_prefix_frames, dtype=np.uint8)
    else:
        if prefix_video_path is None:
            raise ValueError("Either prefix_video_path or real_prefix_frames must be provided.")
        real_prefix, _ts = read_clip(Path(prefix_video_path), width=192)
    if len(real_prefix) > prefix_frames_count:
        raise RuntimeError(
            f"Anti-leakage check failed: prefix contains {len(real_prefix)} > {prefix_frames_count} frames"
        )

    if prefix_actions_override is not None:
        prefix_actions = [list(map(float, r)) for r in prefix_actions_override[: len(real_prefix)]]
        action_space = str(action_space_override or "raw_actions")
    else:
        if action_condition_path is None:
            raise ValueError("Either action_condition_path or prefix_actions_override must be provided.")
        ac_raw = json.loads(Path(action_condition_path).read_text(encoding="utf-8"))
        prefix_actions = [list(map(float, r)) for r in ac_raw["actions"][: len(real_prefix)]]
        action_space = str(ac_raw.get("action_space", "unknown"))

    # Select up to 6 evenly spaced prefix keyframes to send to the VLM (keeps token budget clean even for 30-frame 2.0s prefixes)
    n_pref = len(real_prefix)
    if n_pref <= 6:
        shown_idxs = list(range(n_pref))
    else:
        shown_idxs = sorted(set(int(round(x)) for x in np.linspace(0, n_pref - 1, 6)))

    kin_cues = analyze_prefix_kinematics(real_prefix, prefix_actions)
    (out_dir / "prefix_kinematics.json").write_text(json.dumps(kin_cues, indent=2, ensure_ascii=False), encoding="utf-8")
    blueprint = extract_prefix_visual_blueprint(real_prefix, prefix_actions, kin_cues) if (resilience_mode or adaptive_router is not None) else None
    if blueprint is not None:
        (out_dir / "prefix_visual_blueprint.json").write_text(json.dumps(blueprint, indent=2, ensure_ascii=False), encoding="utf-8")

    # Selective / Adaptive Language Prompt Routing (H11_HF — ZERO future leakage!)
    routing_decision: PromptRoutingDecision | None = None
    active_intent = intent_text
    active_granularity = prompt_granularity
    if adaptive_router is not None:
        tiers_map = dict(prompt_tiers or {})
        if "raw_minimal" not in tiers_map and intent_text.strip():
            tiers_map["raw_minimal"] = intent_text.strip()
        resolved_model = str(getattr(adapter, "model", None) or getattr(adapter, "model_name", None) or "unknown")
        routing_decision = adaptive_router.route_initial(
            model_name=resolved_model,
            real_prefix=real_prefix,
            prefix_actions=prefix_actions,
            prompt_tiers=tiers_map,
            fallback_intent=intent_text,
            blueprint=blueprint,
        )
        active_intent = routing_decision.initial_prompt_text
        active_granularity = routing_decision.initial_prompt_tier
        (out_dir / "prompt_routing_decision.json").write_text(
            routing_decision.model_dump_json(indent=2), encoding="utf-8"
        )
        if verbose:
            print(
                f"[{HARNESS_VERSION}] Selective Prompt Router: model={routing_decision.model_name} ({routing_decision.model_tier}) | "
                f"difficulty={routing_decision.ambiguity.difficulty_level} (amb={routing_decision.ambiguity.ambiguity_score:.2f}) -> "
                f"tier={routing_decision.initial_prompt_tier} ({routing_decision.initial_word_count} words)",
                flush=True,
            )

    sys_prompt = _H9_AUTONOMOUS_SYSTEM_PROMPT if (autonomous_intent_mode or resilience_mode) else _H6_SYSTEM_PROMPT
    if system_prompt_addendum and system_prompt_addendum.strip():
        sys_prompt = sys_prompt + "\n\nEVOLVED RSI DIRECTIVES:\n" + system_prompt_addendum.strip()
    if autonomous_intent_mode or resilience_mode:
        cue_label = active_intent.strip() if active_intent.strip() else "[NONE — infer the full future task strictly from prefix visual motion & scene affordances]"
        extra_bp = (
            f"PREFIX_VISUAL_BLUEPRINT (use these exact numeric photometrics/colors & salient object UVs directly!): {json.dumps(blueprint)}\n"
            if blueprint is not None
            else f"DETERMINISTIC_PREFIX_KINEMATIC_CUES: {json.dumps(kin_cues)}\n"
        )
        pb_block = f"DISTILLED_PLAYBOOK_LESSONS:\n{playbook_guidance}\n" if playbook_guidance else ""
        prompt_text = (
            f"SAMPLE_ID: {sample_id}\n"
            f"HARNESS_MODE: {HARNESS_VERSION}\n"
            f"PROMPT_GRANULARITY: {active_granularity} (ZERO developer scene/robot/skill hints provided!)\n"
            f"COARSE_TASK_CUE: {cue_label}\n"
            f"PREFIX_FRAME_COUNT: {n_pref} (indices 0..{n_pref-1}, fps={prefix_fps:.1f}, duration={n_pref/max(prefix_fps,1e-6):.2f}s)\n"
            f"TARGET_AUTONOMOUS_FUTURE_DURATION: {future_duration_sec:.2f}s AFTER t_cut (NO future video frames shown!)\n"
            f"ACTION_SPACE: {action_space}\n"
            f"{extra_bp}"
            f"{pb_block}"
            f"PREFIX_ACTIONS_SAMPLE (shown keyframes): {json.dumps([[round(v, 4) for v in prefix_actions[i]] for i in shown_idxs if i < len(prefix_actions)])}\n"
            "Note: Every robot uses a FIXED-BASE 5-DOF articulated arm bolted to a pedestal outside the table (kinematics_mode='articulated_fixed_base').\n"
            "First populate 'prefix_analysis' to reason explicitly about the robot embodiment, arm entry side, workspace shape/surface, "
            "visible containers & objects, and your autonomous prediction of what purposeful task the robot will complete over the next "
            f"{future_duration_sec:.1f}s. Then output the complete HighFidelitySceneSpec JSON WITH a physically solvable, DR-robust task_program."
        )
    else:
        prompt_text = (
            f"SAMPLE_ID: {sample_id}\n"
            f"TASK_GOAL_INTENT: {intent_text}\n"
            f"PREFIX_FRAME_COUNT: {n_pref} (indices 0..{n_pref-1}, fps={prefix_fps:.1f}, duration={n_pref/max(prefix_fps,1e-6):.2f}s)\n"
            f"TARGET_AUTONOMOUS_FUTURE_DURATION: {future_duration_sec:.2f}s AFTER t_cut (NO future video frames shown!)\n"
            f"ACTION_SPACE: {action_space}\n"
            + (f"RECOMMENDED_SCENE_STYLE: {scene_style_hint}\n" if scene_style_hint else "")
            + (f"RECOMMENDED_SURFACE_STYLE: {surface_style_hint}\n" if surface_style_hint else "")
            + (f"RECOMMENDED_ROBOT_STYLE: {robot_style_hint}\n" if robot_style_hint else "")
            + (f"RECOMMENDED_ARM_MOUNT_SIDE: {arm_mount_hint}\n" if arm_mount_hint else "")
            + (f"RECOMMENDED_SKILL_TYPE: {skill_hint}\n" if skill_hint else "")
            + f"PREFIX_ACTIONS_SAMPLE (shown keyframes): {json.dumps([[round(v, 4) for v in prefix_actions[i]] for i in shown_idxs if i < len(prefix_actions)])}\n"
            "Inspect the exact visible robot & entry side, tabletop rotation angle & texture, hollow containers (pots/bowls in containers[]), "
            "articulated drawers (if any), and EVERY hero object. Output the complete HighFidelitySceneSpec JSON WITH a physically solvable task_program."
        )

    user_blocks: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for idx in shown_idxs:
        b64 = _img_to_b64_jpeg(real_prefix[idx], max_edge=384)
        user_blocks.append({"type": "text", "text": f"Real prefix frame t={idx} ({idx/max(prefix_fps,1e-6):.2f}s):"})
        user_blocks.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_blocks},
    ]

    best_score = -1e9
    best_spec: HighFidelitySceneSpec | None = None
    best_hypothesis: dict[str, Any] | None = None
    best_round = 0
    history: list[dict[str, Any]] = []

    for r_idx in range(1, max_rounds + 1):
        remaining = max(0.0, max_cost_usd - adapter.total_cost_usd)
        resp = None
        last_exc: Exception | None = None
        for attempt in range(1, 6):
            try:
                resp = adapter.generate(
                    role="hf_video_reconstructor" if r_idx == 1 else "hf_visual_critic_repair",
                    messages=messages,
                    json_schema=None,
                    max_tokens=4096,
                    budget_cap=remaining,
                    seed=r_idx - 1,
                )
                break
            except Exception as exc:
                last_exc = exc
                low_err = str(exc).lower()
                if attempt < 5 and any(tok in low_err for tok in ("502", "503", "504", "429", "timeout", "upstream", "connection", "unavailable")):
                    wait_s = 8 * attempt
                    if verbose:
                        print(f"[{HARNESS_VERSION}] Transient API error on round {r_idx} attempt {attempt}: {exc}; retrying in {wait_s}s...", flush=True)
                    time.sleep(wait_s)
                    continue
                raise
        if resp is None:
            raise RuntimeError(f"Adapter call failed on round {r_idx}: {last_exc}")
        parse_fixes: list[str] = []
        if resilience_mode:
            spec_or_none, hypothesis, parse_fixes, parse_err = resilient_parse_and_repair_spec(
                resp.content, fallback_world_id=sample_id
            )
            raw_text = spec_or_none.model_dump_json(indent=2) if spec_or_none is not None else resp.content
            (out_dir / f"round_{r_idx}_raw.json").write_text(raw_text, encoding="utf-8")
            if hypothesis is not None:
                (out_dir / f"round_{r_idx}_hypothesis.json").write_text(json.dumps(hypothesis, indent=2, ensure_ascii=False), encoding="utf-8")
            if spec_or_none is None:
                err_msg = f"Round {r_idx} {HARNESS_VERSION} parse error: {parse_err}"
                history.append({"round": r_idx, "error": err_msg, "parse_fixes": parse_fixes, "cost_usd": resp.cost_usd})
                if verbose:
                    print(f"[{HARNESS_VERSION}] {err_msg}", flush=True)
                messages.append({"role": "assistant", "content": resp.content[:1500]})
                messages.append({"role": "user", "content": f"PARSE_ERROR: {parse_err}\nReturn ONLY one clean JSON object matching the schema."})
                continue
            spec = spec_or_none
        else:
            hypothesis, raw_text = _extract_h9_hypothesis_and_normalize(_strip_markdown_fence(resp.content))
            (out_dir / f"round_{r_idx}_raw.json").write_text(raw_text, encoding="utf-8")
            if hypothesis is not None:
                (out_dir / f"round_{r_idx}_hypothesis.json").write_text(json.dumps(hypothesis, indent=2, ensure_ascii=False), encoding="utf-8")

            try:
                spec = HighFidelitySceneSpec.model_validate_json(raw_text)
            except Exception as exc:
                err_msg = f"Round {r_idx} HighFidelitySceneSpec schema error: {exc}"
                history.append({"round": r_idx, "error": err_msg, "cost_usd": resp.cost_usd})
                if verbose:
                    print(f"[{HARNESS_VERSION}] {err_msg}", flush=True)
                messages.append({"role": "assistant", "content": raw_text})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"SCHEMA_ERROR:\n{err_msg}\n"
                            "Fix the JSON strictly matching HighFidelitySceneSpec (exact allowed keys, no extras, "
                            "action_axis_map signed permutation of [1,2,3], >=3 parts per object, valid task_program). Return full JSON only."
                        ),
                    }
                )
                continue

        auto_fixes: list[str] = []
        cal_info: dict[str, Any] = {}
        rob_out: dict[str, Any] | None = None
        if resilience_mode:
            # 1) Zero-token deterministic physics + DR robustness pre-flight healer
            spec, auto_fixes = auto_repair_physical_solvability(
                spec,
                prefix_actions,
                future_duration_sec=future_duration_sec,
                check_dr=True,
                enable_visual_clip_repair=enable_visual_clip_repair,
            )
            # 2) Zero-token prefix-ONLY structure, camera, yaw & arm-mount micro-calibrator
            if prefix_cal_max_evals is not None:
                cal_spec, cal_info = auto_calibrate_spec_on_prefix(
                    spec, real_prefix, max_evals=int(prefix_cal_max_evals), prefix_actions=prefix_actions
                )
            else:
                cal_spec, cal_info = auto_calibrate_spec_on_prefix(spec, real_prefix, prefix_actions=prefix_actions)
            spec = cal_spec

        world = HighFidelityWorld(spec)
        sim_out = world.rollout_action_condition(prefix_actions, render=True, width=192, height=144)
        # Physics-only autonomous closed-loop task execution & RL readiness check (ZERO future GT inspection!)
        auto_out = world.rollout_autonomous_task(
            prefix_actions,
            future_duration_sec=future_duration_sec,
            future_fps=10.0,
            render=True,
            width=192,
            height=144,
            check_replay=False,
            prefix_pacing=kin_cues.get("motion_pacing"),
        )
        rl_ready = world.verify_rl_training_readiness(n_seeds=3)
        if resilience_mode:
            rob_out = verify_perturbed_robustness(
                spec, prefix_actions=prefix_actions, future_duration_sec=future_duration_sec, n_trials=3, seed=101 + r_idx
            )
        p_metrics = evaluate_video_pair(real_prefix, sim_out["frames"])
        # Compute prefix-only Sobel Edge Structure Correlation & Color Histogram Similarity (ZERO future access!)
        r0_f = np.asarray(Image.fromarray(np.asarray(real_prefix[0], dtype=np.uint8)).resize((192, 144), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        s0_f = np.asarray(sim_out["frames"][0], dtype=np.float32) / 255.0
        prefix_edge_corr = compute_edge_structure_corr(r0_f, s0_f)
        prefix_color_hist = compute_color_hist_similarity(r0_f, s0_f, bins=16)
        comp = sim_out["complexity"]
        score = _prefix_score(
            p_metrics,
            float(sim_out["initial_max_penetration"]),
            comp,
            edge_corr=prefix_edge_corr,
            require_arm_geoms=(spec.robot.embodiment_family in ("fixed_base_arm", "mobile_manipulator")),
        )
        if enforce_task_solvability:
            if bool(auto_out["task_success"]):
                score += 0.30
            else:
                score -= 0.25
            if bool(rl_ready["ready_for_rl"]):
                score += 0.15
        if rob_out is not None:
            score += 0.25 * float(rob_out["success_rate"]) - 0.15 * (1.0 - float(rob_out["success_rate"]))
        if float(auto_out["constraint_violation_rate"]) > 0.04:
            score -= 0.15
        if resilience_mode and float(auto_out.get("max_penetration", 0.0)) > 0.008:
            score -= 0.25
        vclip_aud = auto_out.get("visual_clip_audit") or world.audit_visual_interpenetration()
        end_aud = auto_out.get("end_state_audit") or world.audit_end_state_semantics()
        if not bool(vclip_aud.get("passed", True)):
            score -= 0.40
        if not bool(end_aud.get("passed", True)):
            score -= 0.40
        # H12_HF: penalize under-displaced or half-finished pushes/transports strictly from sim rollout!
        if resilience_mode and spec.task_program is not None and spec.task_program.skill_type in ("pick_and_place", "push_object"):
            if float(auto_out.get("target_displacement_m", 0.0)) < 0.075:
                score -= 0.22
            if spec.task_program.skill_type == "push_object" and float(auto_out.get("final_target_to_goal_xy_m", 0.0)) > 0.035:
                score -= 0.20

        sim_end_frame = auto_out["frames"][-1] if auto_out["frames"] else None
        end_lbl = f"SIM END ({'OK' if auto_out['task_success'] else 'FAIL'} {auto_out['phase_labels'][-1] if auto_out['phase_labels'] else ''})"
        strip_path = _build_prefix_diagnostic_strip(
            real_prefix,
            sim_out["frames"],
            out_dir / f"round_{r_idx}_prefix_compare.png",
            round_idx=r_idx,
            metrics=p_metrics,
            edge_corr=prefix_edge_corr,
            sim_auto_end_frame=sim_end_frame,
            auto_end_label=end_lbl,
        )
        (out_dir / f"round_{r_idx}_spec.json").write_text(spec.model_dump_json(indent=2), encoding="utf-8")
        (out_dir / f"round_{r_idx}_model.xml").write_text(world.mjcf_xml, encoding="utf-8")

        rec = {
            "round": r_idx,
            "prefix_score": round(score, 4),
            "prefix_ssim": round(p_metrics.mean_ssim, 4),
            "prefix_edge_corr": round(prefix_edge_corr, 4),
            "prefix_color_hist": round(prefix_color_hist, 4),
            "prefix_color_corr": round(p_metrics.quadrant_color_corr, 4),
            "prefix_rgb_mae": round(p_metrics.mean_rgb_mae, 4),
            "prefix_motion_centroid_err": round(p_metrics.motion_centroid_err_norm, 4),
            "prefix_motion_iou": round(p_metrics.motion_region_iou, 4),
            "autonomous_task_success": bool(auto_out["task_success"]),
            "rl_ready": bool(rl_ready["ready_for_rl"]),
            "rl_reasons": list(rl_ready["reasons"]),
            "dr_robustness_rate": float(rob_out["success_rate"]) if rob_out is not None else None,
            "parse_fixes": parse_fixes,
            "physics_auto_fixes": auto_fixes,
            "prefix_calibration": cal_info,
            "target_displacement_m": float(auto_out["target_displacement_m"]),
            "final_target_to_goal_xy_m": float(auto_out["final_target_to_goal_xy_m"]),
            "drawer_displacement_m": float(auto_out["drawer_displacement_m"]),
            "autonomous_violation_rate": round(float(auto_out["constraint_violation_rate"]), 4),
            "real_motion_vec_xy": p_metrics.real_motion_vector_xy,
            "sim_motion_vec_xy": p_metrics.sim_motion_vector_xy,
            "initial_max_penetration_mm": round(float(sim_out["initial_max_penetration"]) * 1000.0, 2),
            "peak_future_penetration_mm": round(float(auto_out.get("max_penetration", 0.0)) * 1000.0, 2),
            "visual_clip_mm": float(vclip_aud.get("max_visual_clip_mm", 0.0)),
            "peak_rollout_visual_clip_mm": float(vclip_aud.get("peak_rollout_visual_clip_mm", vclip_aud.get("max_visual_clip_mm", 0.0))),
            "visual_clip_passed": bool(vclip_aud.get("passed", True)),
            "end_state_semantics_ok": bool(end_aud.get("passed", True)),
            "semantic_anomalies": list(end_aud.get("anomalies", [])),
            "replay_max_diff": float(sim_out["replay_max_diff"]),
            "complexity": comp,
            "cost_usd": round(resp.cost_usd, 6),
            "prompt_tokens": int(resp.prompt_tokens),
            "completion_tokens": int(resp.completion_tokens),
            "diagnostic_strip": str(strip_path),
        }
        history.append(rec)
        if verbose:
            dr_txt = f" | DR={rob_out['success_count']}/{rob_out['n_trials']}" if rob_out is not None else ""
            fix_txt = f" | fixes={len(parse_fixes)}p/{len(auto_fixes)}h/{len(cal_info.get('applied_calibrations', []))}c" if resilience_mode else ""
            print(
                f"[{HARNESS_VERSION}] Round {r_idx}/{max_rounds}: score={score:.4f} | SSIM={p_metrics.mean_ssim:.3f} | "
                f"Edge={prefix_edge_corr:.3f} | CC={p_metrics.quadrant_color_corr:.3f} | MAE={p_metrics.mean_rgb_mae:.3f} | "
                f"task_ok={auto_out['task_success']} | rl_ok={rl_ready['ready_for_rl']}{dr_txt}{fix_txt} | "
                f"pen={rec['initial_max_penetration_mm']}/{rec['peak_future_penetration_mm']}mm | geoms={comp['total_scene_geoms']}",
                flush=True,
            )

        if score > best_score:
            best_score = score
            best_spec = spec
            best_hypothesis = hypothesis
            best_round = r_idx

        if r_idx < max_rounds:
            real_luma = float(np.mean(real_prefix) / 255.0)
            sim_luma = float(np.mean(np.stack(sim_out["frames"], axis=0)) / 255.0)
            diag_arr = np.asarray(Image.open(strip_path).convert("RGB"), dtype=np.uint8)
            diag_b64 = _img_to_b64_jpeg(diag_arr, max_edge=720, quality=88)
            prop_warns = audit_scene_proportions(spec)
            if resilience_mode:
                critique_text = build_surgical_critique(
                    round_idx=r_idx,
                    future_duration_sec=future_duration_sec,
                    p_metrics=p_metrics,
                    auto_out=auto_out,
                    rl_ready=rl_ready,
                    rob_out=rob_out,
                    real_prefix=real_prefix,
                    sim_prefix=sim_out["frames"],
                    auto_fixes=auto_fixes,
                    cal_info=cal_info,
                    prefix_edge_corr=prefix_edge_corr,
                    prefix_color_hist=prefix_color_hist,
                    proportion_warnings=prop_warns,
                    visual_clip_audit=vclip_aud,
                    end_state_audit=end_aud,
                )
                if critique_extra_directives and critique_extra_directives.strip():
                    critique_text = critique_text + "\n\nADDITIONAL EVOLVED SELF-CHECK DIRECTIVES:\n" + critique_extra_directives.strip()
            else:
                solv_hint = ""
                if not auto_out["task_success"] or not rl_ready["ready_for_rl"]:
                    solv_hint = (
                        f"CRITICAL PHYSICAL SOLVABILITY FIX NEEDED: task_success={auto_out['task_success']}, "
                        f"rl_ready={rl_ready['ready_for_rl']}, reasons={rl_ready['reasons']}, "
                        f"target_disp={auto_out['target_displacement_m']:.3f}m, final_dist_to_goal={auto_out['final_target_to_goal_xy_m']:.3f}m, "
                        f"drawer_disp={auto_out['drawer_displacement_m']:.3f}m.\n"
                        "  -> For pick_and_place: ensure target_object is movable=true, mass<=0.18, narrowest horizontal size<=0.036m, "
                        "not colliding with walls/containers, destination container in containers[] has outer_radius>=0.058m, and lift_z>=container_height+0.10.\n"
                        "  -> For close_drawer: ensure drawer_cabinet.init_qpos>=0.14 and drawer front is inside workspace_min/max.\n"
                        "  -> For push_object: ensure target_object is movable=true, goal_pos is ~0.065m beside the landmark object on the clear table.\n"
                    )
                critique_text = (
                    f"VISUAL & PHYSICS SELF-CRITIQUE (Round {r_idx} PREFIX backtest + SIM-ONLY autonomous check — NO real future frames shown):\n"
                    f"- SSIM: {p_metrics.mean_ssim:.4f} (target >= 0.40)\n"
                    f"- Edge Structure Corr: {prefix_edge_corr:.4f} (target >= 0.25)\n"
                    f"- 4x4 Quadrant Color Corr: {p_metrics.quadrant_color_corr:.4f} (target >= 0.93)\n"
                    f"- RGB MAE: {p_metrics.mean_rgb_mae:.4f} (lower better)\n"
                    f"- Brightness: real_luma={real_luma:.3f}, sim_luma={sim_luma:.3f}\n"
                    f"- Motion Centroid RMSE: {p_metrics.motion_centroid_err_norm:.4f}; real_vec={p_metrics.real_motion_vector_xy}, sim_vec={p_metrics.sim_motion_vector_xy}\n"
                    f"- Initial penetration: {rec['initial_max_penetration_mm']}mm (must be <= 2.0mm)\n"
                    f"- Autonomous full-horizon ({future_duration_sec:.1f}s) self-test: task_success={auto_out['task_success']}, rl_ready={rl_ready['ready_for_rl']}\n"
                    + solv_hint
                    + "LOOK closely at the attached diagnostic strip (Row 1=REAL, Row 2=SIM, Row 3=50/50 GHOST+EDGE Cyan=Real/Green=Sim; Col 4=SIM AUTONOMOUS END).\n"
                    "Fix the BIGGEST visual distortion (table_yaw_deg, camera framing/fovy, surface_style, lighting, structures[], arm_mount_side, hollow container shape/size, object positions) "
                    "AND make sure autonomous task_success=True & rl_ready=True! Return the COMPLETE refined HighFidelitySceneSpec JSON."
                )

            # Closed-loop Round-2 selective prompt escalation if Round 1 struggled
            if r_idx == 1 and adaptive_router is not None and routing_decision is not None:
                tiers_map = dict(prompt_tiers or {})
                if "raw_minimal" not in tiers_map and intent_text.strip():
                    tiers_map["raw_minimal"] = intent_text.strip()
                routing_decision, esc_msg = adaptive_router.maybe_escalate_round2(
                    routing_decision,
                    round1_rec=rec,
                    prompt_tiers=tiers_map,
                    fallback_intent=intent_text,
                )
                if esc_msg is not None:
                    critique_text = esc_msg + "\n\n" + critique_text
                    (out_dir / "prompt_routing_decision.json").write_text(
                        routing_decision.model_dump_json(indent=2), encoding="utf-8"
                    )
                    if verbose:
                        print(
                            f"[{HARNESS_VERSION}] Round-2 Selective Escalation: {routing_decision.initial_prompt_tier} -> "
                            f"{routing_decision.escalated_prompt_tier} (reasons={routing_decision.escalation_reasons})",
                            flush=True,
                        )
            messages.append({"role": "assistant", "content": spec.model_dump_json()})
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": critique_text},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{diag_b64}"}},
                    ],
                }
            )

    if best_spec is None:
        raise RuntimeError(f"H6_HF failed to produce a valid HighFidelitySceneSpec in {max_rounds} rounds.")

    best_world = HighFidelityWorld(best_spec)
    best_path = out_dir / "best_spec.json"
    best_xml = out_dir / "best_model.xml"
    best_path.write_text(best_spec.model_dump_json(indent=2), encoding="utf-8")
    best_xml.write_text(best_world.mjcf_xml, encoding="utf-8")
    if best_hypothesis is not None:
        (out_dir / "best_hypothesis.json").write_text(json.dumps(best_hypothesis, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "sample_id": sample_id,
        "autonomous_intent_mode": autonomous_intent_mode,
        "resilience_mode": resilience_mode,
        "prompt_granularity": active_granularity,
        "prompt_routing": routing_decision.model_dump() if routing_decision is not None else None,
        "best_round": best_round,
        "best_prefix_score": round(best_score, 4),
        "best_spec_path": str(best_path),
        "best_model_xml": str(best_xml),
        "best_hypothesis": best_hypothesis,
        "inferred_skill": best_spec.task_program.skill_type if best_spec.task_program else None,
        "inferred_robot": best_spec.robot.robot_style,
        "inferred_arm_mount": best_spec.robot.arm_mount_side,
        "inferred_scene_style": best_spec.enclosure.scene_style,
        "inferred_table_shape": best_spec.enclosure.table_shape,
        "total_cost_usd": round(adapter.total_cost_usd, 6),
        "history": history,
    }
    (out_dir / "h6_hf_prefix_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
