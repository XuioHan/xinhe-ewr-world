"""Model-Resilient General Harness Layer (H10_HF).

Designed specifically so weaker / downgraded / smaller multimodal models still produce
high-fidelity, physically solvable, domain-randomization-robust MuJoCo worlds strictly
from prefix frames (ZERO future-frame or future-action leakage!):

1. `extract_prefix_visual_blueprint`: extracts exact RGB palette, exposure/luma, 3x3 spatial
   color grid, salient colored object blobs, and prefix motion kinematics so weak VLMs do not
   have to guess raw RGB/camera floats blindly.
2. `resilient_parse_and_repair_spec`: fault-tolerant JSON recovery (comments, trailing commas,
   fences, partial truncation) + exhaustive type/range/alias coercion + fuzzy target binding.
3. `auto_repair_physical_solvability`: zero-token deterministic physics healer fixing ungraspable
   widths, narrow containers, low lift clearances, closed drawers, or inflated tolerances.
4. `auto_calibrate_spec_on_prefix`: zero-token prefix-ONLY coordinate optimization tuning
   exposure (`ambient_strength`, `mat_rgba`, `sky_rgb`) & framing (`fovy`, `camera.pos`) on
   `real_prefix[0]` in < 0.6s CPU time.
5. `build_surgical_critique`: numeric, actionable repair directives tailored for smaller models.
6. `DegradedModelWrapper`: deterministic stress wrapper simulating weak-model corruptions for
   controlled offline & online resilience verification.
"""

from __future__ import annotations

import copy
import difflib
import json
import math
import re
from typing import Any

import numpy as np

from adapters.base import AdapterResponse, ModelProviderAdapter
from adapters.json_utils import extract_json_text
from evaluation.future_world_judge import (
    compute_color_hist_similarity,
    compute_edge_structure_corr,
    verify_perturbed_robustness,
)
from evaluation.video_fidelity_eval import VisualPairMetrics, evaluate_video_pair
from harness.hf_constants import (
    CONTAINER_RADIUS_HARD_MAX_M,
    CONTAINER_RADIUS_HARD_MIN_M,
    GOAL_TOLERANCE_DEFAULT_M,
    GOAL_TOLERANCE_MAX_GENERAL_M,
    GOAL_TOLERANCE_MAX_PUSH_M,
    GOAL_TOLERANCE_MIN_M,
    GRIPPER_OPEN_MAX_M,
    GRIPPER_OPEN_MIN_M,
    HARNESS_VERSION,
    HEALER_MAX_CONTAINER_GROWTH_RATIO,
    HEALER_MIN_OBJECT_SHRINK_RATIO,
    MAX_CONTAINER_TO_TABLE_WIDTH_RATIO,
    MAX_CONTAINER_TO_TARGET_DIAMETER_RATIO,
    MAX_GRASPABLE_MASS_KG,
    MAX_INIT_PENETRATION_MM,
    MAX_PEAK_FUTURE_PENETRATION_MM,
    MIN_DR_SUCCESS_RATE,
    MIN_TARGET_MAX_SPAN_M,
)
from sim.high_fidelity import HighFidelitySceneSpec, HighFidelityWorld


# ---------------------------------------------------------------------------
# 1. Prefix-Only Visual & Photometric Blueprint Extractor (ZERO future access)
# ---------------------------------------------------------------------------

def extract_prefix_visual_blueprint(
    real_prefix: np.ndarray,
    prefix_actions: list[list[float]],
    base_kinematics: dict[str, Any],
) -> dict[str, Any]:
    """Extract numeric color, lighting, 3x3 grid, and salient color blobs strictly from prefix frames."""
    arr = np.asarray(real_prefix, dtype=np.float32) / 255.0
    f0 = arr[0]
    h, w, _ = f0.shape

    # 3x3 spatial RGB summary
    grid_3x3: dict[str, list[float]] = {}
    rh, cw = max(1, h // 3), max(1, w // 3)
    for r in range(3):
        for c in range(3):
            patch = f0[r * rh : (r + 1) * rh, c * cw : (c + 1) * cw]
            grid_3x3[f"r{r}c{c}"] = [round(float(np.mean(patch[..., ch])), 3) for ch in range(3)]

    # Recommended surface / sky / ambient estimates from prefix
    top_band = f0[: max(1, h // 5), :, :]
    lower_mid = f0[h // 3 : 5 * h // 6, w // 5 : 4 * w // 5, :]
    sky_rgb = [round(float(np.clip(np.mean(top_band[..., c]), 0.05, 0.92)), 3) for c in range(3)]
    table_rgb = [round(float(np.clip(np.median(lower_mid[..., c]), 0.06, 0.95)), 3) for c in range(3)]
    luma = float(np.mean(0.299 * f0[..., 0] + 0.587 * f0[..., 1] + 0.114 * f0[..., 2]))
    rec_ambient = round(float(np.clip(0.18 + 0.52 * luma, 0.22, 0.65)), 3)

    # Salient colored/high-contrast object blobs (helps weak VLMs localize hero objects!)
    cmax = np.max(f0, axis=-1)
    cmin = np.min(f0, axis=-1)
    sat = np.where(cmax > 0.08, (cmax - cmin) / np.maximum(cmax, 1e-5), 0.0)
    # Also include high-contrast bright/dark anomalies vs local tabletop median
    med_rgb = np.asarray(table_rgb, dtype=np.float32)[None, None, :]
    chroma_dist = np.mean(np.abs(f0 - med_rgb), axis=-1)
    salience = 0.55 * sat + 0.45 * chroma_dist

    blobs: list[dict[str, Any]] = []
    sal_work = salience.copy()
    # Ignore very top 10% border
    sal_work[: max(1, h // 10), :] = 0.0
    for _ in range(3):
        idx = int(np.argmax(sal_work))
        py, px = divmod(idx, w)
        val = float(sal_work[py, px])
        if val < 0.22:
            break
        y0, y1 = max(0, py - h // 14), min(h, py + h // 14 + 1)
        x0, x1 = max(0, px - w // 14), min(w, px + w // 14 + 1)
        blob_rgb = [round(float(np.mean(f0[y0:y1, x0:x1, c])), 3) for c in range(3)]
        # Estimate approximate normalized object bounding box strictly from prefix frame 0
        ly0, ly1 = max(0, py - h // 5), min(h, py + h // 5)
        lx0, lx1 = max(0, px - w // 5), min(w, px + w // 5)
        local_sal = salience[ly0:ly1, lx0:lx1]
        l_mask = local_sal >= max(0.18, val * 0.55)
        if np.any(l_mask):
            ys_m, xs_m = np.where(l_mask)
            bw = float(np.max(xs_m) - np.min(xs_m) + 1) / max(1.0, float(w))
            bh = float(np.max(ys_m) - np.min(ys_m) + 1) / max(1.0, float(h))
        else:
            bw, bh = 0.08, 0.08
        blobs.append(
            {
                "uv": [round(px / max(1.0, float(w - 1)), 3), round(py / max(1.0, float(h - 1)), 3)],
                "rgb": blob_rgb,
                "bbox_wh_norm": [round(bw, 3), round(bh, 3)],
                "aspect_ratio": round(bw / max(bh, 1e-4), 2),
                "salience": round(val, 3),
            }
        )
        # Suppress neighborhood to find next distinct salient object
        sy0, sy1 = max(0, py - h // 6), min(h, py + h // 6)
        sx0, sx1 = max(0, px - w // 6), min(w, px + w // 6)
        sal_work[sy0:sy1, sx0:sx1] = 0.0

    # Heuristic table shape cue: check if high-brightness center is surrounded by dark corners (round table!)
    ch6, cw6 = max(1, h // 6), max(1, w // 6)
    corner_luma = float(
        np.mean(
            [
                float(np.mean(f0[:ch6, :cw6])),
                float(np.mean(f0[:ch6, w - cw6 :])),
                float(np.mean(f0[h - ch6 :, :cw6])),
                float(np.mean(f0[h - ch6 :, w - cw6 :])),
            ]
        )
    )
    center_luma = float(np.mean(f0[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3]))
    possible_round = (center_luma - corner_luma) > 0.35 and corner_luma < 0.28

    return {
        "photometrics": {
            "mean_luma": round(luma, 3),
            "recommended_ambient_strength": rec_ambient,
            "recommended_sky_rgb": sky_rgb,
            "recommended_table_rgba": table_rgb + [1.0],
            "possible_round_table_on_dark_bg": possible_round,
        },
        "spatial_3x3_rgb": grid_3x3,
        "salient_color_blobs": blobs,
        "kinematics": base_kinematics,
    }


# ---------------------------------------------------------------------------
# 2. Fault-Tolerant JSON Recovery + Exhaustive Schema Coercion (Weak-Model Cure)
# ---------------------------------------------------------------------------

def _repair_broken_json_text(raw: str) -> tuple[str, list[str]]:
    """Recover valid JSON from common weak-LLM syntax corruptions (comments, trailing commas, fences, truncation)."""
    fixes: list[str] = []
    txt = raw.strip()
    if not txt:
        return raw, fixes

    # 1. Strip markdown code fence wrapper if present
    fence_m = re.search(r"```(?:json)?\s*([\s\S]*?)```", txt, flags=re.IGNORECASE)
    if fence_m:
        txt = fence_m.group(1).strip()
        fixes.append("stripped_markdown_fence")

    # 2. Slice strictly from outermost '{' to last '}' (never fall back to a small inner dict!)
    first_b = txt.find("{")
    if first_b >= 0:
        last_b = txt.rfind("}")
        txt = txt[first_b : last_b + 1] if last_b > first_b else txt[first_b:]

    # 3. Strip /* ... */ block comments and // single-line comments
    cleaned = re.sub(r"/\*.*?\*/", "", txt, flags=re.DOTALL)
    cleaned = re.sub(r"(?m)(^|[\s,{}\[\]])//[^\n]*$", r"\1", cleaned)
    if cleaned != txt:
        fixes.append("stripped_js_comments")
        txt = cleaned

    # 4. Replace NaN/Infinity tokens
    cleaned = re.sub(r"\b(NaN|Infinity|-Infinity)\b", "0.0", txt)
    if cleaned != txt:
        fixes.append("replaced_nonfinite_literals")
        txt = cleaned

    # 5. Remove trailing commas before } or ] (including across blank lines)
    cleaned = re.sub(r",\s*([}\]])", r"\1", txt)
    if cleaned != txt:
        fixes.append("removed_trailing_commas")
        txt = cleaned

    # Balance truncated braces/brackets if output hit max_tokens right at the end
    try:
        json.loads(txt)
        return txt, fixes
    except Exception:
        pass

    # If unbalanced quotes/braces, trim after last valid comma/brace and close stack
    stack: list[str] = []
    in_str = False
    esc = False
    for ch in txt:
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        else:
            if ch == '"':
                in_str = True
            elif ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]" and stack and stack[-1] == ch:
                stack.pop()
    if in_str:
        txt += '"'
        fixes.append("closed_unterminated_string")
    if stack:
        txt = re.sub(r",\s*$", "", txt) + "".join(reversed(stack))
        txt = re.sub(r",\s*([}\]])", r"\1", txt)
        fixes.append(f"closed_{len(stack)}_unbalanced_brackets")
    return txt, fixes


def _to_float(v: Any, default: float) -> float:
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except Exception:
        return default


def _coerce_vec(v: Any, length: int, default: list[float], lo: float = -10.0, hi: float = 10.0) -> list[float]:
    if isinstance(v, (int, float)):
        arr = [float(v)] * length
    elif isinstance(v, (list, tuple)):
        arr = [_to_float(x, default[min(i, len(default) - 1)]) for i, x in enumerate(v[:length])]
        while len(arr) < length:
            arr.append(default[len(arr)])
    else:
        arr = list(default)
    return [round(float(np.clip(x, lo, hi)), 5) for x in arr]


def _coerce_rgba(v: Any, default: list[float]) -> list[float]:
    if isinstance(v, (list, tuple)) and len(v) == 3:
        vals = [_to_float(x, 0.5) for x in v] + [1.0]
    elif isinstance(v, (list, tuple)) and len(v) >= 4:
        vals = [_to_float(x, 0.5) for x in v[:4]]
    else:
        vals = list(default)
    # Handle 0..255 RGB emitted by weak models!
    if max(vals[:3]) > 1.5:
        vals = [vals[0] / 255.0, vals[1] / 255.0, vals[2] / 255.0, vals[3] / 255.0 if vals[3] > 1.5 else vals[3]]
    return [round(float(np.clip(x, 0.0, 1.0)), 4) for x in vals]


def _coerce_axis_map(v: Any) -> list[int]:
    if isinstance(v, (list, tuple)) and len(v) == 3:
        ints = [int(round(_to_float(x, i + 1))) for i, x in enumerate(v)]
        if sorted(abs(x) for x in ints) == [1, 2, 3]:
            return ints
    return [1, 2, 3]


def resilient_parse_and_repair_spec(
    raw_text: str,
    *,
    fallback_world_id: str = "h10_world",
) -> tuple[HighFidelitySceneSpec | None, dict[str, Any] | None, list[str], str | None]:
    """Parse & deterministically coerce weak-model JSON output into a valid HighFidelitySceneSpec."""
    repaired_txt, fixes = _repair_broken_json_text(raw_text)
    try:
        obj = json.loads(repaired_txt)
    except Exception as exc:
        return None, None, fixes, f"JSON decode failed after repair: {exc}"
    if not isinstance(obj, dict):
        return None, None, fixes, "Top-level JSON is not an object"

    hyp: dict[str, Any] | None = None
    if isinstance(obj.get("prefix_analysis"), dict):
        hyp = dict(obj["prefix_analysis"])

    # Coerce top-level metadata
    world_id = str(obj.get("world_id") or fallback_world_id).strip() or fallback_world_id
    scene_summary = str(obj.get("scene_summary") or "")

    # Coerce robot
    r_in = obj.get("robot") if isinstance(obj.get("robot"), dict) else {}
    rstyle = str(r_in.get("robot_style") or r_in.get("style") or r_in.get("type") or "franka").lower().strip()
    if "google" in rstyle or "everyday" in rstyle:
        rstyle = "google_robot"
    elif "widow" in rstyle or "trossen" in rstyle:
        rstyle = "widowx"
    elif "sawyer" in rstyle or "rethink" in rstyle:
        rstyle = "sawyer"
    elif "franka" in rstyle or "panda" in rstyle:
        rstyle = "franka"
    if rstyle not in ("sawyer", "franka", "widowx", "google_robot"):
        rstyle = "franka"
        fixes.append("coerced_robot_style")

    mount = str(r_in.get("arm_mount_side") or r_in.get("mount_side") or "").lower().strip()
    if mount not in ("back_center", "back_right", "back_left", "right_front", "top_center"):
        mount = {"franka": "back_right", "google_robot": "right_front", "widowx": "top_center"}.get(rstyle, "back_center")
        fixes.append("inferred_default_arm_mount")

    g_raw = _to_float(r_in.get("init_gripper_open", 0.032), 0.032)
    if g_raw > 0.048:
        g_raw = 0.008 + 0.030 * min(1.0, max(0.0, g_raw))
        fixes.append("normalized_gripper_fraction_to_meters")
    g_raw = round(float(np.clip(g_raw, 0.004, 0.048)), 4)

    wmin = _coerce_vec(r_in.get("workspace_min"), 3, [-0.45, -0.45, 0.018], -1.0, 0.0)
    wmax = _coerce_vec(r_in.get("workspace_max"), 3, [0.45, 0.45, 0.44], 0.05, 1.2)
    wmin = [min(-0.42, wmin[0]), min(-0.42, wmin[1]), min(0.018, wmin[2])]
    wmax = [max(0.42, wmax[0]), max(0.42, wmax[1]), max(0.42, wmax[2])]

    emb_fam = str(r_in.get("embodiment_family") or ("mobile_manipulator" if rstyle == "google_robot" else "fixed_base_arm")).lower().strip()
    if emb_fam not in ("fixed_base_arm", "dexterous_hand", "quadruped", "mobile_manipulator", "none"):
        emb_fam = "fixed_base_arm"
    robot_clean = {
        "embodiment_family": emb_fam,
        "robot_style": rstyle,
        "arm_mount_side": mount,
        "kinematics_mode": "cartesian_floating" if str(r_in.get("kinematics_mode", "")).strip() == "cartesian_floating" else "articulated_fixed_base",
        "base_anchor_pos": _coerce_vec(r_in["base_anchor_pos"], 3, [0.34, 0.34, 0.0], -0.8, 0.8) if isinstance(r_in.get("base_anchor_pos"), (list, tuple)) else None,
        "use_menagerie_meshes": bool(r_in.get("use_menagerie_meshes", True)),
        "init_ee_pos": _coerce_vec(r_in.get("init_ee_pos") or r_in.get("ee_pos"), 3, [0.0, 0.0, 0.14], -0.44, 0.44),
        "init_ee_yaw_deg": round(float(np.clip(_to_float(r_in.get("init_ee_yaw_deg", 0.0), 0.0), -180.0, 180.0)), 2),
        "init_gripper_open": g_raw,
        "workspace_min": wmin,
        "workspace_max": wmax,
        "action_scale_xyz": _coerce_vec(r_in.get("action_scale_xyz"), 3, [1.0, 1.0, 0.5], 0.05, 5.0),
        "action_axis_map": _coerce_axis_map(r_in.get("action_axis_map")),
        "action_yaw_scale": round(float(np.clip(_to_float(r_in.get("action_yaw_scale", 0.6), 0.6), -3.0, 3.0)), 3),
    }

    # Coerce enclosure
    e_in = obj.get("enclosure") if isinstance(obj.get("enclosure"), dict) else {}
    sstyle = str(e_in.get("scene_style") or "open_tabletop").lower().strip()
    if sstyle not in ("enclosed_bin", "open_tabletop", "drawer_cabinet"):
        sstyle = "drawer_cabinet" if isinstance(obj.get("drawer_cabinet"), dict) else "open_tabletop"
        fixes.append("coerced_scene_style")
    tshape = str(e_in.get("table_shape") or "rect").lower().strip()
    if tshape not in ("rect", "round"):
        tshape = "round" if "circle" in tshape or "round" in tshape else "rect"
    surf = str(e_in.get("surface_style") or "matte").lower().strip()
    if surf not in ("matte", "wood_grain", "butcher_block", "mottled_gray", "stovetop"):
        if "butcher" in surf or "plank" in surf:
            surf = "butcher_block"
        elif "wood" in surf:
            surf = "wood_grain"
        elif "stove" in surf:
            surf = "stovetop"
        else:
            surf = "matte"

    sky_in = e_in.get("sky_rgb")
    if isinstance(sky_in, (list, tuple)) and len(sky_in) >= 3:
        sky_rgba = _coerce_rgba(list(sky_in[:3]) + [1.0], [0.55, 0.54, 0.52, 1.0])
        sky_rgb = sky_rgba[:3]
    else:
        sky_rgb = [0.55, 0.54, 0.52]

    enc_clean = {
        "scene_style": sstyle,
        "table_shape": tshape,
        "surface_style": surf,
        "table_yaw_deg": round(float(np.clip(_to_float(e_in.get("table_yaw_deg", 0.0), 0.0), -85.0, 85.0)), 2),
        "mat_size": _coerce_vec(e_in.get("mat_size"), 3, [0.34, 0.28, 0.02], 0.01, 1.0),
        "mat_rgba": _coerce_rgba(e_in.get("mat_rgba"), [0.55, 0.52, 0.48, 1.0]),
        "wall_rgba": _coerce_rgba(e_in.get("wall_rgba"), [0.42, 0.40, 0.38, 1.0]),
        "rim_rgba": _coerce_rgba(e_in.get("rim_rgba"), [0.35, 0.32, 0.28, 1.0]),
        "outer_table_rgba": _coerce_rgba(e_in.get("outer_table_rgba"), [0.22, 0.22, 0.24, 1.0]),
        "sky_rgb": sky_rgb,
        "ambient_strength": round(float(np.clip(_to_float(e_in.get("ambient_strength", 0.42), 0.42), 0.1, 0.9)), 3),
        "use_checker_floor": bool(e_in.get("use_checker_floor", False)),
        "wall_height": round(float(np.clip(_to_float(e_in.get("wall_height", 0.115), 0.115), 0.04, 0.30)), 4),
        "wall_tilt_deg": round(float(np.clip(_to_float(e_in.get("wall_tilt_deg", 26.0), 26.0), 0.0, 45.0)), 2),
        "has_corner_tape": bool(e_in.get("has_corner_tape", False)),
        "has_side_trays": bool(e_in.get("has_side_trays", False)),
    }

    # Coerce drawer_cabinet
    cab_clean = None
    if isinstance(obj.get("drawer_cabinet"), dict):
        c_in = obj["drawer_cabinet"]
        tier = str(c_in.get("active_tier") or "middle").lower().strip()
        if tier not in ("top", "middle", "bottom"):
            tier = "bottom" if "low" in tier else ("top" if "up" in tier else "middle")
        sr = _coerce_vec(c_in.get("slide_range"), 2, [0.0, 0.20], 0.0, 0.35)
        if sr[1] <= sr[0] + 0.05:
            sr = [0.0, 0.20]
        cab_sz = _coerce_vec(c_in.get("size"), 3, [0.19, 0.14, 0.14], 0.08, 0.45)
        # Guard against LLMs emitting full width/depth/height (e.g. 0.36, 0.32, 0.27) instead of MuJoCo half-extents!
        if max(cab_sz) > 0.25:
            cab_sz = [round(float(np.clip(x * 0.5, 0.09, 0.22)), 4) for x in cab_sz]
            fixes.append("halved_oversized_drawer_cabinet_full_to_half_extents")
        h_style = str(c_in.get("handle_style") or "bar_pull").lower().strip()
        if h_style not in ("bar_pull", "recessed_pull", "simple_box"):
            h_style = "bar_pull"
        cab_clean = {
            "base_pos": _coerce_vec(c_in.get("base_pos"), 3, [0.0, 0.14, 0.14], -0.6, 0.6),
            "size": cab_sz,
            "drawer_yaw_deg": round(float(np.clip(_to_float(c_in.get("drawer_yaw_deg", 0.0), 0.0), -60.0, 60.0)), 2),
            "cabinet_rgba": _coerce_rgba(c_in.get("cabinet_rgba"), [0.65, 0.62, 0.58, 1.0]),
            "drawer_front_rgba": _coerce_rgba(c_in.get("drawer_front_rgba"), [0.72, 0.68, 0.64, 1.0]),
            "handle_rgba": _coerce_rgba(c_in.get("handle_rgba"), [0.18, 0.18, 0.20, 1.0]),
            "active_tier": tier,
            "handle_style": h_style,
            "init_qpos": round(float(np.clip(_to_float(c_in.get("init_qpos", 0.14), 0.14), 0.0, 0.22)), 4),
            "slide_range": sr,
        }

    # Coerce containers (deduplicating names)
    conts_clean: list[dict[str, Any]] = []
    seen_conts: set[str] = set()
    if isinstance(obj.get("containers"), list):
        for ci, c_in in enumerate(obj["containers"]):
            if not isinstance(c_in, dict):
                continue
            cname = re.sub(r"[^a-zA-Z0-9_]", "_", str(c_in.get("name") or f"container_{ci}")).strip("_") or f"container_{ci}"
            if cname in seen_conts:
                cname = f"{cname}_{ci}"
            seen_conts.add(cname)
            c_preset = str(c_in.get("asset_preset") or "auto").lower().strip()
            if c_preset not in ("auto", "none", "mug", "cup", "bottle", "can", "bowl", "pot", "pan", "pen", "marker", "cloth"):
                c_preset = "auto"
            conts_clean.append(
                {
                    "name": cname,
                    "init_pos": _coerce_vec(c_in.get("init_pos") or c_in.get("pos"), 3, [0.08, 0.04, 0.0], -0.5, 0.5),
                    "outer_radius": round(float(np.clip(_to_float(c_in.get("outer_radius") or c_in.get("radius"), 0.056), CONTAINER_RADIUS_HARD_MIN_M, CONTAINER_RADIUS_HARD_MAX_M)), 4),
                    "wall_thickness": round(float(np.clip(_to_float(c_in.get("wall_thickness") or c_in.get("thickness"), 0.006), 0.003, 0.025)), 4),
                    "height": round(float(np.clip(_to_float(c_in.get("height", 0.070), 0.070), 0.018, 0.20)), 4),
                    "rgba": _coerce_rgba(c_in.get("rgba"), [0.60, 0.61, 0.63, 1.0]),
                    "specular": round(float(np.clip(_to_float(c_in.get("specular", 0.55), 0.55), 0.0, 1.0)), 3),
                    "shininess": round(float(np.clip(_to_float(c_in.get("shininess", 0.50), 0.50), 0.0, 1.0)), 3),
                    "has_handles": bool(c_in.get("has_handles", False)),
                    "handle_length": round(float(np.clip(_to_float(c_in.get("handle_length", 0.0), 0.0), 0.0, 0.22)), 4),
                    "handle_yaw_deg": round(float(np.clip(_to_float(c_in.get("handle_yaw_deg", 0.0), 0.0), -180.0, 180.0)), 2),
                    "segments": int(np.clip(int(_to_float(c_in.get("segments", 16), 16)), 8, 24)),
                    "asset_preset": c_preset,
                }
            )

    # Coerce optional static architectural structures (backdrops, dividers, side benches, shelves)
    structs_clean: list[dict[str, Any]] = []
    seen_structs: set[str] = set()
    if isinstance(obj.get("structures"), list):
        for si, s_in in enumerate(obj["structures"][:6]):
            if not isinstance(s_in, dict):
                continue
            sname = re.sub(r"[^a-zA-Z0-9_]", "_", str(s_in.get("name") or f"struct_{si}")).strip("_") or f"struct_{si}"
            if sname in seen_structs:
                sname = f"{sname}_{si}"
            seen_structs.add(sname)
            ssh = str(s_in.get("shape") or s_in.get("type") or "box").lower().strip()
            if ssh not in ("box", "cylinder"):
                ssh = "cylinder" if "cyl" in ssh else "box"
            raw_ssz = s_in.get("size")
            ssz = _coerce_vec(raw_ssz, 2, [0.06, 0.15], 0.005, 1.8) if ssh == "cylinder" else _coerce_vec(raw_ssz, 3, [0.18, 0.04, 0.18], 0.005, 1.8)
            structs_clean.append(
                {
                    "name": sname,
                    "shape": ssh,
                    "pos": _coerce_vec(s_in.get("pos") or s_in.get("init_pos"), 3, [0.0, 0.35, 0.15], -1.8, 1.8),
                    "euler": _coerce_vec(s_in.get("euler") or s_in.get("euler_deg"), 3, [0.0, 0.0, 0.0], -180.0, 180.0),
                    "size": ssz,
                    "rgba": _coerce_rgba(s_in.get("rgba"), [0.55, 0.50, 0.44, 1.0]),
                    "specular": round(float(np.clip(_to_float(s_in.get("specular", 0.14), 0.14), 0.0, 1.0)), 3),
                    "shininess": round(float(np.clip(_to_float(s_in.get("shininess", 0.18), 0.18), 0.0, 1.0)), 3),
                }
            )

    # Coerce camera
    cam_in = obj.get("camera") if isinstance(obj.get("camera"), dict) else {}
    cam_clean = {
        "pos": _coerce_vec(cam_in.get("pos"), 3, [0.0, -0.56, 0.42], -2.0, 2.0),
        "lookat": _coerce_vec(cam_in.get("lookat"), 3, [0.0, 0.04, 0.04], -1.0, 1.0),
        "fovy": round(float(np.clip(_to_float(cam_in.get("fovy", 48.0), 48.0), 25.0, 85.0)), 2),
        "width": int(np.clip(int(_to_float(cam_in.get("width", 320), 320)), 64, 640)),
        "height": int(np.clip(int(_to_float(cam_in.get("height", 240), 240)), 48, 480)),
    }

    # Coerce objects (guarantee >=1 valid object & >=1 valid part per object, unique names)
    objs_clean: list[dict[str, Any]] = []
    seen_objs: set[str] = set()
    if isinstance(obj.get("objects"), list):
        for oi, o_in in enumerate(obj["objects"][:8]):
            if not isinstance(o_in, dict):
                continue
            oname = re.sub(r"[^a-zA-Z0-9_]", "_", str(o_in.get("name") or f"obj_{oi}")).strip("_") or f"obj_{oi}"
            if oname in seen_objs:
                oname = f"{oname}_{oi}"
            seen_objs.add(oname)
            euler_in = o_in.get("init_euler_deg") or o_in.get("euler_deg")
            if euler_in is None and "yaw_deg" in o_in:
                euler_in = [0.0, 0.0, _to_float(o_in["yaw_deg"], 0.0)]
            parts_clean: list[dict[str, Any]] = []
            seen_p: set[str] = set()
            for pi, p_in in enumerate(o_in.get("parts") or []):
                if not isinstance(p_in, dict):
                    continue
                pname = re.sub(r"[^a-zA-Z0-9_]", "_", str(p_in.get("name") or f"p{pi}")).strip("_") or f"p{pi}"
                if pname in seen_p:
                    pname = f"{pname}_{pi}"
                seen_p.add(pname)
                sh = str(p_in.get("shape") or p_in.get("type") or "box").lower().strip()
                if sh not in ("box", "sphere", "cylinder", "capsule", "ellipsoid"):
                    sh = "box"
                raw_sz = p_in.get("size")
                if sh == "sphere":
                    sz = _coerce_vec(raw_sz, 1, [0.02], 0.004, 0.14)
                elif sh in ("cylinder", "capsule"):
                    sz = _coerce_vec(raw_sz, 2, [0.015, 0.03], 0.004, 0.16)
                else:
                    sz = _coerce_vec(raw_sz, 3, [0.025, 0.020, 0.015], 0.003, 0.18)
                parts_clean.append(
                    {
                        "name": pname,
                        "shape": sh,
                        "size": sz,
                        "pos": _coerce_vec(p_in.get("pos"), 3, [0.0, 0.0, 0.0], -0.25, 0.25),
                        "euler": _coerce_vec(p_in.get("euler") or p_in.get("euler_deg"), 3, [0.0, 0.0, 0.0], -180.0, 180.0),
                        "rgba": _coerce_rgba(p_in.get("rgba"), [0.55, 0.55, 0.55, 1.0]),
                        "specular": round(float(np.clip(_to_float(p_in.get("specular", 0.22), 0.22), 0.0, 1.0)), 3),
                        "shininess": round(float(np.clip(_to_float(p_in.get("shininess", 0.28), 0.28), 0.0, 1.0)), 3),
                    }
                )
            if not parts_clean:
                fixes.append(f"synthesized_default_part_for_{oname}")
                parts_clean = [{"name": "body", "shape": "box", "size": [0.02, 0.02, 0.02], "pos": [0, 0, 0], "euler": [0, 0, 0], "rgba": [0.6, 0.4, 0.3, 1.0], "specular": 0.2, "shininess": 0.25}]
            o_preset = str(o_in.get("asset_preset") or "auto").lower().strip()
            if o_preset not in ("auto", "none", "mug", "cup", "bottle", "can", "bowl", "pot", "pan", "pen", "marker", "cloth"):
                o_preset = "auto"
            objs_clean.append(
                {
                    "name": oname,
                    "init_pos": _coerce_vec(o_in.get("init_pos") or o_in.get("pos"), 3, [0.0, 0.0, 0.02], -0.5, 0.5),
                    "init_euler_deg": _coerce_vec(euler_in, 3, [0.0, 0.0, 0.0], -180.0, 180.0),
                    "mass": round(float(np.clip(_to_float(o_in.get("mass", 0.14), 0.14), 0.08, 10.0)), 4),
                    "friction": _coerce_vec(o_in.get("friction"), 3, [0.65, 0.01, 0.0005], 0.0001, 2.5),
                    "movable": bool(o_in.get("movable", True)),
                    "parts": parts_clean,
                    "asset_preset": o_preset,
                }
            )
    if not objs_clean:
        fixes.append("synthesized_fallback_object")
        objs_clean = [
            {
                "name": "target_item",
                "init_pos": [0.0, 0.0, 0.02],
                "init_euler_deg": [0.0, 0.0, 0.0],
                "mass": 0.12,
                "friction": [0.65, 0.01, 0.0005],
                "movable": True,
                "parts": [
                    {"name": "core", "shape": "box", "size": [0.018, 0.018, 0.018], "pos": [0, 0, 0], "euler": [0, 0, 0], "rgba": [0.75, 0.35, 0.25, 1.0], "specular": 0.2, "shininess": 0.25}
                ],
            }
        ]

    # Coerce task_program + fuzzy name binding (huge win for downgraded models!)
    obj_names = [o["name"] for o in objs_clean]
    cont_names = [c["name"] for c in conts_clean]

    def _fuzzy_bind(raw_name: Any, candidates: list[str]) -> str | None:
        if not raw_name or not candidates:
            return None
        s = str(raw_name).strip()
        if s in candidates:
            return s
        low = s.lower()
        for c in candidates:
            if low == c.lower() or low in c.lower() or c.lower() in low:
                fixes.append(f"fuzzy_bound_{s}_to_{c}")
                return c
        matches = difflib.get_close_matches(low, [c.lower() for c in candidates], n=1, cutoff=0.45)
        if matches:
            for c in candidates:
                if c.lower() == matches[0]:
                    fixes.append(f"fuzzy_bound_{s}_to_{c}")
                    return c
        return None

    tp_clean = None
    tp_in = obj.get("task_program") if isinstance(obj.get("task_program"), dict) else None
    if tp_in is None and isinstance(hyp, dict) and isinstance(hyp.get("autonomous_future_hypothesis"), dict):
        # Recover task_program straight from prefix_analysis if weak model forgot the task_program block!
        ah = hyp["autonomous_future_hypothesis"]
        tp_in = {
            "skill_type": ah.get("inferred_skill", "pick_and_place"),
            "target_object": ah.get("inferred_target"),
            "destination_object": ah.get("inferred_destination"),
        }
        fixes.append("recovered_task_program_from_prefix_analysis")

    if isinstance(tp_in, dict):
        sk = str(tp_in.get("skill_type") or tp_in.get("skill") or "pick_and_place").lower().strip()
        if sk not in ("pick_and_place", "pick_up", "close_drawer", "open_drawer", "push_object", "sweep_waypoints"):
            if "drawer" in sk and "open" in sk:
                sk = "open_drawer"
            elif "drawer" in sk or "close" in sk:
                sk = "close_drawer"
            elif "push" in sk or "slide" in sk:
                sk = "push_object"
            elif "lift" in sk or "pick_up" in sk:
                sk = "pick_up"
            else:
                sk = "pick_and_place"
            fixes.append(f"coerced_skill_type_to_{sk}")
        tgt = _fuzzy_bind(tp_in.get("target_object") or tp_in.get("target"), obj_names)
        dest_raw = tp_in.get("destination_object") or tp_in.get("destination")
        dest = _fuzzy_bind(dest_raw, cont_names + obj_names)
        gpos_in = tp_in.get("goal_pos") or tp_in.get("goal")
        gpos = _coerce_vec(gpos_in, 3, [0.10, 0.0, 0.02], -0.45, 0.45) if gpos_in is not None else None
        # Coerce optional multi-stage skill_steps[]
        steps_clean: list[dict[str, Any]] = []
        if isinstance(tp_in.get("skill_steps"), list):
            valid_step_skills = ("pick_and_place", "pick_up", "close_drawer", "open_drawer", "push_object", "sweep_waypoints", "retract", "wait")
            for si, st_in in enumerate(tp_in["skill_steps"][:6]):
                if not isinstance(st_in, dict):
                    continue
                ssk = str(st_in.get("skill_type") or st_in.get("skill") or "pick_and_place").lower().strip()
                if ssk not in valid_step_skills:
                    if "retract" in ssk:
                        ssk = "retract"
                    elif "wait" in ssk or "hold" in ssk:
                        ssk = "wait"
                    elif "drawer" in ssk and "open" in ssk:
                        ssk = "open_drawer"
                    elif "drawer" in ssk or "close" in ssk:
                        ssk = "close_drawer"
                    elif "push" in ssk or "slide" in ssk:
                        ssk = "push_object"
                    elif "lift" in ssk or "pick_up" in ssk:
                        ssk = "pick_up"
                    else:
                        ssk = "pick_and_place"
                    fixes.append(f"coerced_step_{si}_skill_to_{ssk}")
                st_tgt = _fuzzy_bind(st_in.get("target_object") or st_in.get("target"), obj_names)
                st_dest = _fuzzy_bind(st_in.get("destination_object") or st_in.get("destination"), cont_names + obj_names)
                st_gpos_in = st_in.get("goal_pos") or st_in.get("goal")
                st_gpos = _coerce_vec(st_gpos_in, 3, [0.10, 0.0, 0.02], -0.45, 0.45) if st_gpos_in is not None else None
                st_lift = round(float(np.clip(_to_float(st_in["lift_z"], 0.21), 0.06, 0.36)), 4) if st_in.get("lift_z") is not None else None
                st_tol = None
                if st_in.get("goal_tolerance") is not None:
                    raw_tol = _to_float(st_in["goal_tolerance"], GOAL_TOLERANCE_DEFAULT_M)
                    st_tol = round(float(np.clip(raw_tol, GOAL_TOLERANCE_MIN_M, GOAL_TOLERANCE_MAX_GENERAL_M)), 4)
                    if raw_tol > GOAL_TOLERANCE_MAX_GENERAL_M:
                        fixes.append(f"clamped_step_{si}_goal_tolerance")
                steps_clean.append(
                    {
                        "skill_type": ssk,
                        "target_object": st_tgt,
                        "destination_object": st_dest,
                        "goal_pos": st_gpos,
                        "lift_z": st_lift,
                        "goal_tolerance": st_tol,
                        "duration_ratio": round(float(np.clip(_to_float(st_in.get("duration_ratio", 1.0), 1.0), 0.05, 10.0)), 3),
                        "label": str(st_in.get("label") or ""),
                    }
                )
        p_prof = str(tp_in.get("pacing_profile") or "auto_prefix").lower().strip()
        if p_prof not in ("auto_prefix", "uniform", "front_loaded", "back_loaded"):
            p_prof = "auto_prefix"
        aw_clean = None
        aw_in = tp_in.get("active_phase_window")
        if isinstance(aw_in, (list, tuple)) and len(aw_in) == 2:
            lo_w = float(np.clip(_to_float(aw_in[0], 0.0), 0.0, 0.85))
            hi_w = float(np.clip(_to_float(aw_in[1], 1.0), lo_w + 0.1, 1.0))
            aw_clean = [round(lo_w, 4), round(hi_w, 4)]
        tp_clean = {
            "skill_type": sk,
            "target_object": tgt,
            "destination_object": dest,
            "goal_pos": gpos,
            "lift_z": round(float(np.clip(_to_float(tp_in.get("lift_z", 0.21), 0.21), 0.06, 0.36)), 4),
            "goal_tolerance": round(float(np.clip(_to_float(tp_in.get("goal_tolerance", GOAL_TOLERANCE_DEFAULT_M), GOAL_TOLERANCE_DEFAULT_M), GOAL_TOLERANCE_MIN_M, GOAL_TOLERANCE_MAX_GENERAL_M)), 4),
            "horizon_sec": round(float(np.clip(_to_float(tp_in.get("horizon_sec", 4.0), 4.0), 0.8, 15.0)), 3),
            "skill_steps": steps_clean,
            "pacing_profile": p_prof,
            "active_phase_window": aw_clean,
        }

    # Coerce future_motion_plan
    wps_clean: list[dict[str, Any]] = []
    if isinstance(obj.get("future_motion_plan"), list):
        for wi, wp in enumerate(obj["future_motion_plan"][:8]):
            if not isinstance(wp, dict):
                continue
            wg = _to_float(wp.get("gripper_open", 0.032), 0.032)
            if wg > 0.048:
                wg = 0.008 + 0.030 * min(1.0, max(0.0, wg))
            wps_clean.append(
                {
                    "t_sec": round(float(np.clip(_to_float(wp.get("t_sec", 0.5 * (wi + 1)), 0.5 * (wi + 1)), 0.05, 15.0)), 3),
                    "ee_pos": _coerce_vec(wp.get("ee_pos") or wp.get("pos"), 3, [0.0, 0.0, 0.14], -0.45, 0.45),
                    "ee_yaw_deg": round(float(np.clip(_to_float(wp.get("ee_yaw_deg") or wp.get("yaw_deg"), 0.0), -180.0, 180.0)), 2),
                    "gripper_open": round(float(np.clip(wg, 0.004, 0.048)), 4),
                    "phase_label": str(wp.get("phase_label") or ""),
                }
            )

    clean_dict = {
        "world_id": world_id,
        "scene_summary": scene_summary,
        "robot": robot_clean,
        "enclosure": enc_clean,
        "drawer_cabinet": cab_clean,
        "containers": conts_clean,
        "structures": structs_clean,
        "camera": cam_clean,
        "objects": objs_clean,
        "task_program": tp_clean,
        "future_motion_plan": wps_clean,
        "timestep": round(float(np.clip(_to_float(obj.get("timestep", 0.0015), 0.0015), 0.0005, 0.005)), 6),
        "frame_skip": int(np.clip(int(_to_float(obj.get("frame_skip", 10), 10)), 1, 50)),
    }
    try:
        spec = HighFidelitySceneSpec.model_validate(clean_dict)
        return spec, hyp, fixes, None
    except Exception as exc:
        return None, hyp, fixes, f"Validation failed after resilient coercion: {exc}"


# ---------------------------------------------------------------------------
# 3. Zero-Token Deterministic Physical Solvability Auto-Healer
# ---------------------------------------------------------------------------

def _estimate_obj_horiz_spans(obj: Any) -> tuple[float, float]:
    """Return approximate (hx_half, hy_half) local bounding half-extents of a MultiPartObjectSpec."""
    hx_max, hy_max = 0.0, 0.0
    for p in obj.parts:
        s = p.size
        if p.shape == "sphere":
            hx_max = max(hx_max, abs(p.pos[0]) + s[0])
            hy_max = max(hy_max, abs(p.pos[1]) + s[0])
        elif p.shape in ("cylinder", "capsule"):
            hl = s[1] if len(s) > 1 else s[0]
            # Check orientation roughly via euler[1] / euler[0]
            if abs(float(p.euler[1])) > 45.0:
                hx_max = max(hx_max, abs(p.pos[0]) + hl)
                hy_max = max(hy_max, abs(p.pos[1]) + s[0])
            elif abs(float(p.euler[0])) > 45.0:
                hx_max = max(hx_max, abs(p.pos[0]) + s[0])
                hy_max = max(hy_max, abs(p.pos[1]) + hl)
            else:
                hx_max = max(hx_max, abs(p.pos[0]) + s[0])
                hy_max = max(hy_max, abs(p.pos[1]) + s[0])
        else:
            hx_max = max(hx_max, abs(p.pos[0]) + s[0])
            hy_max = max(hy_max, abs(p.pos[1]) + (s[1] if len(s) > 1 else s[0]))
    return float(hx_max), float(hy_max)


def audit_scene_proportions(spec: HighFidelitySceneSpec) -> list[str]:
    """Audit relative object & container scale realism (H13_HF).

    Returns human-readable proportion warnings (empty list if proportions look realistic).
    Flags bloated cup/bowl mouths, tiny unrealistic target stubs, and extreme container-to-target ratios.
    """
    warnings: list[str] = []
    tbl_span = max(float(spec.enclosure.mat_size[0]), float(spec.enclosure.mat_size[1]), 0.24)
    # 1. Container-vs-tabletop bloat check
    for c in spec.containers:
        if float(c.outer_radius) > 0.095:
            warnings.append(f"oversized_container:{c.name}_radius={c.outer_radius:.3f}m>0.095m")
        elif float(c.outer_radius) > tbl_span * MAX_CONTAINER_TO_TABLE_WIDTH_RATIO:
            warnings.append(
                f"container_too_wide_for_table:{c.name}_radius={c.outer_radius:.3f}m_vs_table={tbl_span:.2f}m"
            )
        if float(c.wall_thickness) > float(c.outer_radius) * 0.22:
            warnings.append(f"overthick_container_wall:{c.name}_wall={c.wall_thickness:.3f}m")

    # 2. Movable target stub check & container-to-target diameter distortion check
    tp = spec.task_program
    target_name = tp.target_object if tp is not None else None
    for o in spec.objects:
        if not o.movable:
            continue
        hx, hy = _estimate_obj_horiz_spans(o)
        max_span = 2.0 * max(hx, hy)
        if max_span < MIN_TARGET_MAX_SPAN_M:
            warnings.append(f"tiny_target_object:{o.name}_span={max_span:.3f}m<{MIN_TARGET_MAX_SPAN_M:.3f}m")
        for c in spec.containers:
            d_oc = math.hypot(float(o.init_pos[0]) - float(c.init_pos[0]), float(o.init_pos[1]) - float(c.init_pos[1]))
            related = (d_oc < float(c.outer_radius)) or (
                tp is not None and o.name == target_name and tp.destination_object == c.name
            )
            if related and max_span < 0.045:
                inner_d = 2.0 * max(0.01, float(c.outer_radius) - float(c.wall_thickness))
                ratio = inner_d / max(max_span, 1e-4)
                if ratio > MAX_CONTAINER_TO_TARGET_DIAMETER_RATIO:
                    warnings.append(
                        f"bloated_container_vs_target:{c.name}_diam={inner_d:.3f}m_vs_{o.name}={max_span:.3f}m(ratio={ratio:.1f}x)"
                    )
    return warnings


def auto_repair_visual_clipping_and_semantics(
    spec: HighFidelitySceneSpec,
) -> tuple[HighFidelitySceneSpec, list[str]]:
    """Zero-token prefix/spec-only repair for `contype=0` visual clipping (穿模) & tall-landmark stacking contradictions."""
    cand = copy.deepcopy(spec)
    fixes: list[str] = []

    # 1. Resolve contradictory tall-landmark destination_object when explicit tabletop goal_pos is present
    tp = cand.task_program
    if tp is not None and tp.skill_type == "pick_and_place" and tp.destination_object and tp.goal_pos is not None:
        cont_names = {c.name for c in cand.containers}
        if tp.destination_object not in cont_names:
            w_chk = HighFidelityWorld(cand)
            d_obj = w_chk._resolve_destination_object_name()
            if d_obj is not None and not w_chk._is_flat_support_object(d_obj):
                d_pos = np.asarray(w_chk.data.xpos[w_chk._obj_body_ids[d_obj]], dtype=np.float64)
                if float(tp.goal_pos[2]) <= 0.06 and math.hypot(float(tp.goal_pos[0]) - float(d_pos[0]), float(tp.goal_pos[1]) - float(d_pos[1])) >= 0.035:
                    fixes.append(f"cleared_tall_landmark_destination_{tp.destination_object}_for_tabletop_goal")
                    tp.destination_object = None

    # 2. Repair room-backdrop structures[] clipping table_mat / cabinet_shell / objects / robot arm (up to 4 passes)
    # Prefer silhouette-preserving Z-trim for tabletop dividers & underside benches before XY SAT push.
    struct_by_geom = {f"struct_{st.name}": st for st in cand.structures}
    table_z_top = 0.0
    table_z_bot = -2.0 * float(cand.enclosure.mat_size[2])
    for _pass in range(4):
        w_vis = HighFidelityWorld(cand)
        w_vis.reset(0)
        aud = w_vis.audit_visual_interpenetration()
        if bool(aud.get("passed", True)):
            break
        moved_any = False
        for cp in aud.get("clip_pairs", []):
            kind = str(cp.get("kind", ""))
            ov_mm = float(cp.get("overlap_mm", 0.0))
            if kind == "arm_struct_clip":
                g_struct = str(cp.get("geom_b", ""))
                if g_struct not in struct_by_geom or ov_mm <= 10.0:
                    continue
                st = struct_by_geom[g_struct]
                mtv = np.asarray(cp.get("mtv", [1.0, 0.0, 0.0]), dtype=np.float64)
                h_mtv = np.array([mtv[0], mtv[1]], dtype=np.float64)
                hn = float(np.linalg.norm(h_mtv))
                if hn < 1e-4:
                    rxy = np.array([float(st.pos[0]), float(st.pos[1])], dtype=np.float64)
                    rn = float(np.linalg.norm(rxy))
                    h_mtv = (rxy / rn) if rn > 1e-4 else np.array([0.0, 1.0], dtype=np.float64)
                else:
                    h_mtv = h_mtv / hn
                shift = (ov_mm / 1000.0) + 0.014
                st.pos = (
                    round(float(st.pos[0] + h_mtv[0] * shift), 4),
                    round(float(st.pos[1] + h_mtv[1] * shift), 4),
                    float(st.pos[2]),
                )
                fixes.append(f"shifted_{st.name}_clear_of_{cp.get('geom_a')}_{shift*1000:.0f}mm")
                moved_any = True
                continue
            g_struct = str(cp.get("geom_a", ""))
            if kind not in ("struct_table_clip", "struct_object_clip") or g_struct not in struct_by_geom:
                continue
            thresh_mm = 10.0 if kind == "struct_object_clip" else 14.0
            if ov_mm <= thresh_mm:
                continue
            st = struct_by_geom[g_struct]
            if kind == "struct_table_clip" and cp.get("geom_b") == "table_mat" and st.shape == "box" and len(st.size) >= 3:
                hz = float(st.size[2])
                z_min = float(st.pos[2]) - hz
                z_max = float(st.pos[2]) + hz
                # Case A: standing divider/wall slicing down through tabletop -> trim bottom to table_z_top + 1mm
                if z_max > table_z_top + 0.04 and z_min < table_z_top:
                    new_bot = table_z_top + 0.001
                    new_hz = max(0.010, (z_max - new_bot) * 0.5)
                    st.size = [st.size[0], st.size[1], round(new_hz, 4)]
                    st.pos = (st.pos[0], st.pos[1], round(new_bot + new_hz, 4))
                    fixes.append(f"trimmed_{st.name}_bottom_onto_tabletop")
                    moved_any = True
                    continue
                # Case B: low side bench touching underside of table_mat -> trim top to table_z_bot - 1mm
                if z_max <= table_z_top + 0.01 and z_min < table_z_bot - 0.01:
                    new_top = table_z_bot - 0.001
                    new_hz = max(0.010, (new_top - z_min) * 0.5)
                    st.size = [st.size[0], st.size[1], round(new_hz, 4)]
                    st.pos = (st.pos[0], st.pos[1], round(z_min + new_hz, 4))
                    fixes.append(f"trimmed_{st.name}_top_below_tabletop")
                    moved_any = True
                    continue
            mtv = np.asarray(cp.get("mtv", [1.0, 0.0, 0.0]), dtype=np.float64)
            # Fallback: push purely in XY away from table/object so vertical silhouette/height stays natural
            h_mtv = np.array([mtv[0], mtv[1]], dtype=np.float64)
            hn = float(np.linalg.norm(h_mtv))
            if hn < 1e-4:
                rxy = np.array([float(st.pos[0]), float(st.pos[1])], dtype=np.float64)
                rn = float(np.linalg.norm(rxy))
                h_mtv = (rxy / rn) if rn > 1e-4 else np.array([0.0, 1.0], dtype=np.float64)
            else:
                h_mtv = h_mtv / hn
            shift = (ov_mm / 1000.0) + 0.010
            st.pos = (
                round(float(st.pos[0] + h_mtv[0] * shift), 4),
                round(float(st.pos[1] + h_mtv[1] * shift), 4),
                float(st.pos[2]),
            )
            fixes.append(f"shifted_{st.name}_clear_of_{cp.get('geom_b')}_{shift*1000:.0f}mm")
            moved_any = True
        if not moved_any:
            break

    return cand, fixes


def auto_repair_physical_solvability(
    spec: HighFidelitySceneSpec,
    prefix_actions: list[list[float]],
    *,
    future_duration_sec: float = 3.5,
    check_dr: bool = True,
    enable_visual_clip_repair: bool = True,
) -> tuple[HighFidelitySceneSpec, list[str]]:
    """Proportion-preserving deterministic physics, visual-clip & DR micro-healer (H15_HF; ZERO future GT, ZERO LLM tokens!).

    Enforces strict caps:
      - Never widens any container mouth beyond +12% (HEALER_MAX_CONTAINER_GROWTH_RATIO).
      - Never shrinks any target object beyond -14% (HEALER_MIN_OBJECT_SHRINK_RATIO).
      - Prefers centering target XY and raising lift_z before any slight geometry adjustment.
    """
    pre_fixes: list[str] = []
    if enable_visual_clip_repair:
        spec, pre_fixes = auto_repair_visual_clipping_and_semantics(spec)

    eval_dur = min(future_duration_sec, 4.2)
    w0 = HighFidelityWorld(spec)
    out0 = w0.rollout_autonomous_task(prefix_actions, future_duration_sec=eval_dur, future_fps=10.0, render=False, check_replay=False)
    rl0 = w0.verify_rl_training_readiness(n_seeds=2)
    dr0 = (
        verify_perturbed_robustness(spec, prefix_actions=prefix_actions, future_duration_sec=eval_dur, n_trials=3, seed=101)
        if check_dr
        else {"success_rate": 1.0}
    )
    nominal_ok0 = bool(out0["task_success"])
    rl_ok0 = bool(rl0["ready_for_rl"])
    dr_rate0 = float(dr0["success_rate"])
    init_pen0 = float(out0["initial_max_penetration"])
    peak_pen0 = float(out0.get("max_penetration", 0.0))

    if nominal_ok0 and rl_ok0 and dr_rate0 >= 0.99 and init_pen0 <= 0.002 and peak_pen0 <= (MAX_PEAK_FUTURE_PENETRATION_MM / 1000.0):
        return spec, pre_fixes

    cand = copy.deepcopy(spec)
    fixes: list[str] = list(pre_fixes)
    tp = cand.task_program
    if tp is None:
        return spec, []

    # Anti-cheat tolerance clamp (top-level + any skill_steps[])
    if float(tp.goal_tolerance) > GOAL_TOLERANCE_MAX_GENERAL_M:
        tp.goal_tolerance = GOAL_TOLERANCE_DEFAULT_M
        fixes.append(f"clamped_goal_tolerance_{GOAL_TOLERANCE_DEFAULT_M:.3f}")
    for si, st in enumerate(tp.skill_steps):
        if st.goal_tolerance is not None and float(st.goal_tolerance) > GOAL_TOLERANCE_MAX_GENERAL_M:
            st.goal_tolerance = GOAL_TOLERANCE_DEFAULT_M
            fixes.append(f"clamped_step_{si}_goal_tolerance_{GOAL_TOLERANCE_DEFAULT_M:.3f}")

    if tp.skill_type == "close_drawer" and cand.drawer_cabinet is not None:
        if float(cand.drawer_cabinet.init_qpos) < 0.11:
            cand.drawer_cabinet.init_qpos = 0.145
            fixes.append("opened_drawer_init_qpos_0.145")
    else:
        tname = w0._resolve_target_name()
        target_obj = next((o for o in cand.objects if o.name == tname), None)
        if target_obj is not None:
            if not target_obj.movable:
                target_obj.movable = True
                fixes.append(f"set_{target_obj.name}_movable_true")
            if float(target_obj.mass) > MAX_GRASPABLE_MASS_KG:
                target_obj.mass = 0.14
                fixes.append(f"reduced_{target_obj.name}_mass_0.14")
            hx_max, hy_max = _estimate_obj_horiz_spans(target_obj)
            min_full_width = 2.0 * min(hx_max, hy_max)
            # Only modestly trim ungraspable width, strictly obeying HEALER_MIN_OBJECT_SHRINK_RATIO (>= 0.86x)
            if min_full_width > 0.068 and tp.skill_type in ("pick_and_place", "pick_up"):
                scale = max(HEALER_MIN_OBJECT_SHRINK_RATIO, 0.056 / max(min_full_width, 1e-4))
                if scale < 0.995:
                    for p in target_obj.parts:
                        p.size = [max(0.004, round(x * scale, 4)) for x in p.size]
                        p.pos = (round(p.pos[0] * scale, 4), round(p.pos[1] * scale, 4), round(p.pos[2] * scale, 4))
                    fixes.append(f"modestly_scaled_{target_obj.name}_graspable_{scale:.2f}x")

            # Source container: prioritize centering XY & raising lift_z BEFORE any <=12% radius nudge!
            for c in cand.containers:
                d_tc = math.hypot(target_obj.init_pos[0] - c.init_pos[0], target_obj.init_pos[1] - c.init_pos[1])
                if d_tc < c.outer_radius:
                    orig_r = float(c.outer_radius)
                    inner_r = float(orig_r - c.wall_thickness)
                    if (dr_rate0 < 0.99 or not nominal_ok0) and d_tc > inner_r * 0.20:
                        target_obj.init_pos = (round(c.init_pos[0], 4), round(c.init_pos[1], 4), target_obj.init_pos[2])
                        fixes.append(f"centered_{target_obj.name}_inside_{c.name}")
                    if tp.lift_z < c.height + 0.125:
                        tp.lift_z = round(min(0.35, c.height + 0.13), 4)
                        fixes.append(f"raised_lift_z_{tp.lift_z}")
                    if float(target_obj.mass) > 0.14 and dr_rate0 < 0.99:
                        target_obj.mass = 0.11
                        fixes.append(f"lightened_{target_obj.name}_for_dr")
                    # Strictly bounded <= +12% container mouth growth (never bloat a realistic mug into a bucket!)
                    if (dr_rate0 < 0.99 or not nominal_ok0) and orig_r < 0.068:
                        new_r = round(min(orig_r * HEALER_MAX_CONTAINER_GROWTH_RATIO, 0.068), 4)
                        if new_r > orig_r + 0.001:
                            c.outer_radius = new_r
                            fixes.append(f"nudged_src_container_{c.name}_{orig_r:.3f}_to_{new_r:.3f}")
                    # Strictly bounded <= -14% length-axis trim if long object still wedges inside cavity
                    inner_r_new = float(c.outer_radius - c.wall_thickness)
                    max_half_len = max(hx_max, hy_max)
                    if (dr_rate0 < 0.99 or not nominal_ok0) and max_half_len > inner_r_new * 0.85:
                        lscale = max(HEALER_MIN_OBJECT_SHRINK_RATIO, (inner_r_new * 0.82) / max(max_half_len, 1e-4))
                        if lscale < 0.995:
                            for p in target_obj.parts:
                                if p.shape in ("cylinder", "capsule") and len(p.size) >= 2:
                                    # Preserve cross-section radius, trim only half-length!
                                    p.size = [p.size[0], max(0.018, round(p.size[1] * lscale, 4))]
                                else:
                                    p.size = [max(0.0045, round(x * lscale, 4)) for x in p.size]
                                p.pos = (round(p.pos[0] * lscale, 4), round(p.pos[1] * lscale, 4), round(p.pos[2] * lscale, 4))
                            fixes.append(f"trimmed_{target_obj.name}_length_{lscale:.2f}x")

            # Destination container: prioritize lift_z clearance & <= +12% radius nudge
            if tp.destination_object:
                for c in cand.containers:
                    if c.name == tp.destination_object:
                        if tp.lift_z < c.height + 0.12 or peak_pen0 > (MAX_PEAK_FUTURE_PENETRATION_MM / 1000.0):
                            tp.lift_z = round(min(0.35, max(tp.lift_z + 0.03, c.height + 0.13)), 4)
                            fixes.append(f"raised_lift_z_{tp.lift_z}")
                        if (peak_pen0 > (MAX_PEAK_FUTURE_PENETRATION_MM / 1000.0) or dr_rate0 < 0.99) and c.outer_radius < 0.068:
                            orig_r = float(c.outer_radius)
                            new_r = round(min(orig_r * HEALER_MAX_CONTAINER_GROWTH_RATIO, 0.068), 4)
                            if new_r > orig_r + 0.001:
                                c.outer_radius = new_r
                                fixes.append(f"nudged_dest_container_{c.name}_{orig_r:.3f}_to_{new_r:.3f}")
            elif peak_pen0 > (MAX_PEAK_FUTURE_PENETRATION_MM / 1000.0) and tp.skill_type in ("pick_and_place", "pick_up"):
                tp.lift_z = round(min(0.35, tp.lift_z + 0.035), 4)
                fixes.append(f"raised_lift_z_pen_guard_{tp.lift_z}")

            # Push-object goal clearance & non-trivial push distance check
            if tp.skill_type == "push_object" and tp.goal_pos is not None:
                gx, gy, gz = tp.goal_pos
                for o in cand.objects:
                    if o.name != target_obj.name and not o.movable:
                        d_gl = math.hypot(gx - o.init_pos[0], gy - o.init_pos[1])
                        if d_gl < 0.056:
                            vx = target_obj.init_pos[0] - o.init_pos[0]
                            vy = target_obj.init_pos[1] - o.init_pos[1]
                            vn = max(1e-5, math.hypot(vx, vy))
                            gx = round(o.init_pos[0] + 0.068 * vx / vn, 4)
                            gy = round(o.init_pos[1] + 0.068 * vy / vn, 4)
                            tp.goal_pos = (gx, gy, gz)
                            fixes.append("offset_push_goal_clear_of_landmark")
                if float(tp.goal_tolerance) > GOAL_TOLERANCE_MAX_PUSH_M:
                    tp.goal_tolerance = GOAL_TOLERANCE_MAX_PUSH_M
                    fixes.append(f"tightened_push_goal_tol_{GOAL_TOLERANCE_MAX_PUSH_M:.3f}")

    if not fixes:
        return spec, pre_fixes

    w1 = HighFidelityWorld(cand)
    out1 = w1.rollout_autonomous_task(prefix_actions, future_duration_sec=eval_dur, future_fps=10.0, render=False, check_replay=False)
    rl1 = w1.verify_rl_training_readiness(n_seeds=2)
    dr1 = (
        verify_perturbed_robustness(cand, prefix_actions=prefix_actions, future_duration_sec=eval_dur, n_trials=3, seed=101)
        if check_dr
        else {"success_rate": 1.0}
    )
    old_key = (
        int(nominal_ok0),
        int(rl_ok0),
        round(dr_rate0, 3),
        int(peak_pen0 <= (MAX_PEAK_FUTURE_PENETRATION_MM / 1000.0)),
        -round(float(out0["constraint_violation_rate"]), 3),
        -round(peak_pen0, 4),
    )
    new_key = (
        int(bool(out1["task_success"])),
        int(bool(rl1["ready_for_rl"])),
        round(float(dr1["success_rate"]), 3),
        int(float(out1.get("max_penetration", 0.0)) <= (MAX_PEAK_FUTURE_PENETRATION_MM / 1000.0)),
        -round(float(out1["constraint_violation_rate"]), 3),
        -round(float(out1.get("max_penetration", 0.0)), 4),
    )
    if new_key > old_key:
        return cand, fixes
    return spec, pre_fixes


# ---------------------------------------------------------------------------
# 4. Zero-Token Prefix-Only Structure-Aware Camera, Yaw & Photometric Calibrator (H11_HF)
# ---------------------------------------------------------------------------

def _orbit_camera_pos(
    pos: tuple[float, float, float],
    lookat: tuple[float, float, float],
    *,
    d_azim_deg: float = 0.0,
    d_elev_deg: float = 0.0,
    dist_scale: float = 1.0,
) -> tuple[float, float, float]:
    """Orbit camera.pos spherically around camera.lookat (azimuth, elevation, radial distance)."""
    p = np.asarray(pos, dtype=np.float64)
    c = np.asarray(lookat, dtype=np.float64)
    v = p - c
    r = float(np.linalg.norm(v))
    if r < 1e-4:
        return pos
    az = math.atan2(v[1], v[0]) + math.radians(d_azim_deg)
    horiz = math.hypot(v[0], v[1])
    el = math.atan2(v[2], max(horiz, 1e-6)) + math.radians(d_elev_deg)
    el = float(np.clip(el, math.radians(8.0), math.radians(82.0)))
    r_new = float(np.clip(r * dist_scale, 0.28, 1.65))
    nx = c[0] + r_new * math.cos(el) * math.cos(az)
    ny = c[1] + r_new * math.cos(el) * math.sin(az)
    nz = max(0.12, c[2] + r_new * math.sin(el))
    return (round(float(nx), 4), round(float(ny), 4), round(float(nz), 4))


def auto_calibrate_spec_on_prefix(
    spec: HighFidelitySceneSpec,
    real_prefix_frames: np.ndarray,
    *,
    max_evals: int = 26,
    prefix_actions: list[list[float]] | None = None,
) -> tuple[HighFidelitySceneSpec, dict[str, Any]]:
    """Structure-aware derivative-free optimizer strictly on real_prefix[0] (ZERO future frames, ZERO LLM tokens!).

    Jointly aligns camera orbit (azimuth/elevation/distance/fovy/lookat), tabletop yaw (when applicable),
    and exposure/photometrics to maximize SSIM + Sobel Edge Structure Corr + Color Corr + Hist Sim - MAE.
    """
    from PIL import Image

    anchor_real_u8 = np.asarray(real_prefix_frames[0], dtype=np.uint8)
    anchor_real = [anchor_real_u8]
    anchor_f32 = (
        np.asarray(Image.fromarray(anchor_real_u8).resize((128, 96), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    )

    def _eval_prefix0(s: HighFidelitySceneSpec, *, check_pen: bool = False) -> tuple[float, VisualPairMetrics, float, float]:
        w = HighFidelityWorld(s)
        w.reset(0)
        if check_pen and w.max_penetration() > 0.0022:
            return -9.0, evaluate_video_pair(anchor_real, [w.render(width=128, height=96)], size_hw=(96, 128)), 0.0, 0.0
        sim0 = w.render(width=128, height=96)
        sim_f32 = np.asarray(sim0, dtype=np.float32) / 255.0
        m = evaluate_video_pair(anchor_real, [sim0], size_hw=(96, 128))
        edge_c = compute_edge_structure_corr(anchor_f32, sim_f32)
        hist_s = compute_color_hist_similarity(anchor_f32, sim_f32, bins=12)
        sc = (
            0.34 * m.mean_ssim
            + 0.26 * max(0.0, edge_c)
            + 0.24 * max(0.0, m.quadrant_color_corr)
            + 0.10 * hist_s
            - 0.30 * m.mean_rgb_mae
        )
        return float(sc), m, float(edge_c), float(hist_s)

    best_spec = copy.deepcopy(spec)
    best_sc, base_m, best_edge, best_hist = _eval_prefix0(best_spec)
    start_sc, start_edge, start_ssim = best_sc, best_edge, float(base_m.mean_ssim)
    best_ssim = start_ssim
    applied: list[str] = []
    evals = 1

    def _try_candidate(cand: HighFidelitySceneSpec, tag: str, *, check_pen: bool = False) -> bool:
        nonlocal best_spec, best_sc, best_edge, best_ssim, best_hist, evals
        if evals >= max_evals:
            return False
        evals += 1
        sc, m_c, e_c, h_c = _eval_prefix0(cand, check_pen=check_pen)
        if sc > best_sc + 0.004:
            best_spec = cand
            best_sc = sc
            best_edge = e_c
            best_ssim = float(m_c.mean_ssim)
            best_hist = h_c
            applied.append(tag)
            return True
        return False

    # 1. Exposure / ambient brightness tuning (fast photometric win)
    for delta in (-0.11, 0.11, -0.05, 0.05):
        c = copy.deepcopy(best_spec)
        c.enclosure.ambient_strength = round(float(np.clip(c.enclosure.ambient_strength + delta, 0.14, 0.85)), 3)
        if _try_candidate(c, f"ambient{delta:+.2f}"):
            break

    # 2. Surface, wall, sky & outer floor photometric gain
    for gain in (0.84, 1.16, 0.92, 1.08):
        c = copy.deepcopy(best_spec)
        c.enclosure.mat_rgba = tuple(round(float(np.clip(v * gain, 0.02, 0.98)), 4) for v in c.enclosure.mat_rgba[:3]) + (1.0,)
        c.enclosure.wall_rgba = tuple(round(float(np.clip(v * gain, 0.02, 0.98)), 4) for v in c.enclosure.wall_rgba[:3]) + (1.0,)
        c.enclosure.outer_table_rgba = tuple(round(float(np.clip(v * gain, 0.02, 0.98)), 4) for v in c.enclosure.outer_table_rgba[:3]) + (1.0,)
        c.enclosure.sky_rgb = tuple(round(float(np.clip(v * gain, 0.02, 0.98)), 4) for v in c.enclosure.sky_rgb)
        if _try_candidate(c, f"photogain*{gain:.2f}"):
            break

    # 2b. Exposed outer floor darkening for open_tabletop with room backdrop structures[] (prefix[0] only!)
    if best_spec.enclosure.scene_style == "open_tabletop" and len(best_spec.structures) > 0:
        for fgain in (0.60, 0.78):
            c = copy.deepcopy(best_spec)
            c.enclosure.outer_table_rgba = tuple(
                round(float(np.clip(v * fgain, 0.02, 0.98)), 4) for v in c.enclosure.outer_table_rgba[:3]
            ) + (1.0,)
            if _try_candidate(c, f"outer_floor*{fgain:.2f}"):
                break

    # 3. Camera spherical orbit azimuth (aligns perspective & diagonal table lines!)
    for daz in (-12.0, 12.0, -6.0, 6.0):
        c = copy.deepcopy(best_spec)
        c.camera.pos = _orbit_camera_pos(c.camera.pos, c.camera.lookat, d_azim_deg=daz)
        if _try_candidate(c, f"cam_az{daz:+.0f}deg"):
            break

    # 4. Camera spherical orbit elevation
    for delv in (-8.0, 8.0, -4.0, 4.0):
        c = copy.deepcopy(best_spec)
        c.camera.pos = _orbit_camera_pos(c.camera.pos, c.camera.lookat, d_elev_deg=delv)
        if _try_candidate(c, f"cam_el{delv:+.0f}deg"):
            break

    # 5. Camera radial zoom & FOV framing
    for dsc in (0.88, 1.12):
        c = copy.deepcopy(best_spec)
        c.camera.pos = _orbit_camera_pos(c.camera.pos, c.camera.lookat, dist_scale=dsc)
        if _try_candidate(c, f"cam_dist*{dsc:.2f}"):
            break
    for dfov in (-6.0, 6.0):
        c = copy.deepcopy(best_spec)
        c.camera.fovy = round(float(np.clip(c.camera.fovy + dfov, 26.0, 82.0)), 2)
        if _try_candidate(c, f"fovy{dfov:+.0f}"):
            break

    # 6. Camera lookat XY micro-centering
    for dx, dy, tag in ((-0.04, 0.0, "look_x-0.04"), (0.04, 0.0, "look_x+0.04"), (0.0, -0.04, "look_y-0.04"), (0.0, 0.04, "look_y+0.04")):
        c = copy.deepcopy(best_spec)
        lx, ly, lz = c.camera.lookat
        c.camera.lookat = (round(lx + dx, 4), round(ly + dy, 4), lz)
        if _try_candidate(c, tag):
            break

    # 7. Rectangular open-tabletop or drawer-cabinet yaw alignment (strictly collision-checked!)
    if best_spec.enclosure.scene_style == "open_tabletop" and best_spec.enclosure.table_shape == "rect":
        for dyaw in (-10.0, 10.0, -5.0, 5.0):
            c = copy.deepcopy(best_spec)
            c.enclosure.table_yaw_deg = round(float(np.clip(c.enclosure.table_yaw_deg + dyaw, -80.0, 80.0)), 2)
            if _try_candidate(c, f"table_yaw{dyaw:+.0f}deg", check_pen=True):
                break
    elif best_spec.enclosure.scene_style == "drawer_cabinet" and best_spec.drawer_cabinet is not None:
        for dyaw in (-8.0, 8.0, -4.0, 4.0):
            c = copy.deepcopy(best_spec)
            assert c.drawer_cabinet is not None
            c.drawer_cabinet.drawer_yaw_deg = round(float(np.clip(c.drawer_cabinet.drawer_yaw_deg + dyaw, -55.0, 55.0)), 2)
            if _try_candidate(c, f"drawer_yaw{dyaw:+.0f}deg", check_pen=True):
                break

    # 8. Prefix-Motion arm_mount_side alignment (strictly prefix frames 0..t_cut, ZERO future frames!)
    if prefix_actions and len(real_prefix_frames) >= 3:
        r_last_u8 = np.asarray(real_prefix_frames[-1], dtype=np.uint8)
        r_last_f32 = (
            np.asarray(Image.fromarray(r_last_u8).resize((128, 96), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        )
        r_pref_diff = np.mean(np.abs(r_last_f32 - anchor_f32), axis=-1)
        if float(np.max(r_pref_diff)) >= 0.08:
            r_m = r_pref_diff >= max(0.05, float(np.percentile(r_pref_diff, 86)))

            def _eval_mount(s: HighFidelitySceneSpec) -> float:
                w = HighFidelityWorld(s)
                so = w.rollout_action_condition(prefix_actions, render=True, width=128, height=96)
                if float(so["initial_max_penetration"]) > 0.0022:
                    return -9.0
                s0 = np.asarray(so["frames"][0], dtype=np.float32) / 255.0
                sl = np.asarray(so["frames"][-1], dtype=np.float32) / 255.0
                s_diff = np.mean(np.abs(sl - s0), axis=-1)
                s_m = s_diff >= max(0.04, float(np.percentile(s_diff, 86)))
                union_m = float(np.sum(np.logical_or(r_m, s_m)))
                p_iou = (float(np.sum(np.logical_and(r_m, s_m))) / union_m) if union_m > 1e-6 else 0.0
                m_pair = evaluate_video_pair([anchor_real_u8, r_last_u8], [so["frames"][0], so["frames"][-1]], size_hw=(96, 128))
                e_avg = 0.5 * (compute_edge_structure_corr(anchor_f32, s0) + compute_edge_structure_corr(r_last_f32, sl))
                vis_sc = 0.34 * m_pair.mean_ssim + 0.26 * max(0.0, e_avg) + 0.24 * max(0.0, m_pair.quadrant_color_corr) - 0.30 * m_pair.mean_rgb_mae
                return float(0.60 * vis_sc + 0.40 * p_iou)

            cur_mount = best_spec.robot.arm_mount_side
            base_m_sc = _eval_mount(best_spec)
            best_m_sc = base_m_sc
            best_m_spec = best_spec
            best_m_name = cur_mount
            # Candidate mounts plausible for the inferred robot
            cand_mounts = (
                ("right_front", "back_right")
                if best_spec.robot.robot_style == "google_robot"
                else ("back_right", "back_left", "top_center", "back_center", "right_front")
            )
            for mnt in cand_mounts:
                if mnt == cur_mount:
                    continue
                c = copy.deepcopy(best_spec)
                c.robot.arm_mount_side = mnt  # type: ignore[assignment]
                msc = _eval_mount(c)
                if msc > best_m_sc + 0.022:
                    best_m_sc = msc
                    best_m_spec = c
                    best_m_name = mnt
            if best_m_name != cur_mount:
                best_spec = best_m_spec
                applied.append(f"arm_mount:{cur_mount}->{best_m_name}")

            # H14_HF: For foreground right_front / google_robot, refine base_anchor_pos on prefix motion only
            if best_spec.robot.arm_mount_side == "right_front" or best_spec.robot.robot_style == "google_robot":
                base_anc_sc = _eval_mount(best_spec)
                best_anc_spec = best_spec
                best_anc_pos: tuple[float, float, float] | None = None
                for anc in ((0.34, -0.34, 0.0), (0.30, -0.38, 0.0), (0.36, -0.30, 0.0)):
                    c = copy.deepcopy(best_spec)
                    c.robot.base_anchor_pos = anc
                    asc = _eval_mount(c)
                    if asc > base_anc_sc + 0.010:
                        base_anc_sc = asc
                        best_anc_spec = c
                        best_anc_pos = anc
                if best_anc_pos is not None:
                    best_spec = best_anc_spec
                    applied.append(f"base_anchor:{best_anc_pos}")

    return best_spec, {
        "prefix0_score_before": round(start_sc, 4),
        "prefix0_score_after": round(best_sc, 4),
        "delta_score": round(best_sc - start_sc, 4),
        "ssim_before": round(start_ssim, 4),
        "ssim_after": round(best_ssim, 4),
        "edge_corr_before": round(start_edge, 4),
        "edge_corr_after": round(best_edge, 4),
        "applied_calibrations": applied,
        "evals": evals,
    }


# ---------------------------------------------------------------------------
# 5. Surgical Numeric Critique Builder (Optimized for Flagship & 6.2-Series VLMs)
# ---------------------------------------------------------------------------

def build_surgical_critique(
    *,
    round_idx: int,
    future_duration_sec: float,
    p_metrics: VisualPairMetrics,
    auto_out: dict[str, Any],
    rl_ready: dict[str, Any],
    rob_out: dict[str, Any] | None,
    real_prefix: np.ndarray,
    sim_prefix: list[np.ndarray],
    auto_fixes: list[str],
    cal_info: dict[str, Any],
    prefix_edge_corr: float | None = None,
    prefix_color_hist: float | None = None,
    proportion_warnings: list[str] | None = None,
    visual_clip_audit: dict[str, Any] | None = None,
    end_state_audit: dict[str, Any] | None = None,
) -> str:
    """Produce concise, numeric, directly actionable repair directives using Ghost+Edge alignment cues."""
    real_luma = float(np.mean(real_prefix) / 255.0)
    sim_luma = float(np.mean(np.stack(sim_prefix, axis=0)) / 255.0)
    luma_ratio = real_luma / max(sim_luma, 0.05)

    actions: list[str] = []
    if abs(real_luma - sim_luma) > 0.045:
        actions.append(
            f"1. EXPOSURE FIX: real_luma={real_luma:.3f} vs sim_luma={sim_luma:.3f} -> scale mat_rgba, wall_rgba, sky_rgb by {luma_ratio:.2f} and tune ambient_strength."
        )
    if prefix_edge_corr is not None and prefix_edge_corr < 0.26:
        actions.append(
            f"2. STRUCTURAL CONTOUR FIX (CRITICAL FOR REAL-VIDEO GROUNDING): Prefix EdgeCorr={prefix_edge_corr:.3f} (target >=0.26) -> "
            "look closely at Row 3 GHOST+EDGE overlay (Cyan=REAL edges, Green=SIM edges)! Adjust camera pos/lookat/fovy, enclosure.table_yaw_deg, "
            "object scale, and add static architectural backdrop elements in structures[] (e.g. cardboard divider, adjacent dark workbench, shelf, backsplash, light floor) so Cyan & Green contours lock together!"
        )
    if p_metrics.quadrant_color_corr < 0.93 or (prefix_color_hist is not None and prefix_color_hist < 0.62):
        actions.append(
            f"3. COLOR/BACKDROP FIX: ColorCorr={p_metrics.quadrant_color_corr:.3f}, HistSim={prefix_color_hist if prefix_color_hist is not None else 'N/A'}; "
            f"worst cells={json.dumps(p_metrics.worst_quadrants[:2])} -> recolor mat/wall/outer_table/structures[] in those cells and pick matching surface_style ('butcher_block'|'wood_grain'|'stovetop'|'matte')."
        )
    if p_metrics.motion_centroid_err_norm > 0.25:
        actions.append(
            f"4. ARM MOTION FIX: real_vec={p_metrics.real_motion_vector_xy} vs sim_vec={p_metrics.sim_motion_vector_xy} -> refine robot.init_ee_pos, arm_mount_side, or action_axis_map."
        )
    if not auto_out.get("task_success", False) or not rl_ready.get("ready_for_rl", False):
        actions.append(
            f"5. SOLVABILITY FIX (CRITICAL): task_success={auto_out.get('task_success')}, rl_ready={rl_ready.get('ready_for_rl')}, "
            f"reasons={rl_ready.get('reasons')}, disp={auto_out.get('target_displacement_m',0):.3f}m, final_dist_to_goal={auto_out.get('final_target_to_goal_xy_m',0):.3f}m, drw_disp={auto_out.get('drawer_displacement_m',0):.3f}m -> "
            "ensure target movable=true, width<=0.036m, mass<=0.16, container outer_radius>=0.064m, lift_z>=container_height+0.13."
        )
    elif float(auto_out.get("target_displacement_m", 0.0)) < 0.078 and float(auto_out.get("drawer_displacement_m", 0.0)) < 0.05:
        actions.append(
            f"5b. FULL GOAL COMPLETION FIX (CRITICAL): target only moved {auto_out.get('target_displacement_m',0):.3f}m (<0.08m) and stopped {auto_out.get('final_target_to_goal_xy_m',0):.3f}m from goal! "
            "Set goal_pos right beside the ACTUAL destination landmark (offset ~0.065m clear of the landmark, >=0.10m from target init_pos) with goal_tolerance<=0.045 so the object genuinely completes the full transport/push!"
        )
    if rob_out is not None and float(rob_out.get("success_rate", 1.0)) < MIN_DR_SUCCESS_RATE:
        actions.append(
            f"6. ROBUSTNESS FIX (4/5 DR REQUIRED): only {rob_out['success_count']}/{rob_out['n_trials']} perturbed-init trials succeeded -> "
            "center target cleanly inside container and raise lift_z slightly without bloating cup/bowl mouth beyond +12%!"
        )
    peak_pen_mm = float(auto_out.get("max_penetration", 0.0)) * 1000.0
    if float(auto_out.get("initial_max_penetration", 0.0)) * 1000.0 > MAX_INIT_PENETRATION_MM or peak_pen_mm > MAX_PEAK_FUTURE_PENETRATION_MM:
        actions.append(
            f"7. PENETRATION FIX: init_pen={float(auto_out.get('initial_max_penetration', 0.0))*1000:.1f}mm, peak_future_pen={peak_pen_mm:.1f}mm (must be <={MAX_PEAK_FUTURE_PENETRATION_MM:.1f}mm) -> "
            "separate overlapping XY positions and raise lift_z / container clearance so the arm never clips walls or objects!"
        )
    if proportion_warnings:
        actions.append(
            f"8. RELATIVE PROPORTION FIX: detected unrealistic scale distortion {proportion_warnings} -> "
            "match true cup/bowl/object ratios from the real prefix (mugs/cups r=0.038–0.050m, bowls/pots r=0.052–0.068m, pens/markers half-len 0.05–0.07m, soda cans r=0.028–0.032m). Do NOT bloat container mouths or shrink targets!"
        )
    if visual_clip_audit is not None and not bool(visual_clip_audit.get("passed", True)):
        offenders = [
            f"{p.get('geom_a')}<->{p.get('geom_b')}({float(p.get('overlap_mm', 0.0)):.1f}mm@t={float(p.get('time_s', 0.0)):.1f}s)"
            for p in list(visual_clip_audit.get("clip_pairs", []))[:3]
        ]
        actions.append(
            f"9. CRITICAL TRAJECTORY-WIDE VISUAL CLIPPING FIX (穿模 detected across t=0..T_end!): {offenders} -> "
            "move the offending backdrop structures[] or walls strictly clear of table_mat (mat_size), hero objects, AND robot arm/pedestal links across the ENTIRE rollout!"
        )
    if end_state_audit is not None and not bool(end_state_audit.get("passed", True)):
        actions.append(
            f"10. CRITICAL END-STATE SEMANTIC FIX: {end_state_audit.get('anomalies', [])} -> "
            "for 'move/put X near Y' beside a tall/narrow landmark (bottle/can), set destination_object=null and place goal_pos on the tabletop (z ~ 0.015m) beside Y! NEVER stack objects on top of narrow landmarks or leave them floating!"
        )
    if not actions:
        actions.append("Physics, visual clipping, semantics & DR pass! Use Row 3 GHOST+EDGE overlay (Cyan=Real, Green=Sim) to snap camera framing, table yaw, backdrop structures[], and hero object proportions even closer to the real prefix.")
    actions.append(
        "AUTONOMOUS VISUAL SELF-INSPECTION CHECKLIST: (a) Check SIM t=0 AND mid/end rollout frames for any structure/wall/arm slicing into table_mat, objects, or robot links; "
        "(b) Check Col 4 (SIM AUTONOMOUS END) to verify the target ended at a physically plausible resting height matching the task cue (no accidental stacking on bottles/cans, no floating)."
    )

    edge_str = f", EdgeCorr={prefix_edge_corr:.4f}" if prefix_edge_corr is not None else ""
    hist_str = f", HistSim={prefix_color_hist:.4f}" if prefix_color_hist is not None else ""
    return (
        f"{HARNESS_VERSION} REAL-VIDEO GROUNDING SELF-CRITIQUE (Round {round_idx} PREFIX backtest + SIM-ONLY physics/DR — ZERO real future frames shown):\n"
        f"- Prefix visual: SSIM={p_metrics.mean_ssim:.4f}, ColorCorr={p_metrics.quadrant_color_corr:.4f}{edge_str}{hist_str}, MAE={p_metrics.mean_rgb_mae:.4f}\n"
        f"- Autonomous {future_duration_sec:.1f}s sim: task_success={auto_out.get('task_success')}, rl_ready={rl_ready.get('ready_for_rl')}, "
        f"DR_robustness={rob_out['success_count']}/{rob_out['n_trials'] if rob_out else 'N/A'}, peak_pen={peak_pen_mm:.1f}mm\n"
        f"- Auto-healer notes: physics_fixes={auto_fixes}, prefix_cal={cal_info.get('applied_calibrations', [])}\n"
        "EXACT FIXES TO APPLY:\n"
        + "\n".join(actions)
        + "\nInspect the 4-column strip (Row 1=REAL prefix, Row 2=SIM prefix, Row 3=50/50 GHOST+EDGE overlay Cyan=Real/Green=Sim; Col 4=SIM-ONLY autonomous end state) and return the COMPLETE refined JSON."
    )


# ---------------------------------------------------------------------------
# 6. Deterministic Weak-Model Corruption Wrapper (For Controlled Stress Tests)
# ---------------------------------------------------------------------------

class DegradedModelWrapper(ModelProviderAdapter):
    """Wraps any adapter and deterministically injects realistic weak-model corruptions
    (markdown prose, JS comments, trailing commas, wrong aliases, 0..255 RGB, dark exposure,
    ungraspable target width) to benchmark Harness resilience under model downgrade.
    """

    def __init__(self, inner: ModelProviderAdapter, *, severity: str = "moderate") -> None:
        super().__init__(model_name=f"degraded({inner.model_name},{severity})")
        self._inner = inner
        self._severity = severity

    def generate(
        self,
        *,
        role: str,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any] | None = None,
        max_tokens: int = 4096,
        budget_cap: float | None = None,
        seed: int = 0,
    ) -> AdapterResponse:
        resp = self._inner.generate(
            role=role,
            messages=messages,
            json_schema=json_schema,
            max_tokens=max_tokens,
            budget_cap=budget_cap,
            seed=seed,
        )
        self.total_cost_usd = self._inner.total_cost_usd
        corrupted = self._corrupt_json(resp.content)
        return AdapterResponse(
            content=corrupted,
            model=resp.model,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            cost_usd=resp.cost_usd,
            latency_ms=resp.latency_ms,
            cached=resp.cached,
            metadata=resp.metadata,
        )

    def _corrupt_json(self, content: str) -> str:
        try:
            data = json.loads(extract_json_text(content))
        except Exception:
            return content
        if not isinstance(data, dict):
            return content

        # Inject classic downgraded-model bugs:
        if isinstance(data.get("robot"), dict):
            data["robot"]["style"] = data["robot"].pop("robot_style", "franka")
            data["robot"]["init_gripper_open"] = 0.92  # fraction instead of meters!
            data["robot"]["action_axis_map"] = [1, 1, 3]  # invalid duplicate axis!
        if isinstance(data.get("enclosure"), dict):
            data["enclosure"]["mat_rgba"] = [int(round(c * 255)) for c in data["enclosure"].get("mat_rgba", [0.5, 0.5, 0.5, 1.0])[:3]]
            data["enclosure"]["ambient_strength"] = 0.14  # way too dark!
            data["enclosure"]["wall_height"] = 0.01  # below schema min!
        if isinstance(data.get("objects"), list) and data["objects"]:
            o0 = data["objects"][0]
            o0["pos"] = o0.pop("init_pos", [0.0, 0.0, 0.02])
            if self._severity == "severe":
                o0["movable"] = False  # forgot movable=true!
                o0["mass"] = 3.5  # absurdly heavy!
                if isinstance(o0.get("parts"), list) and o0["parts"]:
                    o0["parts"][0]["type"] = o0["parts"][0].pop("shape", "box")
        if isinstance(data.get("task_program"), dict):
            data["task_program"]["goal_tolerance"] = 0.12  # inflated tolerance!
            if data["task_program"].get("target_object"):
                data["task_program"]["target"] = "the_" + str(data["task_program"].pop("target_object"))

        body = json.dumps(data, indent=2)
        # Inject JS comment & trailing comma & chatty prose wrapper
        body = body.replace("\n}", ", // trailing comma from weak model\n}")
        return f"Sure! Here is the MuJoCo world JSON:\n```json\n// generated by weak model\n{body}\n```\nHope this helps!"
