"""Lightweight High-Detail Procedural Object & Drawer-Handle Visual Asset Library (`sim/object_asset_library.py`).

Follows the exact `contype="0" conaffinity="0" mass="0.0005"` visual/physics separation philosophy
of `sim/embodiment_library.py`:
  - Physical collision bodies, inertia, and realistic H13 relative proportions stay untouched.
  - Pure-Python procedural multi-geom overlays and inline `<mesh vertex=... face=.../>` revolved
    shells add crisp silhouette fidelity for frequent tabletop objects (mug, cup, bottle, can,
    bowl, pot, pan, pen, marker, cloth) and drawer pulls (`bar_pull`, `recessed_pull`).
  - Zero external binary mesh files; zero Git bloat; clean `asset_preset="none"` /
    `handle_style="simple_box"` fallback.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

ObjectAssetPreset = Literal[
    "auto",
    "none",
    "mug",
    "cup",
    "bottle",
    "can",
    "bowl",
    "pot",
    "pan",
    "pen",
    "marker",
    "cloth",
]
DrawerHandleStyle = Literal["bar_pull", "recessed_pull", "simple_box"]


@dataclass(frozen=True)
class ObjectAssetProfile:
    key: str
    display_name: str
    category: Literal["container", "object", "both"]
    visual_features: tuple[str, ...]
    description: str


OBJECT_ASSET_REGISTRY: dict[str, ObjectAssetProfile] = {
    "mug": ObjectAssetProfile(
        key="mug",
        display_name="Ceramic Mug",
        category="both",
        visual_features=("glazed_rim", "foot_ring", "inner_shadow", "c_handle"),
        description="Ceramic mug with glazed lip ring, recessed foot ring, inner shadow, and 3-capsule ergonomic C-handle.",
    ),
    "cup": ObjectAssetProfile(
        key="cup",
        display_name="Beverage Cup",
        category="both",
        visual_features=("glazed_rim", "foot_ring", "inner_shadow"),
        description="Compact tumbler/cup with tapered rim highlight and recessed base ring.",
    ),
    "bottle": ObjectAssetProfile(
        key="bottle",
        display_name="Tapered Bottle",
        category="object",
        visual_features=("revolved_shoulder", "neck_ring", "ridged_cap", "label_band", "base_ring"),
        description="Pure-Python revolved tapered bottle collar, neck ring, cap crown, wrap label, and base foot.",
    ),
    "can": ObjectAssetProfile(
        key="can",
        display_name="Beverage Can",
        category="object",
        visual_features=("crimped_top_rim", "crimped_bottom_rim", "recessed_lid", "pull_tab", "wrap_stripe"),
        description="Aluminum soda can with brushed rims, recessed dark lid, metallic pull-tab, and center stripe.",
    ),
    "bowl": ObjectAssetProfile(
        key="bowl",
        display_name="Ceramic/Metal Bowl",
        category="both",
        visual_features=("bevel_rim", "foot_ring", "inner_shadow", "accent_band"),
        description="Open-top bowl with smooth bevel lip ring, outer accent ring, and recessed inner shadow.",
    ),
    "pot": ObjectAssetProfile(
        key="pot",
        display_name="Cooking Pot",
        category="container",
        visual_features=("metallic_rim", "foot_ring", "inner_shadow", "accent_band"),
        description="Hollow metallic pot with brushed lip highlight, outer bead ring, and base ring.",
    ),
    "pan": ObjectAssetProfile(
        key="pan",
        display_name="Shallow Pan",
        category="container",
        visual_features=("metallic_rim", "foot_ring", "inner_shadow"),
        description="Shallow pan with metallic rim highlight and recessed cooking base.",
    ),
    "pen": ObjectAssetProfile(
        key="pen",
        display_name="Pen",
        category="object",
        visual_features=("nose_cone", "nib_tip", "rubber_grip", "pocket_clip", "cap_seam", "rear_plug"),
        description="Slim writing pen with tapered nose cone, rubberized grip band, pocket clip, and seam rings.",
    ),
    "marker": ObjectAssetProfile(
        key="marker",
        display_name="Marker / Highlighter",
        category="object",
        visual_features=("nose_cone", "nib_tip", "rubber_grip", "pocket_clip", "cap_seam", "rear_plug"),
        description="Dry-erase marker/highlighter with capped barrel collar, clip bar, and nib end trim.",
    ),
    "cloth": ObjectAssetProfile(
        key="cloth",
        display_name="Folded Cloth",
        category="object",
        visual_features=("hem_strips",),
        description="Tabletop cloth/towel with subtle stitched hem trim strips.",
    ),
}


def list_available_object_assets() -> list[dict[str, Any]]:
    """Return catalog of available lightweight `contype=0` procedural object asset presets."""
    return [
        {
            "key": prof.key,
            "display_name": prof.display_name,
            "category": prof.category,
            "visual_features": list(prof.visual_features),
            "description": prof.description,
        }
        for prof in OBJECT_ASSET_REGISTRY.values()
    ]


def _fmt(vals: tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{float(x):.5f}" for x in vals)


def _emit_visual_geom(parent: ET.Element, attrs: dict[str, str]) -> str:
    g = dict(attrs)
    g["contype"] = "0"
    g["conaffinity"] = "0"
    # Zero mass & density ensures pure visual separation with ZERO CoM/inertia perturbation!
    g["mass"] = "0"
    g["density"] = "0"
    ET.SubElement(parent, "geom", g)
    return g["name"]


def add_object_asset_materials(asset: ET.Element) -> None:
    """Register shared crisp PBR-like accent materials for lightweight tabletop object visuals."""
    mats = (
        ("obj_metal_chrome", "0.84 0.85 0.88 1.0", "0.88", "0.82"),
        ("obj_metal_brushed", "0.70 0.72 0.75 1.0", "0.62", "0.52"),
        ("obj_rubber_grip", "0.14 0.15 0.17 1.0", "0.08", "0.10"),
        ("obj_ceramic_glaze", "0.91 0.90 0.87 1.0", "0.58", "0.64"),
        ("obj_plastic_cap", "0.86 0.87 0.90 1.0", "0.38", "0.42"),
        ("obj_dark_trim", "0.16 0.17 0.19 1.0", "0.24", "0.28"),
        ("obj_pull_tab", "0.78 0.79 0.82 1.0", "0.80", "0.74"),
        ("obj_inner_shadow", "0.11 0.11 0.12 0.55", "0.05", "0.08"),
    )
    existing = {el.attrib.get("name") for el in asset.findall("material")}
    for name, rgba, spec, shin in mats:
        if name not in existing:
            ET.SubElement(asset, "material", {"name": name, "rgba": rgba, "specular": spec, "shininess": shin})


def _unique_mesh_name(asset: ET.Element, desired: str) -> str:
    existing = {el.attrib.get("name") for el in asset.findall("mesh")}
    if desired not in existing:
        return desired
    idx = 1
    while f"{desired}_{idx}" in existing:
        idx += 1
    return f"{desired}_{idx}"


def _add_revolved_mesh(
    asset: ET.Element,
    mesh_name: str,
    profile_rz: list[tuple[float, float]],
    *,
    segments: int = 16,
) -> str:
    """Create a pure-Python inline revolved `<mesh vertex=... face=.../>` asset (zero external files).

    `profile_rz` is a list of `(radius, z)` rings ordered from bottom to top with `radius > 0`.
    Generates explicit indexed triangles with outward-pointing normals so MuJoCo 4.0.1 renders
    tapered/collared shells cleanly without convex-hull artifacts.
    """
    n_rings = len(profile_rz)
    if n_rings < 2 or segments < 6:
        raise ValueError("Revolved mesh requires >= 2 rings and >= 6 segments")

    verts: list[float] = []
    faces: list[int] = []
    for r, z in profile_rz:
        rr = max(0.001, float(r))
        zz = float(z)
        for k in range(segments):
            ang = (2.0 * math.pi * k) / segments
            verts.extend([rr * math.cos(ang), rr * math.sin(ang), zz])

    for ri in range(n_rings - 1):
        row0 = ri * segments
        row1 = (ri + 1) * segments
        for k in range(segments):
            kn = (k + 1) % segments
            a = row0 + k
            b = row0 + kn
            c = row1 + kn
            d = row1 + k
            # Outward CCW winding
            faces.extend([a, b, c, a, c, d])

    # Cap bottom and top rings for clean manifold visuals
    bot_center_idx = len(verts) // 3
    verts.extend([0.0, 0.0, float(profile_rz[0][1])])
    top_center_idx = bot_center_idx + 1
    verts.extend([0.0, 0.0, float(profile_rz[-1][1])])
    top_row = (n_rings - 1) * segments
    for k in range(segments):
        kn = (k + 1) % segments
        faces.extend([bot_center_idx, kn, k])
        faces.extend([top_center_idx, top_row + k, top_row + kn])

    unique_name = _unique_mesh_name(asset, mesh_name)
    vstr = " ".join(f"{v:.5f}" for v in verts)
    fstr = " ".join(str(i) for i in faces)
    ET.SubElement(asset, "mesh", {"name": unique_name, "vertex": vstr, "face": fstr})
    return unique_name


def _add_ring_mesh(
    asset: ET.Element,
    mesh_name: str,
    r_inner: float,
    r_outer: float,
    z_bot: float,
    z_top: float,
    *,
    segments: int = 16,
) -> str:
    """Create a pure-Python thin hollow annulus `<mesh vertex=... face=.../>` for crisp rims/lip rings."""
    ri = max(0.002, float(r_inner))
    ro = max(ri + 0.001, float(r_outer))
    zb = float(z_bot)
    zt = max(zb + 0.0008, float(z_top))
    verts: list[float] = []
    faces: list[int] = []
    # 4 rings: outer_bot, outer_top, inner_top, inner_bot
    rings = ((ro, zb), (ro, zt), (ri, zt), (ri, zb))
    for r, z in rings:
        for k in range(segments):
            ang = (2.0 * math.pi * k) / segments
            verts.extend([r * math.cos(ang), r * math.sin(ang), z])

    def _connect_strip(r0: int, r1: int) -> None:
        base0 = r0 * segments
        base1 = r1 * segments
        for k in range(segments):
            kn = (k + 1) % segments
            a = base0 + k
            b = base0 + kn
            c = base1 + kn
            d = base1 + k
            faces.extend([a, b, c, a, c, d])

    _connect_strip(0, 1)  # outer wall
    _connect_strip(1, 2)  # top lip
    _connect_strip(2, 3)  # inner wall
    _connect_strip(3, 0)  # bottom lip

    unique_name = _unique_mesh_name(asset, mesh_name)
    vstr = " ".join(f"{v:.5f}" for v in verts)
    fstr = " ".join(str(i) for i in faces)
    ET.SubElement(asset, "mesh", {"name": unique_name, "vertex": vstr, "face": fstr})
    return unique_name


def infer_object_asset_preset(name: str, preset: str = "auto") -> str:
    """Resolve an object's `asset_preset` keyword safely without ever failing."""
    p = (preset or "auto").lower().strip()
    if p == "none":
        return "none"
    if p in OBJECT_ASSET_REGISTRY:
        return p
    low = (name or "").lower()
    if "mug" in low:
        return "mug"
    if "cup" in low:
        return "cup"
    if any(t in low for t in ("bottle", "flask")):
        return "bottle"
    if any(t in low for t in ("coke", "soda", "cola", "pepsi", "can")):
        return "can"
    if "bowl" in low:
        return "bowl"
    if any(t in low for t in ("pan", "saucepan")):
        return "pan"
    if "pot" in low:
        return "pot"
    if any(t in low for t in ("marker", "sharpie", "highlighter")):
        return "marker"
    if any(t in low for t in ("pen", "pencil")):
        return "pen"
    if any(t in low for t in ("cloth", "towel", "napkin")):
        return "cloth"
    return "none"


def infer_container_asset_preset(name: str, preset: str = "auto") -> str:
    """Resolve a hollow container's `asset_preset` keyword safely."""
    p = (preset or "auto").lower().strip()
    if p == "none":
        return "none"
    if p in ("mug", "cup", "bowl", "pot", "pan"):
        return p
    low = (name or "").lower()
    if "mug" in low:
        return "mug"
    if "cup" in low:
        return "cup"
    if "pan" in low or "saucepan" in low:
        return "pan"
    if "pot" in low:
        return "pot"
    if "bowl" in low:
        return "bowl"
    return "bowl"


def _euler_deg_to_rot(euler_deg: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = [math.radians(float(a)) for a in euler_deg]
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    rot_x = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float64)
    rot_y = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float64)
    rot_z = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float64)
    return rot_x @ rot_y @ rot_z


def _compute_local_bbox_and_axis(parts: list[Any]) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute local `(center_xyz, half_extents_xyz, primary_axis_0_1_2)` from sanitized parts."""
    mins = np.array([1e9, 1e9, 1e9], dtype=np.float64)
    maxs = np.array([-1e9, -1e9, -1e9], dtype=np.float64)
    for p in parts:
        c = np.asarray(p.pos, dtype=np.float64)
        rot = _euler_deg_to_rot(p.euler)
        s = [float(x) for x in p.size]
        if p.shape == "sphere":
            he = np.array([s[0], s[0], s[0]], dtype=np.float64)
        elif p.shape in ("cylinder", "capsule"):
            rad = s[0]
            hl = s[1] if len(s) > 1 else rad
            ax = rot[:, 2]
            if p.shape == "capsule":
                he = np.abs(ax) * hl + rad
            else:
                he = np.abs(ax) * hl + rad * np.sqrt(np.maximum(0.0, 1.0 - ax * ax))
        else:
            sx = s[0]
            sy = s[1] if len(s) > 1 else sx
            sz = s[2] if len(s) > 2 else sy
            he = np.abs(rot[:, 0]) * sx + np.abs(rot[:, 1]) * sy + np.abs(rot[:, 2]) * sz
        mins = np.minimum(mins, c - he)
        maxs = np.maximum(maxs, c + he)
    if np.any(mins > maxs):
        return np.zeros(3, dtype=np.float64), np.array([0.02, 0.02, 0.02], dtype=np.float64), 2
    center = 0.5 * (mins + maxs)
    half_ext = np.maximum(0.002, 0.5 * (maxs - mins))
    primary_axis = int(np.argmax(half_ext))
    return center, half_ext, primary_axis


def _axis_basis(primary_axis: int) -> tuple[str, np.ndarray, np.ndarray]:
    """Return `(euler_str_mapping_Z_to_axis, unit_axis_vec, unit_perp_vec)`."""
    if primary_axis == 0:
        return "0 90 0", np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    if primary_axis == 1:
        return "90 0 0", np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    return "0 0 0", np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])


def add_container_visual_details(
    asset: ET.Element,
    body: ET.Element,
    cont: Any,
    *,
    support_z: float = 0.0,
) -> list[str]:
    """Attach lightweight `contype=0` visual detail rings/handles to a `HollowContainerSpec` body.

    Strictly honors `cont.outer_radius`, `cont.wall_thickness`, and `cont.height` (never bloats collision).
    """
    _ = support_z
    preset = infer_container_asset_preset(cont.name, getattr(cont, "asset_preset", "auto"))
    if preset == "none":
        return []

    r_out = float(cont.outer_radius)
    wt = min(float(cont.wall_thickness), r_out * 0.35)
    h = float(cont.height)
    r_in = max(0.008, r_out - wt)
    seg = max(12, int(getattr(cont, "segments", 16)))
    emitted: list[str] = []

    is_metal = preset in ("pot", "pan")
    rim_mat = "obj_metal_chrome" if is_metal else "obj_ceramic_glaze"
    foot_mat = "obj_metal_brushed" if is_metal else "obj_dark_trim"

    # 1. Crisp beveled top lip ring (inline revolved annulus mesh, contype=0)
    lip_h = min(0.0045, max(0.0022, h * 0.07))
    lip_mesh = _add_ring_mesh(
        asset,
        f"cmesh_{cont.name}_lip",
        max(0.004, r_in - 0.0006),
        r_out + 0.0012,
        max(0.004, h - lip_h * 0.6),
        h + lip_h * 0.45,
        segments=seg,
    )
    emitted.append(
        _emit_visual_geom(
            body,
            {
                "name": f"contdet_{cont.name}_lip_rim",
                "type": "mesh",
                "mesh": lip_mesh,
                "material": rim_mat,
            },
        )
    )

    # 2. Recessed base foot ring (thin visual trim ring near z=0)
    foot_h = min(0.005, max(0.0025, h * 0.08))
    foot_mesh = _add_ring_mesh(
        asset,
        f"cmesh_{cont.name}_foot",
        max(0.004, r_out * 0.72),
        r_out * 0.92,
        0.0002,
        foot_h,
        segments=seg,
    )
    emitted.append(
        _emit_visual_geom(
            body,
            {
                "name": f"contdet_{cont.name}_foot_ring",
                "type": "mesh",
                "mesh": foot_mesh,
                "material": foot_mat,
            },
        )
    )

    # 3. Inner recessed bottom shadow disc for realistic hollow depth cue
    emitted.append(
        _emit_visual_geom(
            body,
            {
                "name": f"contdet_{cont.name}_inner_shadow",
                "type": "cylinder",
                "pos": _fmt((0.0, 0.0, wt + 0.0006)),
                "size": _fmt((max(0.006, r_in - 0.001), 0.0005)),
                "material": "obj_inner_shadow",
            },
        )
    )

    # 4. Subtle outer contour accent ring for bowls/pots/mugs
    if preset in ("bowl", "pot", "mug"):
        band_z = h * 0.58
        band_mesh = _add_ring_mesh(
            asset,
            f"cmesh_{cont.name}_band",
            max(0.006, r_out - 0.0002),
            r_out + 0.0009,
            band_z - 0.0016,
            band_z + 0.0016,
            segments=seg,
        )
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"contdet_{cont.name}_accent_band",
                    "type": "mesh",
                    "mesh": band_mesh,
                    "material": "obj_metal_brushed" if is_metal else "obj_ceramic_glaze",
                },
            )
        )

    # 5. Ergonomic 3-capsule C-handle for mugs if no explicit handle is already defined
    if preset == "mug" and not getattr(cont, "has_handles", False) and float(getattr(cont, "handle_length", 0.0)) <= 0.01:
        proj = min(0.020, max(0.012, r_out * 0.40))
        hr = min(0.0042, max(0.0028, r_out * 0.08))
        z_hi = h * 0.78
        z_lo = h * 0.24
        x0 = r_out - 0.001
        x1 = r_out + proj
        c_mat = f"mat_cont_{cont.name}"
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"contdet_{cont.name}_c_handle_top",
                    "type": "capsule",
                    "fromto": _fmt((x0, 0.0, z_hi, x1, 0.0, z_hi - 0.004)),
                    "size": f"{hr:.5f}",
                    "material": c_mat,
                },
            )
        )
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"contdet_{cont.name}_c_handle_spine",
                    "type": "capsule",
                    "fromto": _fmt((x1, 0.0, z_hi - 0.004, x1, 0.0, z_lo + 0.004)),
                    "size": f"{hr:.5f}",
                    "material": c_mat,
                },
            )
        )
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"contdet_{cont.name}_c_handle_bot",
                    "type": "capsule",
                    "fromto": _fmt((x1, 0.0, z_lo + 0.004, x0, 0.0, z_lo)),
                    "size": f"{hr:.5f}",
                    "material": c_mat,
                },
            )
        )

    return emitted


def add_object_visual_details(
    asset: ET.Element,
    body: ET.Element,
    obj: Any,
    clean_parts: list[Any],
) -> list[str]:
    """Attach lightweight `contype=0` procedural visual details to a `MultiPartObjectSpec` body.

    Strictly derives dimensions from the object's existing sanitized bounding box so collision
    geometry and H13 relative proportions are 100% preserved.
    """
    preset = infer_object_asset_preset(obj.name, getattr(obj, "asset_preset", "auto"))
    if preset == "none" or not clean_parts:
        return []

    center, he, primary_axis = _compute_local_bbox_and_axis(clean_parts)
    euler_str, u_ax, u_perp = _axis_basis(primary_axis)
    hl = float(he[primary_axis])
    other_axes = [i for i in range(3) if i != primary_axis]
    r_lat = max(0.003, float(0.5 * (he[other_axes[0]] + he[other_axes[1]])))
    emitted: list[str] = []

    if preset == "can":
        # Crimped brushed aluminum rims, recessed dark lid, metallic pull-tab, and mid-body label stripe
        rim_r = max(0.008, r_lat * 0.96)
        for tag, sgn in (("top", 1.0), ("bot", -1.0)):
            p_rim = center + u_ax * (sgn * max(0.005, hl - 0.003))
            emitted.append(
                _emit_visual_geom(
                    body,
                    {
                        "name": f"objdet_{obj.name}_rim_{tag}",
                        "type": "cylinder",
                        "pos": _fmt(p_rim),
                        "euler": euler_str,
                        "size": _fmt((rim_r, 0.0028)),
                        "material": "obj_metal_chrome",
                    },
                )
            )
        p_lid = center + u_ax * (hl - 0.0002)
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_lid_inner",
                    "type": "cylinder",
                    "pos": _fmt(p_lid),
                    "euler": euler_str,
                    "size": _fmt((max(0.005, rim_r * 0.80), 0.0009)),
                    "material": "obj_metal_brushed",
                },
            )
        )
        p_tab = center + u_ax * (hl + 0.0012) + u_perp * (rim_r * 0.16)
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_pull_tab",
                    "type": "box",
                    "pos": _fmt(p_tab),
                    "euler": euler_str,
                    "size": _fmt((max(0.003, rim_r * 0.18), max(0.004, rim_r * 0.30), 0.0009)),
                    "material": "obj_pull_tab",
                },
            )
        )
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_stripe",
                    "type": "cylinder",
                    "pos": _fmt(center),
                    "euler": euler_str,
                    "size": _fmt((r_lat + 0.0006, max(0.003, hl * 0.14))),
                    "material": "obj_ceramic_glaze",
                },
            )
        )
        return emitted

    if preset == "bottle":
        # Pure-Python inline revolved tapered shoulder collar + neck ring + ridged cap crown + label band
        r_body = max(0.009, r_lat * 0.99)
        r_neck = max(0.005, r_body * 0.44)
        z_sh0 = hl * 0.28
        z_sh1 = hl * 0.72
        z_cap = hl * 0.90
        profile = [
            (r_body * 1.01, z_sh0),
            (r_body * 0.96, z_sh0 + (z_sh1 - z_sh0) * 0.28),
            (r_body * 0.74, z_sh0 + (z_sh1 - z_sh0) * 0.60),
            (r_neck * 1.10, z_sh1),
            (r_neck, z_cap),
        ]
        m_shoulder = _add_revolved_mesh(asset, f"omesh_{obj.name}_shoulder", profile, segments=16)
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_shoulder_mesh",
                    "type": "mesh",
                    "mesh": m_shoulder,
                    "pos": _fmt(center),
                    "euler": euler_str,
                    "material": "obj_plastic_cap",
                },
            )
        )
        # Neck collar ring
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_neck_ring",
                    "type": "cylinder",
                    "pos": _fmt(center + u_ax * (hl * 0.76)),
                    "euler": euler_str,
                    "size": _fmt((r_neck * 1.16, 0.0022)),
                    "material": "obj_metal_chrome",
                },
            )
        )
        # Ridged cap crown
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_cap_crown",
                    "type": "cylinder",
                    "pos": _fmt(center + u_ax * (hl * 0.94)),
                    "euler": euler_str,
                    "size": _fmt((r_neck * 1.12, max(0.003, hl * 0.07))),
                    "material": "obj_plastic_cap",
                },
            )
        )
        # Base foot ring & front wrap-around label band
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_base_ring",
                    "type": "cylinder",
                    "pos": _fmt(center - u_ax * max(0.004, hl - 0.003)),
                    "euler": euler_str,
                    "size": _fmt((r_body * 0.96, 0.0028)),
                    "material": "obj_metal_brushed",
                },
            )
        )
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_label_band",
                    "type": "cylinder",
                    "pos": _fmt(center - u_ax * (hl * 0.14)),
                    "euler": euler_str,
                    "size": _fmt((r_body + 0.0005, max(0.006, hl * 0.24))),
                    "material": "obj_ceramic_glaze",
                },
            )
        )
        return emitted

    if preset in ("pen", "marker"):
        # Oriented cleanly along the object's longest axis: rubber grip, cap seam, pocket clip, nose cone, rear plug
        r_bar = max(0.004, min(0.011, r_lat * 0.96))
        nose_prof = [
            (r_bar * 0.98, 0.0),
            (r_bar * 0.68, 0.007),
            (r_bar * 0.30, 0.012),
        ]
        m_nose = _add_revolved_mesh(asset, f"omesh_{obj.name}_nose", nose_prof, segments=12)
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_nose_cone",
                    "type": "mesh",
                    "mesh": m_nose,
                    "pos": _fmt(center + u_ax * max(0.010, hl - 0.012)),
                    "euler": euler_str,
                    "material": "obj_metal_chrome",
                },
            )
        )
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_nib_tip",
                    "type": "sphere",
                    "pos": _fmt(center + u_ax * (hl + 0.0005)),
                    "size": _fmt((max(0.0018, r_bar * 0.26),)),
                    "material": "obj_dark_trim",
                },
            )
        )
        # Rubber grip band near nose end
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_grip_band",
                    "type": "cylinder",
                    "pos": _fmt(center + u_ax * (hl * 0.46)),
                    "euler": euler_str,
                    "size": _fmt((r_bar + 0.0005, max(0.006, hl * 0.16))),
                    "material": "obj_rubber_grip",
                },
            )
        )
        # Cap seam metallic ring
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_cap_seam",
                    "type": "cylinder",
                    "pos": _fmt(center - u_ax * (hl * 0.30)),
                    "euler": euler_str,
                    "size": _fmt((r_bar + 0.0008, 0.0018)),
                    "material": "obj_metal_chrome",
                },
            )
        )
        # Slim pocket clip bar running along cap section
        clip_a = center - u_ax * (hl * 0.80) + u_perp * (r_bar + 0.0022)
        clip_b = center - u_ax * (hl * 0.34) + u_perp * (r_bar + 0.0022)
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_pocket_clip",
                    "type": "capsule",
                    "fromto": _fmt((*clip_a, *clip_b)),
                    "size": _fmt((max(0.0013, r_bar * 0.18),)),
                    "material": "obj_metal_chrome",
                },
            )
        )
        # Rear plug
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_rear_plug",
                    "type": "cylinder",
                    "pos": _fmt(center - u_ax * max(0.010, hl - 0.002)),
                    "euler": euler_str,
                    "size": _fmt((r_bar * 0.90, 0.0022)),
                    "material": "obj_dark_trim",
                },
            )
        )
        return emitted

    if preset in ("mug", "cup"):
        # MultiPartObjectSpec fallback mug/cup (top rim ring, dark opening disc, base ring, optional C-handle)
        r_cup = max(0.016, min(0.060, float(0.5 * (he[0] + he[1]))))
        h_half = float(he[2])
        lip_m = _add_ring_mesh(
            asset,
            f"omesh_{obj.name}_lip",
            max(0.008, r_cup * 0.86),
            r_cup + 0.0010,
            center[2] + h_half - 0.0035,
            center[2] + h_half + 0.0012,
            segments=16,
        )
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_lip_rim",
                    "type": "mesh",
                    "mesh": lip_m,
                    "material": "obj_ceramic_glaze",
                },
            )
        )
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_inner_top",
                    "type": "cylinder",
                    "pos": _fmt((center[0], center[1], center[2] + h_half + 0.0002)),
                    "size": _fmt((max(0.006, r_cup * 0.84), 0.0005)),
                    "material": "obj_inner_shadow",
                },
            )
        )
        emitted.append(
            _emit_visual_geom(
                body,
                {
                    "name": f"objdet_{obj.name}_foot_ring",
                    "type": "cylinder",
                    "pos": _fmt((center[0], center[1], center[2] - h_half + 0.002)),
                    "size": _fmt((r_cup * 0.90, 0.002)),
                    "material": "obj_dark_trim",
                },
            )
        )
        if preset == "mug":
            proj = min(0.018, r_cup * 0.40)
            hr = min(0.0040, max(0.0025, r_cup * 0.08))
            x0, x1 = center[0] + r_cup - 0.001, center[0] + r_cup + proj
            z_hi, z_lo = center[2] + h_half * 0.55, center[2] - h_half * 0.50
            hmat = f"mat_{obj.name}_{clean_parts[0].name}"
            emitted.append(
                _emit_visual_geom(
                    body,
                    {"name": f"objdet_{obj.name}_handle_top", "type": "capsule", "fromto": _fmt((x0, center[1], z_hi, x1, center[1], z_hi - 0.003)), "size": f"{hr:.5f}", "material": hmat},
                )
            )
            emitted.append(
                _emit_visual_geom(
                    body,
                    {"name": f"objdet_{obj.name}_handle_spine", "type": "capsule", "fromto": _fmt((x1, center[1], z_hi - 0.003, x1, center[1], z_lo + 0.003)), "size": f"{hr:.5f}", "material": hmat},
                )
            )
            emitted.append(
                _emit_visual_geom(
                    body,
                    {"name": f"objdet_{obj.name}_handle_bot", "type": "capsule", "fromto": _fmt((x1, center[1], z_lo + 0.003, x0, center[1], z_lo)), "size": f"{hr:.5f}", "material": hmat},
                )
            )
        return emitted

    if preset == "bowl":
        r_b = max(0.018, min(0.080, float(0.5 * (he[0] + he[1]))))
        h_half = float(he[2])
        lip_m = _add_ring_mesh(
            asset,
            f"omesh_{obj.name}_bowl_lip",
            max(0.008, r_b * 0.86),
            r_b + 0.0012,
            center[2] + h_half - 0.0032,
            center[2] + h_half + 0.0012,
            segments=16,
        )
        emitted.append(
            _emit_visual_geom(
                body,
                {"name": f"objdet_{obj.name}_lip_rim", "type": "mesh", "mesh": lip_m, "material": "obj_ceramic_glaze"},
            )
        )
        emitted.append(
            _emit_visual_geom(
                body,
                {"name": f"objdet_{obj.name}_inner_top", "type": "cylinder", "pos": _fmt((center[0], center[1], center[2] + h_half + 0.0002)), "size": _fmt((max(0.008, r_b * 0.84), 0.0005)), "material": "obj_inner_shadow"},
            )
        )
        emitted.append(
            _emit_visual_geom(
                body,
                {"name": f"objdet_{obj.name}_foot_ring", "type": "cylinder", "pos": _fmt((center[0], center[1], center[2] - h_half + 0.0018)), "size": _fmt((r_b * 0.72, 0.0018)), "material": "obj_dark_trim"},
            )
        )
        return emitted

    if preset == "cloth":
        # Subtle stitched hem trim strips along front/back borders
        for tag, sgn in (("front", -1.0), ("back", 1.0)):
            emitted.append(
                _emit_visual_geom(
                    body,
                    {
                        "name": f"objdet_{obj.name}_hem_{tag}",
                        "type": "box",
                        "pos": _fmt((center[0], center[1] + sgn * max(0.004, he[1] - 0.004), center[2] + he[2] + 0.0003)),
                        "size": _fmt((max(0.006, he[0] * 0.96), 0.0022, 0.0005)),
                        "material": "obj_dark_trim",
                    },
                )
            )
        return emitted

    return emitted


def add_drawer_handle_visuals(
    parent_body: ET.Element,
    *,
    prefix: str,
    center_pos: tuple[float, float, float],
    handle_half_w: float,
    handle_style: DrawerHandleStyle,
    handle_mat: str,
    front_half_x: float,
    front_half_z: float,
) -> list[str]:
    """Attach crisp `contype=0` drawer-handle pulls & panel bevel trims without changing collision bounds."""
    if handle_style == "simple_box":
        return []

    cx, cy, cz = float(center_pos[0]), float(center_pos[1]), float(center_pos[2])
    hw = max(0.025, float(handle_half_w))
    face_y = cy + 0.018  # flush on outer face of drawer_front (which sits ~18mm behind handle center)
    emitted: list[str] = []

    if handle_style == "bar_pull":
        # Escutcheon backing plate flush on drawer face
        emitted.append(
            _emit_visual_geom(
                parent_body,
                {
                    "name": f"{prefix}_vis_plate",
                    "type": "box",
                    "pos": _fmt((cx, face_y - 0.001, cz)),
                    "size": _fmt((hw + 0.008, 0.0018, 0.010)),
                    "material": handle_mat,
                },
            )
        )
        # Left & right brushed metallic cylindrical standoffs
        for side, sgn in (("l", -1.0), ("r", 1.0)):
            sx = cx + sgn * (hw * 0.78)
            emitted.append(
                _emit_visual_geom(
                    parent_body,
                    {
                        "name": f"{prefix}_vis_standoff_{side}",
                        "type": "cylinder",
                        "pos": _fmt((sx, 0.5 * (cy + face_y), cz)),
                        "euler": "90 0 0",
                        "size": _fmt((0.0045, max(0.004, abs(face_y - cy) * 0.5))),
                        "material": "obj_metal_brushed",
                    },
                )
            )
        # Rounded horizontal chrome grip bar
        emitted.append(
            _emit_visual_geom(
                parent_body,
                {
                    "name": f"{prefix}_vis_bar",
                    "type": "capsule",
                    "fromto": _fmt((cx - hw, cy, cz, cx + hw, cy, cz)),
                    "size": "0.0062",
                    "material": "obj_metal_chrome",
                },
            )
        )
    elif handle_style == "recessed_pull":
        # Recessed dark finger pocket frame + brushed bottom lip
        emitted.append(
            _emit_visual_geom(
                parent_body,
                {
                    "name": f"{prefix}_vis_pocket",
                    "type": "box",
                    "pos": _fmt((cx, face_y - 0.0015, cz)),
                    "size": _fmt((hw, 0.0022, 0.013)),
                    "material": "obj_dark_trim",
                },
            )
        )
        emitted.append(
            _emit_visual_geom(
                parent_body,
                {
                    "name": f"{prefix}_vis_lip",
                    "type": "capsule",
                    "fromto": _fmt((cx - hw + 0.004, cy + 0.008, cz - 0.010, cx + hw - 0.004, cy + 0.008, cz - 0.010)),
                    "size": "0.0038",
                    "material": "obj_metal_brushed",
                },
            )
        )

    # Subtle chamfer trim strips along drawer panel top/bottom edge for crisp depth cue
    for tag, sgn in (("top", 1.0), ("bot", -1.0)):
        emitted.append(
            _emit_visual_geom(
                parent_body,
                {
                    "name": f"{prefix}_vis_trim_{tag}",
                    "type": "box",
                    "pos": _fmt((cx, face_y - 0.0008, cz + sgn * max(0.010, front_half_z - 0.003))),
                    "size": _fmt((max(0.020, front_half_x - 0.004), 0.0012, 0.0018)),
                    "material": "obj_dark_trim",
                },
            )
        )

    return emitted
