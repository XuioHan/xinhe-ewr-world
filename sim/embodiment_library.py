"""Modular High-Detail Embodiment Asset Library (`sim/embodiment_library.py`).

Supports a **hybrid official-CAD + procedural architecture**:
  - When official `google-deepmind/mujoco_menagerie` STL/OBJ CAD meshes are present locally
    in `assets/menagerie/<subdir>/` (gitignored, fetched via `scripts/fetch_menagerie_assets.py`),
    high-resolution CAD visual shells & authentic vendor textures are mounted onto our
    rock-solid 5-DOF articulated robot joints & gripper fingers (`contype=0 conaffinity=0`).
  - Whenever local Menagerie meshes are absent or `use_menagerie_meshes=False`, it falls back
    seamlessly to our hardware-faithful procedural multi-geom models.

Registered embodiments:
  - `franka`       : Franka Emika Panda (`franka_emika_panda` — real `hand_0..4.obj`, `finger_0/1.obj`, wrist stereo cam)
  - `google_robot` : Google / Everyday Robot (`google_robot` — real `link_gripper_v.obj`, `link_finger_base_v.obj`, `link_finger_tip_v.obj`, textured!)
  - `widowx`       : Trossen WidowX-250s (`trossen_wx250s` — real `wx250s_7_gripper.stl`, `wx250s_9_gripper_bar.stl`, `wx250s_10_gripper_finger.stl`)
  - `sawyer`       : Rethink Robotics Sawyer (`rethink_robotics_sawyer` — real `l6_0..5.obj`, `base_0/1.obj`)
  - `dexterous_hand` / `quadruped`: extensible non-arm slots (Harness never mandates an arm!).
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

EmbodimentFamily = Literal["fixed_base_arm", "dexterous_hand", "quadruped", "mobile_manipulator", "none"]
DEFAULT_MENAGERIE_ROOT = Path(__file__).resolve().parent.parent / "assets" / "menagerie"


@dataclass(frozen=True)
class EmbodimentProfile:
    key: str
    display_name: str
    family: EmbodimentFamily
    typical_datasets: tuple[str, ...]
    default_mount_side: str
    gripper_style: str
    description: str
    menagerie_subdir: str | None = None


EMBODIMENT_REGISTRY: dict[str, EmbodimentProfile] = {
    "franka": EmbodimentProfile(
        key="franka",
        display_name="Franka Emika Panda (DROID Wrist-Cam)",
        family="fixed_base_arm",
        typical_datasets=("droid", "robomimic", "oxe"),
        default_mount_side="back_right",
        gripper_style="franka_hand_parallel",
        description="Official Franka Emika Panda Hand & finger CAD meshes, white/black harmonic-drive rings, and front wrist stereo camera.",
        menagerie_subdir="franka_emika_panda",
    ),
    "google_robot": EmbodimentProfile(
        key="google_robot",
        display_name="Google / Everyday Robot Arm",
        family="mobile_manipulator",
        typical_datasets=("oxe/fractal20220817_data", "rt1"),
        default_mount_side="right_front",
        gripper_style="everyday_tan_scoop",
        description="Official textured Everyday Robot gripper & contoured tan 2-finger scoop paddles CAD meshes.",
        menagerie_subdir="google_robot",
    ),
    "widowx": EmbodimentProfile(
        key="widowx",
        display_name="Trossen WidowX-250s 6DOF",
        family="fixed_base_arm",
        typical_datasets=("oxe/bridge", "bridge_v2"),
        default_mount_side="top_center",
        gripper_style="widowx_skeletal_pincer",
        description="Official Trossen WX250s matte-black STL gripper, bar & skeletal pincers, dual parallel upper-arm rails, and Dynamixel servo blocks.",
        menagerie_subdir="trossen_wx250s",
    ),
    "sawyer": EmbodimentProfile(
        key="sawyer",
        display_name="Rethink Robotics Sawyer",
        family="fixed_base_arm",
        typical_datasets=("robonet",),
        default_mount_side="back_center",
        gripper_style="sawyer_electric_parallel",
        description="Official Rethink Sawyer wrist/base CAD meshes, glossy crimson motor pods, black cable hose, and electric parallel jaws.",
        menagerie_subdir="rethink_robotics_sawyer",
    ),
    "dexterous_hand": EmbodimentProfile(
        key="dexterous_hand",
        display_name="Multi-Finger Dexterous Hand (Extensible Slot)",
        family="dexterous_hand",
        typical_datasets=("dexterous", "shadow_hand", "allegro"),
        default_mount_side="back_center",
        gripper_style="multi_finger",
        description="Reserved modular embodiment slot for Shadow/Allegro/LEAP dexterous hands.",
        menagerie_subdir="shadow_hand",
    ),
    "quadruped": EmbodimentProfile(
        key="quadruped",
        display_name="Quadruped Locomotion Robot (Extensible Slot)",
        family="quadruped",
        typical_datasets=("locomotion", "go2", "spot"),
        default_mount_side="back_center",
        gripper_style="none",
        description="Reserved modular embodiment slot for Unitree Go2 / Boston Dynamics Spot quadrupeds.",
        menagerie_subdir="unitree_go2",
    ),
}


def has_local_menagerie_meshes(style: str, menagerie_root: Path | None = None) -> bool:
    """Return True if the exact required visual CAD mesh files exist locally for `style`."""
    prof = EMBODIMENT_REGISTRY.get(style)
    if prof is None or not prof.menagerie_subdir:
        return False
    adir = (menagerie_root or DEFAULT_MENAGERIE_ROOT) / prof.menagerie_subdir / "assets"
    if not adir.is_dir():
        return False
    sentinels = {
        "franka": ("hand_0.obj", "hand_1.obj", "hand_4.obj", "finger_0.obj", "finger_1.obj"),
        "google_robot": ("link_gripper_v.obj", "link_finger_base_v.obj", "link_finger_tip_v.obj", "robot_texture.png"),
        "widowx": ("wx250s_7_gripper.stl", "wx250s_9_gripper_bar.stl", "wx250s_10_gripper_finger.stl"),
        "sawyer": ("l6_1.obj", "l6_2.obj", "l6_3.obj", "base_0.obj", "base_1.obj"),
    }
    req = sentinels.get(style)
    if not req:
        return False
    return all((adir / fn).is_file() for fn in req)


def list_available_embodiments(menagerie_root: Path | None = None) -> list[dict[str, Any]]:
    """Return catalog of registered embodiments + whether local Menagerie CAD meshes are ready."""
    root = menagerie_root or DEFAULT_MENAGERIE_ROOT
    out: list[dict[str, Any]] = []
    for k, prof in EMBODIMENT_REGISTRY.items():
        out.append(
            {
                "key": k,
                "display_name": prof.display_name,
                "family": prof.family,
                "default_mount_side": prof.default_mount_side,
                "gripper_style": prof.gripper_style,
                "menagerie_local_available": has_local_menagerie_meshes(k, root),
                "description": prof.description,
            }
        )
    return out


def _fmt(vals: tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{float(x):.5f}" for x in vals)


def _mesh_path(style: str, filename: str, menagerie_root: Path | None = None) -> str:
    prof = EMBODIMENT_REGISTRY[style]
    assert prof.menagerie_subdir is not None
    p = (menagerie_root or DEFAULT_MENAGERIE_ROOT) / prof.menagerie_subdir / "assets" / filename
    return p.resolve().as_posix()


def add_embodiment_materials(asset: ET.Element) -> None:
    """Register rich hardware-specific PBR-like MuJoCo materials for all robot embodiments."""
    mats = (
        ("emb_franka_white", "0.93 0.93 0.94 1.0", "0.38", "0.45"),
        ("emb_franka_dark", "0.14 0.15 0.17 1.0", "0.22", "0.28"),
        ("emb_franka_silver", "0.76 0.77 0.79 1.0", "0.70", "0.65"),
        ("emb_franka_cam_lens", "0.06 0.08 0.11 1.0", "0.85", "0.85"),
        ("emb_google_shell", "0.84 0.83 0.80 1.0", "0.22", "0.26"),
        ("emb_google_bellows", "0.18 0.18 0.20 1.0", "0.15", "0.18"),
        ("emb_google_tan_jaw", "0.78 0.67 0.52 1.0", "0.18", "0.22"),
        ("emb_google_pad_dark", "0.20 0.19 0.18 1.0", "0.12", "0.14"),
        ("emb_widowx_matte_blk", "0.10 0.10 0.11 1.0", "0.24", "0.30"),
        ("emb_widowx_servo", "0.15 0.16 0.18 1.0", "0.32", "0.38"),
        ("emb_widowx_metal", "0.52 0.54 0.57 1.0", "0.62", "0.58"),
        ("emb_sawyer_red", "0.68 0.10 0.09 1.0", "0.48", "0.55"),
        ("emb_sawyer_cap", "0.11 0.11 0.12 1.0", "0.26", "0.30"),
        ("emb_sawyer_silver", "0.74 0.75 0.77 1.0", "0.68", "0.62"),
        ("emb_invis_contact", "0.0 0.0 0.0 0.0", "0.0", "0.0"),
    )
    for name, rgba, spec, shin in mats:
        ET.SubElement(asset, "material", {"name": name, "rgba": rgba, "specular": spec, "shininess": shin})


def add_menagerie_mesh_assets(
    asset: ET.Element,
    style: str,
    *,
    use_menagerie_meshes: bool = True,
    menagerie_root: Path | None = None,
) -> bool:
    """Register official Menagerie CAD meshes & vendor textures for `style` if available locally.
    Returns True when Menagerie CAD mode is active for this embodiment.
    """
    if not use_menagerie_meshes or not has_local_menagerie_meshes(style, menagerie_root):
        return False

    if style == "franka":
        for fn in ("hand_0.obj", "hand_1.obj", "hand_2.obj", "hand_3.obj", "hand_4.obj", "finger_0.obj", "finger_1.obj"):
            ET.SubElement(asset, "mesh", {"name": f"mng_franka_{fn[:-4]}", "file": _mesh_path(style, fn, menagerie_root)})
        return True

    if style == "google_robot":
        for tex_name, fn in (
            ("mng_g_robot_tex", "robot_texture.png"),
            ("mng_g_fbase_tex", "finger_base_texture.png"),
            ("mng_g_ftip_tex", "finger_tip_texture.png"),
        ):
            ET.SubElement(asset, "texture", {"name": tex_name, "type": "2d", "file": _mesh_path(style, fn, menagerie_root)})
        ET.SubElement(asset, "material", {"name": "mng_g_robot_mat", "texture": "mng_g_robot_tex", "specular": "0.24", "shininess": "0.26"})
        ET.SubElement(asset, "material", {"name": "mng_g_fbase_mat", "texture": "mng_g_fbase_tex", "specular": "0.18", "shininess": "0.22"})
        ET.SubElement(asset, "material", {"name": "mng_g_ftip_mat", "texture": "mng_g_ftip_tex", "specular": "0.16", "shininess": "0.18"})
        for fn in ("link_gripper_v.obj", "link_finger_base_v.obj", "link_finger_tip_v.obj"):
            ET.SubElement(asset, "mesh", {"name": f"mng_google_{fn[:-4]}", "file": _mesh_path(style, fn, menagerie_root)})
        return True

    if style == "widowx":
        ET.SubElement(asset, "texture", {"name": "mng_wx_tex", "type": "2d", "file": _mesh_path(style, "interbotix_black.png", menagerie_root)})
        ET.SubElement(asset, "material", {"name": "mng_wx_black", "texture": "mng_wx_tex", "specular": "0.28", "shininess": "0.34"})
        for fn in ("wx250s_7_gripper.stl", "wx250s_9_gripper_bar.stl", "wx250s_10_gripper_finger.stl"):
            ET.SubElement(
                asset,
                "mesh",
                {"name": f"mng_wx_{fn[:-4]}", "file": _mesh_path(style, fn, menagerie_root), "scale": "0.001 0.001 0.001"},
            )
        return True

    if style == "sawyer":
        for fn in ("l6_0.obj", "l6_1.obj", "l6_2.obj", "l6_3.obj", "l6_4.obj", "l6_5.obj", "base_0.obj", "base_1.obj"):
            ET.SubElement(asset, "mesh", {"name": f"mng_sawyer_{fn[:-4]}", "file": _mesh_path(style, fn, menagerie_root)})
        return True

    return False


def _emit_visual_geoms(parent: ET.Element, geoms: list[dict[str, str]]) -> None:
    for g in geoms:
        d = dict(g)
        d["contype"] = "0"
        d["conaffinity"] = "0"
        if "mass" not in d:
            d["mass"] = "0.0005"
        ET.SubElement(parent, "geom", d)


def add_detailed_pedestal_geoms(ped: ET.Element, style: str, z_sh: float, *, menagerie_active: bool = False) -> None:
    """Hardware-faithful bolted base pedestal geometry per robot type."""
    if style == "franka":
        _emit_visual_geoms(
            ped,
            [
                {"name": "arm_base_flange", "type": "cylinder", "pos": "0 0 0.012", "size": "0.076 0.012", "material": "emb_franka_dark"},
                {"name": "arm_base_plinth", "type": "box", "pos": "-0.020 0 0.036", "size": "0.068 0.056 0.022", "material": "emb_franka_white"},
                {"name": "arm_base_column", "type": "cylinder", "pos": _fmt((0.0, 0.0, z_sh * 0.48)), "size": _fmt((0.044, z_sh * 0.42)), "material": "emb_franka_white"},
                {"name": "arm_base_ring_low", "type": "cylinder", "pos": _fmt((0.0, 0.0, z_sh * 0.30)), "size": "0.046 0.008", "material": "emb_franka_dark"},
                {"name": "arm_base_collar", "type": "cylinder", "pos": _fmt((0.0, 0.0, z_sh - 0.026)), "size": "0.047 0.018", "material": "emb_franka_dark"},
                {"name": "arm_base_silver_ring", "type": "cylinder", "pos": _fmt((0.0, 0.0, z_sh - 0.048)), "size": "0.045 0.005", "material": "emb_franka_silver"},
            ],
        )
    elif style == "widowx":
        _emit_visual_geoms(
            ped,
            [
                {"name": "arm_base_flange", "type": "cylinder", "pos": "0 0 0.010", "size": "0.064 0.010", "material": "emb_widowx_matte_blk"},
                {"name": "arm_base_column", "type": "cylinder", "pos": _fmt((0.0, 0.0, z_sh * 0.42)), "size": _fmt((0.036, z_sh * 0.38)), "material": "emb_widowx_matte_blk"},
                {"name": "arm_base_servo_box", "type": "box", "pos": _fmt((0.0, 0.0, z_sh - 0.036)), "size": "0.028 0.026 0.024", "material": "emb_widowx_servo"},
                {"name": "arm_base_bracket_l", "type": "box", "pos": _fmt((0.0, -0.028, z_sh - 0.014)), "size": "0.022 0.004 0.022", "material": "emb_widowx_metal"},
                {"name": "arm_base_bracket_r", "type": "box", "pos": _fmt((0.0, 0.028, z_sh - 0.014)), "size": "0.022 0.004 0.022", "material": "emb_widowx_metal"},
            ],
        )
    elif style == "google_robot":
        _emit_visual_geoms(
            ped,
            [
                {"name": "arm_base_flange", "type": "box", "pos": "0 0 0.020", "size": "0.075 0.075 0.020", "material": "emb_google_bellows"},
                {"name": "arm_base_column", "type": "cylinder", "pos": _fmt((0.0, 0.0, z_sh * 0.48)), "size": _fmt((0.046, z_sh * 0.44)), "material": "emb_google_shell"},
                {"name": "arm_base_bellows", "type": "cylinder", "pos": _fmt((0.0, 0.0, z_sh - 0.028)), "size": "0.049 0.020", "material": "emb_google_bellows"},
            ],
        )
    else:  # sawyer
        if menagerie_active:
            _emit_visual_geoms(
                ped,
                [
                    {"name": "arm_base_cad_0", "type": "mesh", "mesh": "mng_sawyer_base_0", "pos": "0 0 0.0", "material": "emb_sawyer_cap"},
                    {"name": "arm_base_cad_1", "type": "mesh", "mesh": "mng_sawyer_base_1", "pos": "0 0 0.0", "material": "emb_sawyer_red"},
                    {"name": "arm_base_column", "type": "cylinder", "pos": _fmt((0.0, 0.0, z_sh * 0.50)), "size": _fmt((0.042, z_sh * 0.42)), "material": "emb_sawyer_red"},
                    {"name": "arm_base_collar", "type": "cylinder", "pos": _fmt((0.0, 0.0, z_sh - 0.030)), "size": "0.046 0.020", "material": "emb_sawyer_cap"},
                ],
            )
        else:
            _emit_visual_geoms(
                ped,
                [
                    {"name": "arm_base_flange", "type": "cylinder", "pos": "0 0 0.014", "size": "0.074 0.014", "material": "emb_sawyer_cap"},
                    {"name": "arm_base_column", "type": "cylinder", "pos": _fmt((0.0, 0.0, z_sh * 0.45)), "size": _fmt((0.042, z_sh * 0.43)), "material": "emb_sawyer_red"},
                    {"name": "arm_base_collar", "type": "cylinder", "pos": _fmt((0.0, 0.0, z_sh - 0.030)), "size": "0.046 0.020", "material": "emb_sawyer_cap"},
                    {"name": "arm_base_ring", "type": "cylinder", "pos": _fmt((0.0, 0.0, z_sh - 0.054)), "size": "0.045 0.006", "material": "emb_sawyer_silver"},
                ],
            )


def add_detailed_turret_geoms(turret: ET.Element, style: str) -> None:
    """Hardware-faithful J1 shoulder turret housing per robot type."""
    if style == "franka":
        _emit_visual_geoms(
            turret,
            [
                {"name": "arm_turret_drum", "type": "cylinder", "pos": "0 0 0", "euler": "90 0 0", "size": "0.042 0.034", "material": "emb_franka_white"},
                {"name": "arm_turret_ring_a", "type": "cylinder", "pos": "0 0.033 0", "euler": "90 0 0", "size": "0.039 0.006", "material": "emb_franka_dark"},
                {"name": "arm_turret_cap", "type": "cylinder", "pos": "0 0.040 0", "euler": "90 0 0", "size": "0.026 0.003", "material": "emb_franka_silver"},
                {"name": "arm_turret_ring_b", "type": "cylinder", "pos": "0 -0.033 0", "euler": "90 0 0", "size": "0.039 0.006", "material": "emb_franka_dark"},
            ],
        )
    elif style == "widowx":
        _emit_visual_geoms(
            turret,
            [
                {"name": "arm_turret_servo", "type": "box", "pos": "0 0 0", "size": "0.024 0.030 0.022", "material": "emb_widowx_servo"},
                {"name": "arm_turret_horn_a", "type": "cylinder", "pos": "0 0.031 0", "euler": "90 0 0", "size": "0.016 0.004", "material": "emb_widowx_metal"},
                {"name": "arm_turret_horn_b", "type": "cylinder", "pos": "0 -0.031 0", "euler": "90 0 0", "size": "0.016 0.004", "material": "emb_widowx_metal"},
            ],
        )
    elif style == "google_robot":
        _emit_visual_geoms(
            turret,
            [
                {"name": "arm_turret_drum", "type": "cylinder", "pos": "0 0 0", "euler": "90 0 0", "size": "0.044 0.032", "material": "emb_google_shell"},
                {"name": "arm_turret_cap_a", "type": "cylinder", "pos": "0 0.033 0", "euler": "90 0 0", "size": "0.034 0.005", "material": "emb_google_bellows"},
                {"name": "arm_turret_cap_b", "type": "cylinder", "pos": "0 -0.033 0", "euler": "90 0 0", "size": "0.034 0.005", "material": "emb_google_bellows"},
            ],
        )
    else:
        _emit_visual_geoms(
            turret,
            [
                {"name": "arm_turret_drum", "type": "cylinder", "pos": "0 0 0", "euler": "90 0 0", "size": "0.044 0.036", "material": "emb_sawyer_red"},
                {"name": "arm_turret_cap", "type": "cylinder", "pos": "0 0.037 0", "euler": "90 0 0", "size": "0.035 0.005", "material": "emb_sawyer_cap"},
                {"name": "arm_turret_cap_b", "type": "cylinder", "pos": "0 -0.037 0", "euler": "90 0 0", "size": "0.035 0.005", "material": "emb_sawyer_cap"},
            ],
        )


def add_detailed_upper_arm_geoms(upper: ET.Element, style: str, l1: float) -> None:
    """Hardware-faithful J2 upper-arm link + elbow housing per robot type."""
    if style == "franka":
        _emit_visual_geoms(
            upper,
            [
                {"name": "upper_arm_link", "type": "capsule", "fromto": f"0 0 0 {l1:.4f} 0 0", "size": "0.028", "material": "emb_franka_white"},
                {"name": "upper_arm_shroud", "type": "box", "pos": _fmt((l1 * 0.45, 0.0, 0.012)), "size": _fmt((l1 * 0.34, 0.022, 0.016)), "material": "emb_franka_white"},
                {"name": "upper_arm_band", "type": "cylinder", "pos": _fmt((l1 * 0.52, 0.0, 0.0)), "euler": "0 90 0", "size": "0.031 0.010", "material": "emb_franka_dark"},
                {"name": "elbow_drum", "type": "cylinder", "pos": _fmt((l1, 0.0, 0.0)), "euler": "90 0 0", "size": "0.036 0.028", "material": "emb_franka_white"},
                {"name": "elbow_ring", "type": "cylinder", "pos": _fmt((l1, -0.029, 0.0)), "euler": "90 0 0", "size": "0.031 0.005", "material": "emb_franka_dark"},
                {"name": "elbow_cap", "type": "cylinder", "pos": _fmt((l1, 0.029, 0.0)), "euler": "90 0 0", "size": "0.022 0.004", "material": "emb_franka_silver"},
            ],
        )
    elif style == "widowx":
        _emit_visual_geoms(
            upper,
            [
                {"name": "upper_arm_rail_top", "type": "box", "pos": _fmt((l1 * 0.5, 0.0, 0.014)), "size": _fmt((l1 * 0.48, 0.012, 0.0055)), "material": "emb_widowx_matte_blk"},
                {"name": "upper_arm_rail_bot", "type": "box", "pos": _fmt((l1 * 0.5, 0.0, -0.014)), "size": _fmt((l1 * 0.48, 0.012, 0.0055)), "material": "emb_widowx_matte_blk"},
                {"name": "upper_arm_brace", "type": "box", "pos": _fmt((l1 * 0.5, 0.0, 0.0)), "size": "0.008 0.013 0.016", "material": "emb_widowx_metal"},
                {"name": "elbow_servo_block", "type": "box", "pos": _fmt((l1, 0.0, 0.0)), "size": "0.024 0.025 0.022", "material": "emb_widowx_servo"},
                {"name": "elbow_horn", "type": "cylinder", "pos": _fmt((l1, -0.026, 0.0)), "euler": "90 0 0", "size": "0.015 0.004", "material": "emb_widowx_metal"},
            ],
        )
    elif style == "google_robot":
        _emit_visual_geoms(
            upper,
            [
                {"name": "upper_arm_link", "type": "capsule", "fromto": f"0 0 0 {l1:.4f} 0 0", "size": "0.029", "material": "emb_google_shell"},
                {"name": "upper_arm_seam", "type": "cylinder", "pos": _fmt((l1 * 0.5, 0.0, 0.0)), "euler": "0 90 0", "size": "0.030 0.007", "material": "emb_google_bellows"},
                {"name": "elbow_drum", "type": "cylinder", "pos": _fmt((l1, 0.0, 0.0)), "euler": "90 0 0", "size": "0.038 0.028", "material": "emb_google_shell"},
                {"name": "elbow_bellows", "type": "cylinder", "pos": _fmt((l1, -0.029, 0.0)), "euler": "90 0 0", "size": "0.028 0.005", "material": "emb_google_bellows"},
            ],
        )
    else:
        _emit_visual_geoms(
            upper,
            [
                {"name": "upper_arm_link", "type": "capsule", "fromto": f"0 0 0 {l1:.4f} 0 0", "size": "0.028", "material": "emb_sawyer_red"},
                {"name": "upper_arm_band", "type": "cylinder", "pos": _fmt((l1 * 0.5, 0.0, 0.0)), "euler": "0 90 0", "size": "0.030 0.010", "material": "emb_sawyer_cap"},
                {"name": "elbow_drum", "type": "cylinder", "pos": _fmt((l1, 0.0, 0.0)), "euler": "90 0 0", "size": "0.039 0.028", "material": "emb_sawyer_red"},
                {"name": "elbow_ring", "type": "cylinder", "pos": _fmt((l1, -0.029, 0.0)), "euler": "90 0 0", "size": "0.031 0.005", "material": "emb_sawyer_cap"},
            ],
        )


def add_detailed_forearm_geoms(forearm: ET.Element, style: str, l2: float) -> None:
    """Hardware-faithful J3 forearm link + wrist joint housing per robot type."""
    if style == "franka":
        _emit_visual_geoms(
            forearm,
            [
                {"name": "forearm_link", "type": "capsule", "fromto": f"0 0 0 {l2:.4f} 0 0", "size": "0.023", "material": "emb_franka_white"},
                {"name": "forearm_cable_spine", "type": "box", "pos": _fmt((l2 * 0.48, 0.0, 0.020)), "size": _fmt((l2 * 0.36, 0.010, 0.006)), "material": "emb_franka_dark"},
                {"name": "arm_forearm_cuff", "type": "cylinder", "pos": _fmt((l2, 0.0, 0.0)), "euler": "90 0 0", "size": "0.029 0.022", "material": "emb_franka_white"},
                {"name": "arm_forearm_ring", "type": "cylinder", "pos": _fmt((l2, -0.023, 0.0)), "euler": "90 0 0", "size": "0.024 0.004", "material": "emb_franka_dark"},
            ],
        )
    elif style == "widowx":
        _emit_visual_geoms(
            forearm,
            [
                {"name": "forearm_extrusion", "type": "box", "pos": _fmt((l2 * 0.5, 0.0, 0.0)), "size": _fmt((l2 * 0.48, 0.013, 0.013)), "material": "emb_widowx_matte_blk"},
                {"name": "forearm_cable", "type": "capsule", "fromto": f"0.02 0 0.016 {l2 - 0.02:.4f} 0 0.016", "size": "0.0045", "material": "emb_widowx_servo"},
                {"name": "arm_forearm_servo", "type": "box", "pos": _fmt((l2, 0.0, 0.0)), "size": "0.022 0.022 0.020", "material": "emb_widowx_servo"},
            ],
        )
    elif style == "google_robot":
        _emit_visual_geoms(
            forearm,
            [
                {"name": "forearm_link", "type": "capsule", "fromto": f"0 0 0 {l2:.4f} 0 0", "size": "0.025", "material": "emb_google_shell"},
                {"name": "forearm_collar", "type": "cylinder", "pos": _fmt((l2 * 0.65, 0.0, 0.0)), "euler": "0 90 0", "size": "0.026 0.008", "material": "emb_google_bellows"},
                {"name": "arm_forearm_cuff", "type": "cylinder", "pos": _fmt((l2, 0.0, 0.0)), "euler": "90 0 0", "size": "0.030 0.022", "material": "emb_google_bellows"},
            ],
        )
    else:
        _emit_visual_geoms(
            forearm,
            [
                {"name": "forearm_link", "type": "capsule", "fromto": f"0 0 0 {l2:.4f} 0 0", "size": "0.023", "material": "emb_sawyer_red"},
                {"name": "forearm_hose", "type": "capsule", "fromto": f"0.02 0.018 0.012 {l2 - 0.02:.4f} 0.016 0.010", "size": "0.007", "material": "emb_sawyer_cap"},
                {"name": "arm_forearm_cuff", "type": "cylinder", "pos": _fmt((l2, 0.0, 0.0)), "euler": "90 0 0", "size": "0.030 0.022", "material": "emb_sawyer_cap"},
            ],
        )


def add_detailed_wrist_pitch_geoms(wrist_p: ET.Element, style: str) -> None:
    """Hardware-faithful J4 wrist pitch flange & collar per robot type."""
    if style == "franka":
        _emit_visual_geoms(
            wrist_p,
            [
                {"name": "wrist_cuff", "type": "cylinder", "pos": "0 0 -0.014", "size": "0.025 0.016", "material": "emb_franka_dark"},
                {"name": "wrist_accent_band", "type": "cylinder", "pos": "0 0 -0.002", "size": "0.027 0.006", "material": "emb_franka_white"},
                {"name": "wrist_flange", "type": "cylinder", "pos": "0 0 -0.031", "size": "0.026 0.004", "material": "emb_franka_silver"},
            ],
        )
    elif style == "widowx":
        _emit_visual_geoms(
            wrist_p,
            [
                {"name": "wrist_cuff", "type": "box", "pos": "0 0 -0.014", "size": "0.018 0.020 0.018", "material": "emb_widowx_servo"},
                {"name": "wrist_bracket", "type": "box", "pos": "0 0 -0.030", "size": "0.024 0.014 0.005", "material": "emb_widowx_metal"},
            ],
        )
    elif style == "google_robot":
        _emit_visual_geoms(
            wrist_p,
            [
                {"name": "wrist_cuff", "type": "cylinder", "pos": "0 0 -0.015", "size": "0.027 0.017", "material": "emb_google_bellows"},
                {"name": "wrist_shell", "type": "cylinder", "pos": "0 0 -0.003", "size": "0.029 0.006", "material": "emb_google_shell"},
            ],
        )
    else:
        _emit_visual_geoms(
            wrist_p,
            [
                {"name": "wrist_cuff", "type": "cylinder", "pos": "0 0 -0.014", "size": "0.025 0.016", "material": "emb_sawyer_cap"},
                {"name": "wrist_accent_band", "type": "cylinder", "pos": "0 0 -0.002", "size": "0.027 0.006", "material": "emb_sawyer_red"},
            ],
        )


def add_detailed_gripper_housing(ee_body: ET.Element, style: str, *, menagerie_active: bool = False) -> None:
    """Mount official Menagerie CAD gripper shell (when active) OR refined procedural housing."""
    if menagerie_active and style == "franka":
        # Official Franka Panda Hand (`hand_0..4.obj`): local +Z in panda.xml points down along -Z here,
        # and finger slide axis Y rotates to X -> euler="180 0 90".
        _emit_visual_geoms(
            ee_body,
            [
                {"name": "grip_cad_hand_0", "type": "mesh", "mesh": "mng_franka_hand_0", "pos": "0 0 0.072", "euler": "180 0 90", "material": "emb_franka_white"},
                {"name": "grip_cad_hand_1", "type": "mesh", "mesh": "mng_franka_hand_1", "pos": "0 0 0.072", "euler": "180 0 90", "material": "emb_franka_dark"},
                {"name": "grip_cad_hand_2", "type": "mesh", "mesh": "mng_franka_hand_2", "pos": "0 0 0.072", "euler": "180 0 90", "material": "emb_franka_dark"},
                {"name": "grip_cad_hand_3", "type": "mesh", "mesh": "mng_franka_hand_3", "pos": "0 0 0.072", "euler": "180 0 90", "material": "emb_franka_white"},
                {"name": "grip_cad_hand_4", "type": "mesh", "mesh": "mng_franka_hand_4", "pos": "0 0 0.072", "euler": "180 0 90", "material": "emb_franka_white"},
                # DROID stereo wrist camera pod mounted flush on front face
                {"name": "grip_wrist_cam_mount", "type": "box", "pos": "0 -0.028 0.048", "size": "0.026 0.008 0.010", "material": "emb_franka_dark"},
                {"name": "grip_wrist_cam_lens_l", "type": "cylinder", "pos": "-0.014 -0.036 0.048", "euler": "90 0 0", "size": "0.0045 0.002", "material": "emb_franka_cam_lens"},
                {"name": "grip_wrist_cam_lens_r", "type": "cylinder", "pos": "0.014 -0.036 0.048", "euler": "90 0 0", "size": "0.0045 0.002", "material": "emb_franka_cam_lens"},
            ],
        )
        return

    if menagerie_active and style == "google_robot":
        # Official textured Everyday Robot gripper (`link_gripper_v.obj` + `robot_texture.png`)
        _emit_visual_geoms(
            ee_body,
            [
                {"name": "grip_cad_google_palm", "type": "mesh", "mesh": "mng_google_link_gripper_v", "pos": "0 0 0.072", "euler": "180 0 90", "material": "mng_g_robot_mat"},
                {"name": "grip_cam_bezel", "type": "cylinder", "pos": "0 -0.034 0.052", "euler": "90 0 0", "size": "0.009 0.004", "material": "emb_franka_cam_lens"},
            ],
        )
        return

    if menagerie_active and style == "widowx":
        # Official Trossen WX250s STL gripper & bar: raw mesh extends along -Y, bar spans X in [-0.0517, 0.0517].
        # grip_q = Rx(+90°) maps (x, y, z) -> (x, -z, y) so -Y -> -Z and bar stays horizontal along X!
        _emit_visual_geoms(
            ee_body,
            [
                {"name": "grip_cad_wx_body", "type": "mesh", "mesh": "mng_wx_wx250s_7_gripper", "pos": "0 0.007 0.098", "quat": "0.70711 0.70711 0 0", "material": "mng_wx_black"},
                {"name": "grip_cad_wx_bar", "type": "mesh", "mesh": "mng_wx_wx250s_9_gripper_bar", "pos": "0 0.007 0.098", "quat": "0.70711 0.70711 0 0", "material": "mng_wx_black"},
            ],
        )
        return

    if menagerie_active and style == "sawyer":
        # Official Rethink Sawyer precision wrist flange ring (l6_3.obj) tucked flush above electric parallel jaw bar.
        # (Skip l6_0..2 which are tiny off-axis Rethink badge decals at y=+0.066m.)
        _emit_visual_geoms(
            ee_body,
            [
                {"name": "grip_cad_sawyer_l6_3", "type": "mesh", "mesh": "mng_sawyer_l6_3", "pos": "0 0 0.080", "material": "emb_sawyer_cap"},
                {"name": "grip_cuff_collar", "type": "cylinder", "pos": "0 0 0.056", "size": "0.032 0.012", "material": "emb_sawyer_cap"},
                {"name": "grip_palm_block", "type": "box", "pos": "0 0 0.032", "size": "0.048 0.018 0.014", "material": "emb_sawyer_cap"},
                {"name": "grip_palm_plate", "type": "box", "pos": "0 0 0.020", "size": "0.046 0.015 0.005", "material": "emb_sawyer_silver"},
            ],
        )
        return

    # --- Procedural Fallback ---
    if style == "franka":
        _emit_visual_geoms(
            ee_body,
            [
                {"name": "grip_palm_upper", "type": "box", "pos": "0 0 0.044", "size": "0.056 0.020 0.016", "material": "emb_franka_white"},
                {"name": "grip_palm_face", "type": "box", "pos": "0 0 0.026", "size": "0.054 0.017 0.008", "material": "emb_franka_dark"},
                {"name": "grip_rail_bar", "type": "box", "pos": "0 0 0.018", "size": "0.052 0.008 0.005", "material": "emb_franka_silver"},
                {"name": "grip_wrist_cam_mount", "type": "box", "pos": "0 -0.026 0.050", "size": "0.026 0.009 0.011", "material": "emb_franka_dark"},
                {"name": "grip_wrist_cam_lens_l", "type": "cylinder", "pos": "-0.014 -0.035 0.050", "euler": "90 0 0", "size": "0.005 0.002", "material": "emb_franka_cam_lens"},
                {"name": "grip_wrist_cam_lens_r", "type": "cylinder", "pos": "0.014 -0.035 0.050", "euler": "90 0 0", "size": "0.005 0.002", "material": "emb_franka_cam_lens"},
            ],
        )
    elif style == "google_robot":
        _emit_visual_geoms(
            ee_body,
            [
                {"name": "grip_palm_core", "type": "box", "pos": "0 0 0.042", "size": "0.048 0.024 0.018", "material": "emb_google_bellows"},
                {"name": "grip_palm_fairing", "type": "box", "pos": "0 0 0.025", "size": "0.046 0.021 0.009", "material": "emb_google_shell"},
                {"name": "grip_cam_bezel", "type": "cylinder", "pos": "0 -0.026 0.044", "euler": "90 0 0", "size": "0.011 0.005", "material": "emb_franka_cam_lens"},
            ],
        )
    elif style == "widowx":
        _emit_visual_geoms(
            ee_body,
            [
                {"name": "grip_servo_body", "type": "box", "pos": "0 0 0.040", "size": "0.038 0.018 0.016", "material": "emb_widowx_servo"},
                {"name": "grip_rail_housing", "type": "box", "pos": "0 0 0.022", "size": "0.044 0.012 0.007", "material": "emb_widowx_matte_blk"},
                {"name": "grip_rack_strip", "type": "box", "pos": "0 0 0.017", "size": "0.040 0.005 0.003", "material": "emb_widowx_metal"},
            ],
        )
    else:
        _emit_visual_geoms(
            ee_body,
            [
                {"name": "grip_cuff_collar", "type": "cylinder", "pos": "0 0 0.056", "size": "0.032 0.014", "material": "emb_sawyer_cap"},
                {"name": "grip_palm_block", "type": "box", "pos": "0 0 0.034", "size": "0.048 0.018 0.014", "material": "emb_sawyer_cap"},
                {"name": "grip_palm_plate", "type": "box", "pos": "0 0 0.021", "size": "0.046 0.015 0.005", "material": "emb_sawyer_silver"},
            ],
        )


def add_detailed_finger_visuals(
    finger_body: ET.Element,
    style: str,
    side: str,
    sign: int,
    *,
    menagerie_active: bool = False,
) -> tuple[str, str]:
    """Add official Menagerie CAD finger mesh (when active) OR procedural finger overlay,
    and return (pad_material, tip_material) for the physical contact pads.
    """
    if menagerie_active and style == "franka":
        ez = "180 0 -90" if sign < 0 else "180 0 90"
        _emit_visual_geoms(
            finger_body,
            [
                {"name": f"finger_{side}_cad_0", "type": "mesh", "mesh": "mng_franka_finger_0", "pos": "0 0 0.016", "euler": ez, "material": "emb_franka_white"},
                {"name": f"finger_{side}_cad_1", "type": "mesh", "mesh": "mng_franka_finger_1", "pos": "0 0 0.016", "euler": ez, "material": "emb_franka_dark"},
            ],
        )
        return "emb_invis_contact", "emb_invis_contact"

    if menagerie_active and style == "google_robot":
        ez_base = "168 0 -90" if sign < 0 else "168 0 90"
        ez_tip = "176 0 -90" if sign < 0 else "176 0 90"
        _emit_visual_geoms(
            finger_body,
            [
                {"name": f"finger_{side}_cad_base", "type": "mesh", "mesh": "mng_google_link_finger_base_v", "pos": _fmt((sign * 0.003, 0.0, 0.034)), "euler": ez_base, "material": "mng_g_fbase_mat"},
                {"name": f"finger_{side}_cad_tip", "type": "mesh", "mesh": "mng_google_link_finger_tip_v", "pos": _fmt((sign * 0.002, 0.0, -0.008)), "euler": ez_tip, "material": "mng_g_ftip_mat"},
            ],
        )
        return "emb_invis_contact", "emb_invis_contact"

    if menagerie_active and style == "widowx":
        # Raw wx250s_10_gripper_finger extends along +X (tip -0.0432, root +0.0122) with grip face at y=0.
        # Explicit quaternions map +X->+Z and outer thickness +Y -> sign*X with zero Euler ambiguity.
        q = "0.50000 0.50000 -0.50000 0.50000" if sign < 0 else "-0.50000 0.50000 0.50000 0.50000"
        _emit_visual_geoms(
            finger_body,
            [
                {"name": f"finger_{side}_cad_wx", "type": "mesh", "mesh": "mng_wx_wx250s_10_gripper_finger", "pos": _fmt((sign * 0.001, 0.0, 0.016)), "quat": q, "material": "mng_wx_black"},
            ],
        )
        return "emb_invis_contact", "emb_invis_contact"

    # --- Procedural Fallback ---
    if style == "google_robot":
        _emit_visual_geoms(
            finger_body,
            [
                {"name": f"finger_{side}_scoop_neck", "type": "box", "pos": _fmt((sign * 0.013, 0.0, 0.010)), "size": "0.008 0.013 0.012", "material": "emb_google_tan_jaw"},
                {"name": f"finger_{side}_scoop_outer", "type": "box", "pos": _fmt((sign * 0.014, 0.0, -0.010)), "size": "0.004 0.0135 0.018", "material": "emb_google_tan_jaw"},
            ],
        )
        return "emb_google_tan_jaw", "emb_google_pad_dark"
    if style == "franka":
        _emit_visual_geoms(
            finger_body,
            [
                {"name": f"finger_{side}_carriage", "type": "box", "pos": _fmt((sign * 0.011, 0.0, 0.012)), "size": "0.008 0.010 0.009", "material": "emb_franka_white"},
                {"name": f"finger_{side}_outer_rib", "type": "box", "pos": _fmt((sign * 0.012, 0.0, -0.008)), "size": "0.003 0.009 0.019", "material": "emb_franka_silver"},
            ],
        )
        return "emb_franka_white", "emb_franka_dark"
    if style == "widowx":
        _emit_visual_geoms(
            finger_body,
            [
                {"name": f"finger_{side}_clamp", "type": "box", "pos": _fmt((sign * 0.011, 0.0, 0.012)), "size": "0.007 0.008 0.009", "material": "emb_widowx_matte_blk"},
                {"name": f"finger_{side}_strut", "type": "box", "pos": _fmt((sign * 0.012, 0.0, -0.008)), "size": "0.003 0.007 0.018", "material": "emb_widowx_servo"},
            ],
        )
        return "emb_widowx_matte_blk", "emb_widowx_servo"
    _emit_visual_geoms(
        finger_body,
        [
            {"name": f"finger_{side}_carriage", "type": "box", "pos": _fmt((sign * 0.011, 0.0, 0.012)), "size": "0.008 0.009 0.009", "material": "emb_sawyer_silver"},
        ],
    )
    return "emb_sawyer_silver", "emb_sawyer_cap"
