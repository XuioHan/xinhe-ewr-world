"""Single Source of Truth for High-Fidelity General Harness Constants (`H15_HF`).

Eliminates drift and mutual contradictions across system prompts, JSON parsers,
deterministic physics healers, prefix calibrators, and the FutureWorldJudge.
"""

from __future__ import annotations

# --- Harness Version Tag ---
HARNESS_VERSION = "H15_HF"

# --- H15_HF Visual-Clipping & Semantic End-State Hard Gate Bounds ---
MAX_INITIAL_VISUAL_CLIP_TABLE_MM = 18.0
MAX_INITIAL_VISUAL_CLIP_OBJECT_MM = 10.0
MAX_VISUAL_CLIP_ARM_MM = 15.0
FLAT_SUPPORT_MAX_HEIGHT_M = 0.055
FLAT_SUPPORT_MIN_SPAN_M = 0.065
MAX_GOAL_Z_MISMATCH_M = 0.090

# --- H14_HF Kinematics, Drawer Clearance & Prefix Motion Pacing ---
MOBILE_MANIPULATOR_RIGHT_FRONT_ANCHOR = (0.34, -0.34, 0.0)
MOBILE_MANIPULATOR_SHOULDER_Z_M = 0.34
CLOSE_DRAWER_HANDLE_STANDOFF_EXTRA_M = 0.012
PACING_GAMMA_MIN = 0.82
PACING_GAMMA_MAX = 1.22

# --- Physical & Anti-Cheat Bounds (Single Canonical Authority) ---
WORKSPACE_MIN_XYZ = (-0.45, -0.45, 0.018)
WORKSPACE_MAX_XYZ = (0.45, 0.45, 0.44)

GRIPPER_OPEN_MIN_M = 0.004
GRIPPER_OPEN_MAX_M = 0.048

GOAL_TOLERANCE_MIN_M = 0.015
GOAL_TOLERANCE_DEFAULT_M = 0.050
GOAL_TOLERANCE_MAX_GENERAL_M = 0.065  # Hard parser clamp (below Judge 0.068 anti-cheat ceiling)
GOAL_TOLERANCE_MAX_PUSH_M = 0.045     # Tight completion bound for push_object
JUDGE_ANTI_CHEAT_TOLERANCE_MAX_M = 0.068

MIN_INIT_GAP_M = 0.075
MIN_TARGET_DISPLACEMENT_M = 0.075
MIN_DRAWER_DISPLACEMENT_M = 0.095
MIN_LIFT_DISPLACEMENT_M = 0.055

MAX_INIT_PENETRATION_MM = 2.5
MAX_PEAK_FUTURE_PENETRATION_MM = 8.0
MIN_DR_SUCCESS_RATE = 0.80  # 4/5 perturbed trials required

# --- Relative Object Scale & Proportion Preservation Rules (H13_HF) ---
# Prevent healers or models from artificially bloating cup/bowl mouths or shrinking pens into toothpicks!
REALISTIC_CUP_MUG_RADIUS_RANGE_M = (0.038, 0.052)     # 7.6–10.4 cm mouth diameter
REALISTIC_BOWL_POT_RADIUS_RANGE_M = (0.050, 0.072)    # 10.0–14.4 cm mouth diameter
CONTAINER_RADIUS_HARD_MIN_M = 0.032
CONTAINER_RADIUS_HARD_MAX_M = 0.140
HEALER_MAX_CONTAINER_GROWTH_RATIO = 1.12              # Never widen any container > +12%
HEALER_MIN_OBJECT_SHRINK_RATIO = 0.86                 # Never shrink any target object > -14%
MAX_CONTAINER_TO_TABLE_WIDTH_RATIO = 0.34             # Flag giant oversized pot/bowl relative to tabletop
MIN_TARGET_MAX_SPAN_M = 0.024                         # Flag tiny unrealistic target stubs
MAX_CONTAINER_TO_TARGET_DIAMETER_RATIO = 3.6          # Flag giant container mouth around tiny target
MIN_GRASPABLE_MASS_KG = 0.08
MAX_GRASPABLE_MASS_KG = 0.20

# --- Canonical Distilled General Playbook (No Conflicting Numbers!) ---
CANONICAL_H13_PLAYBOOK = (
    "- Fixed-base articulated arm: keep movable objects & containers inside [-0.28, +0.28] XY for clean elbow-up IK.\n"
    "- Arm entry mount: 'right_front' (lower-right foreground, Google Robot), 'back_right'/'back_left' (behind table corner, Franka), 'top_center' (top edge, WidowX), 'back_center' (Sawyer).\n"
    "- REALISTIC RELATIVE PROPORTIONS (CRITICAL): match real-world object size ratios from the prefix video! Mugs/cups have outer_radius 0.038–0.050m (NOT 0.08m!); small bowls/pots 0.052–0.068m; pens/markers length 0.10–0.14m (half-len 0.05–0.07m, radius 0.006–0.009m); soda cans radius 0.028–0.032m, height ~0.11m; snack bags ~0.15–0.20m wide. NEVER bloat a bowl mouth or shrink objects disproportionately!\n"
    "- Real-Video Grounding: NEVER emit drawer_cabinet unless a real cabinet with drawers is visible! Use half-extents for drawer_cabinet.size (e.g. [0.19, 0.14, 0.14]). Reconstruct prominent room backdrops (cardboard dividers, dark benches, shelves, backsplash, floor) in structures[] (contype=0) and use 'butcher_block' for striped wood counters.\n"
    f"- Full Goal Completion & 5/5 DR: place goal_pos right beside the actual destination landmark (offset ~0.060m clear, >={MIN_INIT_GAP_M:.2f}m from start) with goal_tolerance <= {GOAL_TOLERANCE_MAX_PUSH_M:.3f}m for push_object and <= 0.058m for pick_and_place; set lift_z >= container.height + 0.11m and mass in [{MIN_GRASPABLE_MASS_KG:.2f}, {MAX_GRASPABLE_MASS_KG:.2f}]."
)

CANONICAL_H14_PLAYBOOK = (
    CANONICAL_H13_PLAYBOOK
    + "\n"
    + "- Mobile Manipulator Foreground Mount (CRITICAL for SweptIoU): for Google Robot ('google_robot'), use arm_mount_side='right_front' (pedestal anchored in lower-right foreground at [0.34, -0.34, 0.0]) so the arm enters from the lower-right instead of crossing high behind the cabinet/table.\n"
    + "- Optional Multi-Stage Planning & Prefix Pacing: keep atomic tasks as single-step skill_type; use task_program.skill_steps[] ONLY when chaining 2+ sequential primitives (e.g. open_drawer -> retract, pick_and_place A -> pick_and_place B). Set pacing_profile='auto_prefix' so rollout rhythm adapts deterministically from prefix motion.\n"
    + "- High-Detail contype=0 Object & Handle Assets: set asset_preset='auto' (or 'mug|cup|bottle|can|bowl|pot|pan|pen|marker|cloth') on objects/containers and handle_style='bar_pull|recessed_pull' on drawer_cabinet for crisp silhouette fidelity without altering collision or H13 proportions."
)

CANONICAL_H15_PLAYBOOK = (
    CANONICAL_H14_PLAYBOOK
    + "\n"
    + "- Zero Trajectory-Wide Visual Clipping (CRITICAL): keep all room-backdrop structures[] (dividers, adjacent benches, uprights) and backdrop walls STRICTLY CLEAR of table_mat (mat_size), hero objects, AND the robot arm/pedestal links across the ENTIRE rollout (t=0..T_end, even though structures/walls use contype=0!).\n"
    + "- 'Near / Beside' Grounding Semantics (CRITICAL): for 'move/put X near Y' beside a tall/narrow landmark (water bottle, soda can, pen), set destination_object=null and specify a tabletop goal_pos beside Y (z ~ 0.015m, offset ~0.060m clear). ONLY set destination_object to a hollow container (bowl/pot/mug) or a flat wide support (cloth/plate/tray, height <= 0.055m); NEVER stack objects on top of bottles/cans!\n"
    + "- Autonomous Visual Self-Audit: every round, inspect SIM t=0 for any structure/arm clipping the table/objects and inspect Col 4 (SIM AUTONOMOUS END) for unnatural stacking, floating objects, or wrong final height/location."
)
