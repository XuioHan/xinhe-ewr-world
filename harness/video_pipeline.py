"""Real video-prefix + short intent prompt -> interactive 6-field EWR -> 7-layer validation -> RSI loop."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Literal

from adapters.base import BudgetExceededError, ModelProviderAdapter
from adapters.manual_bridge_adapter import ManualBridgeAdapter
from adapters.mock_adapter import FixtureMockAdapter
from adapters.openai_adapter import OpenAICompatibleAdapter
from benchmarks.video_tasks import VideoTaskSpec
from ewr.serialization import ewr_from_json, ewr_json_schema, ewr_to_json
from ewr.video_bridge import encode_real_video_prefix, sol_episode_to_ewr
from harness.free_code_baseline import validate_free_code_in_sandbox
from harness.playbook import (
    HarnessRunArchive,
    PlaybookRetrievalMode,
    PlaybookStore,
    extract_repair_rule,
)
from harness.promote import compute_validator_hash
from harness.sandbox import run_validation_sandbox
from harness.world_bank import WorldBank
from sim.compiler import compile_ewr_to_mjcf
from trajectory_harness.loop import predict as sol_predict
from trajectory_harness.tracking import observe_frames, read_clip
from validators.types import ValidationReport

VideoPipelineMode = Literal["direct-ewr", "sol-bridge"]
HarnessVersion = Literal["H0", "H1", "H2", "H3", "H4", "H5"]

_EMBODIMENT_GROUNDING_BLOCK = (
    "HARD_CONTRACT_AND_EMBODIMENT_CONSTRAINTS (must obey on Round 1):\n"
    "1. Top-level keys MUST be EXACTLY 6: entities, relations, dynamics, task, observation, randomization.\n"
    "2. observation.fields MUST ONLY use a subset of: "
    "['ee_pos', 'ee_vel', 'gripper_width', 'target_pos', 'target_vel', 'goal_delta', "
    "'joint_pos', 'joint_vel', 'contact_force', 'task_phase'] with include_images=false.\n"
    "   - Never invent fields like agent_pos, object_pos, object_quat, object_vel, goal_pos, relative_pos.\n"
    "3. GEOMETRY & WORKSPACE INVARIANTS:\n"
    "   - Set entities.table.top_z = 0.0 (table size [0.45, 0.45, 0.04]).\n"
    "   - Every object's init_pos[2] MUST satisfy init_pos[2] >= max(table.top_z + half_z + 0.0005, workspace_min[2]).\n"
    "   - For horizontal/lying capsule (quat [0.7071, 0, 0.7071, 0]), half_z = radius (size[0]); ensure radius >= 0.014.\n"
    "   - Keep ALL objects' init_pos, agent.init_pos, task.goal_pos, and drawer handles strictly inside [workspace_min, workspace_max].\n"
    "   - Avoid placing extra static/movable objects inside the direct grasp/push footprint of the target.\n"
    "4. EMBODIMENT SOLVABILITY (MuJoCo parallel-jaw & pusher):\n"
    "   - For template='pick_place' (agent.kind='cartesian_gripper'): jaws open along +/-X up to 0.050m half-width (0.10m max).\n"
    "     Keep target_entity X half-extent in [0.016, 0.032]m (if elongated box/capsule, orient long axis along Y, NOT X!).\n"
    "     Use target mass in [0.12, 0.30]kg, friction=[1.2, 0.01, 0.001], agent.init_pos[2]=0.12, agent.init_gripper=0.045,\n"
    "     goal_tolerance in [0.035, 0.045], max_steps in [160, 220], and keep any container/destination rim low (<= 0.030m) or flat marker\n"
    "     so the vertical gripper pads can descend cleanly to goal_pos without hitting tall enclosure walls.\n"
    "     Use goal_pos[2] = target.init_pos[2] (tabletop resting height) and displacement >= 0.10m.\n"
    "   - For template='push' (agent.kind='cartesian_pusher'): place agent behind target along -push_dir by half_xy + 0.065m\n"
    "     at z=max(target.init_pos[2], 0.025). Use friction=[0.40, 0.005, 0.0001] (or [0.50, 0.02, 0.025] for rolling shapes),\n"
    "     displacement in [0.10, 0.16]m, goal_tolerance in [0.035, 0.045], max_steps in [140, 200].\n"
    "   - For template='drawer' (agent.kind='cartesian_gripper' + entities.fixtures with kind='drawer'):\n"
    "     keep task.stages=[] (single-stage), include 'joint_pos' in observation.fields,\n"
    "     slide_axis=[0.0, -1.0, 0.0], slide_range=[0.0, 0.20], goal_joint_pos in [0.10, 0.16],\n"
    "     box_size=[0.11, 0.10, 0.045], base_pos=[0.0, 0.18, 0.055], agent.init_pos=[0.0, -0.04, 0.055],\n"
    "     goal_tolerance in [0.025, 0.040], max_steps in [160, 220].\n"
    "5. Use dynamics: timestep=0.002, frame_skip=10, integrator='implicitfast', solver_iterations=50.\n"
    "6. Keep randomization mild (object_pos_noise_xy=0.004, mass/friction_scale_range=[0.9, 1.1])."
)


_H2_EXTRA_GROUNDING_BLOCK = (
    "H2_VERIFIED_PHYSICS_AND_CAVITY_RULES (learned from real validation failures):\n"
    "- pick_place solid-support rule: NEVER place task.goal_pos INSIDE a solid static object (e.g. a cylinder pot or box)!\n"
    "  Either omit any solid container prop at (goal_pos[0], goal_pos[1]) (bare tabletop goal_pos[2] = target.init_pos[2]),\n"
    "  OR place goal_pos[2] = support_top_z + target_half_z + 0.001 strictly ON TOP of the static prop (with support_top_z <= 0.04m).\n"
    "- pick_place grasp height rule: use target half_z >= 0.018m (e.g., box size [0.022, 0.024, 0.022] with init_pos[2]=0.0225,\n"
    "  X half-extent in [0.018, 0.028]m, friction=[1.2, 0.01, 0.001]) so parallel-jaw pads close reliably around the body.\n"
    "- drawer cavity rule: for template='drawer', ALWAYS set entities.objects = [] (leave empty!).\n"
    "  Do NOT place loose objects inside or above the drawer cabinet because solid cabinet/tray walls cause initial penetration.\n"
    "  Use fixtures=[{name:'main_drawer', kind:'drawer', base_pos:[0.0, 0.18, 0.055], box_size:[0.11, 0.10, 0.045],\n"
    "  wall_thickness:0.01, slide_axis:[0.0, -1.0, 0.0], slide_range:[0.0, 0.20], init_qpos:0.0, damping:2.0, mass:0.6}],\n"
    "  agent.init_pos=[0.0, -0.04, 0.055], goal_joint_pos=0.14, goal_tolerance=0.030, observation.fields including 'joint_pos'."
)


_H3_EXTRA_GROUNDING_BLOCK = (
    "H3_OBSERVATION_CORRIDOR_AND_STABILITY_RULES (learned from H2 validation failures):\n"
    "- MANDATORY CORE observation.fields: ALWAYS include ALL 4 core fields "
    "['ee_pos', 'ee_vel', 'target_pos', 'goal_delta'] in observation.fields "
    "(plus 'gripper_width' for pick_place/drawer and 'joint_pos' for drawer). "
    "Omitting 'target_pos' or 'goal_delta' crashes ScriptedExpertPolicy with KeyError.\n"
    "- push unobstructed corridor & agent standoff rule:\n"
    "  * NEVER spawn agent.init_pos overlapping target.init_pos! Place agent behind target along -push_dir:\n"
    "    agent.init_pos[:2] = target.init_pos[:2] - push_dir * (target_half_xy + 0.065), z = max(target.init_pos[2], 0.025).\n"
    "  * Keep push target box half-extents compact: [0.024, 0.024, 0.024] to [0.034, 0.034, 0.030] "
    "(avoid overly wide >0.042m targets that topple or wedge).\n"
    "  * NEVER place any static movable=False obstacle (such as a solid 'bin' block) intersecting the straight swept corridor "
    "from target.init_pos to task.goal_pos (leave at least target_half_xy + 0.020m clearance around the entire path and goal_pos).\n"
    "- dynamics stability rule (prevents |qacc| > 5000 explosions under random actions):\n"
    "  * Keep ALL movable object masses >= 0.15 kg; omit unnecessary loose clutter props or thin multi-wall rim boxes.\n"
    "  * Use dynamics: timestep=0.0015, frame_skip=10, integrator='implicitfast', solver_iterations=80, contact_damping_ratio=1.2.\n"
    "  * Keep agent.max_step_delta <= 0.020.\n"
    "- blind / empty-intent video rule: when INTENT_PROMPT is blank or '[BLIND: ...]', infer a clean single-target "
    "tabletop 'push' or 'pick_place' task grounded in visible objects and prefix motion without inventing fragile multi-wall enclosures."
)


_H4_EXTRA_GROUNDING_BLOCK = (
    "H4_EXACT_HALF_EXTENT_AND_WORKSPACE_FLOOR_RULES (learned from H3 val failures):\n"
    "- MUJOCO SIZE = HALF-EXTENTS, NOT FULL DIMENSIONS! (100% of H3 Pass@1 misses were caused by full-vs-half confusion):\n"
    "  * box size=[hx, hy, hz] has FULL height = 2*hz, so init_pos[2] MUST be >= max(table.top_z + hz + 0.0005, workspace_min[2]).\n"
    "  * Example: a box with size=[0.022, 0.022, 0.04] has height 0.08m -> init_pos[2]=0.0405 (NOT 0.0205!).\n"
    "  * cylinder size=[radius, half_length]: upright cylinder init_pos[2] >= max(table.top_z + half_length + 0.0005, workspace_min[2]).\n"
    "  * capsule size=[radius, half_length]: upright init_pos[2] >= radius + half_length + 0.0005; lying flat init_pos[2] >= max(radius + 0.0005, workspace_min[2]).\n"
    "- THIN PROP WORKSPACE FLOOR: even static decorative props (e.g., flat spatula/mat with hz=0.008) MUST have "
    "init_pos[2] >= workspace_min[2] (default 0.012m). Never emit init_pos[2] < 0.012!\n"
    "- For pick_place targets, set friction=[1.2, 0.01, 0.001] (NOT 0.5) so parallel jaws lift reliably without slip."
)


def _quat_to_r2(quat: Any) -> tuple[float, float, float]:
    """Return 3rd row (world-Z projection) of rotation matrix for unit quaternion [w, x, y, z]."""
    if not isinstance(quat, list) or len(quat) != 4:
        return (0.0, 0.0, 1.0)
    w, x, y, z = float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3])
    n = (w * w + x * x + y * y + z * z) ** 0.5
    if n < 1e-9:
        return (0.0, 0.0, 1.0)
    w, x, y, z = w / n, x / n, y / n, z / n
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return (r20, r21, r22)


def _estimate_obj_half_z(obj: dict[str, Any]) -> float:
    """Compute vertical half-extent of an EWR rigid object respecting init_quat."""
    shape = obj.get("shape", "box")
    size = obj.get("size", [0.02, 0.02, 0.02])
    if not isinstance(size, list) or not size:
        return 0.02
    r20, r21, r22 = _quat_to_r2(obj.get("init_quat", [1.0, 0.0, 0.0, 0.0]))
    if shape == "sphere":
        return float(size[0])
    if shape == "box" and len(size) >= 3:
        return abs(r20) * float(size[0]) + abs(r21) * float(size[1]) + abs(r22) * float(size[2])
    if shape == "cylinder" and len(size) >= 2:
        rad, hl = float(size[0]), float(size[1])
        return abs(r22) * hl + rad * max(0.0, 1.0 - r22 * r22) ** 0.5
    if shape == "capsule" and len(size) >= 2:
        rad, hl = float(size[0]), float(size[1])
        return abs(r22) * hl + rad
    return float(size[-1])


def _h4_preflight_normalize_ewr(
    candidate_content: str,
    spec: VideoTaskSpec,
) -> tuple[str, list[str]]:
    """Deterministic zero-LLM-token pre-sandbox EWR normalizer for H4.

    Fixes strictly mechanical contract/geometry/stability oversights (forbidden obs fields,
    missing core obs fields, full-vs-half z clipping, workspace floor/bound clamp, push
    agent-on-target overlap, dynamics floors, pick_place target friction floor) WITHOUT
    altering the frozen validator or touching malformed JSON.
    """
    try:
        obj = json.loads(candidate_content)
    except Exception:
        return candidate_content, []
    if not isinstance(obj, dict):
        return candidate_content, []

    from ewr.schema import FORBIDDEN_OBS_FIELDS

    notes: list[str] = []
    ents = obj.get("entities")
    task = obj.get("task")
    obs = obj.get("observation")
    dyn = obj.get("dynamics")

    # 1. Observation hygiene: include_images=false, strip forbidden, ensure mandatory core fields.
    if isinstance(obs, dict):
        if obs.get("include_images") is not False:
            obs["include_images"] = False
            notes.append("obs.include_images->false")
        raw_fields = obs.get("fields", [])
        if isinstance(raw_fields, list):
            allowed = [
                "ee_pos", "ee_vel", "gripper_width", "target_pos", "target_vel",
                "goal_delta", "joint_pos", "joint_vel", "contact_force", "task_phase",
            ]
            cleaned: list[str] = []
            for f in raw_fields:
                fs = str(f)
                if fs in FORBIDDEN_OBS_FIELDS:
                    notes.append(f"obs.strip_forbidden:{fs}")
                    continue
                if fs in allowed and fs not in cleaned:
                    cleaned.append(fs)
            tmpl = task.get("template") if isinstance(task, dict) else spec.template
            req = ["ee_pos", "ee_vel", "target_pos", "goal_delta"]
            if tmpl in ("pick_place", "drawer"):
                req.append("gripper_width")
            if tmpl == "drawer":
                req.append("joint_pos")
            for rf in req:
                if rf not in cleaned:
                    cleaned.append(rf)
                    notes.append(f"obs.add:{rf}")
            obs["fields"] = cleaned

    # 2. Dynamics stability floors.
    if isinstance(dyn, dict):
        ts = dyn.get("timestep")
        if isinstance(ts, (int, float)) and float(ts) > 0.0015:
            dyn["timestep"] = 0.0015
            notes.append(f"dyn.timestep:{ts}->0.0015")
        iters = dyn.get("solver_iterations")
        if isinstance(iters, (int, float)) and int(iters) < 80:
            dyn["solver_iterations"] = 80
            notes.append(f"dyn.solver_iterations:{iters}->80")
        cdamp = dyn.get("contact_damping_ratio")
        if isinstance(cdamp, (int, float)) and float(cdamp) < 1.2:
            dyn["contact_damping_ratio"] = 1.2
            notes.append(f"dyn.contact_damping_ratio:{cdamp}->1.2")

    if not isinstance(ents, dict):
        return (json.dumps(obj, ensure_ascii=False) if notes else candidate_content), notes

    table = ents.get("table", {}) if isinstance(ents.get("table"), dict) else {}
    table_top_z = float(table.get("top_z", 0.0))
    agent = ents.get("agent") if isinstance(ents.get("agent"), dict) else None
    ws_min = [float(v) for v in agent.get("workspace_min", spec.workspace_min)] if agent else list(spec.workspace_min)
    ws_max = [float(v) for v in agent.get("workspace_max", spec.workspace_max)] if agent else list(spec.workspace_max)

    def _clamp_vec(vec: list[Any], *, margin: float = 0.0, keep_z_floor: float | None = None) -> tuple[list[float], bool]:
        out = [float(vec[0]), float(vec[1]), float(vec[2])]
        changed = False
        for i in range(3):
            lo = ws_min[i] + (margin if i < 2 else 0.0)
            hi = ws_max[i] - (margin if i < 2 else 0.0)
            if i == 2 and keep_z_floor is not None:
                lo = max(lo, keep_z_floor)
            nv = min(max(out[i], lo), hi)
            if abs(nv - out[i]) > 1e-6:
                out[i] = round(nv, 4)
                changed = True
        return out, changed

    # 3. Rigid objects: lift table/half_z clipping, clamp into workspace, stability mass/friction floors.
    objects = ents.get("objects", []) if isinstance(ents.get("objects"), list) else []
    target_name = task.get("target_entity") if isinstance(task, dict) else None
    tmpl = task.get("template") if isinstance(task, dict) else spec.template
    target_obj: dict[str, Any] | None = None
    target_lifted_z: float | None = None

    for o in objects:
        if not isinstance(o, dict):
            continue
        is_target = o.get("name") == target_name
        if is_target:
            target_obj = o
        if o.get("movable", True) and isinstance(o.get("mass"), (int, float)) and float(o["mass"]) < 0.15:
            notes.append(f"obj[{o.get('name')}].mass:{o['mass']}->0.15")
            o["mass"] = 0.15
        if is_target and tmpl == "pick_place":
            fric = o.get("friction")
            if isinstance(fric, list) and len(fric) >= 1 and float(fric[0]) < 1.15:
                notes.append(f"obj[{o.get('name')}].friction[0]:{fric[0]}->1.2")
                o["friction"] = [1.2, float(fric[1]) if len(fric) > 1 else 0.01, float(fric[2]) if len(fric) > 2 else 0.001]
        pos = o.get("init_pos")
        if isinstance(pos, list) and len(pos) == 3:
            hz = _estimate_obj_half_z(o)
            min_z = max(table_top_z + hz + 0.0005, ws_min[2])
            old_z = float(pos[2])
            new_pos, changed = _clamp_vec(pos, margin=0.005, keep_z_floor=min_z)
            if changed:
                # Only lift z if clipping was mechanical (below min_z) or out of workspace bounds.
                notes.append(f"obj[{o.get('name')}].init_pos:{[round(float(v), 4) for v in pos]}->{new_pos}")
                o["init_pos"] = new_pos
                if is_target and new_pos[2] > old_z + 1e-4:
                    target_lifted_z = new_pos[2]

    # 4. Task goal_pos workspace clamp + keep z >= target resting floor.
    if isinstance(task, dict) and isinstance(task.get("goal_pos"), list) and len(task["goal_pos"]) == 3:
        gp = task["goal_pos"]
        gp_floor = ws_min[2]
        if target_obj is not None and tmpl in ("push", "pick_place"):
            t_hz = _estimate_obj_half_z(target_obj)
            gp_floor = max(gp_floor, table_top_z + t_hz + 0.0005)
            if target_lifted_z is not None and float(gp[2]) < target_lifted_z - 1e-4:
                gp_floor = max(gp_floor, target_lifted_z)
        new_gp, changed = _clamp_vec(gp, margin=0.005, keep_z_floor=gp_floor)
        if changed:
            notes.append(f"task.goal_pos:{[round(float(v), 4) for v in gp]}->{new_gp}")
            task["goal_pos"] = new_gp

    # 5. Agent workspace clamp & push standoff anti-overlap.
    if agent is not None and isinstance(agent.get("init_pos"), list) and len(agent["init_pos"]) == 3:
        apos = [float(v) for v in agent["init_pos"]]
        if tmpl == "push" and target_obj is not None and isinstance(target_obj.get("init_pos"), list) and len(target_obj["init_pos"]) == 3:
            tpos = [float(v) for v in target_obj["init_pos"]]
            tsize = target_obj.get("size", [0.025, 0.025, 0.025])
            tshape = target_obj.get("shape", "box")
            if tshape == "capsule" and len(tsize) >= 2:
                t_half_xy = float(tsize[0]) + float(tsize[1])
            elif tshape == "box" and len(tsize) >= 2:
                t_half_xy = max(float(tsize[0]), float(tsize[1]))
            else:
                t_half_xy = float(tsize[0]) if tsize else 0.025
            dist_xy = ((apos[0] - tpos[0]) ** 2 + (apos[1] - tpos[1]) ** 2) ** 0.5
            if dist_xy < t_half_xy + 0.035:
                gp = task.get("goal_pos", [tpos[0], tpos[1] + 0.12, tpos[2]]) if isinstance(task, dict) else [tpos[0], tpos[1] + 0.12, tpos[2]]
                dx = float(gp[0]) - tpos[0]
                dy = float(gp[1]) - tpos[1]
                norm = (dx * dx + dy * dy) ** 0.5
                ux, uy = (dx / norm, dy / norm) if norm > 1e-6 else (0.0, 1.0)
                standoff = t_half_xy + 0.065
                apos = [tpos[0] - ux * standoff, tpos[1] - uy * standoff, max(apos[2], tpos[2], 0.025)]
                notes.append(f"agent.push_standoff->{[round(v, 4) for v in apos]}")
            elif target_lifted_z is not None and apos[2] < target_lifted_z - 1e-4:
                apos[2] = max(apos[2], target_lifted_z)
                notes.append(f"agent.push_z_lift->{round(apos[2], 4)}")
        new_apos, changed = _clamp_vec(apos, margin=0.005)
        if changed or new_apos != [round(float(v), 4) for v in agent["init_pos"]]:
            if changed:
                notes.append(f"agent.init_pos_clamp->{new_apos}")
            agent["init_pos"] = new_apos

    if not notes:
        return candidate_content, []
    return json.dumps(obj, ensure_ascii=False), notes


_H5_DISTILLED_PROMPT = (
    "Output ONLY valid JSON for an interactive MuJoCo 6-field EWR grounded in the video prefix (do not hallucinate unseen frames).\n"
    "TOP KEYS (exact 6): entities, relations, dynamics, task, observation, randomization.\n"
    "SKELETON:\n"
    '{"entities":{"table":{"name":"table","size":[0.45,0.45,0.04],"top_z":0.0},'
    '"agent":{"name":"agent","kind":"cartesian_gripper|cartesian_pusher","init_pos":[x,y,z],"init_gripper":0.045,"workspace_min":[-0.3,-0.3,0.012],"workspace_max":[0.3,0.3,0.3],"max_step_delta":0.02},'
    '"objects":[{"name":"id","shape":"box|sphere|cylinder|capsule","size":[...],"mass":0.2,"friction":[1.2,0.01,0.001],"init_pos":[x,y,z],"init_quat":[1,0,0,0],"movable":true,"rgba":[r,g,b,1]}],'
    '"fixtures":[]},"relations":[],"dynamics":{"timestep":0.0015,"frame_skip":10,"integrator":"implicitfast","solver_iterations":80,"contact_damping_ratio":1.2},'
    '"task":{"task_id":"...","template":"pick_place|push|drawer","description":"...","target_entity":"...","goal_pos":[x,y,z],"goal_joint_pos":null,"goal_tolerance":0.04,"max_steps":180,"reward_type":"dense","success_bonus":10.0,"stages":[]},'
    '"observation":{"fields":["ee_pos","ee_vel","target_pos","goal_delta"],"include_images":false},'
    '"randomization":{"object_pos_noise_xy":0.004,"mass_scale_range":[0.9,1.1],"friction_scale_range":[0.9,1.1]}}\n'
    "ALLOWED obs fields ONLY: ee_pos, ee_vel, gripper_width, target_pos, target_vel, goal_delta, joint_pos, joint_vel, contact_force, task_phase. Never include forbidden fields.\n"
    "MuJoCo size = HALF-extents: init_pos[2] >= max(table.top_z + half_z + 0.0005, 0.012). Keep all poses inside workspace.\n"
    "TEMPLATES:\n"
    "- pick_place: cartesian_gripper, target X half-extent 0.018..0.028m, half_z>=0.018m, friction=[1.2,0.01,0.001], init_pos[2] of agent=0.12, "
    "add 'gripper_width' to obs, displacement>=0.10m. Never put goal_pos INSIDE a solid static object (bare table or strictly ON TOP with top_z<=0.04m).\n"
    "- push: cartesian_pusher, compact target 0.024..0.034m, friction=[0.4,0.005,0.0001], agent behind target along -push_dir by half_xy+0.065m, "
    "NO static obstacle intersecting straight corridor [target.init_pos, goal_pos].\n"
    "- drawer: cartesian_gripper, entities.objects=[], add 'gripper_width','joint_pos' to obs, "
    "fixtures=[{name:'main_drawer',kind:'drawer',base_pos:[0,0.18,0.055],box_size:[0.11,0.10,0.045],wall_thickness:0.01,slide_axis:[0,-1,0],slide_range:[0,0.20],damping:2.0,mass:0.6}], "
    "agent.init_pos=[0,-0.04,0.055], task.target_entity='main_drawer', goal_pos=null, goal_tolerance=0.03. "
    "Open: init_qpos=0.0, goal_joint_pos=0.14, stages=[]. "
    "Close: init_qpos=0.16, goal_joint_pos=0.02, add 'task_phase' to obs, stages=[{stage_id:'close_drawer',action_type:'drawer',target_entity:'main_drawer',goal_joint_pos:0.02,goal_direction:'le',goal_tolerance:0.03}].\n"
    "- Blind/empty intent: infer a clean single-target tabletop push or pick_place task without multi-wall enclosures."
)


def _extract_template_scoped_skill(skill_context: str, template: str) -> str:
    """Extract a concise (~500 char) slice for only the active task template."""
    if not skill_context.strip():
        return ""
    header = f"# Task Skill: `{template}`"
    sections = skill_context.split("# Task Skill:")
    matched = ""
    for sec in sections:
        text = sec.strip()
        if text.startswith(f"`{template}`"):
            matched = f"{header}\n" + text.split("\n", 1)[1].strip() if "\n" in text else header
            break
    if not matched:
        return ""
    # Keep only Verified parameters and Common failures and fixes to minimize prompt tokens.
    kept: list[str] = []
    keep_on = False
    for line in matched.splitlines():
        if line.startswith("## "):
            low = line.lower()
            keep_on = ("verified parameters" in low) or ("common failures" in low)
            if keep_on:
                kept.append(line)
            continue
        if keep_on and line.strip():
            kept.append(line)
    out = "\n".join(kept).strip()
    if len(out) > 520:
        out = out[:517] + "..."
    return out


def _h5_preflight_normalize_ewr(
    candidate_content: str,
    spec: VideoTaskSpec,
) -> tuple[str, list[str]]:
    """Expanded zero-LLM-token pre-sandbox normalizer for H5 (distilled prompt + strict safety net)."""
    try:
        obj = json.loads(candidate_content)
    except Exception:
        return candidate_content, []
    if not isinstance(obj, dict):
        return candidate_content, []

    notes: list[str] = []
    # Top-level safe defaults when distilled prompt drops boilerplate fields.
    if "relations" not in obj or not isinstance(obj.get("relations"), list):
        obj["relations"] = []
        notes.append("default.relations=[]")
    if "randomization" not in obj or not isinstance(obj.get("randomization"), dict):
        obj["randomization"] = {
            "object_pos_noise_xy": 0.004,
            "mass_scale_range": [0.9, 1.1],
            "friction_scale_range": [0.9, 1.1],
        }
        notes.append("default.randomization")

    ents = obj.get("entities")
    if isinstance(ents, dict):
        if "table" not in ents or not isinstance(ents.get("table"), dict):
            ents["table"] = {"name": "table", "size": [0.45, 0.45, 0.04], "top_z": 0.0}
            notes.append("default.table")
        if "fixtures" not in ents or not isinstance(ents.get("fixtures"), list):
            ents["fixtures"] = []
        if "objects" not in ents or not isinstance(ents.get("objects"), list):
            ents["objects"] = []

    # Map common hallucinated observation field aliases before H4 hygiene strips unknowns.
    obs = obj.get("observation")
    alias_map = {
        "agent_pos": "ee_pos",
        "gripper_pos": "ee_pos",
        "end_effector_pos": "ee_pos",
        "agent_vel": "ee_vel",
        "end_effector_vel": "ee_vel",
        "object_pos": "target_pos",
        "object_vel": "target_vel",
    }
    if isinstance(obs, dict) and isinstance(obs.get("fields"), list):
        mapped: list[str] = []
        for f in obs["fields"]:
            fs = str(f)
            if fs in alias_map:
                tgt = alias_map[fs]
                notes.append(f"obs.alias:{fs}->{tgt}")
                if tgt not in mapped:
                    mapped.append(tgt)
            elif fs not in mapped:
                mapped.append(fs)
        obs["fields"] = mapped

    task = obj.get("task")
    if isinstance(task, dict) and isinstance(ents, dict):
        tmpl = task.get("template") or spec.template
        objects = ents.get("objects", [])
        fixtures = ents.get("fixtures", [])

        # Drawer hygiene: clear loose objects clipping cabinet/tray walls, fix stage_id key,
        # enforce non-trivial stroke (>=0.08m), and auto-add close stage.
        drawer_fix = next(
            (f for f in fixtures if isinstance(f, dict) and f.get("kind") == "drawer"), None
        )
        raw_stages = task.get("stages")
        if isinstance(raw_stages, list):
            for st_i, st in enumerate(raw_stages):
                if isinstance(st, dict) and "stage_id" not in st and "name" in st:
                    st["stage_id"] = str(st.pop("name"))
                    notes.append(f"stage[{st_i}].name->stage_id")
        if tmpl == "drawer" and drawer_fix is not None:
            if objects:
                ents["objects"] = []
                notes.append("drawer.clear_objects")
            init_q = float(drawer_fix.get("init_qpos", 0.0))
            goal_q_raw = task.get("goal_joint_pos")
            goal_q = float(goal_q_raw) if isinstance(goal_q_raw, (int, float)) else 0.14
            if abs(goal_q - init_q) < 0.08:
                if init_q >= 0.12:
                    goal_q = 0.02
                else:
                    init_q = 0.0
                    goal_q = 0.14
                drawer_fix["init_qpos"] = init_q
                task["goal_joint_pos"] = goal_q
                notes.append(f"drawer.widen_stroke:{init_q}->{goal_q}")
            stages = task.get("stages")
            if init_q > goal_q + 0.03 and (not isinstance(stages, list) or len(stages) == 0):
                task["stages"] = [
                    {
                        "stage_id": "close_drawer",
                        "action_type": "drawer",
                        "target_entity": str(drawer_fix.get("name", "main_drawer")),
                        "goal_joint_pos": goal_q,
                        "goal_direction": "le",
                        "goal_tolerance": max(0.025, float(task.get("goal_tolerance", 0.03))),
                    }
                ]
                notes.append("drawer.auto_close_stage")

        # Ensure task_phase is included whenever multi-stage or close_drawer stage is set.
        if isinstance(task.get("stages"), list) and len(task["stages"]) > 0 and isinstance(obs, dict):
            fields = obs.get("fields", [])
            if isinstance(fields, list) and "task_phase" not in fields:
                fields.append("task_phase")
                obs["fields"] = fields
                notes.append("obs.add:task_phase")

        # Target resting on top of a thin static support (e.g. cheese on pan_base): lift target to avoid penetration.
        target_name = task.get("target_entity")
        target_obj = next(
            (o for o in objects if isinstance(o, dict) and o.get("name") == target_name), None
        )
        if tmpl == "pick_place" and target_obj is not None and isinstance(target_obj.get("init_pos"), list) and len(target_obj["init_pos"]) == 3:
            t_hz = _estimate_obj_half_z(target_obj)
            tx, ty, tz = float(target_obj["init_pos"][0]), float(target_obj["init_pos"][1]), float(target_obj["init_pos"][2])
            for o in objects:
                if not isinstance(o, dict) or o.get("movable", True) or o.get("name") == target_name:
                    continue
                opos = o.get("init_pos", [0.0, 0.0, 0.0])
                osize = o.get("size", [0.0, 0.0, 0.0])
                oshape = o.get("shape", "box")
                if not isinstance(opos, list) or len(opos) < 3 or not isinstance(osize, list) or not osize:
                    continue
                ox, oy, oz = float(opos[0]), float(opos[1]), float(opos[2])
                ohz = _estimate_obj_half_z(o)
                if oshape == "cylinder" and len(osize) >= 2:
                    on_top = ((tx - ox) ** 2 + (ty - oy) ** 2) ** 0.5 <= float(osize[0]) + 0.015
                elif oshape == "box" and len(osize) >= 2:
                    on_top = abs(tx - ox) <= float(osize[0]) + 0.015 and abs(ty - oy) <= float(osize[1]) + 0.015
                else:
                    on_top = False
                top_z = oz + ohz
                if on_top and top_z <= 0.045 and tz < top_z + t_hz - 0.001:
                    new_tz = round(top_z + t_hz + 0.0005, 4)
                    target_obj["init_pos"] = [tx, ty, new_tz]
                    tz = new_tz
                    notes.append(f"pick_place.lift_target_on_{o.get('name')}->{new_tz}")

        # Pick-place goal inside solid static prop: lift onto top if low (<=0.045m), else remove blocker.
        gp = task.get("goal_pos")
        if tmpl == "pick_place" and target_obj is not None and isinstance(gp, list) and len(gp) == 3:
            t_hz = _estimate_obj_half_z(target_obj)
            gx, gy, gz = float(gp[0]), float(gp[1]), float(gp[2])
            kept_objs: list[Any] = []
            for o in objects:
                if not isinstance(o, dict) or o.get("movable", True) or o.get("name") == target_name:
                    kept_objs.append(o)
                    continue
                opos = o.get("init_pos", [0.0, 0.0, 0.0])
                osize = o.get("size", [0.0, 0.0, 0.0])
                oshape = o.get("shape", "box")
                if not isinstance(opos, list) or len(opos) < 3 or not isinstance(osize, list) or not osize:
                    kept_objs.append(o)
                    continue
                ox, oy, oz = float(opos[0]), float(opos[1]), float(opos[2])
                ohz = _estimate_obj_half_z(o)
                if oshape == "cylinder" and len(osize) >= 2:
                    inside_xy = ((gx - ox) ** 2 + (gy - oy) ** 2) ** 0.5 <= float(osize[0]) + 0.015
                elif oshape == "box" and len(osize) >= 2:
                    inside_xy = abs(gx - ox) <= float(osize[0]) + 0.015 and abs(gy - oy) <= float(osize[1]) + 0.015
                else:
                    inside_xy = False
                top_z = oz + ohz
                if inside_xy and gz < top_z + t_hz - 0.002:
                    if top_z <= 0.045:
                        new_gz = round(top_z + t_hz + 0.001, 4)
                        task["goal_pos"] = [gx, gy, new_gz]
                        gz = new_gz
                        notes.append(f"pick_place.lift_goal_on_{o.get('name')}->{new_gz}")
                        kept_objs.append(o)
                    else:
                        notes.append(f"pick_place.remove_blocking_static:{o.get('name')}")
                else:
                    kept_objs.append(o)
            ents["objects"] = kept_objs

    base_out, h4_notes = _h4_preflight_normalize_ewr(json.dumps(obj, ensure_ascii=False), spec)
    all_notes = notes + h4_notes
    if not all_notes:
        return candidate_content, []
    return base_out, all_notes


def _build_targeted_geometry_hints(
    candidate_content: str | None,
    *,
    include_h3_checks: bool = False,
) -> list[str]:
    """Inspect exact MuJoCo colliding geom/body pairs when Layer 3 geometry fails."""
    if not candidate_content:
        return []
    try:
        import mujoco
        from sim.world import MuJoCoWorld

        ewr = ewr_from_json(candidate_content)
        world = MuJoCoWorld(ewr, apply_randomization=False)
        world.reset(0)
        pairs: dict[tuple[str, str], float] = {}
        for ci in range(int(world.data.ncon)):
            con = world.data.contact[ci]
            if float(con.dist) < -0.002:
                ga = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom1)) or f"geom_{con.geom1}"
                gb = mujoco.mj_id2name(world.model, mujoco.mjtObj.mjOBJ_GEOM, int(con.geom2)) or f"geom_{con.geom2}"
                key = tuple(sorted((ga, gb)))  # type: ignore[assignment]
                pen_mm = -float(con.dist) * 1000.0
                if pen_mm > pairs.get(key, 0.0):
                    pairs[key] = pen_mm
        hints: list[str] = []
        agent_collided = False
        for (ga, gb), pen_mm in sorted(pairs.items(), key=lambda x: x[1], reverse=True)[:5]:
            extra = ""
            if ("cab_" in ga or "tray_" in ga or "cab_" in gb or "tray_" in gb) and ("geom_" in ga or "geom_" in gb):
                extra = " For template='drawer', remove extra object (set entities.objects=[]) so nothing clips the solid cabinet/tray walls."
            if any(tok in (ga + " " + gb).lower() for tok in ("agent", "pusher", "gripper", "ee_", "jaw", "finger")):
                agent_collided = True
            hints.append(f"Exact colliding pair: {ga} <-> {gb} (penetration={pen_mm:.1f}mm).{extra}")

        if include_h3_checks and agent_collided:
            try:
                obj = json.loads(candidate_content)
                task = obj.get("task", {}) if isinstance(obj.get("task"), dict) else {}
                ents = obj.get("entities", {}) if isinstance(obj.get("entities"), dict) else {}
                objects = ents.get("objects", []) if isinstance(ents.get("objects"), list) else []
                target_name = task.get("target_entity")
                target = next((o for o in objects if isinstance(o, dict) and o.get("name") == target_name), None)
                if target is not None:
                    tpos = target.get("init_pos", [0.0, 0.0, 0.025])
                    tsize = target.get("size", [0.025, 0.025, 0.025])
                    tshape = target.get("shape", "box")
                    t_hz = float(tsize[2]) if (tshape == "box" and len(tsize) >= 3) else float(tsize[0])
                    if tshape == "capsule" and len(tsize) >= 2:
                        t_half_xy = float(tsize[0]) + float(tsize[1])
                    elif tshape == "box" and len(tsize) >= 2:
                        t_half_xy = max(float(tsize[0]), float(tsize[1]))
                    else:
                        t_half_xy = float(tsize[0])
                    if task.get("template") == "push" and isinstance(task.get("goal_pos"), list) and len(task["goal_pos"]) >= 2:
                        dx = float(task["goal_pos"][0]) - float(tpos[0])
                        dy = float(task["goal_pos"][1]) - float(tpos[1])
                        norm = (dx * dx + dy * dy) ** 0.5
                        ux, uy = (dx / norm, dy / norm) if norm > 1e-6 else (0.0, 1.0)
                        standoff = t_half_xy + 0.065
                        sx = round(float(tpos[0]) - ux * standoff, 4)
                        sy = round(float(tpos[1]) - uy * standoff, 4)
                        sz = round(max(float(tpos[2]), 0.025), 4)
                        hints.append(
                            f"Agent overlaps '{target_name}'! Move agent.init_pos behind target along -push_dir to [{sx}, {sy}, {sz}]."
                        )
                    elif task.get("template") == "pick_place":
                        safe_z = round(max(float(tpos[2]) + t_hz + 0.06, 0.12), 4)
                        hints.append(
                            f"Gripper overlaps scene object! Raise agent.init_pos[2] to >= {safe_z}m above target top_z."
                        )
            except Exception:
                pass
        return hints
    except Exception:
        return []


def _build_targeted_unsolvable_hints(
    candidate_content: str | None,
    *,
    include_h2_checks: bool = False,
    include_h3_checks: bool = False,
) -> list[str]:
    """Client-side diagnostic analysis of candidate EWR JSON when Layer 7 solvability fails."""
    if not candidate_content:
        return []
    try:
        obj = json.loads(candidate_content)
    except Exception:
        return []
    if not isinstance(obj, dict):
        return []

    hints: list[str] = []
    task = obj.get("task", {}) if isinstance(obj.get("task"), dict) else {}
    ents = obj.get("entities", {}) if isinstance(obj.get("entities"), dict) else {}
    obs = obj.get("observation", {}) if isinstance(obj.get("observation"), dict) else {}
    template = task.get("template")
    target_name = task.get("target_entity")
    objects = ents.get("objects", []) if isinstance(ents.get("objects"), list) else []
    fixtures = ents.get("fixtures", []) if isinstance(ents.get("fixtures"), list) else []
    obs_fields = obs.get("fields", []) if isinstance(obs.get("fields"), list) else []

    if template == "pick_place":
        target = next((o for o in objects if isinstance(o, dict) and o.get("name") == target_name), None)
        if target is not None:
            size = target.get("size", [])
            shape = target.get("shape", "box")
            quat = target.get("init_quat", [1.0, 0.0, 0.0, 0.0])
            if shape == "box" and len(size) >= 1 and float(size[0]) > 0.036:
                hints.append(
                    f"Target '{target_name}' box X half-extent ({size[0]}m) is too wide for +/-X parallel jaws; "
                    "reduce size[0] to 0.022..0.030m."
                )
            elif shape == "capsule" and len(size) >= 2:
                # If tilted along X (nonzero qy), its X half-extent exceeds gripper opening.
                if len(quat) == 4 and abs(float(quat[2])) > 0.3 and float(size[1]) > 0.036:
                    hints.append(
                        f"Capsule '{target_name}' is oriented along X (half-length {size[1]}m > jaw gap). "
                        "Orient it along Y using init_quat=[0.7071, 0.7071, 0.0, 0.0] OR shrink half-length to <=0.032m so +/-X jaws can grasp it."
                    )
            fric = target.get("friction", [0.5, 0.005, 0.0001])
            if isinstance(fric, list) and len(fric) >= 1 and float(fric[0]) < 1.0:
                hints.append(
                    f"Target '{target_name}' sliding friction ({fric[0]}) is too low for reliable lifting; set friction=[1.2, 0.01, 0.001]."
                )
        goal_pos = task.get("goal_pos")
        if isinstance(goal_pos, list) and len(goal_pos) == 3:
            tall_walls = []
            for o in objects:
                if not isinstance(o, dict) or o.get("movable", True):
                    continue
                opos = o.get("init_pos", [0, 0, 0])
                osize = o.get("size", [0, 0, 0])
                if o.get("shape") == "box" and len(osize) == 3:
                    top_z = float(opos[2]) + float(osize[2])
                    dx = float(opos[0]) - float(goal_pos[0])
                    dy = float(opos[1]) - float(goal_pos[1])
                    if top_z > 0.055 and (dx * dx + dy * dy) ** 0.5 < 0.14:
                        tall_walls.append(o.get("name"))
            if tall_walls:
                hints.append(
                    f"Static walls/rims {tall_walls} near goal_pos exceed 0.055m height and block the vertical gripper pads. "
                    "Remove extra wall boxes or lower rim height so top_z <= 0.032m (use a single flat cylinder/box destination pad or low tray)."
                )
        if float(task.get("goal_tolerance", 0.035)) < 0.030:
            hints.append("Increase task.goal_tolerance to 0.038..0.045m.")
        if int(task.get("max_steps", 150)) < 160:
            hints.append("Increase task.max_steps to 180..220.")

        if include_h2_checks and target is not None:
            tsize = target.get("size", [0.022, 0.022, 0.022])
            tshape = target.get("shape", "box")
            t_hz = float(tsize[2]) if (tshape == "box" and len(tsize) == 3) else float(tsize[0])
            if t_hz < 0.016:
                hints.append(
                    f"Target '{target_name}' half_z ({t_hz:.4f}m) is too flat for reliable parallel-jaw grasping; "
                    "increase size[2] to 0.022m and init_pos[2] to 0.0225m."
                )
            if isinstance(goal_pos, list) and len(goal_pos) == 3:
                gx, gy, gz = float(goal_pos[0]), float(goal_pos[1]), float(goal_pos[2])
                for o in objects:
                    if not isinstance(o, dict) or o.get("movable", True) or o.get("name") == target_name:
                        continue
                    opos = o.get("init_pos", [0, 0, 0])
                    osize = o.get("size", [0, 0, 0])
                    oshape = o.get("shape", "box")
                    ox, oy, oz = float(opos[0]), float(opos[1]), float(opos[2])
                    if oshape == "cylinder" and len(osize) >= 2:
                        rad, ohz = float(osize[0]), float(osize[1])
                        inside_xy = ((gx - ox) ** 2 + (gy - oy) ** 2) ** 0.5 <= rad + 0.015
                    elif oshape == "box" and len(osize) == 3:
                        ohz = float(osize[2])
                        inside_xy = abs(gx - ox) <= float(osize[0]) + 0.015 and abs(gy - oy) <= float(osize[1]) + 0.015
                    else:
                        continue
                    support_top_z = oz + ohz
                    min_valid_goal_z = support_top_z + t_hz
                    if inside_xy and gz < min_valid_goal_z - 0.002:
                        hints.append(
                            f"task.goal_pos={goal_pos} is INSIDE solid static object '{o.get('name')}' (top_z={support_top_z:.4f}m)! "
                            f"Either remove '{o.get('name')}' (place on bare table at goal_pos[2]={t_hz + 0.0005:.4f}m) "
                            f"OR raise goal_pos[2] to {min_valid_goal_z + 0.001:.4f}m (strictly ON TOP of '{o.get('name')}')."
                        )

    if template == "push":
        target = next((o for o in objects if isinstance(o, dict) and o.get("name") == target_name), None)
        if target is not None:
            fric = target.get("friction", [0.5, 0.005, 0.0001])
            if isinstance(fric, list) and len(fric) >= 1 and float(fric[0]) > 0.7:
                hints.append(
                    f"Target '{target_name}' friction ({fric[0]}) is high for pushing; reduce sliding friction to 0.35..0.50."
                )
            if include_h3_checks:
                tshape = target.get("shape", "box")
                tsize = target.get("size", [0.025, 0.025, 0.025])
                t_hx = float(tsize[0]) if len(tsize) >= 1 else 0.025
                t_hy = float(tsize[1]) if (tshape == "box" and len(tsize) >= 2) else t_hx
                t_half_xy = max(t_hx, t_hy)
                if t_half_xy > 0.042:
                    hints.append(
                        f"Push target '{target_name}' XY half-extent ({t_half_xy:.3f}m) is large; "
                        "shrink to 0.024..0.034m for clean pushing."
                    )
                tpos = target.get("init_pos", [0.0, 0.0, 0.025])
                goal_pos = task.get("goal_pos")
                if isinstance(tpos, list) and len(tpos) >= 2 and isinstance(goal_pos, list) and len(goal_pos) >= 2:
                    tx, ty = float(tpos[0]), float(tpos[1])
                    gx, gy = float(goal_pos[0]), float(goal_pos[1])
                    margin = t_half_xy + 0.015
                    sample_pts = [
                        (tx + (gx - tx) * (i / 10.0), ty + (gy - ty) * (i / 10.0))
                        for i in range(11)
                    ]
                    for o in objects:
                        if not isinstance(o, dict) or o.get("movable", True) or o.get("name") == target_name:
                            continue
                        opos = o.get("init_pos", [0.0, 0.0, 0.0])
                        osize = o.get("size", [0.0, 0.0, 0.0])
                        oshape = o.get("shape", "box")
                        if not isinstance(opos, list) or len(opos) < 2 or not isinstance(osize, list) or not osize:
                            continue
                        ox, oy = float(opos[0]), float(opos[1])
                        blocked = False
                        for px, py in sample_pts:
                            if oshape == "box" and len(osize) >= 2:
                                if abs(px - ox) <= float(osize[0]) + margin and abs(py - oy) <= float(osize[1]) + margin:
                                    blocked = True
                                    break
                            elif oshape in ("cylinder", "sphere"):
                                rad = float(osize[0])
                                if ((px - ox) ** 2 + (py - oy) ** 2) ** 0.5 <= rad + margin:
                                    blocked = True
                                    break
                        if blocked:
                            hints.append(
                                f"Static obstacle '{o.get('name')}' blocks the swept push corridor from target.init_pos "
                                f"({tx:.3f}, {ty:.3f}) to goal_pos ({gx:.3f}, {gy:.3f}) with margin {margin:.3f}m! "
                                f"Remove '{o.get('name')}' or move it completely outside the push corridor."
                            )
        if float(task.get("goal_tolerance", 0.035)) < 0.032:
            hints.append("Increase task.goal_tolerance to 0.038..0.045m.")

    if template == "drawer":
        if not fixtures:
            hints.append("template='drawer' requires an ArticulatedFixture (kind='drawer') in entities.fixtures.")
        if "joint_pos" not in obs_fields:
            hints.append("Add 'joint_pos' to observation.fields for template='drawer'.")
        if float(task.get("goal_tolerance", 0.025)) < 0.025:
            hints.append("Set task.goal_tolerance to 0.030..0.040m.")

    return hints


def _build_targeted_compile_and_dynamics_hints(
    report: ValidationReport,
    candidate_content: str | None,
) -> list[str]:
    """H3+ client-side diagnostics for KeyError obs omissions and dynamics explosions."""
    hints: list[str] = []
    summary = report.summary_text()
    obs_keys = ("target_pos", "goal_delta", "ee_pos", "ee_vel", "joint_pos", "gripper_width")
    missing_from_err = [k for k in obs_keys if f"'{k}'" in summary and "KeyError" in summary]

    obj: dict[str, Any] | None = None
    if candidate_content:
        try:
            parsed = json.loads(candidate_content)
            if isinstance(parsed, dict):
                obj = parsed
        except Exception:
            obj = None

    if obj is not None:
        obs = obj.get("observation", {}) if isinstance(obj.get("observation"), dict) else {}
        task = obj.get("task", {}) if isinstance(obj.get("task"), dict) else {}
        fields = [str(f) for f in (obs.get("fields", []) if isinstance(obs.get("fields"), list) else [])]
        req = ["ee_pos", "ee_vel", "target_pos", "goal_delta"]
        tmpl = task.get("template")
        if tmpl in ("pick_place", "drawer"):
            req.append("gripper_width")
        if tmpl == "drawer":
            req.append("joint_pos")
        missing_fields = sorted(set(missing_from_err) | {k for k in req if k not in fields})
        if missing_fields and (missing_from_err or report.failed_layer in ("compile", "state", "unsolvable")):
            hints.append(
                f"ScriptedExpertPolicy / runtime requires missing observation.fields: {missing_fields}. "
                f"Include all of {req} in observation.fields."
            )
    elif missing_from_err:
        hints.append(
            f"Validation crashed with KeyError on observation field(s) {missing_from_err}. "
            "Add them to observation.fields (always include ['ee_pos', 'ee_vel', 'target_pos', 'goal_delta'])."
        )

    is_dyn = report.error_category == "dynamics" or any(
        tok in summary.lower() for tok in ("qacc", "explosion", "nan", "diverged")
    )
    if is_dyn:
        dyn_issues: list[str] = []
        if obj is not None:
            dyn = obj.get("dynamics", {}) if isinstance(obj.get("dynamics"), dict) else {}
            ents = obj.get("entities", {}) if isinstance(obj.get("entities"), dict) else {}
            task = obj.get("task", {}) if isinstance(obj.get("task"), dict) else {}
            target_name = task.get("target_entity")
            objects = ents.get("objects", []) if isinstance(ents.get("objects"), list) else []
            ts = float(dyn.get("timestep", 0.002))
            iters = int(dyn.get("solver_iterations", 50))
            if ts > 0.0015:
                dyn_issues.append(f"timestep={ts} (>0.0015)")
            if iters < 80:
                dyn_issues.append(f"solver_iterations={iters} (<80)")
            light_objs = [
                str(o.get("name"))
                for o in objects
                if isinstance(o, dict) and o.get("movable", True) and float(o.get("mass", 0.2)) < 0.15
            ]
            if light_objs:
                dyn_issues.append(f"light movable object(s) <0.15kg: {light_objs}")
            clutter = [
                str(o.get("name"))
                for o in objects
                if isinstance(o, dict) and o.get("movable", True) and o.get("name") != target_name
            ]
            if clutter:
                dyn_issues.append(f"extra movable clutter: {clutter}")
        detail = f" Detected: {', '.join(dyn_issues)}." if dyn_issues else ""
        hints.append(
            f"Dynamics instability detected.{detail} "
            "Set dynamics.timestep=0.001, solver_iterations=100, contact_damping_ratio=1.5, "
            "raise all movable object masses >= 0.15kg, keep agent.max_step_delta <= 0.020, "
            "and remove non-target loose clutter objects."
        )
    return hints


def _format_action_condition_summary(
    action_condition: Any,
    action_condition_path: str | None,
) -> tuple[str | None, dict[str, Any]]:
    """Validate anti-leakage boundary and format a concise summary of action conditions."""
    from benchmarks.dataset_schema import ActionConditionSequence, _is_hidden_gt_path

    if action_condition_path and _is_hidden_gt_path(action_condition_path):
        raise ValueError(
            f"Anti-leakage violation: action_condition_path must not reference hidden_gt: {action_condition_path}"
        )

    seq: ActionConditionSequence | None = None
    if action_condition is not None:
        if isinstance(action_condition, dict):
            bad_keys = [k for k in action_condition.keys() if "hidden_gt" in str(k).lower()]
            if bad_keys:
                raise ValueError(f"Anti-leakage violation: hidden_gt keys in action_condition: {bad_keys}")
            seq = ActionConditionSequence.model_validate(action_condition)
        elif isinstance(action_condition, ActionConditionSequence):
            seq = action_condition
        else:
            raise TypeError(f"Unsupported action_condition type: {type(action_condition)}")
    elif action_condition_path and Path(action_condition_path).is_file():
        seq = ActionConditionSequence.model_validate_json(
            Path(action_condition_path).read_text(encoding="utf-8")
        )

    if seq is None:
        return None, {"has_action_condition": False, "action_condition_steps": 0}

    preview_rows = seq.actions[:5]
    summary = (
        f"ACTION_CONDITION_SUMMARY:\n"
        f"- action_space: {seq.action_space}\n"
        f"- action_dim: {seq.action_dim}\n"
        f"- fps: {seq.fps}\n"
        f"- steps: {len(seq.actions)}\n"
        f"- preview_actions: {json.dumps(preview_rows)}"
    )
    return summary, {
        "has_action_condition": True,
        "action_condition_steps": len(seq.actions),
        "action_condition_dim": seq.action_dim,
    }


def build_video_initial_messages(
    spec: VideoTaskSpec,
    playbook_context: str,
    *,
    require_video_file: bool = False,
    sol_prior_ewr_json: str | None = None,
    action_condition: Any = None,
    harness_version: HarnessVersion = "H0",
    skill_context: str = "",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct multimodal OpenAI messages from a real video prefix + short language intent prompt."""
    if harness_version == "H5":
        system_prompt = _H5_DISTILLED_PROMPT
    else:
        system_prompt = (
            "You are an expert multimodal MuJoCo EWR (Executable World Representation) world generator. "
            "Observe the REAL robot video prefix frames (strictly up to the cut point; never hallucinate unseen suffix frames) "
            "together with the short language intent cue. "
            "Output ONLY valid JSON conforming strictly to the 6-field interactive EWR schema "
            "(entities, relations, dynamics, task, observation, randomization) so the resulting world can be compiled "
            "into a deterministic, solvable MuJoCo RL environment. "
            "Supported rigid shapes: box, sphere, cylinder, capsule. "
            "Never include forbidden observation leakage fields (object_id, world_template_id, is_success, source_video, video_id, intent_prompt)."
        )
        if harness_version in ("H1", "H2", "H3", "H4"):
            system_prompt += "\n\n" + _EMBODIMENT_GROUNDING_BLOCK
        if harness_version in ("H2", "H3", "H4"):
            system_prompt += "\n\n" + _H2_EXTRA_GROUNDING_BLOCK
        if harness_version in ("H3", "H4"):
            system_prompt += "\n\n" + _H3_EXTRA_GROUNDING_BLOCK
        if harness_version == "H4":
            system_prompt += "\n\n" + _H4_EXTRA_GROUNDING_BLOCK

    intent_line = spec.intent_prompt.strip() or "[BLIND: no language cue supplied; infer task from prefix motion]"
    header_parts = [
        f"TASK_ID: {spec.task_id}",
        f"TEMPLATE: {spec.template}",
        f"INTENT_PROMPT: {intent_line}",
        f"PREFIX_FRAMES: {spec.prefix_frames}",
        f"WORKSPACE_MIN: {spec.workspace_min}",
        f"WORKSPACE_MAX: {spec.workspace_max}",
        f"MAX_STEPS: {spec.max_steps}",
        f"PLAYBOOK_LESSONS:\n{playbook_context}",
    ]
    if harness_version == "H5" and skill_context.strip():
        scoped_skill = _extract_template_scoped_skill(skill_context, spec.template)
        if scoped_skill:
            header_parts.append(f"TASK_SKILL ({spec.template}):\n{scoped_skill}")
    elif harness_version in ("H2", "H3", "H4") and skill_context.strip():
        header_parts.append(f"VERIFIED_TASK_SKILLS:\n{skill_context.strip()}")
    header_text = "\n".join(header_parts)

    content_blocks: list[dict[str, Any]] = [{"type": "text", "text": header_text}]
    video_meta: dict[str, Any] = {"has_real_frames": False, "video_path": spec.video_path}

    has_file = bool(spec.video_path) and Path(spec.video_path).is_file()
    if has_file:
        if harness_version == "H5":
            img_blocks, records, meta = encode_real_video_prefix(
                spec,
                sample_frames_override=min(3, spec.prefix_frames),
                max_edge=384,
            )
        else:
            img_blocks, records, meta = encode_real_video_prefix(spec)
        content_blocks.extend(img_blocks)
        video_meta.update(meta)
        video_meta["has_real_frames"] = True
        video_meta["frame_records"] = records
    elif require_video_file:
        raise FileNotFoundError(
            f"Real video prefix file is required for '{spec.task_id}', got: {spec.video_path}"
        )

    ac_summary, ac_meta = _format_action_condition_summary(
        action_condition, spec.action_condition_path
    )
    video_meta.update(ac_meta)
    if ac_summary is not None:
        content_blocks.append({"type": "text", "text": ac_summary})

    if sol_prior_ewr_json is not None:
        content_blocks.append(
            {
                "type": "text",
                "text": (
                    "INITIAL_SOL_BRIDGED_EWR_DRAFT (verify geometry, contacts, and task solvability):\n"
                    + sol_prior_ewr_json
                ),
            }
        )

    return (
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": content_blocks},
        ],
        video_meta,
    )


def build_video_diagnostic_message(
    report: ValidationReport,
    round_idx: int,
    *,
    candidate_content: str | None = None,
    harness_version: HarnessVersion = "H0",
) -> dict[str, Any]:
    hint_list = list(report.repair_hints)
    if harness_version in ("H2", "H3", "H4", "H5") and report.failed_layer == "geometry":
        hint_list.extend(
            _build_targeted_geometry_hints(
                candidate_content, include_h3_checks=(harness_version in ("H3", "H4", "H5"))
            )
        )
    if harness_version in ("H1", "H2", "H3", "H4", "H5") and report.error_category == "unsolvable":
        hint_list.extend(
            _build_targeted_unsolvable_hints(
                candidate_content,
                include_h2_checks=(harness_version in ("H2", "H3", "H4", "H5")),
                include_h3_checks=(harness_version in ("H3", "H4", "H5")),
            )
        )
    if harness_version in ("H3", "H4", "H5"):
        hint_list.extend(_build_targeted_compile_and_dynamics_hints(report, candidate_content))
    hints = "\n".join(f"- {h}" for h in hint_list)
    return {
        "role": "user",
        "content": (
            f"VALIDATION_DIAGNOSTIC: Round {round_idx} failed.\n"
            f"FAILED_LAYER: {report.failed_layer}\n"
            f"ERROR_CATEGORY: {report.error_category}\n"
            f"SUMMARY: {report.summary_text()}\n"
            f"REPAIR_HINTS:\n{hints}\n"
            "Fix the interactive 6-field EWR JSON locally while preserving visual grounding from the real video prefix, "
            "and return the full valid JSON."
        ),
    }


def _create_video_adapter(
    adapter_name: str,
    video_tasks: list[VideoTaskSpec],
    max_cost_usd: float,
) -> ModelProviderAdapter:
    if adapter_name == "mock":
        return FixtureMockAdapter(video_tasks=video_tasks, max_cost_usd=max_cost_usd)
    if adapter_name == "manual":
        return ManualBridgeAdapter(max_cost_usd=max_cost_usd)
    if adapter_name == "openai":
        return OpenAICompatibleAdapter(max_cost_usd=max_cost_usd)
    raise ValueError(f"Unsupported adapter '{adapter_name}'; expected 'mock', 'manual', or 'openai'")


def run_sol_stage_for_task(
    spec: VideoTaskSpec,
    adapter: ModelProviderAdapter,
    sol_work_root: Path,
    *,
    horizon: float = 0.5,
) -> Path:
    """Obtain or execute Stage-1 Sol 3D proxy reconstruction on a real video prefix."""
    if spec.sol_run_dir and (Path(spec.sol_run_dir) / "history" / "model.json").is_file():
        return Path(spec.sol_run_dir)

    ep_dir = sol_work_root / spec.task_id
    if (ep_dir / "history" / "model.json").is_file():
        return ep_dir

    if not spec.video_path or not Path(spec.video_path).is_file():
        raise FileNotFoundError(
            f"sol-bridge mode needs either an existing sol_run_dir (with history/model.json) "
            f"or a real video file for '{spec.task_id}' (got video_path={spec.video_path})."
        )

    frames, times = read_clip(Path(spec.video_path), count=spec.prefix_frames)
    # Trim to at most the last 6 prefix frames matching Sol's 4-head + 2-backtest window.
    if len(frames) > 6:
        frames = frames[-6:]
        times = times[-6:]
    obs = observe_frames(frames, times - times[-1])
    ep_dir.mkdir(parents=True, exist_ok=True)
    sol_predict(obs, horizon, ep_dir, adapter, instruction=spec.intent_prompt)
    return ep_dir


def run_video_harness(
    *,
    video_tasks: list[VideoTaskSpec],
    adapter_name: str = "mock",
    adapter: ModelProviderAdapter | None = None,
    video_pipeline: VideoPipelineMode = "direct-ewr",
    playbook_mode: PlaybookRetrievalMode = "task_local",
    strategy: Literal["one-shot", "best-of-3", "iterative-repair"] = "iterative-repair",
    representation: Literal["ewr", "free-code"] = "ewr",
    world_bank_dir: Path | str = "world_bank_video",
    playbook_path: Path | str = "playbook.json",
    sol_work_dir: Path | str = "runs/sol_bridge",
    max_rounds: int = 3,
    max_cost_usd: float = 1.0,
    timeout_sec: float = 45.0,
    replay_seeds: int = 5,
    require_video_file: bool = False,
    project_root: Path | None = None,
    verbose: bool = True,
    action_conditions_by_task: dict[str, Any] | None = None,
    run_archive_dir: Path | str | None = None,
    candidate_config: dict[str, Any] | None = None,
    harness_version: HarnessVersion = "H0",
    skill_context: str = "",
) -> Any:
    """Execute the real-video-prefix + short-intent -> interactive EWR -> 7-layer validation -> RSI loop."""
    from harness.run import HarnessResult, TaskRunResult

    run_t0 = time.perf_counter()
    active_adapter = adapter or _create_video_adapter(adapter_name, video_tasks, max_cost_usd)
    playbook = PlaybookStore(playbook_path)
    world_bank = WorldBank(world_bank_dir)
    sol_root = Path(sol_work_dir)
    schema = ewr_json_schema() if representation == "ewr" else None
    effective_rounds = 1 if strategy == "one-shot" else max(1, max_rounds)

    results: list[TaskRunResult] = []
    pass_at_1_count = 0
    archive = HarnessRunArchive(run_archive_dir) if run_archive_dir is not None else None
    if archive is not None:
        archive.write_candidate_config(
            candidate_config
            or {
                "adapter": adapter_name,
                "video_pipeline": video_pipeline,
                "playbook_mode": playbook_mode,
                "strategy": strategy,
                "representation": representation,
                "max_rounds": effective_rounds,
                "max_cost_usd": max_cost_usd,
                "validator_sha256": compute_validator_hash(),
            }
        )
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_adapter_calls = 0

    for spec in video_tasks:
        lessons = playbook.retrieve(spec.template, retrieval_mode=playbook_mode)
        sol_bridged_json: str | None = None
        sol_stage_cost = 0.0
        sol_error: str | None = None

        if video_pipeline == "sol-bridge" and representation == "ewr":
            cost_before_sol = active_adapter.total_cost_usd
            try:
                ep_dir = run_sol_stage_for_task(spec, active_adapter, sol_root)
                bridged_ewr = sol_episode_to_ewr(
                    ep_dir,
                    task_id=spec.task_id,
                    intent_prompt=spec.intent_prompt,
                    video_path=spec.video_path,
                    video_sha256=spec.video_sha256,
                    prefix_frames=spec.prefix_frames,
                    cut_frame=spec.cut_frame,
                )
                sol_bridged_json = ewr_to_json(bridged_ewr)
            except Exception as exc:
                sol_error = str(exc)
                if verbose:
                    print(f"[{spec.task_id}] Sol bridge pre-stage note: {sol_error}")
            sol_stage_cost = max(0.0, active_adapter.total_cost_usd - cost_before_sol)

        base_messages, _video_meta = build_video_initial_messages(
            spec,
            playbook.format_prompt_context(lessons),
            require_video_file=require_video_file,
            sol_prior_ewr_json=sol_bridged_json,
            action_condition=(
                action_conditions_by_task.get(spec.task_id)
                if action_conditions_by_task
                else None
            ),
            harness_version=harness_version,
            skill_context=skill_context,
        )
        messages = list(base_messages)

        passed = False
        repaired = False
        rounds_used = 0
        task_cost = sol_stage_cost
        error_categories: list[str] = []
        last_failed_report: ValidationReport | None = None
        last_failed_content: str | None = None
        best_layers_passed = -1
        world_dir_str: str | None = None
        pb_entry_id: str | None = None

        for round_idx in range(1, effective_rounds + 1):
            rounds_used = round_idx
            candidate_content: str

            if round_idx == 1 and sol_bridged_json is not None:
                # Validate the deterministic Sol->EWR lifted world directly on Round 1 (0 extra LLM tokens!).
                candidate_content = sol_bridged_json
            else:
                remaining_budget = max(0.0, max_cost_usd - active_adapter.total_cost_usd)
                call_messages = list(base_messages) if strategy == "best-of-3" else messages
                role = (
                    "ewr_repair"
                    if (strategy == "iterative-repair" and round_idx > 1)
                    else "ewr_video_generator"
                )
                call_schema = None if (harness_version == "H5" and representation == "ewr") else schema
                try:
                    resp = active_adapter.generate(
                        role=role,
                        messages=call_messages,
                        json_schema=call_schema,
                        max_tokens=2048,
                        budget_cap=remaining_budget,
                        seed=round_idx - 1,
                    )
                except BudgetExceededError as exc:
                    if verbose:
                        print(f"[{spec.task_id}] Round {round_idx}/{effective_rounds} ABORTED: {exc}")
                    error_categories.append("budget")
                    break
                task_cost += resp.cost_usd
                total_adapter_calls += 1
                total_prompt_tokens += int(resp.prompt_tokens)
                total_completion_tokens += int(resp.completion_tokens)
                candidate_content = resp.content

            norm_notes: list[str] = []
            if harness_version == "H5" and representation == "ewr":
                candidate_content, norm_notes = _h5_preflight_normalize_ewr(candidate_content, spec)
                if norm_notes and verbose:
                    print(f"[{spec.task_id}] (H5 preflight) normalized {len(norm_notes)} field(s): {', '.join(norm_notes[:6])}")
            elif harness_version == "H4" and representation == "ewr":
                candidate_content, norm_notes = _h4_preflight_normalize_ewr(candidate_content, spec)
                if norm_notes and verbose:
                    print(f"[{spec.task_id}] (H4 preflight) normalized {len(norm_notes)} field(s): {', '.join(norm_notes[:6])}")

            if representation == "free-code":
                report = validate_free_code_in_sandbox(
                    candidate_content,
                    project_root=project_root,
                    timeout_sec=timeout_sec,
                    replay_seeds=replay_seeds,
                )
            else:
                report = run_validation_sandbox(
                    candidate_content,
                    project_root=project_root,
                    timeout_sec=timeout_sec,
                    replay_seeds=replay_seeds,
                )

            if archive is not None:
                diff_payload = None
                if last_failed_content is not None and round_idx > 1 and representation == "ewr":
                    diff_payload = extract_repair_rule(
                        last_failed_content,
                        candidate_content,
                        last_failed_report.error_category if (last_failed_report and last_failed_report.error_category) else "schema",
                        spec.template,
                    )
                if norm_notes:
                    diff_payload = dict(diff_payload or {})
                    diff_payload["h4_preflight_normalizations"] = norm_notes
                archive.record_round(
                    spec.task_id,
                    round_idx,
                    candidate_content=candidate_content,
                    diagnostic=report.model_dump(mode="json"),
                    diff_info=diff_payload,
                )

            if report.passed:
                passed = True
                if round_idx == 1:
                    pass_at_1_count += 1
                elif strategy == "iterative-repair":
                    repaired = True

                if representation == "free-code":
                    tdir = Path(world_bank_dir) / spec.task_id
                    tdir.mkdir(parents=True, exist_ok=True)
                    (tdir / "candidate_world.py").write_text(candidate_content, encoding="utf-8")
                    (tdir / "validation_report.json").write_text(
                        report.model_dump_json(indent=2), encoding="utf-8"
                    )
                    (tdir / "metadata.json").write_text(
                        json.dumps(
                            {
                                "task_id": spec.task_id,
                                "input_mode": "video-intent",
                                "video_pipeline": video_pipeline,
                                "representation": "free-code",
                                "strategy": strategy,
                                "rounds_used": rounds_used,
                                "metrics": report.metrics,
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    world_dir_str = str(tdir)
                else:
                    ewr = ewr_from_json(candidate_content)
                    mjcf_xml = compile_ewr_to_mjcf(ewr)
                    saved_dir = world_bank.save_world(
                        spec.task_id,
                        ewr,
                        mjcf_xml,
                        report,
                        rounds_used=rounds_used,
                        repaired=repaired,
                    )
                    world_dir_str = str(saved_dir)

                if (
                    representation == "ewr"
                    and repaired
                    and last_failed_report is not None
                    and last_failed_report.error_category
                ):
                    failed_layer = next(
                        (l for l in last_failed_report.layers if not l.passed), None
                    )
                    symptom = (
                        failed_layer.message
                        if failed_layer
                        else last_failed_report.summary_text()
                    )
                    fix_pattern = " | ".join(last_failed_report.repair_hints)
                    diff_rule: dict[str, Any] = {}
                    if last_failed_content is not None:
                        diff_rule = extract_repair_rule(
                            last_failed_content,
                            candidate_content,
                            last_failed_report.error_category,
                            spec.template,
                        )
                    pb_entry = playbook.record_experience(
                        category=last_failed_report.error_category,
                        template=spec.template,
                        symptom=symptom,
                        fix_pattern=fix_pattern,
                        diff_fields=diff_rule.get("diff_fields", []),
                        change_summary=diff_rule.get("change_summary", ""),
                        rule_text=diff_rule.get("rule_text", ""),
                    )
                    pb_entry_id = pb_entry.id

                if verbose:
                    status_tag = "REPAIRED & PASSED" if repaired else "PASSED"
                    print(
                        f"[{spec.task_id}] ({video_pipeline}) Round {round_idx}/{effective_rounds}: "
                        f"{status_tag} -> saved to {world_dir_str}"
                        + (f" | playbook={pb_entry_id}" if pb_entry_id else "")
                    )
                break

            layers_ok = sum(1 for l in report.layers if l.passed)
            if layers_ok >= best_layers_passed:
                best_layers_passed = layers_ok
                last_failed_report = report
                last_failed_content = candidate_content
            if report.error_category:
                error_categories.append(report.error_category)
            if verbose:
                print(
                    f"[{spec.task_id}] ({video_pipeline}) Round {round_idx}/{effective_rounds}: "
                    f"FAILED ({report.summary_text()})"
                )

            if strategy == "iterative-repair":
                messages.append({"role": "assistant", "content": candidate_content})
                messages.append(
                    build_video_diagnostic_message(
                        report,
                        round_idx,
                        candidate_content=candidate_content,
                        harness_version=harness_version,
                    )
                )

        results.append(
            TaskRunResult(
                task_id=spec.task_id,
                template=spec.template,
                passed=passed,
                rounds_used=rounds_used,
                repaired=repaired,
                error_categories=error_categories,
                cost_usd=task_cost,
                world_dir=world_dir_str,
                playbook_entry_id=pb_entry_id,
            )
        )

    elapsed_sec = time.perf_counter() - run_t0
    total = len(video_tasks)
    passed_count = sum(1 for r in results if r.passed)
    valid_rate = (passed_count / total) if total else 0.0
    avg_rounds = (sum(r.rounds_used for r in results) / total) if total else 0.0
    cost_per_valid = (
        (active_adapter.total_cost_usd / passed_count) if passed_count > 0 else None
    )

    summary = HarnessResult(
        adapter=adapter_name,
        input_mode="video-intent",
        video_pipeline=video_pipeline,
        prompt_mode="natural",
        playbook_mode=playbook_mode,
        strategy=strategy,
        representation=representation,
        total_tasks=total,
        passed_tasks=passed_count,
        pass_at_1=(pass_at_1_count / total) if total else 0.0,
        repair_success_rate=valid_rate,
        valid_world_rate=valid_rate,
        avg_rounds=avg_rounds,
        total_elapsed_sec=elapsed_sec,
        total_cost_usd=active_adapter.total_cost_usd,
        cost_per_valid_world=cost_per_valid,
        validator_sha256=compute_validator_hash(),
        results=results,
    )

    if archive is not None:
        usage = (
            active_adapter.usage_summary()
            if hasattr(active_adapter, "usage_summary")
            else {
                "calls": total_adapter_calls,
                "prompt_tokens": total_prompt_tokens,
                "completion_tokens": total_completion_tokens,
                "total_tokens": total_prompt_tokens + total_completion_tokens,
                "total_cost_usd": active_adapter.total_cost_usd,
            }
        )
        archive.write_budget_usage(usage)
        archive.write_final_scores(summary.model_dump(mode="json"))
        templates_seen = sorted({spec.template for spec in video_tasks})
        cost_map: dict[str, dict[str, Any]] = {}
        for tmpl in templates_seen:
            t_res = [r for r in results if r.template == tmpl]
            cost_map[tmpl] = {
                "mean_rounds": round(sum(r.rounds_used for r in t_res) / max(1, len(t_res)), 2),
                "mean_calls_per_task": round(total_adapter_calls / max(1, total), 2),
                "mean_tokens_per_task": round((total_prompt_tokens + total_completion_tokens) / max(1, total), 1),
                "mean_cost_usd_per_task": round(sum(r.cost_usd for r in t_res) / max(1, len(t_res)), 6),
            }
        archive.export_skills(playbook, templates=templates_seen, step_costs_by_template=cost_map)

    if verbose:
        cpvw = f"${cost_per_valid:.6f}" if cost_per_valid is not None else "N/A"
        print(
            f"\n=== Video-Intent Harness Summary ===\n"
            f"Adapter: {summary.adapter} (pipeline={video_pipeline} | playbook={summary.playbook_mode} | "
            f"strategy={summary.strategy} | repr={summary.representation})\n"
            f"Passed: {summary.passed_tasks}/{summary.total_tasks} (Valid Rate: {summary.valid_world_rate:.1%}) | "
            f"Pass@1: {summary.pass_at_1:.1%} | Avg Rounds: {summary.avg_rounds:.2f} | "
            f"Elapsed: {summary.total_elapsed_sec:.2f}s | Total Cost: ${summary.total_cost_usd:.6f} | Cost/Valid: {cpvw}"
        )

    return summary
