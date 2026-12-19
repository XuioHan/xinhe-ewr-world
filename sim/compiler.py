"""Compile a validated EWR contract into a deterministic MuJoCo MJCF XML model."""

from __future__ import annotations

import xml.etree.ElementTree as ET

from ewr.schema import EWR, ArticulatedFixture, RigidObject


def _fmt(vals: tuple[float, ...] | list[float]) -> str:
    return " ".join(f"{float(x):.6g}" for x in vals)


def _add_rigid_object(worldbody: ET.Element, obj: RigidObject) -> None:
    body = ET.SubElement(
        worldbody,
        "body",
        name=f"obj_{obj.name}",
        pos=_fmt(obj.init_pos),
        quat=_fmt(obj.init_quat),
    )
    if obj.movable:
        ET.SubElement(body, "freejoint", name=f"joint_{obj.name}")

    condim = "6" if (obj.shape in {"sphere", "capsule", "cylinder"} and obj.friction[2] > 0.001) else "4"
    geom_attrs: dict[str, str] = {
        "name": f"geom_{obj.name}",
        "type": obj.shape,
        "size": _fmt(obj.size),
        "mass": f"{obj.mass:.6g}",
        "friction": _fmt(obj.friction),
        "condim": condim,
        "solref": "0.004 1",
        "solimp": "0.95 0.99 0.001",
        "rgba": _fmt(obj.rgba),
    }
    ET.SubElement(body, "geom", **geom_attrs)
    ET.SubElement(body, "site", name=f"site_{obj.name}", pos="0 0 0", size="0.004")


def _add_drawer_fixture(worldbody: ET.Element, fix: ArticulatedFixture) -> None:
    bx, by, bz = fix.box_size
    wt = fix.wall_thickness
    clr = 0.004  # 4 mm clearance between sliding tray and cabinet walls

    cab = ET.SubElement(
        worldbody,
        "body",
        name=f"fixture_{fix.name}_cabinet",
        pos=_fmt(fix.base_pos),
    )
    wall_rgba = "0.52 0.36 0.22 1"
    # Bottom, top, left, right, and back (+Y) walls; front (-Y) is open.
    walls = [
        ("bottom", (0.0, 0.0, -bz - wt * 0.5), (bx + wt, by + wt, wt * 0.5)),
        ("top", (0.0, 0.0, bz + wt * 0.5), (bx + wt, by + wt, wt * 0.5)),
        ("left", (-bx - wt * 0.5, 0.0, 0.0), (wt * 0.5, by + wt, bz + wt)),
        ("right", (bx + wt * 0.5, 0.0, 0.0), (wt * 0.5, by + wt, bz + wt)),
        ("back", (0.0, by + wt * 0.5, 0.0), (bx, wt * 0.5, bz + wt)),
    ]
    for wname, wpos, wsize in walls:
        ET.SubElement(
            cab,
            "geom",
            name=f"{fix.name}_cab_{wname}",
            type="box",
            pos=_fmt(wpos),
            size=_fmt(wsize),
            friction=_fmt(fix.friction),
            rgba=wall_rgba,
        )

    tray = ET.SubElement(
        cab,
        "body",
        name=f"fixture_{fix.name}_tray",
        pos="0 0 0",
    )
    ET.SubElement(
        tray,
        "joint",
        name=f"joint_{fix.name}",
        type="slide",
        axis=_fmt(fix.slide_axis),
        range=f"{fix.slide_range[0]:.6g} {fix.slide_range[1]:.6g}",
        damping=f"{fix.damping:.6g}",
        armature="0.05",
    )

    tx = max(0.02, bx - clr)
    ty = max(0.02, by - clr)
    tz = max(0.015, bz - clr)
    tray_rgba = _fmt(fix.rgba)

    ET.SubElement(
        tray,
        "geom",
        name=f"{fix.name}_tray_bottom",
        type="box",
        pos=_fmt((0.0, 0.0, -tz + wt * 0.5)),
        size=_fmt((tx, ty, wt * 0.5)),
        mass=f"{fix.mass * 0.45:.6g}",
        friction=_fmt(fix.friction),
        rgba=tray_rgba,
    )
    ET.SubElement(
        tray,
        "geom",
        name=f"{fix.name}_tray_front",
        type="box",
        pos=_fmt((0.0, -ty + wt * 0.5, 0.0)),
        size=_fmt((tx, wt * 0.5, tz)),
        mass=f"{fix.mass * 0.35:.6g}",
        friction=_fmt(fix.friction),
        rgba=tray_rgba,
    )
    # T-shaped handle protruding on -Y so the X-axis gripper can hook behind the knob.
    stem_y = -ty - 0.016
    knob_y = -ty - 0.042
    ET.SubElement(
        tray,
        "geom",
        name=f"{fix.name}_handle_stem",
        type="box",
        pos=_fmt((0.0, stem_y, 0.0)),
        size="0.008 0.016 0.012",
        mass=f"{fix.mass * 0.10:.6g}",
        friction="1.5 0.01 0.001",
        condim="4",
        rgba="0.85 0.72 0.25 1",
    )
    ET.SubElement(
        tray,
        "geom",
        name=f"{fix.name}_handle_knob",
        type="box",
        pos=_fmt((0.0, knob_y, 0.0)),
        size="0.018 0.010 0.020",
        mass=f"{fix.mass * 0.10:.6g}",
        friction="1.5 0.01 0.001",
        condim="4",
        rgba="0.90 0.76 0.28 1",
    )
    ET.SubElement(
        tray,
        "site",
        name=f"site_{fix.name}_handle",
        pos=_fmt((0.0, stem_y, 0.0)),
        size="0.005",
        rgba="1 0 0 1",
    )


def _add_agent(worldbody: ET.Element, actuator: ET.Element, ewr: EWR) -> None:
    agent = ewr.entities.agent
    wmin = agent.workspace_min
    wmax = agent.workspace_max

    ee_body = ET.SubElement(worldbody, "body", name="ee_base", pos="0 0 0")
    for idx, axis_name in enumerate(("x", "y", "z")):
        axis_vec = ["0", "0", "0"]
        axis_vec[idx] = "1"
        ET.SubElement(
            ee_body,
            "joint",
            name=f"ee_{axis_name}",
            type="slide",
            axis=" ".join(axis_vec),
            range=f"{wmin[idx]:.6g} {wmax[idx]:.6g}",
            damping="4.0",
            armature="0.05",
        )
        ET.SubElement(
            actuator,
            "position",
            name=f"act_ee_{axis_name}",
            joint=f"ee_{axis_name}",
            kp="300",
            kv="35",
            forcerange="-120 120",
            ctrlrange=f"{wmin[idx]:.6g} {wmax[idx]:.6g}",
        )

    ET.SubElement(
        ee_body,
        "site",
        name="ee_site",
        pos="0 0 0",
        size="0.005",
        rgba="0.1 0.9 0.2 1",
    )

    if agent.kind == "cartesian_pusher":
        ET.SubElement(
            ee_body,
            "geom",
            name="pusher_tip",
            type="sphere",
            pos="0 0 0",
            size="0.015",
            mass="0.3",
            friction="0.4 0.005 0.0001",
            condim="4",
            rgba="0.90 0.28 0.20 1",
        )
        ET.SubElement(
            ee_body,
            "geom",
            name="pusher_stem",
            type="cylinder",
            pos="0 0 0.045",
            size="0.007 0.035",
            mass="0.1",
            contype="0",
            conaffinity="0",
            rgba="0.30 0.32 0.36 1",
        )
    else:
        # Cartesian parallel-jaw gripper opening along +/-X.
        ET.SubElement(
            ee_body,
            "geom",
            name="gripper_palm",
            type="box",
            pos="0 0 0.032",
            size="0.048 0.014 0.008",
            mass="0.3",
            contype="0",
            conaffinity="0",
            rgba="0.28 0.30 0.34 1",
        )
        for side, sign in (("l", -1), ("r", 1)):
            fbody = ET.SubElement(ee_body, "body", name=f"finger_{side}", pos="0 0 0")
            ET.SubElement(
                fbody,
                "joint",
                name=f"finger_{side}_joint",
                type="slide",
                axis=f"{sign} 0 0",
                range="0.002 0.05",
                damping="2.0",
                armature="0.02",
            )
            ET.SubElement(
                fbody,
                "geom",
                name=f"finger_{side}_pad",
                type="box",
                pos=f"{sign * 0.008:.6g} 0 0",
                size="0.008 0.014 0.018",
                mass="0.1",
                friction="1.8 0.02 0.002",
                condim="4",
                solref="0.004 1",
                solimp="0.95 0.99 0.001",
                rgba="0.18 0.20 0.24 1",
            )
            ET.SubElement(
                actuator,
                "position",
                name=f"act_finger_{side}",
                joint=f"finger_{side}_joint",
                kp="250",
                kv="25",
                forcerange="-60 60",
                ctrlrange="0.002 0.05",
            )


def compile_ewr_to_mjcf(ewr: EWR) -> str:
    """Compile an EWR instance into deterministic MuJoCo MJCF XML."""
    root = ET.Element("mujoco", model=ewr.task.task_id)
    ET.SubElement(root, "compiler", angle="radian", coordinate="local")
    ET.SubElement(
        root,
        "option",
        timestep=f"{ewr.dynamics.timestep:.6g}",
        gravity=_fmt(ewr.dynamics.gravity),
        integrator=ewr.dynamics.integrator,
        cone="elliptic",
        impratio="10",
        iterations=str(ewr.dynamics.solver_iterations),
        noslip_iterations="3",
    )

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="480")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        name="grid_tex",
        type="2d",
        builtin="checker",
        rgb1="0.82 0.80 0.76",
        rgb2="0.74 0.72 0.68",
        width="256",
        height="256",
    )
    ET.SubElement(
        asset,
        "material",
        name="table_mat",
        texture="grid_tex",
        texrepeat="6 6",
        reflectance="0.05",
    )

    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        pos="0.2 -0.4 1.2",
        dir="-0.15 0.3 -1.0",
        diffuse="0.85 0.85 0.85",
    )

    table = ewr.entities.table
    table_center_z = table.top_z - table.size[2]
    ET.SubElement(
        worldbody,
        "geom",
        name=table.name,
        type="box",
        pos=_fmt((0.0, 0.0, table_center_z)),
        size=_fmt(table.size),
        friction=_fmt(table.friction),
        condim="4",
        material="table_mat",
        rgba=_fmt(table.rgba),
    )

    if ewr.task.stages:
        for stage in ewr.task.stages:
            if stage.goal_pos is not None:
                marker_z = max(table.top_z + 0.001, float(stage.goal_pos[2]) - 0.016)
                ET.SubElement(
                    worldbody,
                    "site",
                    name=f"goal_site_{stage.stage_id}",
                    type="cylinder",
                    pos=_fmt((stage.goal_pos[0], stage.goal_pos[1], marker_z)),
                    size=f"{stage.goal_tolerance:.6g} 0.001",
                    rgba="0.15 0.85 0.30 0.45",
                )
    elif ewr.task.goal_pos is not None:
        ET.SubElement(
            worldbody,
            "site",
            name="goal_site",
            type="cylinder",
            pos=_fmt((ewr.task.goal_pos[0], ewr.task.goal_pos[1], table.top_z + 0.001)),
            size=f"{ewr.task.goal_tolerance:.6g} 0.001",
            rgba="0.15 0.85 0.30 0.45",
        )

    for obj in ewr.entities.objects:
        _add_rigid_object(worldbody, obj)

    for fix in ewr.entities.fixtures:
        _add_drawer_fixture(worldbody, fix)

    actuator = ET.SubElement(root, "actuator")
    _add_agent(worldbody, actuator, ewr)

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode")
