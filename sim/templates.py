"""Reference EWR templates and builders for Push, PickPlace, Drawer, and Composite tasks."""

from __future__ import annotations

from typing import Any

from benchmarks.loader import StageSpec, TaskSpec
from ewr.schema import (
    AgentEntity,
    ArticulatedFixture,
    DynamicsConfig,
    EWR,
    EntitiesConfig,
    ObservationConfig,
    RandomizationConfig,
    RigidObject,
    SpatialRelation,
    TableEntity,
    TaskConfig,
    TaskStage,
)


def _object_half_z(shape: str, size: list[float]) -> float:
    if shape == "box":
        return float(size[2])
    if shape == "sphere":
        return float(size[0])
    if shape == "capsule":
        return float(size[0]) + float(size[1])
    return float(size[1])


def _to_task_stages(stages: list[StageSpec] | None) -> list[TaskStage]:
    if not stages:
        return []
    return [
        TaskStage(
            stage_id=s.stage_id,
            action_type=s.action_type,
            target_entity=s.target_entity,
            goal_pos=s.goal_pos,
            goal_joint_pos=s.goal_joint_pos,
            goal_direction=s.goal_direction,
            goal_tolerance=s.goal_tolerance,
            description=s.description,
        )
        for s in stages
    ]


def _build_extra_objects(extra_objects: list[dict[str, Any]] | None) -> list[RigidObject]:
    if not extra_objects:
        return []
    result: list[RigidObject] = []
    for item in extra_objects:
        result.append(
            RigidObject(
                name=str(item["name"]),
                shape=item.get("shape", "box"),
                size=[float(x) for x in item["size"]],
                mass=float(item.get("mass", 0.22)),
                friction=tuple(float(x) for x in item.get("friction", (0.5, 0.005, 0.0001))),
                init_pos=tuple(float(x) for x in item["init_pos"]),
                init_quat=tuple(float(x) for x in item.get("init_quat", (1.0, 0.0, 0.0, 0.0))),
                movable=bool(item.get("movable", True)),
                rgba=tuple(float(x) for x in item.get("rgba", (0.45, 0.55, 0.75, 1.0))),
            )
        )
    return result


def build_push_ewr(
    *,
    task_id: str = "push_01",
    description: str = "Push the wooden block along the tabletop to the target zone.",
    target_entity: str = "block_a",
    init_pos: tuple[float, float, float] = (0.0, 0.0, 0.025),
    goal_pos: tuple[float, float, float] = (0.14, 0.0, 0.025),
    goal_tolerance: float = 0.035,
    max_steps: int = 120,
    workspace_min: tuple[float, float, float] = (-0.30, -0.30, 0.012),
    workspace_max: tuple[float, float, float] = (0.30, 0.30, 0.30),
    object_size: list[float] | None = None,
    object_shape: str = "box",
    mass: float = 0.22,
    friction: tuple[float, float, float] = (0.35, 0.004, 0.0001),
    extra_objects: list[RigidObject] | None = None,
    stages: list[TaskStage] | None = None,
) -> EWR:
    size = object_size or [0.025, 0.025, 0.025]
    obs_fields = ["ee_pos", "ee_vel", "target_pos", "target_vel", "goal_delta"]
    if stages:
        obs_fields.append("task_phase")
    objs = [
        RigidObject(
            name=target_entity,
            shape=object_shape,  # type: ignore[arg-type]
            size=size,
            mass=mass,
            friction=friction,
            init_pos=init_pos,
            rgba=(0.22, 0.56, 0.88, 1.0),
        )
    ]
    if extra_objects:
        existing = {o.name for o in objs}
        for eo in extra_objects:
            if eo.name not in existing:
                objs.append(eo)
                existing.add(eo.name)

    return EWR(
        entities=EntitiesConfig(
            table=TableEntity(name="table", size=(0.45, 0.45, 0.04), top_z=0.0),
            agent=AgentEntity(
                name="agent",
                kind="cartesian_pusher",
                init_pos=(max(workspace_min[0] + 0.04, init_pos[0] - 0.09), init_pos[1], 0.022),
                workspace_min=workspace_min,
                workspace_max=workspace_max,
                max_step_delta=0.022,
            ),
            objects=objs,
            fixtures=[],
        ),
        relations=[
            SpatialRelation(subject=target_entity, predicate="on", object="table", min_clearance=0.0),
            SpatialRelation(subject="agent", predicate="in_front_of", object=target_entity, min_clearance=0.03),
        ],
        dynamics=DynamicsConfig(timestep=0.002, frame_skip=10, integrator="implicitfast"),
        task=TaskConfig(
            task_id=task_id,
            template="push",
            description=description,
            target_entity=target_entity,
            goal_pos=goal_pos,
            goal_tolerance=goal_tolerance,
            max_steps=max_steps,
            reward_type="dense",
            success_bonus=10.0,
            stages=stages or [],
        ),
        observation=ObservationConfig(
            fields=obs_fields,
            include_images=False,
        ),
        randomization=RandomizationConfig(
            object_pos_noise_xy=0.004,
            goal_pos_noise_xy=0.0,
            mass_scale_range=(0.9, 1.1),
            friction_scale_range=(0.9, 1.1),
        ),
    )


def build_pick_place_ewr(
    *,
    task_id: str = "pick_place_01",
    description: str = "Grasp cube_a, lift it above the table, and place it on the target zone.",
    target_entity: str = "cube_a",
    init_pos: tuple[float, float, float] = (-0.08, 0.0, 0.022),
    goal_pos: tuple[float, float, float] = (0.10, 0.05, 0.022),
    goal_tolerance: float = 0.035,
    max_steps: int = 160,
    workspace_min: tuple[float, float, float] = (-0.30, -0.30, 0.012),
    workspace_max: tuple[float, float, float] = (0.30, 0.30, 0.30),
    object_size: list[float] | None = None,
    object_shape: str = "box",
    mass: float = 0.18,
    friction: tuple[float, float, float] = (1.2, 0.01, 0.001),
    extra_objects: list[RigidObject] | None = None,
    stages: list[TaskStage] | None = None,
) -> EWR:
    size = object_size or [0.022, 0.022, 0.022]
    obs_fields = ["ee_pos", "ee_vel", "gripper_width", "target_pos", "goal_delta"]
    if stages:
        obs_fields.append("task_phase")
    objs = [
        RigidObject(
            name=target_entity,
            shape=object_shape,  # type: ignore[arg-type]
            size=size,
            mass=mass,
            friction=friction,
            init_pos=init_pos,
            rgba=(0.88, 0.46, 0.18, 1.0),
        )
    ]
    if extra_objects:
        existing = {o.name for o in objs}
        for eo in extra_objects:
            if eo.name not in existing:
                objs.append(eo)
                existing.add(eo.name)

    return EWR(
        entities=EntitiesConfig(
            table=TableEntity(name="table", size=(0.45, 0.45, 0.04), top_z=0.0),
            agent=AgentEntity(
                name="agent",
                kind="cartesian_gripper",
                init_pos=(init_pos[0], init_pos[1], 0.12),
                init_gripper=0.045,
                workspace_min=workspace_min,
                workspace_max=workspace_max,
                max_step_delta=0.022,
            ),
            objects=objs,
            fixtures=[],
        ),
        relations=[
            SpatialRelation(subject=target_entity, predicate="on", object="table", min_clearance=0.0),
        ],
        dynamics=DynamicsConfig(timestep=0.002, frame_skip=10, integrator="implicitfast"),
        task=TaskConfig(
            task_id=task_id,
            template="pick_place",
            description=description,
            target_entity=target_entity,
            goal_pos=goal_pos,
            goal_tolerance=goal_tolerance,
            max_steps=max_steps,
            reward_type="dense",
            success_bonus=10.0,
            stages=stages or [],
        ),
        observation=ObservationConfig(
            fields=obs_fields,
            include_images=False,
        ),
        randomization=RandomizationConfig(
            object_pos_noise_xy=0.004,
            goal_pos_noise_xy=0.0,
            mass_scale_range=(0.9, 1.1),
            friction_scale_range=(0.9, 1.1),
        ),
    )


def build_drawer_ewr(
    *,
    task_id: str = "drawer_01",
    description: str = "Grasp the handle of main_drawer and pull it open along -Y.",
    target_entity: str = "main_drawer",
    goal_joint_pos: float = 0.14,
    goal_tolerance: float = 0.025,
    max_steps: int = 160,
    workspace_min: tuple[float, float, float] = (-0.30, -0.30, 0.012),
    workspace_max: tuple[float, float, float] = (0.30, 0.30, 0.30),
    base_pos: tuple[float, float, float] = (0.0, 0.18, 0.055),
    box_size: tuple[float, float, float] = (0.11, 0.10, 0.045),
    slide_axis: tuple[float, float, float] = (0.0, -1.0, 0.0),
    slide_range: tuple[float, float] = (0.0, 0.20),
    damping: float = 2.0,
    mass: float = 0.6,
    stages: list[TaskStage] | None = None,
) -> EWR:
    obs_fields = ["ee_pos", "ee_vel", "gripper_width", "target_pos", "joint_pos", "goal_delta"]
    if stages:
        obs_fields.append("task_phase")

    init_x = max(workspace_min[0] + 0.04, min(workspace_max[0] - 0.04, base_pos[0]))
    init_y = max(workspace_min[1] + 0.05, min(workspace_max[1] - 0.05, base_pos[1] - 0.22))
    init_z = max(workspace_min[2] + 0.01, min(workspace_max[2] - 0.04, base_pos[2]))

    return EWR(
        entities=EntitiesConfig(
            table=TableEntity(name="table", size=(0.45, 0.45, 0.04), top_z=0.0),
            agent=AgentEntity(
                name="agent",
                kind="cartesian_gripper",
                init_pos=(init_x, init_y, init_z),
                init_gripper=0.045,
                workspace_min=workspace_min,
                workspace_max=workspace_max,
                max_step_delta=0.022,
            ),
            objects=[],
            fixtures=[
                ArticulatedFixture(
                    name=target_entity,
                    kind="drawer",
                    base_pos=base_pos,
                    box_size=box_size,
                    wall_thickness=0.01,
                    slide_axis=slide_axis,
                    slide_range=slide_range,
                    init_qpos=0.0,
                    damping=damping,
                    mass=mass,
                )
            ],
        ),
        relations=[
            SpatialRelation(subject=target_entity, predicate="on", object="table", min_clearance=0.0),
        ],
        dynamics=DynamicsConfig(timestep=0.002, frame_skip=10, integrator="implicitfast"),
        task=TaskConfig(
            task_id=task_id,
            template="drawer",
            description=description,
            target_entity=target_entity,
            goal_joint_pos=goal_joint_pos,
            goal_tolerance=goal_tolerance,
            max_steps=max_steps,
            reward_type="dense",
            success_bonus=10.0,
            stages=stages or [],
        ),
        observation=ObservationConfig(
            fields=obs_fields,
            include_images=False,
        ),
        randomization=RandomizationConfig(
            object_pos_noise_xy=0.0,
            goal_pos_noise_xy=0.0,
            mass_scale_range=(0.95, 1.05),
            friction_scale_range=(0.95, 1.05),
        ),
    )


def build_composite_ewr(spec: TaskSpec) -> EWR:
    """Build an EWR instance for a multi-stage composite task."""
    fix_spec = spec.fixture_spec or {}
    fixtures: list[ArticulatedFixture] = []
    fixture_names: set[str] = set()
    if fix_spec:
        fix_name = str(fix_spec.get("name", spec.target_entity))
        fixture_names.add(fix_name)
        fixtures.append(
            ArticulatedFixture(
                name=fix_name,
                kind="drawer",
                base_pos=tuple(float(x) for x in fix_spec.get("base_pos", (0.0, 0.18, 0.055))),
                box_size=tuple(float(x) for x in fix_spec.get("box_size", (0.11, 0.10, 0.045))),
                wall_thickness=0.01,
                slide_axis=tuple(float(x) for x in fix_spec.get("slide_axis", (0.0, -1.0, 0.0))),
                slide_range=tuple(float(x) for x in fix_spec.get("slide_range", (0.0, 0.20))),
                init_qpos=0.0,
                damping=float(fix_spec.get("damping", 2.0)),
                mass=float(fix_spec.get("mass", 0.6)),
            )
        )

    objects: list[RigidObject] = []
    object_names: set[str] = set()
    for eo in _build_extra_objects(spec.extra_objects):
        if eo.name not in object_names:
            objects.append(eo)
            object_names.add(eo.name)

    if spec.target_entity not in fixture_names and spec.target_entity not in object_names:
        size = spec.object_size or [0.022, 0.022, 0.022]
        half_z = _object_half_z(spec.object_shape, size)
        init_pos = spec.init_pos or (-0.12, -0.08, half_z)
        overrides = spec.physics_overrides or {}
        mass = float(overrides.get("mass", 0.20))
        friction = tuple(float(x) for x in overrides.get("friction", (1.2, 0.01, 0.001)))
        objects.append(
            RigidObject(
                name=spec.target_entity,
                shape=spec.object_shape,
                size=size,
                mass=mass,
                friction=friction,  # type: ignore[arg-type]
                init_pos=init_pos,
                rgba=(0.88, 0.46, 0.18, 1.0),
            )
        )
        object_names.add(spec.target_entity)

    stages = _to_task_stages(spec.stages)
    relations = [
        SpatialRelation(subject=o.name, predicate="on", object="table", min_clearance=0.0)
        for o in objects
    ] + [
        SpatialRelation(subject=f.name, predicate="on", object="table", min_clearance=0.0)
        for f in fixtures
    ]

    return EWR(
        entities=EntitiesConfig(
            table=TableEntity(name="table", size=(0.45, 0.45, 0.04), top_z=0.0),
            agent=AgentEntity(
                name="agent",
                kind="cartesian_gripper",
                init_pos=(-0.14, -0.08, 0.12),
                init_gripper=0.045,
                workspace_min=spec.workspace_min,
                workspace_max=spec.workspace_max,
                max_step_delta=0.022,
            ),
            objects=objects,
            fixtures=fixtures,
        ),
        relations=relations,
        dynamics=DynamicsConfig(timestep=0.002, frame_skip=10, integrator="implicitfast"),
        task=TaskConfig(
            task_id=spec.task_id,
            template="composite",
            description=spec.description,
            target_entity=spec.target_entity,
            goal_pos=spec.goal_pos,
            goal_joint_pos=spec.goal_joint_pos,
            goal_tolerance=spec.goal_tolerance,
            max_steps=spec.max_steps,
            reward_type="dense",
            success_bonus=10.0,
            stages=stages,
        ),
        observation=ObservationConfig(
            fields=[
                "ee_pos",
                "ee_vel",
                "gripper_width",
                "target_pos",
                "target_vel",
                "goal_delta",
                "joint_pos",
                "task_phase",
            ],
            include_images=False,
        ),
        randomization=RandomizationConfig(
            object_pos_noise_xy=0.0,
            goal_pos_noise_xy=0.0,
            mass_scale_range=(0.95, 1.05),
            friction_scale_range=(0.95, 1.05),
        ),
    )


def build_ewr_from_task_spec(spec: TaskSpec, *, repaired: bool = False) -> EWR:
    """Build an EWR instance from a TaskSpec.

    For deliberate fault-injection tasks:
    - `repaired=False`: preserves faulty geometry/trivial-goal parameters (Round 1).
    - `repaired=True`: applies the corresponding repair (Round 2).
    """
    if spec.template == "composite":
        return build_composite_ewr(spec)

    overrides = spec.physics_overrides or {}
    extra_objs = _build_extra_objects(spec.extra_objects)
    stages = _to_task_stages(spec.stages)

    if spec.template == "push":
        size = spec.object_size or [0.025, 0.025, 0.025]
        half_z = _object_half_z(spec.object_shape, size)
        init_pos = spec.init_pos or (0.0, 0.0, half_z)
        goal_pos = spec.goal_pos or (0.14, 0.0, half_z)

        if repaired and spec.category == "fix_clipping":
            init_pos = (init_pos[0], init_pos[1], half_z)
        if repaired and spec.category == "fix_unreachable":
            clamped_x = max(
                spec.workspace_min[0] + 0.08, min(spec.workspace_max[0] - 0.14, goal_pos[0])
            )
            clamped_y = max(
                spec.workspace_min[1] + 0.08, min(spec.workspace_max[1] - 0.08, goal_pos[1])
            )
            goal_pos = (clamped_x, clamped_y, half_z)
        if repaired and spec.category == "fix_trivial_goal":
            goal_pos = (0.14, 0.0, half_z)

        mass = float(overrides.get("repaired_mass", overrides.get("mass", 0.22)))
        friction = tuple(
            float(x)
            for x in overrides.get(
                "repaired_friction", overrides.get("friction", (0.35, 0.004, 0.0001))
            )
        )

        return build_push_ewr(
            task_id=spec.task_id,
            description=spec.description,
            target_entity=spec.target_entity,
            init_pos=init_pos,
            goal_pos=goal_pos,
            goal_tolerance=spec.goal_tolerance,
            max_steps=spec.max_steps,
            workspace_min=spec.workspace_min,
            workspace_max=spec.workspace_max,
            object_size=size,
            object_shape=spec.object_shape,
            mass=mass,
            friction=friction,  # type: ignore[arg-type]
            extra_objects=extra_objs,
            stages=stages,
        )

    if spec.template == "pick_place":
        size = spec.object_size or [0.022, 0.022, 0.022]
        half_z = _object_half_z(spec.object_shape, size)
        mass = float(overrides.get("repaired_mass", overrides.get("mass", 0.18)))
        friction = tuple(
            float(x)
            for x in overrides.get(
                "repaired_friction", overrides.get("friction", (1.2, 0.01, 0.001))
            )
        )
        return build_pick_place_ewr(
            task_id=spec.task_id,
            description=spec.description,
            target_entity=spec.target_entity,
            init_pos=spec.init_pos or (-0.08, 0.0, half_z),
            goal_pos=spec.goal_pos or (0.10, 0.05, half_z),
            goal_tolerance=spec.goal_tolerance,
            max_steps=spec.max_steps,
            workspace_min=spec.workspace_min,
            workspace_max=spec.workspace_max,
            object_size=size,
            object_shape=spec.object_shape,
            mass=mass,
            friction=friction,  # type: ignore[arg-type]
            extra_objects=extra_objs,
            stages=stages,
        )

    fix = spec.fixture_spec or {}
    base_pos = fix.get("base_pos", (0.0, 0.18, 0.055))
    if repaired and spec.category == "fix_handle_out" and "repaired_base_pos" in fix:
        base_pos = fix["repaired_base_pos"]

    return build_drawer_ewr(
        task_id=spec.task_id,
        description=spec.description,
        target_entity=spec.target_entity,
        goal_joint_pos=spec.goal_joint_pos if spec.goal_joint_pos is not None else 0.14,
        goal_tolerance=spec.goal_tolerance,
        max_steps=spec.max_steps,
        workspace_min=spec.workspace_min,
        workspace_max=spec.workspace_max,
        base_pos=tuple(float(x) for x in base_pos),
        box_size=tuple(float(x) for x in fix.get("box_size", (0.11, 0.10, 0.045))),
        slide_axis=tuple(float(x) for x in fix.get("slide_axis", (0.0, -1.0, 0.0))),
        slide_range=tuple(float(x) for x in fix.get("slide_range", (0.0, 0.20))),
        damping=float(fix.get("damping", 2.0)),
        mass=float(fix.get("mass", 0.6)),
        stages=stages,
    )
