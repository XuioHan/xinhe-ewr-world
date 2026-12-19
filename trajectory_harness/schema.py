"""Trajectory EWR for rigid proxies. Independent of the v0 policy-task contract."""
from typing import Annotated, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

Coord = Annotated[float, Field(ge=-100, le=100)]
Unit = Annotated[float, Field(ge=0, le=1)]
Length = Annotated[float, Field(ge=0.0001, le=20)]
Angle = Annotated[float, Field(ge=-36000, le=36000)]
Vec3 = tuple[Coord, Coord, Coord]
RGB = tuple[Unit, Unit, Unit]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Pose(Contract):
    t: float = Field(ge=0, le=60)
    xyz: Vec3
    rpy: tuple[Angle, Angle, Angle] = (0, 0, 0)


class Body(Contract):
    name: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_]{0,39}$")
    shape: Literal["sphere", "box", "cylinder", "capsule"]
    size: list[Length] = Field(min_length=1, max_length=3)
    color: RGB
    poses: list[Pose] = Field(min_length=1, max_length=120)

    @model_validator(mode="after")
    def check_track(self):
        count = {"sphere": 1, "box": 3, "capsule": 2, "cylinder": 2}[self.shape]
        if len(self.size) != count:
            raise ValueError(f"{self.name}: {self.shape} needs {count} size values")
        if self.poses[0].t != 0:
            raise ValueError(f"{self.name}: first pose must be at t=0")
        for a, b in zip(self.poses, self.poses[1:]):
            dt = b.t - a.t
            if dt <= 0 or np.linalg.norm(np.subtract(a.xyz, b.xyz)) > 50 * dt:
                raise ValueError(f"{self.name}: times must increase and speed must be <=50 m/s")
        return self


class Camera(Contract):
    target: Vec3
    distance: float = Field(ge=0.05, le=100)
    azimuth: float = Field(ge=-360, le=360)
    elevation: float = Field(ge=-90, le=0)
    fovy: float = Field(default=45, ge=10, le=120)


class Trajectory(Contract):
    camera: Camera
    floor_color: RGB
    bodies: list[Body] = Field(min_length=1, max_length=24)

    def check_horizon(self, horizon: float):
        names = [b.name for b in self.bodies]
        if len(set(names)) != len(names):
            raise ValueError("Body names must be unique")
        for body in self.bodies:
            if len(body.poses) > 1 and abs(body.poses[-1].t - horizon) > 1e-8:
                raise ValueError(f"{body.name}: last timestamp must equal {horizon}")


def fixture(horizon: float) -> Trajectory:
    """Fixed offline test, never used as a fallback for a failed model call."""
    return Trajectory(
        camera=Camera(target=(0, 0, 0.18), distance=1.35, azimuth=90, elevation=-20),
        floor_color=(0.34, 0.44, 0.48),
        bodies=[Body(name="ball", shape="sphere", size=[0.075], color=(0.92, 0.25, 0.1),
                     poses=[Pose(t=horizon*i/20, xyz=(-0.45+0.9*i/20, 0, 0.075))
                            for i in range(21)])],
    )
