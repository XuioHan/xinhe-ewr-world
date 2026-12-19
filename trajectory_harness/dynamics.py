"""Sol's typed motion program. History and forecast use explicitly separate clocks."""
import numpy as np
from pydantic import Field, model_validator


from .schema import Contract, Trajectory, Pose
from .pushing import push
from .replay import prepare, vertical_extent


class Segment(Contract):
    end_s: float = Field(gt=0, le=6,description="Seconds since the specified program origin")
    target_px_s: tuple[float,float] = Field(description="Velocity at deadline, linearly ramped from preceding velocity")


class Rule(Contract):
    gain: float = Field(default=1,ge=0,le=2)
    damping_per_s: float = Field(default=0,ge=0,le=15)
    turn_deg_s: float = Field(default=0,ge=-720,le=720)
    turn_delay_s: float = Field(default=0,ge=0,le=1)
    segments: list[Segment] = Field(default_factory=list,max_length=5)

    @model_validator(mode="after")
    def bounded_segments(self):
        if self.segments and (self.gain!=1 or self.damping_per_s or self.turn_deg_s or self.turn_delay_s):
            raise ValueError("Use segments alone, without gain, damping or rotation.")
        prev=0.
        for item in self.segments:
            if item.end_s-prev < .02-1e-8:
                raise ValueError("Deadlines must increase by at least 0.02 seconds.")
            prev=item.end_s
        return self


class State(Contract):
    palm_px: tuple[float, float]
    velocity_px_s: tuple[float, float]
    cue: str = Field(min_length=1, max_length=320)


class Model(Contract):
    scene: Trajectory
    rigid_group: list[str] = Field(min_length=1, max_length=12)
    supported: list[str] = Field(max_length=24)
    movable: list[str] | None = Field(default=None,max_length=24,
        description="Pushable tabletop items only, a subset of supported. Never include furniture.")
    state: State
    rule: Rule

    @model_validator(mode="after")
    def validate_initial(self):
        names = [body.name for body in self.scene.bodies]
        if len(names) != len(set(names)) or "floor" in names:
            raise ValueError("Use unique names. floor is reserved.")
        if any(len(b.poses) != 1 for b in self.scene.bodies):
            raise ValueError("Only one pose at t=0 per body. The rule generates all future poses.")
        if not set(self.rigid_group + self.supported) <= set(names):
            raise ValueError("Group and supported bodies must exist.")
        if set(self.rigid_group) & set(self.supported):
            raise ValueError("Supported objects must be outside the moving group.")
        if self.movable and not set(self.movable) <= set(self.supported):
            raise ValueError("Movable objects must be supported.")
        return self


class Revision(Contract):
    initial_velocity_px_s: tuple[float,float] | None = Field(default=None,
        description="Corrected head velocity only if supported by measured residuals")
    rule: Rule
    diagnosis: str = Field(min_length=1, max_length=360)


def validate_state(model, state, obs):
    h,w = obs.frames.shape[1:3]
    x,y = state.palm_px
    if not (0 <= x < w and 0 <= y < h) or np.linalg.norm(state.velocity_px_s) > 6*max(w,h):
        raise ValueError("Palm must be inside image, speed at most 6 image widths/s.")


def integrate(rule, velocity, times,elapsed=0.):
    # Deadlines belong to the original head clock. Re-observing the world must not
    # repeat a turn that has already happened during the withheld prefix.
    if rule.segments:
        times=np.asarray(times,dtype=float)
        pos=np.zeros((*times.shape,2))
        v=np.asarray(velocity,dtype=float)
        start=0.
        for segment in rule.segments:
            end=segment.end_s-elapsed
            if end<=1e-8:
                continue
            target=np.asarray(segment.target_px_s)
            t=np.clip(times-start,0.,end-start)[...,None]
            pos += v*t + .5*(target-v)*t*t/(end-start)
            v,start=target,end
        return pos+np.maximum(times-start,0.)[...,None]*v
    # Closed-form integral of a decaying 2-D velocity, with delayed signed rotation.
    def integral(rate, duration):
        return duration if abs(rate) < 1e-10 else np.expm1(rate*duration)/rate
    times = np.asarray(times, dtype=float)
    pre = np.minimum(times, max(0.,rule.turn_delay_s-elapsed))
    k = -rule.damping_per_s
    area = integral(k, pre) + np.exp(k*pre)*integral(k+1j*np.deg2rad(rule.turn_deg_s), times-pre)
    z = complex(*velocity)*rule.gain*area
    return np.stack([z.real,z.imag], axis=-1)


def rollout(model, state, rule, obs, horizon, frames, *, elapsed=0.):
    """Lift a palm path at the scene's estimated depth, sharing translation across the group."""
    validate_state(model, state, obs)
    h,w = obs.frames.shape[1:3]
    scene = model.scene.model_copy(deep=True)
    objects = {b.name:b for b in scene.bodies}
    group = [objects[n] for n in dict.fromkeys(model.rigid_group)]
    for name in model.supported:
        b = objects[name]
        p = b.poses[0]
        p.xyz = (*p.xyz[:2],vertical_extent(b))
    cam = scene.camera
    az,el = np.deg2rad([cam.azimuth,cam.elevation])
    look = np.array([np.cos(el)*np.cos(az), np.cos(el)*np.sin(az), np.sin(el)])
    right = np.array([np.sin(az),-np.cos(az),0.])
    down = np.cross(look,right)
    eye = np.array(cam.target)-cam.distance*look
    palm = np.array(group[0].poses[0].xyz)
    depth = (palm-eye) @ look
    if depth <= 1e-5:
        raise ValueError("Palm is behind camera.")
    if any(np.linalg.norm(seg.target_px_s)>6*max(w,h) for seg in rule.segments):
        raise ValueError("Segment velocity exceeds six image widths/s.")
    boundaries = [seg.end_s-elapsed for seg in rule.segments if 1e-7<seg.end_s-elapsed<horizon-1e-7]
    times = np.linspace(0,horizon,min(frames,119-len(boundaries))+1)
    # Include exact phase boundaries even when they do not coincide with a video frame.
    for t in boundaries:
        if np.min(np.abs(times-t))>1e-7:
            times=np.sort(np.append(times,t))
    uv = np.asarray(state.palm_px)+integrate(rule,state.velocity_px_s,times,elapsed)
    focal = h/(2*np.tan(np.deg2rad(cam.fovy/2)))
    rays = look + ((uv-[(w-1)/2,(h-1)/2])/focal) @ np.stack([right,down])
    min_z = max(vertical_extent(b)-b.poses[0].xyz[2] for b in group)
    if rays[0,2] < -1e-6:
        depth = min(depth,(palm[2]+min_z-eye[2])/rays[0,2])
    if depth <= 1e-5:
        raise ValueError("Camera below required gripper clearance.")
    delta = eye + depth*rays - palm
    clipped = delta[:,2] < min_z
    delta[:,2] = np.maximum(delta[:,2],min_z)
    for body in group:
        p = body.poses[0]
        body.poses = [Pose(t=float(t),xyz=np.array(p.xyz)+shift,rpy=p.rpy)
                      for t,shift in zip(times,delta)]
    interaction = push(scene,model,times,w,h)
    scene = Trajectory.model_validate(scene.model_dump())
    prepared = prepare(scene,horizon,frames,w,h)
    prepared[-1]["interaction"] = interaction
    prepared[-1]["floor_clamped_knots"] = int(clipped.sum())
    coords = (palm+delta-eye) @ np.stack([right,down,look]).T
    if np.any(coords[:,2] <= 1e-6):
        raise ValueError("Palm leaves camera depth.")
    actual = [(w-1)/2,(h-1)/2] + focal*coords[:,:2]/coords[:,2,None]
    residual = np.linalg.norm(actual-uv,axis=1)
    prepared[-1]["max_palm_projection_error_px"] = float(residual.max())
    if residual[0] > 3*max(w,h)/192:
        raise ValueError("Initial palm forced off target by table. Reduce depth or adjust geometry.")
    # MuJoCo interpolates positions before perspective projection.
    sampled = np.stack([np.interp(prepared[2],times,coords[:,k]) for k in range(3)],axis=1)
    playback = [(w-1)/2,(h-1)/2]+focal*sampled[:,:2]/sampled[:,2,None]
    prepared[-1]["segment_boundaries_s"]=boundaries
    return scene, prepared, playback
