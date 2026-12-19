"""Screen cut-state measurements and simulated palm paths in native pixels."""
import numpy as np


def inside(xy, size):
    return np.all((xy >= 0) & (xy < size), axis=-1)


def guard_cut(state, evidence, obs, horizon):
    size = np.array(obs.frames.shape[1:3][::-1], float)
    position = np.array(state.palm_px)
    velocity = np.array(state.velocity_px_s)
    track = evidence["track"]
    weak = evidence["identity"] == "unverified" or evidence["velocity_mode"] in (
        "sol_only_unconfirmed", "identity_conflict_fallback")
    limit = max(size) * (.8 if weak else 2.)
    dt = min(.15, horizon)
    reasons = []
    if np.linalg.norm(velocity) > limit:
        reasons.append("speed")
    if not inside(position + dt * velocity, size):
        reasons.append("imminent_exit")
    audit = dict(input=state.model_dump(), risk=reasons, limit_px_s=limit, window_s=dt)
    if reasons:
        # A weak chain alone cannot justify an anchor switch. Require agreement
        # with at least two texture tracks at every step, and a failing raw state.
        if (evidence["identity"] == "unverified" and track["complete"]
                and all(s["support"] >= 2 and s["quality"] in ("agreement","rigid","template")
                        for s in track["steps"])):
            centers = np.asarray(track["centers_px"])
            measured = (centers[-1]-centers[-2])/track["steps"][-1]["dt_s"]
            if inside(centers[-1],size) and np.linalg.norm(measured) <= 2*max(size):
                position,velocity = centers[-1],measured
                audit["reanchored"] = True
        scale = min(1., limit / max(np.linalg.norm(velocity),1e-9))
        room = np.where(velocity >= 0, size - position, position)
        scale = min(scale, float(np.min(.9*room/np.maximum(np.abs(velocity)*dt,1e-9))))
        velocity = velocity*scale
        audit["scale"] = scale
    safe = state.model_copy(update=dict(palm_px=tuple(position.tolist()),
                                        velocity_px_s=tuple(velocity.tolist())))
    audit["output"] = safe.model_dump()
    evidence.update(guard=audit, estimate=safe.model_dump())
    return safe


def check_path(result, obs):
    _, prepared, xy = result
    times = prepared[2]
    size = np.array(obs.frames.shape[1:3][::-1])
    if not np.isfinite(xy).all():
        raise ValueError("Nonfinite palm projection")
    lost = np.flatnonzero(~inside(xy,size))
    if len(lost):
        raise ValueError(f"Palm out of frame at +{times[lost[0]]:.4f}s")
    speed = np.linalg.norm(np.diff(xy,axis=0),axis=1)/np.diff(times)
    if speed.max() > 2*max(size)+1e-6:
        raise ValueError("Projected palm speed exceeds two image widths/s")
    return float(speed.max())

