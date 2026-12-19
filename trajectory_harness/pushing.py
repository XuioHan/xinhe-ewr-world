"""Planar contact response. MuJoCo supplies contact normals, the palm is prescribed."""
import mujoco
import numpy as np
from .replay import compile_scene, positions
from .schema import Pose


def movable_names(model):
    # The compatibility path allows replay of old supported-body scenes.
    candidates = model.supported if model.movable is None else model.movable
    fixed = ("tray", "table", "floor", "ground", "platform", "surface", "wall", "baseplate")
    return [name for name in dict.fromkeys(candidates) if not any(x in name.lower() for x in fixed)]


def push(scene, model, times, width, height):
    names = movable_names(model)
    log = dict(method="planar_push_v1", movable=names, events=[], decay_per_s=12.)
    if not names:
        return log
    physics = mujoco.MjModel.from_xml_string(compile_scene(scene,width,height))
    data = mujoco.MjData(physics)
    # The existing compiler emits one floor geom then exactly one geom per body.
    ids = {b.name:i+1 for i,b in enumerate(scene.bodies)}
    targets = {ids[name] for name in names}
    effectors = {ids[name] for name in model.rigid_group[:3]}
    path = positions(scene,times).reshape(len(times),-1,7)
    palm = ids[model.rigid_group[0]]-1
    vel = {k:np.zeros(2) for k in targets}
    active,sliding = set(),set()

    def event(k,kind,t):
        log["events"].append(dict(body=scene.bodies[k-1].name,kind=kind,time_s=float(t)))

    for j,t in enumerate(times):
        dt = times[j]-times[j-1] if j else 0.
        if j:
            for k in targets:
                path[j,k-1,:2] = path[j-1,k-1,:2]
        data.qpos[:] = path[j].ravel()
        mujoco.mj_forward(physics,data)
        hand = (path[j,palm,:2]-path[j-1,palm,:2])/dt if j else np.zeros(2)
        touching=set()
        forces={}
        for c in data.contact:
            a,b=int(c.geom1),int(c.geom2)
            normal=c.frame[:2].copy()
            if a in targets and b in effectors:
                a,b=b,a
                normal=-normal
            if not (a in effectors and b in targets) or c.dist>1e-6:
                continue
            touching.add(b)
            length=np.linalg.norm(normal)
            if length<.35:
                continue
            normal/=length
            closing=float(normal@hand)
            if closing>.001 and closing>forces.get(b,(0.,))[0]:
                forces[b]=(closing,normal)
        for k in sorted(touching-active):
            event(k,"contact",t)
        for k in sorted(active-touching):
            event(k,"release",t)
        active=touching
        if not j:
            continue
        for k in sorted(targets):
            if k in forces:
                closing,normal=forces[k]
                # Never pull an object along a separating normal. Low tangential transfer.
                vel[k]=closing*normal+.2*(hand-closing*normal)
                if k not in sliding:
                    event(k,"push",t)
                sliding.add(k)
            else:
                if k in sliding:
                    event(k,"coast",t)
                    sliding.remove(k)
                vel[k]*=np.exp(-log["decay_per_s"]*dt)
                if 0<np.linalg.norm(vel[k])<.003:
                    vel[k][:]=0
                    event(k,"rest",t)
            path[j,k-1,:2]+=vel[k]*dt
    for k in sorted(targets):
        obj=scene.bodies[k-1]
        if np.max(np.abs(path[:,k-1,:2]-path[0,k-1,:2]))>1e-8:
            angle=obj.poses[0].rpy
            obj.poses=[Pose(t=float(t),xyz=v[:3],rpy=angle) for t,v in zip(times,path[:,k-1])]
    return log

