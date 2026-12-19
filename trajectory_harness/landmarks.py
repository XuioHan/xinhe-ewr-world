"""Independent evaluation channels. This module only runs after forecasts are frozen."""
import numpy as np
from .tracking import grayscale, match
from .forecast import save_json
from .schema import Trajectory
from .experiment import load
from .pushing import movable_names
from .dynamics import Model

norm=np.linalg.norm


def project_centers(scene,body,times,w,h):
    cam=scene.camera
    az,el=np.deg2rad([cam.azimuth,cam.elevation])
    look=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
    right=np.array([np.sin(az),-np.cos(az),0.])
    down=np.cross(look,right)
    t=[p.t for p in body.poses]
    pos=np.column_stack([np.interp(times,t,[p.xyz[k] for p in body.poses]) for k in range(3)])
    delta=pos-np.array(cam.target)+cam.distance*look
    depth=delta@look
    depth[depth<=1e-6]=np.nan
    f=h/(2*np.tan(np.deg2rad(cam.fovy/2)))
    return np.array([(w-1)/2,(h-1)/2])+f*(delta@np.stack([right,down]).T)/depth[:,None]


def locate(a,b,anchor,radius):
    # Forward/backward patch consensus, not an unverified extrapolation.
    deltas=[]
    for dx,dy in [(0,0),(-6,0),(6,0),(0,-6),(0,6),(-6,-6),(6,6),(6,-6),(-6,6)]:
        seed=np.rint(anchor)+[dx,dy]
        opts=dict(radius=radius,half=4,min_score=.81,min_margin=.045)
        q=match(a,b,seed,**opts)
        if q is None:
            continue
        back=match(b,a,q,**opts)
        if back is not None and norm(back-seed)<=1.5:
            deltas.append(q-seed)
    if len(deltas)<2:
        # A larger distinctive template can reacquire a palm where corners vanish.
        # Keep single-template support separate from multi-patch consensus.
        seed=np.rint(anchor)
        opts=dict(radius=radius,half=9,min_score=.78,min_margin=.06)
        q=match(a,b,seed,**opts)
        if q is not None:
            back=match(b,a,q,**opts)
            if back is not None and norm(back-seed)<=1.5:
                if not deltas or norm(q-seed-deltas[0])<=3.:
                    return anchor+q-seed,1
        return None
    d=np.array(deltas)
    near=norm(d[:,None]-d[None,:],axis=2)<=3.
    keep=near[np.argmax(near.sum(axis=1))]
    if keep.sum()<2 or keep.sum()*2<=len(d):
        return None
    delta=np.median(d[keep],axis=0)
    point=anchor+delta
    if not np.all((point>=0)&(point<np.array(a.shape[::-1]))):
        return None
    return point,int(keep.sum())


def track_anchor(gray,anchor):
    path=np.full((len(gray),2),np.nan)
    support=[0]*len(gray)
    if not np.all(np.isfinite(anchor)) or not np.all((anchor>=0)&(anchor<np.array(gray.shape[1:][::-1]))):
        return path,support
    path[0]=anchor
    for j in range(1,len(gray)):
        q=None
        if np.isfinite(path[j-1]).all():
            q=locate(gray[j-1],gray[j],path[j-1],30)
        if q is None and j>1:
            q=locate(gray[0],gray[j],path[0],40)
        if q is not None:
            path[j],support[j]=q
    return path,support


def events(path,times):
    steps=np.diff(path,axis=0)
    speed=norm(steps,axis=1)/np.diff(times)
    result=dict(turn=None,stop=None,restart=None)
    for j in range(1,len(speed)):
        if not np.isfinite(speed[j-1:j+1]).all():
            continue
        a,b=speed[j-1:j+1]
        u,v=steps[j-1:j+1]
        if min(a,b)>20 and u@v < .5*norm(u)*norm(v) and result["turn"] is None:
            result["turn"]=float(times[j])
        if a>20 and b<=10 and result["stop"] is None:
            result["stop"]=float(times[j])
        if a<=10 and b>20 and result["restart"] is None:
            result["restart"]=float(times[j])
    return result


def compare_event(expected,predicted,complete):
    if not complete:
        return dict(status="unknown",expected=expected,predicted=predicted)
    if expected is None or predicted is None:
        status="absent" if expected==predicted else "miss" if predicted is None else "extra"
        return dict(status=status,expected=expected,predicted=predicted)
    error=float(predicted-expected)
    return dict(status="hit" if abs(error)<=.100001 else "timing",error_s=error,
                expected=expected,predicted=predicted)


def measure(path,reference,times,w,h):
    mask=np.isfinite(reference).all(axis=1)&np.isfinite(path).all(axis=1)
    available=mask.copy()
    available[0]=False
    scale=np.array([256./w,256./h])
    a=(reference-reference[0])*scale
    b=(path-path[0])*scale
    err=norm(a-b,axis=1)
    end=bool(mask[0] and mask[-1])
    moving=(norm(a,axis=1)>=4)&(norm(b,axis=1)>=1)&available
    cosine=(a*b).sum(1)/np.maximum(norm(a,axis=1)*norm(b,axis=1),1e-9)
    truth=events(reference,times)
    pred=events(path,times)
    return dict(visible=int(available.sum()),total=len(times)-1,
        ade_256px=float(err[available].mean()) if available.any() and mask[0] else None,
        fde_256px=float(err[-1]) if end else None,
        direction_cosine=float(cosine[moving].mean()) if moving.any() else None,
        direction_count=int(moving.sum()),
        predicted_displacement=float(norm(b[-1])) if mask[0] and np.isfinite(b[-1]).all() else None,
        observed_displacement=float(norm(a[-1])) if end else None,
        events={k:compare_event(truth[k],pred[k],bool(mask.all())) for k in truth})


def points(xy):
    return [q.round(3).tolist() if np.isfinite(q).all() else None for q in xy]


def reference_push(palm,item,times):
    # Motion onset near the gripper is only a 2-D cue, never proof of contact.
    if not np.isfinite([palm,item]).all():
        return None,False
    for j in range(1,len(times)):
        d=item[j]-item[j-1]
        u=palm[j]-palm[j-1]
        if norm(d)>=3 and norm(u)>=2 and (u@d)>.45*norm(u)*norm(d) and norm(item[j-1]-palm[j-1])<38:
            return float(times[j]),True
    return None,True


def evaluate(folder,obs,ts,frames,owners,annotations=None):
    """No post-cut frame or annotation ever enters fit, ranking or replanning."""
    history=folder/"history"
    model=Model(**load(history/"model.json"))
    runs={k:folder/"forecasts"/k for k in ("before","selected")}
    scenes={k:Trajectory(**load(d/"ewr.json")) for k,d in runs.items()}
    t=np.r_[0.,ts]
    gray=grayscale(np.concatenate([obs.frames[-1:],frames]))
    h,w=gray.shape[1:]
    palm=model.rigid_group[0]
    names=[palm,*movable_names(model)]
    paths={}
    logs={}
    for k,scene in scenes.items():
        bodies={b.name:b for b in scene.bodies}
        paths[k]={name:project_centers(scene,bodies[name],t,w,h) for name in names}
        logs[k]=load(runs[k]/"report.json")["geometry"].get("interaction",{}).get("events",[])
    refs={}
    trace={}
    annotations=annotations or {}
    for name in names:
        if name in annotations.get("tracks",{}):
            raw=annotations["tracks"][name]
            track=np.array([v if v is not None else [np.nan,np.nan] for v in raw],float)
            if track.shape!=(len(t),2) or not np.isfinite(track[0]).all():
                raise ValueError("Each manual track needs the cut and all suffix slots")
            counts=None
            method="manual"
        else:
            # Fixed, prefix-only landmark, independent of post-cut paths and map ownership.
            anchor=(np.asarray(load(history/"cut_state.json")["palm_px"]) if name==palm
                    else paths["before"][name][0])
            track,counts=track_anchor(gray,anchor)
            method="automatic"
        refs[name]=track
        trace[name]=dict(reference=points(track),support=counts,source=method,
                         predicted={k:points(v[name]) for k,v in paths.items()})
    result=dict(times_s=t.tolist(),palm=palm,reference=trace,
                legacy_has_effector=any(x in model.rigid_group for x in owners),runs={})
    for k,tracks in paths.items():
        scores={name:measure(q,refs[name],t,w,h) for name,q in tracks.items()}
        for name in names[1:]:
            cue,known=reference_push(refs[palm],refs[name],t)
            push=next((e["time_s"] for e in logs[k] if e["body"]==name and e["kind"]=="push"),None)
            scores[name]["push_proxy"]=compare_event(cue,push,known)
            contact=next((e["time_s"] for e in logs[k] if e["body"]==name and e["kind"]=="contact"),None)
            manual=annotations.get("contact_s",{})
            scores[name]["contact"]=compare_event(manual.get(name),contact,name in manual)
        result["runs"][k]=scores
    save_json(folder/("landmarks_manual.json" if annotations else "landmarks.json"),result)
    return result

