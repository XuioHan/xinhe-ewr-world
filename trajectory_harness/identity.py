"""Track a single semantic palm anchor and combine independent prefix measurements."""
import numpy as np
from PIL import Image, ImageDraw

from .history import palm_tracks
from .tracking import grayscale, match

norm = np.linalg.norm


def template_step(a,b,center,radius=32):
    """Round trip of a large central template, separate from the small texture patches."""
    p = np.rint(center)
    opts = dict(radius=radius,half=8,min_score=.78,min_margin=.04)
    q = match(a,b,p,**opts)
    if q is None:
        return None
    back = match(b,a,q,**opts)
    if back is None or norm(back-p)>1.5:
        return None
    return q-p


def rigid_step(src,dst,center):
    """Robust, orientation-preserving 2D rigid transform of several separated patches."""
    good = np.isfinite(dst).all(axis=1)
    a,b = src[good],dst[good]
    if len(a)<3 or np.max(norm(a-a.mean(0),axis=1))<5:
        return None
    for iteration in range(2):
        x,y = a.mean(0),b.mean(0)
        u,_,vt = np.linalg.svd((a-x).T@(b-y))
        if np.linalg.det(u@vt)<0:
            u[:,-1] *= -1
        rotation = u@vt
        residual = norm((a-x)@rotation+y-b,axis=1)
        keep = residual<=2.5
        if keep.sum()<3 or keep.sum()*2<=len(a):
            return None
        if keep.all():
            return (center-x)@rotation+y-center
        a,b = a[keep],b[keep]
    return None


def follow(frames,times,anchor):
    """Use the same anchor, with fresh support each step. Never bridge a lost chain silently."""
    gray = grayscale(frames)
    center = np.asarray(anchor,float)
    trace = [center.tolist()]
    steps = []
    for i in range(1,len(frames)):
        dt = float(times[i]-times[i-1])
        seeds,tracks,counts = palm_tracks(frames[i-1:i+1],center)
        rigid = rigid_step(seeds,tracks[0],center)
        local = template_step(gray[i-1],gray[i],center)
        if rigid is not None and local is not None and norm(rigid-local)<=4:
            move,quality = .6*rigid+.4*local,"agreement"
        elif rigid is not None and local is None and counts[0]>=4:
            move,quality = rigid,"rigid"
        elif local is not None and rigid is None:
            move,quality = local,"template"
        else:
            move,quality = None,"conflict" if rigid is not None else "lost"
        info = dict(support=counts[0],quality=quality,dt_s=dt,
                    template_px_s=None if local is None else (local/dt).tolist(),
                    rigid_px_s=None if rigid is None else (rigid/dt).tolist())
        steps.append(info)
        if move is None:
            break
        center = center+move
        h,w = gray[i].shape
        if not (0<=center[0]<w and 0<=center[1]<h):
            info["quality"]="lost"
            break
        trace.append(center.tolist())
    complete = len(trace)==len(frames)
    return dict(centers_px=trace,steps=steps,complete=complete,
                endpoint_px=trace[-1] if complete else None)


def compatible(a,b):
    return norm(a-b)<=max(18.,.55*max(norm(a),norm(b)))


def combine(visual,step):
    """Fuse only supported directions. Never replace a velocity with one query track."""
    v = np.asarray(visual,float)
    local,rigid = (step[k] for k in ("template_px_s","rigid_px_s"))
    if step["quality"]=="agreement":
        measured = .4*np.array(local)+.6*np.array(rigid)
        if compatible(v,measured):
            return .5*v+.5*measured,"three_sources"
        # The two image estimators can be correlated. Limit disputed speed in one frame.
        limit = max(30.,norm(v))
        bounded = measured*min(1.,limit/max(norm(measured),1e-9))
        return .25*v+.75*bounded,"bounded_visual_conflict"
    if step["quality"] in ("template","rigid"):
        measured = np.array(local if step["quality"]=="template" else rigid)
        if compatible(v,measured):
            return .7*v+.3*measured,"two_sources"
    return v,"sol_only_unconfirmed"


def estimate(obs,state,*,reference=None):
    """At fit use only the head, and at the cut propagate from the last head frame."""
    raw = np.array(state.palm_px,float)
    if reference is None:
        track = follow(obs.frames[::-1],obs.times[::-1],raw)
        center,identity = raw,"head_anchor"
        step = track["steps"][0]
    else:
        track = follow(obs.frames[-3:],obs.times[-3:],reference)
        endpoint = track["endpoint_px"]
        identity,center = "unverified",raw
        step = track["steps"][-1]
        if endpoint is not None:
            end = np.asarray(endpoint)
            close = norm(raw-end)<=8
            strong = all(s["quality"] in ("rigid","agreement") for s in track["steps"])
            if close:
                identity,center = "consistent",.7*end+.3*raw
            elif strong and np.min(np.minimum(end,np.array(obs.frames.shape[1:3][::-1])-1-end))>=5:
                identity,center = "rejected_anchor_switch",end
        if identity=="unverified":
            # A distant landmark at the cut cannot supply a trustworthy trajectory from the head.
            # Reacquire directly against the original palm if forward chaining was ambiguous.
            a,b = grayscale(obs.frames[[-3,-1]])
            move = template_step(a,b,reference,48)
            if move is not None:
                end = np.asarray(reference)+move
                if norm(end-raw)<=8:
                    identity,center = "reacquired",.7*end+.3*raw
            back = follow(obs.frames[-1:-3:-1],obs.times[-1:-3:-1],center)
            track["backward_check"]=back
            step=back["steps"][0]
    velocity,mode = combine(state.velocity_px_s,step)
    if identity=="unverified" and mode=="bounded_visual_conflict":
        velocity,mode=np.array(state.velocity_px_s),"identity_conflict_fallback"
    if identity=="rejected_anchor_switch" and step["quality"]=="rigid":
        # The reported velocity could belong to another link. Limit it to a correction
        # supported by the rigid multi-patch consensus.
        measured = np.asarray(step["rigid_px_s"])
        velocity = measured*min(1.,max(30.,norm(state.velocity_px_s))/max(norm(measured),1e-9))
        mode = "bounded_rigid_reanchor"
    result=state.model_copy(update=dict(palm_px=tuple(center.tolist()),velocity_px_s=tuple(velocity.tolist())))
    evidence=dict(raw=state.model_dump(),estimate=result.model_dump(),identity=identity,
                  velocity_mode=mode,track=track)
    return result,evidence


def overlay(obs,cut,path):
    h,w=obs.frames.shape[1:3]
    image=Image.new("RGB",(w*3,h+24),"#152736")
    draw=ImageDraw.Draw(image)
    for i,frame in enumerate(obs.frames[-3:]):
        image.paste(Image.fromarray(frame),(i*w,24))
        draw.text((i*w+5,5),f"{obs.times[i-3]:.2f}s",fill="white")
    for i,pt in enumerate(cut["track"]["centers_px"]):
        x,y=pt[0]+i*w,pt[1]+24
        draw.ellipse((x-5,y-5,x+5,y+5),outline="cyan",width=2)
    for key,color,r in [("raw","orange",6),("estimate","lime",3)]:
        x,y=cut[key]["palm_px"]
        x+=2*w
        y+=24
        draw.ellipse((x-r,y-r,x+r,y+r),outline=color,width=2)
    image.save(path)
