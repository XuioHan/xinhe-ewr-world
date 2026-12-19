"""Fit on prefix head, test and revise on its tail, then freeze and extrapolate."""
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
from PIL import Image

from .dynamics import Model, State, Revision, rollout, validate_state
from .identity import estimate, overlay
from .forecast import Policy, PredictionFailure, messages, project_tracks, save_json
from .replay import render
from .tracking import observe_frames
from .history import palm_tracks
from .requests import ask
from .guard import guard_cut
from .plans import propose, validate_history, select_future
from .evaluation import metrics

POLICY = Policy(window=3, gain=1, samples=8)
RULE = """Predict a reusable executable motion program in image pixels, x right y down.
Use up to five segments to accelerate, brake, stop or reverse. Each has an absolute end_s
measured from the last head frame and target_px_s=[vx,vy]. Velocity ramps linearly
to that vector, then holds until the next ramp. Repeated zero targets mean a pause.
Deadlines must be increasing, at least 0.02 s apart. Choose a simple supported plan.
For segments keep gain=1, damping_per_s=turn_deg_s=turn_delay_s=0. For a simple smooth law
you may instead use segments=[] with gain, exponential damping and delayed rotation in
degrees per second clockwise. Do not assume a grasp from proximity alone."""
BUILD = RULE + """
Build a compact 3D proxy scene at the LAST shown frame. Meters, z up, table z=0 provided.
Camera azimuth 90 looks along +Y, +X right, negative elevation looks down. Angles in degrees.
Exactly one pose at t=0 per body, center xyz and rpy. RGB in [0,1]. Box half-sizes,
sphere radius, capsule/cylinder [radius,half-length] with long axis local Z (roll 90 to lie flat).
List tabletop objects in supported so the compiler sets their heights.
In movable list only pushable supported objects. Use [] if none. Keep the tray, table,
mounts and background fixed. Preserve separate poses and accurate sizes for nearby toys.
Do not prescribe a stop solely because the prefix ends. Inspect changes of velocity.
Name the gripper palm FIRST in rigid_group, then fingers and any genuinely carried objects.
They translate together at the inferred palm depth. Movable items respond to geometric contact.
Estimate palm_px and physical image velocity from observed frames, separating arm and background.
Use the rigid palm between the jaw bases. Exclude the dark wrist joint, links and fingertips. Give a short visible cue. Omit all point assignments."""
UPDATE = """Estimate only the CURRENT observed state at the last frame. The proxy scene and motion law
are frozen. Measure palm center in image pixels and terminal velocity in px/s, x right y down.
Track the exact physical palm landmark marked by the cyan ring in the earlier image. Never substitute a wrist joint or finger. Measure velocity from recent timestamps.
Give a short visible cue. Omit all point assignments. Do not forecast."""


def split_prefix(obs):
    if len(obs.times) < 5:
        raise ValueError("At least five observed frames are required.")
    # Re-seed *before* the split. Slicing the final query tracks would leak later frames.
    head = observe_frames(obs.frames[:-2].copy(), obs.times[:-2].copy())
    return head, obs.times[-2:]-obs.times[-3]


def rows(xy):
    return [[p.round(3).tolist() if np.isfinite(p).all() else None for p in frame] for frame in xy]


def historical(model, head, times, history, result):
    h,w = head.frames.shape[1:3]
    pred,prepared,_ = result
    seeds,truth,support = history
    palm = np.array([model.state.palm_px])
    delta = project_tracks(pred,[model.rigid_group[0]],palm,times,w,h)-palm
    projected = seeds+delta
    score = metrics(projected,truth,seeds,w,h)
    static = metrics(np.broadcast_to(seeds,truth.shape),truth,seeds,w,h)
    return dict(times_s=times.tolist(), anchors_px=seeds.tolist(), support=support,
                projected_px=rows(projected), tracked_px=rows(truth), group_metrics=score,
                stationary_ade=static["ade_256px"], geometry=prepared[-1])


def enough(audit):
    m = audit["group_metrics"]
    return min(m["visible_per_frame"]) >= 2


def better(before, after):
    if not enough(before):
        return False
    x,y = before["group_metrics"],after["group_metrics"]
    return (y["ade_256px"] + .5 < x["ade_256px"] and y["fde_256px"] <= x["fde_256px"]
            and after["geometry"]["floor_clamped_knots"] <= before["geometry"]["floor_clamped_knots"]
            and after["geometry"]["max_proxy_overlap_m"] <= before["geometry"]["max_proxy_overlap_m"]+.002)


def fit(obs, adapter, folder, horizon=.5, *, local_controls=False):
    head,times = split_prefix(obs)
    span = float(times[-1])
    def run(m,rule):
        return rollout(m,m.state,rule,head,span,20)
    def establish(raw):
        validate_state(raw,raw.state,head)
        state,info=estimate(head,raw.state)
        model=raw.model_copy(update={"state":state})
        return model,info,run(model,model.rule)
    prompt = messages(head,span+horizon,POLICY,BUILD,motion_only=True)
    prompt[1]["content"].append(dict(type="text",text=f"Next observation at +{span:.4f}s. Plan through +{span+horizon:.4f}s."))
    _,(model,head_info,initial) = ask(adapter,folder,"build",prompt,Model,establish)
    save_json(folder/"head_evidence.json",head_info)
    save_json(folder/"model.json",model.model_dump())
    save_json(folder/"history_initial_ewr.json",initial[0].model_dump())
    pool = propose(head,model,span,horizon,POLICY,adapter,folder,local_controls)
    truth = palm_tracks(obs.frames[-3:],model.state.palm_px)
    validate_history(pool,model,head,times,truth,historical,enough,folder)
    before = historical(model,head,times,truth,initial)
    save_json(folder/"history_initial.json",before)
    decision = dict(reason="insufficient_tracks",accepted=False,elapsed_s=span,
                    head_velocity_px_s=list(model.state.velocity_px_s),
                    corrected_head_velocity_px_s=None)
    chosen = model.rule
    if enough(before):
        feedback = dict(model=model.model_dump(),history=before,forecast_end_s=span+horizon,
                        prefix_scores=[{k:v for k,v in c.items() if k in
                                        ("id","ade","fde","score","validation_error")}
                                       for c in pool["candidates"]])
        prompt = [dict(role="system",content=RULE+"""
Only repair history. All changes end at the cut. The two withheld historical observations are now available. Diagnose a velocity estimation
error separately from an error in dynamics. If v0 was wrong, supply initial_velocity_px_s
in original pixels per second at head time 0. Otherwise set it to null. Return the entire
rule even if unchanged. Never use a fast spin to imitate an incorrect v0. Do not invent
changes beyond measured history to fit an unseen future. Camera, palm identity and geometry
are frozen. Use absolute pixel positions, ignore null observations and contradictory tracks."""),
                  dict(role="user",content=json.dumps(feedback,allow_nan=False))]
        def candidate_run(fix):
            velocity=fix.initial_velocity_px_s or model.state.velocity_px_s
            corrected=model.model_copy(update={"state":model.state.model_copy(update={"velocity_px_s":velocity})})
            return corrected,run(corrected,fix.rule)
        try:
            fix,(corrected,candidate)=ask(adapter,folder,"revise",prompt,Revision,candidate_run,retries=0)
            after=historical(corrected,head,times,truth,candidate)
            decision.update(diagnosis=fix.diagnosis,initial_history_ade=before["group_metrics"]["ade_256px"],
                            revised_history_ade=after["group_metrics"]["ade_256px"])
            save_json(folder/"history_revision.json",after)
            save_json(folder/"history_revision_ewr.json",candidate[0].model_dump())
            if better(before,after):
                chosen=fix.rule
                decision.update(reason="improved_history",accepted=True,
                                corrected_head_velocity_px_s=fix.initial_velocity_px_s)
            else:
                decision.update(reason="no_safe_improvement")
        except PredictionFailure as exc:
            decision.update(reason="invalid_revision",error=str(exc))
    decision.update(rule=chosen.model_dump(), head_frames=len(head.times), withheld_prefix_frames=2)
    save_json(folder/"selection.json",decision)
    return model,chosen,decision


def write_prediction(dest, model, state, rule, result, obs, horizon, adapter, elapsed):
    pred,prepared,xy = result
    h,w = obs.frames.shape[1:3]
    n = len(prepared[2])-1
    fps = n*.25/horizon
    dest.mkdir()
    geometry = render(dest,prepared,w,h,fps)
    save_json(dest/"ewr.json",pred.model_dump())
    save_json(dest/"world_program.json",dict(scene=model.scene.model_dump(),rigid_group=model.rigid_group,
              supported=model.supported,movable=model.movable,interaction=prepared[-1]["interaction"],
              state=state.model_dump(),rule=rule.model_dump(),
              elapsed_s=elapsed, horizon_s=horizon))
    np.savez_compressed(dest/"palm_trace.npz",times=prepared[2],palm_px=xy)
    Image.fromarray(obs.frames[-1]).save(dest/"prefix_last.png")
    save_json(dest/"report.json",dict(model=adapter.model if adapter else "gpt-6.2-sol",adapter="openai",horizon=horizon,frames=n,
              width=w,height=h,fps=fps,speed=.25,geometry=geometry,
              source=dict(prefix_frames=len(obs.times),last_pts_seconds=float(-obs.times[0]),input_speed=1)))


def predict(obs,horizon,folder,adapter,*,local_controls=False,instruction=None):
    if not .02 <= horizon <= 5:
        raise ValueError("Base version supports 0.02 to 5 physical seconds.")
    work = folder/"history"
    work.mkdir(exist_ok=True)
    model,_,decision = fit(obs,adapter,work,horizon,local_controls=local_controls)
    anchor=model.state.palm_px
    prompt = messages(obs,0,POLICY,UPDATE,motion_only=True,anchor=anchor)
    context = dict(palm=model.rigid_group[0],anchor_px=anchor,anchor_time_s=float(obs.times[-3]))
    prompt[1]["content"].append(dict(type="text",text=json.dumps(context)))
    n = max(1,round(horizon*24/.25))
    def measure(raw):
        validate_state(model,raw,obs)
        state,info=estimate(obs,raw,reference=anchor)
        state=guard_cut(state,info,obs,horizon)
        return state,info
    _,(state,info)=ask(adapter,work,"update_state",prompt,State,measure)
    save_json(work/"cut_state.json",state.model_dump())
    save_json(work/"cut_evidence.json",info)
    overlay(obs,info,work/"identity.png")
    try:
        old,new,future=select_future(model,state,obs,horizon,n,decision,info,POLICY,adapter,
                                     work,local_controls,instruction=instruction)
    except ValueError as exc:
        failure=PredictionFailure(str(exc))
        failure.role="update_state"
        raise failure from exc
    head_info=json.loads((work/"head_evidence.json").read_text(encoding="utf8"))
    decision["history_rule"]=decision.pop("rule")
    final=dict(decision,transfer="disabled",identity=info["identity"],guard=info["guard"],
               head_velocity_mode=head_info["velocity_mode"],cut_velocity_mode=info["velocity_mode"],
               before_velocity_px_s=state.velocity_px_s,selected_velocity_px_s=state.velocity_px_s,
               rule=new[0].model_dump(),forecast_elapsed_s=new[1],future=future)
    save_json(work/"selection.json",final)
    with TemporaryDirectory(dir=folder) as tmp:
        stage=Path(tmp)/"forecasts"
        stage.mkdir()
        for label,(rule,elapsed,result) in (("before",old),("selected",new)):
            write_prediction(stage/label,model,state,rule,result,obs,horizon,adapter,elapsed)
        stage.rename(folder/"forecasts")
