"""A single high-level action cue, released only at the forecast boundary."""
import json
import re
from pathlib import Path
from pydantic import Field
from .schema import Contract
from .dynamics import Segment,Rule,rollout
from .forecast import messages,PredictionFailure,save_json
from .guard import check_path
from .requests import ask
from .selection import geometry_ok,assess

FILE = Path(__file__).resolve().parent.parent / "benchmarks" / "video_manifests" / "intent20.json"

def instructions(rows,path=FILE):
    entries=json.loads(path.read_text(encoding="utf8"))
    expected={r["id"]:(r["sha256"],r["cut"]) for r in rows}
    data={}
    if len(entries)!=len(rows) or len(expected)!=len(rows):
        raise ValueError("Expected one instruction per episode")
    for item in entries:
        key=item["id"]
        if key in data or expected.get(key)!=(item["sha256"],item["cut"]):
            raise ValueError(f"Mismatched or duplicate action cue: {key}")
        line=item["instruction"]
        if not re.fullmatch(r"机械臂[一-鿿]{2,16}。",line):
            raise ValueError(f"Expected one short Chinese action sentence: {key}")
        data[key]=line
    return data

GUIDE="""Infer the physical gripper palm motion from the video. If a command is supplied,
treat it only as the intended next action, never as proof of contact or success.
Left and right are image directions. Infer object identity, motion and interaction yourself.
Return an executable continuation with 1 to 5 velocity targets [vx,vy] in image pixels
per second (+x right, +y down). Time starts at the last frame. Initial velocity comes
from your earlier measurement. Ramp linearly between targets and hold the last target.
end_s deadlines must be increasing, spaced by at least 0.02 s, within the forecast horizon.
A sustained velocity is allowed. Stay within the camera view."""

class Continuation(Contract):
    segments:list[Segment]=Field(min_length=1,max_length=5)

def make_prompt(obs,horizon,policy,line):
    # No trajectory ID, numeric actions, labels, scene descriptions or motion summaries.
    prompt=messages(obs,horizon,policy,GUIDE,motion_only=True)
    if line:
        prompt[1]["content"].append({"type":"text","text":line})
    return prompt

def condition(pool,model,state,obs,horizon,n,policy,adapter,work,valid,ref,line):
    prompt=make_prompt(obs,horizon,policy,line)
    audit=pool["condition"]=dict(instruction=line,provisional=pool["selected"])
    def check(answer):
        rule=Rule(segments=answer.segments)
        if rule.segments[-1].end_s>horizon+1e-7:
            raise ValueError("Deadline beyond forecast horizon")
        if any(sum(v*v for v in s.target_px_s)>(2*max(obs.frames.shape[1:3]))**2 for s in rule.segments):
            raise ValueError("Velocity target exceeds two image widths/s")
        result=rollout(model,state,rule,obs,horizon,n)
        peak=check_path(result,obs)
        if not geometry_ok(result[1][-1],ref):
            raise ValueError("New geometry violation. Reduce travel or change direction.")
        return rule,result,peak
    try:
        _,(rule,result,peak)=ask(adapter,work,"continuation",prompt,Continuation,check,retries=1)
    except PredictionFailure as exc:
        audit.update(outcome="fallback",error=str(exc)[:420])
    else:
        key="instructed" if line else "blind"
        item=dict(id=key,rule=rule.model_dump(),origin="cut_only",score=None,
                  peak_px_s=peak,geometry=result[1][-1],trace_px=result[2].round(4).tolist())
        assess(item,result,pool["motion"])
        pool["candidates"].append(item)
        valid[key]=(rule,0.,result)
        pool.update(selected=key,reason="cut_"+key)
        audit.update(outcome="accepted")
    save_json(work/"condition_result.json",audit)
