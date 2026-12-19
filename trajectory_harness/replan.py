"""A separate, post-validation proposal. Never claim a validation score for it."""
import json
import numpy as np
from pydantic import Field
from .schema import Contract
from .dynamics import Segment, Rule, rollout
from .requests import ask
from .forecast import messages, PredictionFailure
from .selection import assess, geometry_ok
from .guard import check_path


class Replan(Contract):
    replace: bool
    evidence: str = Field(min_length=1,max_length=320)
    segments: list[Segment] = Field(max_length=5)


GUIDE="""Reconsider the proposed continuation using the NEW cut measurement, history
residuals, and visible evidence. You may propose one independent corrected continuation.
Use replace=false and segments=[] to keep the proposal if no change is justified.
When replacing, provide 2-5 new distinct velocity targets (px/s right, down), linear ramps.
All increasing end_s deadlines start from NOW, minimum spacing 0.02s, within the
forecast horizon. Final speed holds. The first velocity is fixed to the measured one.
Separate measurement mistakes from acceleration, turn, contact, release or restart.
Use the measured speed trend. If no braking cue, do not stop by default. Do not copy
a corrected historical velocity into the current state. Cite the observation or residual
that warrants keeping or changing this trajectory. This proposal gets no historical score."""


def reconsider(context,model,state,obs,horizon,n,decision,policy,adapter,work,valid,reference):
    selected=context["selected"]
    items=context["candidates"]
    incumbent=next(c for c in items if c["id"]==selected)
    if not (decision["accepted"] or context["reason"]=="motion_fallback" or
            (incumbent["early_stop"] and not context["motion"]["observed_braking"])
            or context["status"]=="invalid_hypotheses"):
        return
    prompt=messages(obs,horizon,policy,GUIDE,motion_only=True,anchor=model.state.palm_px)
    audit=json.loads((work/"history_initial.json").read_text(encoding="utf8"))
    fields=("id","rule","score","path_px","tail_px","unsupported_stop","cut_penalty")
    payload=dict(current=state.model_dump(),motion=context["motion"],history=decision,
                 support=audit["support"],observed=audit["tracked_px"],original=audit["projected_px"],
                 provisional={k:incumbent.get(k) for k in fields},reason=context["reason"],
                 contacts=incumbent["geometry"]["interaction"]["events"][:12])
    prompt[1]["content"].append(dict(type="text",text=json.dumps(payload,allow_nan=False)))

    def check(obj):
        if not obj.replace:
            return None
        rule=Rule(segments=obj.segments)
        if len(rule.segments)<2 or rule.segments[-1].end_s>horizon+1e-7:
            raise ValueError("Use at least two distinct phases within the horizon.")
        targets=np.array([s.target_px_s for s in rule.segments])
        if (np.linalg.norm(targets,axis=1).max()>2*max(obs.frames.shape[1:3]) or
                np.max(np.linalg.norm(targets-targets[0],axis=1))<1):
            raise ValueError("Targets must vary and respect the speed limit.")
        return rule

    try:
        response,rule=ask(adapter,work,"replan",prompt,Replan,check,retries=0)
    except PredictionFailure as exc:
        context["replan"]=dict(outcome="invalid",error=str(exc)[:300])
        return
    audit=context["replan"]=dict(provisional=selected,evidence=response.evidence,outcome="kept")
    if rule is None:
        return
    item=dict(id="replan",rule=rule.model_dump(),origin="cut_only",score=None,evidence=response.evidence)
    items.append(item)
    try:
        result=rollout(model,state,rule,obs,horizon,n)
        item["peak_px_s"]=check_path(result,obs)
    except ValueError as exc:
        item["forecast_error"]=str(exc)[:350]
        audit["outcome"]="unsafe"
        return
    item.update(geometry=result[1][-1],trace_px=result[2].round(4).tolist())
    assess(item,result,context["motion"])
    if not geometry_ok(item["geometry"],reference):
        item["geometry_rejected"]=True
        audit["outcome"]="geometry"
    elif item["cut_penalty"]>incumbent["cut_penalty"] or item["unsupported_stop"]:
        audit["outcome"]="inconsistent_with_cut"
    elif not context["motion"]["reliable"] and item["fallback_cost"]>incumbent["fallback_cost"]+5:
        audit["outcome"]="unsupported_excursion"
    elif np.max(np.linalg.norm(result[2]-valid[selected][2][2],axis=1))<1.:
        audit["outcome"]="duplicate"
    else:
        valid["replan"]=(rule,0.,result)
        audit["outcome"]="accepted"
        context.update(selected="replan",reason="cut_replan")

