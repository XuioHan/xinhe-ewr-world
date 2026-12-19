"""Commit hypotheses before observing the validation tail. Rank before evaluation."""
import json
import numpy as np
from pydantic import Field
from .schema import Contract
from .dynamics import Rule, Segment, integrate, rollout
from .forecast import messages, save_json, PredictionFailure
from .requests import ask
from .guard import check_path
from .selection import motion_evidence,assess,rank,geometry_ok
from .replan import reconsider
from .intent import condition


class Hypothesis(Contract):
    evidence: str = Field(min_length=1, max_length=260)
    segments: list[Segment] = Field(min_length=2, max_length=5)


class Proposals(Contract):
    candidates: list[Hypothesis] = Field(min_length=2, max_length=3)


class Choice(Contract):
    candidate_id: str = Field(min_length=1, max_length=32)
    evidence: str = Field(min_length=1, max_length=320)


PROPOSE = """Generate two or three distinct executable gripper palm motion hypotheses.
The clock RESTARTS at each observation anchor (t=0), using its measured starting velocity.
Each policy will be run first from the last frame shown and later from a new measurement.
Prefer three behaviorally different alternatives. Include a sustained nonzero plan
when motion is present. Include a real variation in target velocity rather than
repeating the same target. When supported, model a change in direction or a pause
followed by a restart. At most one all-zero brake. A video ending is NOT a stop cue.
Use only visible evidence. Consider continuation, braking/holding, or a turn/restart
where justified. Put the best-supported plan first. State the cue and uncertainty.
Each plan has 2-5 linearly ramped velocity targets [vx,vy] px/s (right,down).
end_s are deadlines from restart, increasing by >=0.02 s, within the horizon.
Include a target beyond the test window and different early behavior across plans.
A repeated zero target means holding. Last velocity persists. Do not specify a new
initial state. Do not force a reversal without visual evidence."""


def validate_plans(obj, state, span, horizon, size):
    paths = []
    endings=[]
    for item in obj.candidates:
        rule = Rule(segments=item.segments)
        if not span < rule.segments[-1].end_s <= horizon+1e-7:
            raise ValueError("Final target must follow test window and fit forecast horizon.")
        if any(np.linalg.norm(s.target_px_s)>2*size for s in item.segments):
            raise ValueError("Limit target speed to two image widths per second.")
        path = integrate(rule,state.velocity_px_s,np.linspace(0,span,21))
        if any(np.max(np.linalg.norm(path-p,axis=1)) < .5 for p in paths):
            raise ValueError("Plans must differ by at least 0.5 px during the test window.")
        paths.append(path)
        late=integrate(rule,state.velocity_px_s,np.linspace(span,horizon,16))
        endings.append(late-late[0])
    if np.linalg.norm(state.velocity_px_s)>=12:
        if max(np.linalg.norm(x,axis=1).max() for x in endings)<1:
            raise ValueError("Include a sustained alternative beyond the test window.")
        if all(np.linalg.norm(x-endings[0],axis=1).max()<1 for x in endings):
            raise ValueError("Need different motion beyond the test window.")
    if all(len({s.target_px_s for s in x.segments})==1 for x in obj.candidates):
        raise ValueError("At least one plan must vary its target velocity across phases.")
    return obj


def propose(head, model, span, horizon, policy, adapter, work, local_controls):
    # The function has no reference to the final two images or their feature tracks.
    items = [dict(id="original",rule=model.rule.model_dump(),origin="head"),
             dict(id="brake",rule=Rule(segments=[Segment(end_s=max(.02,min(.12,horizon)),
                                                         target_px_s=(0,0))]).model_dump(),origin="restart"),
             dict(id="coast",rule=Rule().model_dump(),origin="restart")]
    status = "local_controls" if local_controls else "short_horizon"
    if not local_controls and horizon >= .04 and horizon > span+1e-7:
        prompt = messages(head,horizon,policy,PROPOSE,motion_only=True)
        prompt[1]["content"].append(dict(type="text", text=json.dumps(dict(
            initial_state=model.state.model_dump(), test_window_s=span, horizon_s=horizon))))
        try:
            proposals,_ = ask(adapter,work,"hypotheses",prompt,Proposals,
                              lambda q: validate_plans(q,model.state,span,horizon,max(head.frames.shape[1:3])))
            for i,p in enumerate(proposals.candidates):
                items.append(dict(id=f"sol_{i+1}",origin="restart",evidence=p.evidence,
                                  rule=Rule(segments=p.segments).model_dump()))
            status="committed"
        except PredictionFailure as exc:
            status="invalid_hypotheses"
            save_json(work/"hypotheses_failure.json",dict(error=str(exc)))
    items.append(dict(id="glide",rule=Rule(damping_per_s=5).model_dump(),origin="restart"))
    result=dict(status=status,candidates=items)
    save_json(work/"committed.json",result)
    return result


def validate_history(pool,model,head,times,truth,historical,enough,work):
    for item in pool["candidates"]:
        try:
            result=rollout(model,model.state,Rule(**item["rule"]),head,float(times[-1]),20)
            audit=historical(model,head,times,truth,result)
            save_json(work/("validation_"+item["id"]+".json"),audit)
            m=audit["group_metrics"]
            item.update(ade=m["ade_256px"],fde=m["fde_256px"],score=None)
            if enough(audit):
                item["score"]=item["ade"]+.25*item["fde"]
        except ValueError as exc:
            item["validation_error"]=str(exc)[:300]
    save_json(work/"validation.json",pool)


CHOOSE = """Choose one candidate_id from the shortlist, using only observed frames and
the supplied historical diagnostics. The cyan ring denotes the earlier palm anchor.
Compare direction, braking time, reversal and contact evidence at the cut. History
repairs concern the past only. No modifying the current state or inventing a new rule.
Original uses the head clock, others restart now. Lower rank_cost is better.
Check observed braking and tail travel. Prefer a supported continuation if there is no
evidence of a stop. No inferred grasp from mere proximity.
Cite a visible cue and explain the choice briefly. Do not infer an unseen command."""


def select_future(model,state,obs,horizon,n,decision,info,policy,adapter,work,local_controls,*,instruction=None):
    pool=json.loads((work/"validation.json").read_text(encoding="utf8"))
    valid={}
    pool["motion"]=motion_evidence(state,info)
    for item in pool["candidates"]:
        if "validation_error" in item:
            continue
        rule=Rule(**item["rule"])
        elapsed=decision["elapsed_s"] if item["origin"]=="head" else 0.
        try:
            result=rollout(model,state,rule,obs,horizon,n,elapsed=elapsed)
            item["peak_px_s"]=check_path(result,obs)
            item["geometry"]=result[1][-1]
            item["trace_px"]=result[2].round(4).tolist()
            assess(item,result,pool["motion"])
            valid[item["id"]]=(rule,elapsed,result)
        except ValueError as exc:
            item["forecast_error"]=str(exc)[:350]
    if not valid:
        save_json(work/"candidates.json",pool)
        raise ValueError("No safe palm path, remeasure the cut state.")
    baseline=next(k for k in ("original","brake","coast",*valid) if k in valid)
    safe=[x for x in pool["candidates"] if x["id"] in valid]
    # Reject new penetrations relative to the guarded control.
    ref=valid[baseline][2][1][-1]
    eligible=[]
    for x in safe:
        geo=x["geometry"]
        if not geometry_ok(geo,ref):
            x["geometry_rejected"]=True
        else:
            eligible.append(x)
    shortlist,chosen,reason=rank(eligible)
    pool.update(baseline=baseline,shortlist=[x["id"] for x in shortlist])
    save_json(work/"candidates.json",pool)
    if len(shortlist)>1 and not local_controls and pool["status"]=="committed":
        # Consult Sol only for genuinely different rollouts within the score margin.
        xy=valid[chosen][2][2]
        if any(np.max(np.linalg.norm(valid[x["id"]][2][2]-xy,axis=1))>.5 for x in shortlist):
            prompt=messages(obs,horizon,policy,CHOOSE,motion_only=True,anchor=model.state.palm_px)
            context=dict(current=state.model_dump(),guard=info["guard"],motion=pool["motion"],
                         history={k:v for k,v in decision.items() if k in
                                  ("elapsed_s","accepted","reason","diagnosis",
                                   "initial_history_ade","revised_history_ade")},
                         shortlist=[{k:v for k,v in x.items() if k not in ("geometry","trace_px")}
                                    for x in shortlist])
            prompt[1]["content"].append(dict(type="text",text=json.dumps(context,allow_nan=False)))
            def allowed(answer):
                if answer.candidate_id not in pool["shortlist"]:
                    raise ValueError("Choose an eligible candidate_id only.")
                return answer.candidate_id
            try:
                reply,chosen=ask(adapter,work,"choose_future",prompt,Choice,allowed,retries=0)
                reason="sol_shortlist"
                pool["choice_evidence"]=reply.evidence
            except PredictionFailure as exc:
                pool["choice_error"]=str(exc)[:300]
                reason="prefix_score_after_invalid_choice"
    pool.update(selected=chosen,reason=reason)
    pool["provisional"]=chosen
    pool["initial_selection_reason"]=reason
    if not local_controls:
        if instruction is None:
            reconsider(pool,model,state,obs,horizon,n,decision,policy,adapter,work,valid,ref)
        else:
            condition(pool,model,state,obs,horizon,n,policy,adapter,work,valid,ref,instruction)
        chosen,reason=pool["selected"],pool["reason"]
    save_json(work/"candidates.json",pool)
    summary=dict(baseline=baseline,selected=chosen,reason=reason,provisional=pool["provisional"],
                 condition=pool.get("condition"),replan=pool.get("replan"),motion=pool["motion"],shortlist=pool["shortlist"],
                 proposal_status=pool["status"],changed=not np.allclose(valid[baseline][2][2],
                                                                       valid[chosen][2][2]))
    return valid[baseline],valid[chosen],summary

