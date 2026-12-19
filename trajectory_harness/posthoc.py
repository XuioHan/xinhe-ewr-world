"""Compare already frozen candidate laws *after* official selection and scoring."""
import numpy as np
from .experiment import load
from .dynamics import Model, Rule, State, rollout
from .forecast import project_tracks, save_json
from .evaluation import metrics


def compare_candidates(folder,obs,horizon,owners,ts,truth,official):
    history=folder/"history"
    model=Model(**load(history/"model.json"))
    state=State(**load(history/"cut_state.json"))
    pool=load(history/"candidates.json")
    elapsed=load(history/"selection.json")["elapsed_s"]
    h,w=obs.frames.shape[1:3]
    scores={}
    for c in pool["candidates"]:
        if "trace_px" not in c or c.get("geometry_rejected"):
            continue
        pred,_,trace=rollout(model,state,Rule(**c["rule"]),obs,horizon,max(1,round(96*horizon)),
                             elapsed=elapsed if c["origin"]=="head" else 0.)
        if not np.allclose(trace,c["trace_px"],atol=.00006,rtol=0):
            raise ValueError("Candidate does not reproduce its committed path")
        xy=project_tracks(pred,owners,obs.xy[-1],ts,w,h)
        scores[c["id"]]=metrics(xy,truth,obs.xy[-1],w,h)["ade_256px"]
    selected=pool["selected"]
    if not np.isclose(scores[selected],official,atol=1e-5):
        raise ValueError("Frozen candidate does not reproduce original score")
    best=min(scores,key=scores.get)
    save_json(folder/"posthoc.json",dict(scores=scores,selected=selected,best_after_gt=best,
              gap_256px=official-scores[best],evaluation_only=True))

