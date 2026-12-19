"""Evaluation-only ownership annotations based strictly on the observed prefix."""
import json
from typing import Literal

import numpy as np
from pydantic import Field, create_model

from .forecast import messages, save_json, project_tracks
from .loop import POLICY
from .requests import ask
from .schema import Contract, Trajectory

GUIDE = """Label the numbered points on the FINAL observed image, in numeric order.
For every dot give its exact body name in query_body_map. Use floor for static background.
Repeat the same name whenever several points are on the same object.
The output array is indexed by query number, not a list of distinct bodies.
Return only query_body_map. Do not describe the assignments in prose."""


def mapping_contract(names,count):
    if count < 1 or not names:
        raise ValueError("Need at least one query and one scene body.")
    allowed = Literal[tuple(dict.fromkeys([*names,"floor"]))]
    return create_model("QueryBodyMap",__base__=Contract,
            query_body_map=(list[allowed], Field(min_length=count,max_length=count,
                            description="One body per numbered dot in order. Duplicates are allowed.")))


def map_queries(folder,obs,api):
    program = json.loads((folder/"forecasts"/"selected"/"world_program.json").read_text(encoding="utf8"))
    names = [body["name"] for body in program["scene"]["bodies"]]
    n = len(obs.xy[-1])
    contract = mapping_contract(names,n)
    context = dict(count=n,body_names=names,
                   queries=[dict(index=i,xy=xy.tolist()) for i,xy in enumerate(obs.xy[-1],1)])
    prompt = messages(obs,0,POLICY,GUIDE)
    prompt[1]["content"].append(dict(type="text",text=json.dumps(context)))
    work = folder/"mapping"
    work.mkdir(exist_ok=True)
    save_json(work/"schema.json",contract.model_json_schema())
    def validate_projection(mapping):
        h,w = obs.frames.shape[1:3]
        for name in ("before","selected"):
            run = folder/"forecasts"/name
            scene = Trajectory.model_validate_json((run/"ewr.json").read_text(encoding="utf8"))
            with np.load(run/"palm_trace.npz") as trace:
                project_tracks(scene,mapping.query_body_map,obs.xy[-1],trace["times"],w,h)
    result,_ = ask(api,work,"query_body_map",prompt,contract,validate_projection)
    save_json(folder/"query_body_map.json",result.model_dump())
    return result.query_body_map
