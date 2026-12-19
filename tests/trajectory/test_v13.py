import json
import numpy as np
import pytest

from .test_base import Fake, observed, read, scene
from trajectory_harness.dynamics import Model, State
from trajectory_harness.forecast import PredictionFailure
from trajectory_harness.guard import guard_cut, check_path
from trajectory_harness.loop import predict
from trajectory_harness.requests import ask
from trajectory_harness.plans import Proposals, validate_plans


@pytest.mark.parametrize("extra",[False, True])
def test_scene_wrapper_only_in_single_field_retry(tmp_path,extra):
    class Repair(Fake):
        def generate(self,role,messages,schema,max_tokens,budget,seed):
            reply=super().generate(role,messages,schema,max_tokens,budget,seed)
            obj=json.loads(reply.content)
            if not seed:
                obj["scene"]["bodies"]=[]
            else:
                assert list(schema["properties"])==["scene"]
                obj=scene()
                if extra:
                    obj["state"]={"palm_px":[2,2]}
            reply.content=json.dumps(obj)
            return reply
    prompt=[{},dict(content=[dict(type="image_url")]*4)]
    def run():
        return ask(Repair(),tmp_path,"build",prompt,Model,lambda x:x)
    if extra:
        with pytest.raises(PredictionFailure,match="only the requested"):
            run()
        assert not (tmp_path/"build_accepted.json").exists()
    else:
        model,_=run()
        assert model.state.palm_px==(50,40)
        assert read(tmp_path/"build_1.json")["normalization"]=="wrapped_bare_scene"


def test_weak_velocity_guard_and_late_exit():
    obs=observed()
    raw=State(palm_px=(40,5),velocity_px_s=(-190,-470),cue="weak")
    evidence=dict(identity="unverified",velocity_mode="sol_only_unconfirmed",track=dict(complete=False))
    bounded=guard_cut(raw,evidence,obs,.5)
    assert evidence["guard"]["risk"]==["speed","imminent_exit"]
    assert bounded.velocity_px_s[1]*.15+5>0
    with pytest.raises(ValueError,match="out of frame"):
        check_path((None,[None,None,np.arange(3)*.2],np.array([[40,5],[48,8],[104,10]])),obs)


def test_reject_unobservable_candidate_difference():
    plan=dict(evidence="same so far",segments=[dict(end_s=.2,target_px_s=[0,0]),
                                               dict(end_s=.5,target_px_s=[0,0])])
    other=json.loads(json.dumps(plan))
    other["segments"][1]["target_px_s"]=[60,0]
    obj=Proposals(candidates=[plan,other])
    state=State(palm_px=[20,40],velocity_px_s=[30,0],cue="moving")
    with pytest.raises(ValueError,match="differ"):
        validate_plans(obj,state,.2,.5,104)


@pytest.mark.parametrize("scenario",["valid","invalid_choice","late_exit","invalid_plans"])
def test_candidate_selection_and_render(tmp_path,scenario):
    class Solver(Fake):
        def generate(self,role,messages,schema,max_tokens,budget,seed):
            result=super().generate(role,messages,schema,max_tokens,budget,seed)
            assert "ground_truth" not in str(messages)
            if role=="hypotheses":
                assert self.calls[0]=="build" and "revise" not in self.calls
                q=json.loads(result.content)
                q["candidates"][0]=dict(evidence="coast then turn",segments=[
                    dict(end_s=.2,target_px_s=[30,0]),
                    dict(end_s=.3,target_px_s=[200 if scenario=="late_exit" else -30,0])])
                if scenario=="invalid_plans":
                    q["candidates"]=[]
                result.content=json.dumps(q)
            if role=="choose_future":
                assert "update_state" in self.calls
                result.content=json.dumps(dict(candidate_id="unknown" if scenario=="invalid_choice"
                                               else "sol_1",evidence="reversal cue"))
            return result
    api=Solver()
    predict(observed(),.5,tmp_path,api)
    hist=tmp_path/"history"
    selection=read(hist/"selection.json")
    audit=read(hist/"candidates.json")
    program=read(tmp_path/"forecasts/selected/world_program.json")
    assert program["state"]==read(tmp_path/"forecasts/before/world_program.json")["state"]
    if scenario=="valid":
        assert audit["reason"]=="sol_shortlist" and audit["selected"]=="sol_1"
        assert program["elapsed_s"]==0 and program["rule"]==selection["rule"]
        assert program["rule"]!=selection["history_rule"]
        with np.load(tmp_path/"forecasts/selected/palm_trace.npz") as f:
            assert f["palm_px"][-1,0]==pytest.approx(f["palm_px"][0,0],abs=.01)
    elif scenario=="invalid_choice":
        assert audit["reason"]=="prefix_score_after_invalid_choice" and audit["selected"]=="coast"
    elif scenario=="late_exit":
        assert "sol_1" not in audit["shortlist"]
        assert "out of frame" in audit["candidates"][3]["forecast_error"]
    else:
        assert audit["status"]=="invalid_hypotheses" and audit["selected"]=="coast"
        assert api.calls.count("hypotheses")==2

