import json
import numpy as np
import pytest

from trajectory_harness.dynamics import Model, State, Rule, rollout
from trajectory_harness.loop import predict
from trajectory_harness.landmarks import track_anchor, measure, reference_push, compare_event
from trajectory_harness.palm_review import palm_review
from trajectory_harness.plans import Proposals, validate_plans
from trajectory_harness.selection import rank, motion_evidence, assess
from trajectory_harness.pushing import movable_names
from trajectory_harness.dev20 import FILE
from .test_base import observed, scene, Fake, read


def test_multichannel_motion_and_missing_data():
    xy=np.array([[5,5],[12,5],[5,5],[5,5],[12,5],[20,5]],float)
    times=np.arange(6)*.1
    m=measure(xy+4,xy,times,192,144)
    assert m["ade_256px"]==0 and m["direction_cosine"]==pytest.approx(1)
    assert all(event["status"]=="hit" for event in m["events"].values())
    xy[-1]=np.nan
    partial=measure(np.zeros_like(xy),xy,times,192,144)
    assert partial["fde_256px"] is None and partial["visible"]==4
    assert partial["events"]["turn"]["status"]=="unknown"
    assert compare_event(None,.2,False)["status"]=="unknown"
    assert compare_event(.1,.4,True)["status"]=="timing"


def test_motion_cue_needs_proximity():
    palm=np.array([[0.,0],[6,0],[12,0]])
    times=[0,.1,.2]
    assert reference_push(palm,palm+10,times)==(.1,True)
    assert reference_push(palm,palm+100,times)==(None,True)


def test_anchor_reacquires_after_occlusion():
    rng=np.random.default_rng(1)
    a=rng.normal(100,30,(90,100)).astype("float32")
    xy,s=track_anchor(np.stack([a,a*0,np.roll(a,16,axis=1)]),np.array([40.,45.]))
    assert np.isnan(xy[1]).all() and s[1]==0 and s[2]>=2
    np.testing.assert_allclose(xy[2],[56,45])


def test_weak_fallback_not_first_candidate():
    c=[dict(id="original",score=None,fallback_cost=48),dict(id="glide",score=None,fallback_cost=4)]
    assert rank(c)==([],"glide","motion_fallback")


def test_braking_is_checked_against_motion_and_contact():
    state=State(palm_px=[50,40],velocity_px_s=[60,0],cue="moving")
    def evaluate(center,events):
        info=dict(identity="consistent",track=dict(complete=True,centers_px=[[38,40],[44,40],[center,40]],
                 steps=[dict(dt_s=.1,quality="agreement")]*2))
        cue=motion_evidence(state,info)
        c=dict(geometry=dict(interaction=dict(events=events)),score=3.)
        t=np.linspace(0,.5,51)
        assess(c,(None,[None,None,t],np.column_stack([np.minimum(t,.1)*40,t*0])),cue)
        return c
    assert evaluate(50,[])["rank_cost"]>3
    assert evaluate(46,[])["rank_cost"]==3
    assert evaluate(50,[dict(kind="push",time_s=.1)])["rank_cost"]==3


def test_push_release_and_static_furniture():
    world=scene()
    world["bodies"][0]["poses"][0]["xyz"]=[0,0,.021]
    world["bodies"][2].update(shape="box",size=[.04,.04,.03],poses=[dict(t=0,xyz=[.18,0,.03])])
    s=State(palm_px=[51.5,39.5],velocity_px_s=[40,0],cue="push")
    law=Rule(segments=[dict(end_s=.2,target_px_s=[40,0]),dict(end_s=.3,target_px_s=[-40,0])])
    model=Model(scene=world,state=s,rule=law,rigid_group=["palm"],supported=["toy"])
    pred,prep,_=rollout(model,s,law,observed(),.5,48)
    ev=prep[-1]["interaction"]["events"]
    assert {"contact","push","release","coast"}<={e["kind"] for e in ev}
    x=np.array([p.xyz[0] for p in pred.bodies[-1].poses])
    assert x[-1]>x[0] and min(np.diff(x))>=0 and np.diff(x)[-1]<np.diff(x).max()
    assert len(model.scene.bodies[-1].poses)==1
    immobile=model.model_copy(update=dict(movable=[]))
    assert len(rollout(immobile,s,law,observed(),.5,48)[0].bodies[-1].poses)==1
    assert movable_names(model.model_copy(update=dict(supported=["Tray","tabletop","toy"])))==["toy"]


def test_all_duplicate_phases_rejected():
    q=Proposals(candidates=[dict(evidence="model",segments=[
           dict(end_s=.1,target_px_s=v),dict(end_s=.5,target_px_s=v)]) for v in ([30,0],[0,0])])
    with pytest.raises(ValueError,match="vary"):
        validate_plans(q,State(palm_px=[30,40],velocity_px_s=[30,0],cue="move"),.2,.5,104)


@pytest.mark.parametrize("ok",[True,False])
def test_replan_follows_history_and_never_claims_a_score(tmp_path,ok):
    class Rev(Fake):
        def generate(self,role,messages,schema,max_tokens,budget,seed):
            reply=super().generate(role,messages,schema,max_tokens,budget,seed)
            if role=="replan":
                assert self.calls.index("revise")<self.calls.index("update_state")<self.calls.index(role)
                assert "ground_truth" not in str(messages) and "manual_palm" not in str(messages)
                assert "diagnosis" in str(messages)
                reply.content=json.dumps(dict(replace=True,evidence="change",segments=[
                    dict(end_s=.1,target_px_s=[30,0]),dict(end_s=.5 if ok else 1,target_px_s=[12,12])]))
            return reply
    predict(observed(),.5,tmp_path,Rev())
    pool=read(tmp_path/"history/candidates.json")
    assert not any(x["id"]=="replan" for x in read(tmp_path/"history/committed.json")["candidates"])
    if ok:
        assert pool["selected"]=="replan" and pool["candidates"][-1]["score"] is None
        assert read(tmp_path/"forecasts/selected/world_program.json")["elapsed_s"]==0
    else:
        assert pool["replan"]["outcome"]=="invalid" and pool["selected"]==pool["provisional"]


def test_frozen_manual_labels(tmp_path):
    plan=read(FILE)["selected"]
    for r in plan:
        row=dict(id=r["id"],sha256=r["sha256"],cut=r["prefix_frames"]-1)
        fake=dict(times_s=(np.arange(6)*.1).tolist(),palm="P",
                  reference=dict(P=dict(reference=[[0,0]]*6,predicted={"selected":[[0,0]]*6})))
        result=palm_review(tmp_path,row,fake)
        assert result["runs"]["selected"]["ade_256px"]==result["runs"]["stationary"]["ade_256px"]
    with pytest.raises(ValueError,match="cut"):
        palm_review(tmp_path,dict(row,cut=99),fake)

