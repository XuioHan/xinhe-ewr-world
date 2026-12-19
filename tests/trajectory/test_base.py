import json
from types import SimpleNamespace

import numpy as np
import pytest

from trajectory_harness.dynamics import Model, Rule, State, integrate, rollout
from trajectory_harness.loop import fit, predict, split_prefix
from trajectory_harness.tracking import observe_frames
from trajectory_harness.forecast import project_tracks
from trajectory_harness.history import palm_tracks


def scene():
    return dict(camera=dict(target=[0,0,.12],distance=1.5,azimuth=90,elevation=-90,fovy=55),
                floor_color=[.3,.3,.3],
                bodies=[dict(name="palm",shape="box",size=[.06,.04,.02],color=[1,1,1],
                             poses=[dict(t=0,xyz=[0,0,.12])]),
                        dict(name="finger",shape="box",size=[.01,.03,.02],color=[1,1,1],
                             poses=[dict(t=0,xyz=[.05,.07,.12])]),
                        dict(name="toy",shape="capsule",size=[.03,.055],color=[1,0,0],
                             poses=[dict(t=0,xyz=[-.4,.2,0],rpy=[90,0,0])])])


def rule(gain):
    return dict(gain=gain,damping_per_s=0,turn_deg_s=0,turn_delay_s=0)


def observed():
    pattern = np.random.default_rng(44).integers(0,255,(80,104,3),dtype=np.uint8)
    return observe_frames(np.stack([np.roll(pattern,3*i,axis=1) for i in range(6)]),np.arange(6)*.1)


class Fake:
    model="fixture"
    max_cost_usd=1.
    def __init__(self, gain=1.0):
        self.calls=[]
        self.gain=gain

    def generate(self,role,messages,schema,max_tokens,budget,seed):
        self.calls.append(role)
        if role=="replan":
            answer=dict(replace=False,segments=[],evidence="No phase change")
        elif role=="hypotheses":
            assert sum(p["type"]=="image_url" for p in messages[1]["content"])==4
            answer=dict(candidates=[
                dict(evidence="brake",segments=[dict(end_s=.1,target_px_s=[0,0]),
                                               dict(end_s=.4,target_px_s=[0,0])]),
                dict(evidence="reverse",segments=[dict(end_s=.1,target_px_s=[-30,0]),
                                                  dict(end_s=.4,target_px_s=[-20,0])])])
        elif role=="choose_future":
            choices=json.loads(messages[1]["content"][-1]["text"])["shortlist"]
            answer=dict(candidate_id=choices[0]["id"],evidence="recent velocity")
        elif role=="revise":
            answer=dict(rule=rule(self.gain),diagnosis="Constant displacement.")
        else:
            parts=messages[1]["content"]
            assert sum(p["type"]=="image_url" for p in parts)==(4 if role=="build" else 6)
            assert "measured_velocity" not in str(parts) and "query_xy" not in str(parts)
            state=dict(palm_px=[50,40],velocity_px_s=[30,0],cue="horizontal")
            if role=="build":
                answer=dict(scene=scene(),state=state,rule=rule(.2),
                            rigid_group=["palm","finger"],supported=["toy"])
            else:
                answer=state
        return SimpleNamespace(content=json.dumps(answer),cached=False,metadata={},prompt_tokens=1,completion_tokens=1)


def read(path):
    return json.loads(path.read_text())


def test_no_tail_query_leakage():
    obs=observed()
    orig,ts=split_prefix(obs)
    obs.frames[-2:]=0
    obs.xy[:]=999
    other,_=split_prefix(obs)
    np.testing.assert_allclose(orig.xy,other.xy,equal_nan=True)
    np.testing.assert_allclose(ts,[.1,.2])
    assert orig.times[-1]==0


def test_damping_and_delayed_turn():
    r=Rule(**rule(1))
    np.testing.assert_allclose(integrate(r,[10,0],[.1,.2]),[[1,0],[2,0]])
    r.damping_per_s=3
    assert 0<integrate(r,[10,0],[.2])[0,0]<2
    r.damping_per_s=0
    r.turn_deg_s=180
    r.turn_delay_s=.1
    a,b=integrate(r,[10,0],[.1,.6])
    np.testing.assert_allclose(a,[1,0])
    assert b[1]>0


def test_loop_and_actual_render(tmp_path):
    obs=observed()
    api=Fake()
    predict(obs,.5,tmp_path,api)
    assert api.calls==["build","hypotheses","revise","update_state","replan"]
    decision=read(tmp_path/"history"/"selection.json")
    assert decision["accepted"]
    old,new=[tmp_path/"forecasts"/key for key in ("before","selected")]
    p,q=[read(d/"world_program.json") for d in (old,new)]
    assert p["state"]==q["state"] and p["rule"]["gain"]==.2 and q["rule"]["gain"]==1.
    assert read(new/"ewr.json")["bodies"][2]["poses"][0]["xyz"][2]==pytest.approx(.03)
    assert (new/"prediction.mp4").stat().st_size>0
    traj=np.load(new/"palm_trace.npz")["palm_px"]
    np.testing.assert_allclose(traj[-1]-traj[0],[15,0],atol=1e-6)


def test_reject_bad_revision(tmp_path):
    _,r,decision=fit(observed(),Fake(2.),tmp_path)
    assert not decision["accepted"] and r.gain==.2


def test_missing_tracks_do_not_trigger_revision(tmp_path):
    obs=observed()
    obs.frames[-2:]=0
    api=Fake()
    _,_,decision=fit(obs,api,tmp_path)
    assert decision["reason"]=="insufficient_tracks" and api.calls==["build","hypotheses"]


def test_only_initial_pose_allowed():
    x=scene()
    x["bodies"][0]["poses"].append(dict(t=.2,xyz=[0,0,.1]))
    with pytest.raises(ValueError,match="one pose"):
        Model(scene=x,state=State(palm_px=(50,40),velocity_px_s=(10,0),cue="test"),
              rule=rule(1),rigid_group=["palm"],supported=["toy"])


def test_invalid_rule_keeps_original(tmp_path):
    class Malformed(Fake):
        def generate(self,role,*args,**kwargs):
            reply=super().generate(role,*args,**kwargs)
            if role=="revise":
                bad=json.loads(reply.content)
                bad["scene"]=scene()
                reply.content=json.dumps(bad)
            return reply
    _,r,decision=fit(observed(),Malformed(),tmp_path)
    assert decision["reason"]=="invalid_revision" and r.gain==.2


def test_floor_contact_preserves_finger_offset():
    obs=observed()
    state=State(palm_px=(52,40),velocity_px_s=(0,120),cue="down")
    world=scene()
    world["camera"]["elevation"]=-40
    model=Model(scene=world,state=state,rule=rule(1),rigid_group=["palm","finger"],supported=["toy"])
    pred,prepared,_=rollout(model,state,model.rule,obs,.5,48)
    assert prepared[-1]["floor_clamped_knots"]>0
    palm,finger=pred.bodies[:2]
    for a,b in zip(palm.poses,finger.poses):
        assert a.xyz[2]>=.02-1e-9
        np.testing.assert_allclose(np.subtract(b.xyz,a.xyz),[.05,.07,0],atol=1e-8)


@pytest.mark.parametrize("count",[1,3,6])
def test_dynamic_mapping(count):
    from trajectory_harness.mapping import mapping_contract
    m=mapping_contract(["palm","toy"],count)
    field=m.model_json_schema()["properties"]["query_body_map"]
    assert field["maxItems"]==field["minItems"]==count
    assert set(field["items"]["enum"])=={"palm","toy","floor"}
    assert m(query_body_map=["palm"]*count).query_body_map==["palm"]*count
    for bad in [["toy"]*(count+1),["palm"]*(count-1),["wrong"]*count]:
        with pytest.raises(ValueError):
            m(query_body_map=bad)
    assert "attachments" not in str(Model.model_json_schema())
    assert "query_body_map" not in str(State.model_json_schema())


def test_partial_patch_preserves_valid_model(tmp_path):
    class Broken(Fake):
        def generate(self,role,messages,schema,max_tokens,budget,seed):
            reply=super().generate(role,messages,schema,max_tokens,budget,seed)
            if role=="build":
                obj=json.loads(reply.content)
                if seed==0:
                    obj["rule"]["gain"]=50
                else:
                    assert list(schema["properties"])==["rule"]
                    obj={"rule":rule(.2)}
                reply.content=json.dumps(obj)
            return reply
    model,_,_=fit(observed(),Broken(),tmp_path)
    assert model.rule.gain==.2 and model.scene.bodies[0].name=="palm"
    assert read(tmp_path/"build_1.json")["requested_fields"]==["rule"]


def test_map_failure_and_retry_only_map(tmp_path,monkeypatch):
    import scripts.run_sol_video as runner
    obs=observed()
    calls=[]
    class Mapper(Fake):
        def generate(self,role,messages,schema,max_tokens,budget,seed):
            if role!="query_body_map":
                return super().generate(role,messages,schema,max_tokens,budget,seed)
            calls.append(seed)
            assert list(schema["properties"])==["query_body_map"]
            assert "ground_truth" not in str(messages)
            folder=tmp_path/"sample"/"forecasts"/"selected"
            assert (folder/"prediction.mp4").exists() and (folder/"ewr.json").exists()
            n=len(obs.xy[-1])
            if seed==1:
                assert f"exactly {n} names, got 1" in messages[-1]["content"]
            data={"query_body_map":["palm"]*(1 if seed<2 else n)}
            return SimpleNamespace(content=json.dumps(data),cached=False,metadata={},prompt_tokens=1,completion_tokens=1)
    api=Mapper()
    monkeypatch.setattr(runner,"inputs",lambda *args:(obs,.5,.1,None))
    monkeypatch.setattr(runner,"compare",lambda *args:None)
    monkeypatch.setattr(runner,"reference",lambda *args:(np.array([.1,.2]),obs.xy[-2:],obs.frames[-2:]))
    args=(tmp_path,tmp_path,dict(id="sample"),api,SimpleNamespace())
    first=runner.episode(*args)
    assert first["status"]=="invalid_mapping" and first["prediction_status"]=="ok"
    previous=list(api.calls)
    assert runner.episode(*args)==first and calls==[0,1]
    repaired=runner.episode(*args,retry_invalid=True)
    assert repaired["status"]=="ok" and previous==api.calls and calls==[0,1,2]
    assert runner.episode(*args,retry_invalid=True)==repaired and calls==[0,1,2]
    assert list((tmp_path/"sample").glob("failed_*.json"))


def test_failed_state_retry_reuses_build(tmp_path,monkeypatch):
    import scripts.run_sol_video as runner
    class Broken(Fake):
        def generate(self,role,messages,schema,max_tokens,budget,seed):
            reply=super().generate(role,messages,schema,max_tokens,budget,seed)
            if role=="update_state" and seed<2:
                reply.content="{}"
            return reply
    obs=observed()
    api=Broken()
    monkeypatch.setattr(runner,"inputs",lambda *args:(obs,.5,.1,None))
    args=(tmp_path,tmp_path,dict(id="sample"),api,SimpleNamespace())
    result=runner.episode(*args)
    assert result["status"]=="invalid_prediction" and result["failed_stage"]=="update_state"
    runner.restart_failed(tmp_path/"sample",result)
    predict(obs,.5,tmp_path/"sample",api)
    assert api.calls.count("build")==1 and api.calls.count("revise")==1
    assert api.calls.count("update_state")==3
    assert read(tmp_path/"sample"/"history"/"update_state_2.json")["seed"]==2


def test_legacy_invalid_recovery_without_ownership_guess(tmp_path):
    from trajectory_harness.recovery import import_episode
    from trajectory_harness.requests import PendingCall
    from trajectory_harness.forecast import save_json
    source=tmp_path/"old"
    new=tmp_path/"new"/"case"
    new.mkdir(parents=True)
    clip=tmp_path/"clips"
    old=source/"case"/"history"
    old.mkdir(parents=True)
    for part in (source/"clips"/"case",clip):
        part.mkdir(parents=True)
        (part/"prefix.mp4").write_bytes(b"fixture")
    original=dict(scene=scene(),state=dict(palm_px=[50,40],velocity_px_s=[30,0],
                  attachments=["palm","finger"],cue="1=palm 2=floor"),rule=rule(.2),
                  rigid_group=["palm","finger"],supported=["toy"])
    record=dict(error="Use exactly 6 valid body names or floor in numbered order.",
                response=json.dumps(original))
    save_json(old/"build_0.json",record)
    obs=observed()
    info=import_episode(source,new,clip,obs)
    assert info["stages"]=={"build":"build_0.json"}
    assert read(old/"build_0.json")==record
    assert "attachments" not in read(new/"history"/"build_accepted.json")["state"]
    assert not (new/"query_body_map.json").exists()
    with pytest.raises(PendingCall,match="hypotheses"):
        fit(obs,None,new/"history")
    (clip/"prefix.mp4").write_bytes(b"different")
    with pytest.raises(ValueError,match="Prefix bytes"):
        import_episode(source,new,clip,obs)
