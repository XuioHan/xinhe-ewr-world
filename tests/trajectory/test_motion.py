import json
import numpy as np
import pytest

from trajectory_harness.dynamics import Rule, State, integrate
from trajectory_harness.identity import estimate, combine, rigid_step
from trajectory_harness.loop import fit,predict
from .test_base import Fake, observed, read, rule


def state(pos=(50,40),v=(30,0)):
    return State(palm_px=pos,velocity_px_s=v,cue="palm at jaw bases")


def test_anchor_switch_corrected():
    obs=observed()
    actual,info=estimate(obs,state((80,10)),reference=(50,40))
    assert info["identity"]=="rejected_anchor_switch"
    np.testing.assert_allclose(actual.palm_px,[56,40],atol=.3)
    np.testing.assert_allclose(actual.velocity_px_s,[30,0],atol=.1)


def test_no_manual_point_hint_and_occlusion():
    obs=observed()
    obs.frames[-2:]=0
    actual,info=estimate(obs,state(),reference=(50,40))
    assert info["identity"]=="unverified" and not info["track"]["complete"]
    assert actual.velocity_px_s==(30,0)
    assert info["velocity_mode"]=="sol_only_unconfirmed"


def test_rigid_anchor_and_outlier():
    src=np.array([[5.,0.],[0,8.],[12.,3.],[-6.,-8.],[5.,-4.]])
    center=np.array([2.,-1.])
    dst=(src-center)@np.array([[0.,1.],[-1.,0.]])+center+[4,-2]
    np.testing.assert_allclose(rigid_step(src,dst,center),[4,-2],atol=1e-8)
    assert rigid_step(src[:1],dst[:1],center) is None
    v,reason=combine([30,0],dict(template_px_s=[-170,0],rigid_px_s=None,quality="template"))
    assert reason=="sol_only_unconfirmed"
    np.testing.assert_allclose(v,[30,0])


def test_brake_stop_restart_reverse_and_rebase():
    r=Rule(segments=[dict(end_s=.1,target_px_s=[0,0]),dict(end_s=.2,target_px_s=[0,0]),
                     dict(end_s=.4,target_px_s=[-20,0])])
    x=integrate(r,[20,0],[0,.1,.2,.4,.5])
    np.testing.assert_allclose(x[:,0],[0,1,1,-1,-3],atol=1e-9)
    # The first two segments have already happened, and velocity is measured again.
    y=integrate(r,[0,0],[.2,.3],elapsed=.2)
    np.testing.assert_allclose(y[:,0],[-2,-4],atol=1e-9)
    np.testing.assert_allclose(integrate(r,[10,0],[.1],elapsed=.45),[[1,0]])


def test_reject_invalid_segments():
    a=dict(end_s=.1,target_px_s=[1,0])
    for opts in (dict(segments=[a,a]),dict(segments=[a],gain=.4),dict(segments=[a]*6)):
        with pytest.raises(ValueError):
            Rule(**opts)


def test_initial_velocity_can_be_repaired_separately(tmp_path):
    class Correct(Fake):
        def generate(self,role,messages,schema,max_tokens,budget,seed):
            res=super().generate(role,messages,schema,max_tokens,budget,seed)
            if role=="build":
                obj=json.loads(res.content)
                obj["rule"]=rule(1.)
                obj["state"]["velocity_px_s"]=[-60,0]
                res.content=json.dumps(obj)
            elif role=="revise":
                res.content=json.dumps(dict(rule=rule(1.),initial_velocity_px_s=[30,0],
                                             diagnosis="initial direction was wrong"))
            return res
    _,chosen,decision=fit(observed(),Correct(),tmp_path)
    assert decision["accepted"] and decision["corrected_head_velocity_px_s"]==(30.,0.)
    assert chosen.gain==1.
    assert read(tmp_path/"history_revision.json")["group_metrics"]["ade_256px"]<.001


def test_velocity_residual_never_applied(tmp_path):
    predict(observed(),.5,tmp_path,Fake())
    dec=read(tmp_path/"history"/"selection.json")
    assert dec["accepted"] and dec["transfer"]=="disabled"
    assert dec["before_velocity_px_s"]==dec["selected_velocity_px_s"]


def test_program_propagates_to_render(tmp_path):
    class Program(Fake):
        def generate(self,role,*args,**kwargs):
            res=super().generate(role,*args,**kwargs)
            if role in ("build","revise"):
                obj=json.loads(res.content)
                obj["rule"]=dict(segments=[dict(end_s=.2,target_px_s=[30,0]),
                                            dict(end_s=.4,target_px_s=[0,0]),
                                            dict(end_s=.6,target_px_s=[-30,0])])
                res.content=json.dumps(obj)
            return res
    predict(observed(),.5,tmp_path,Program())
    p=tmp_path/"forecasts"/"selected"
    x=np.load(p/"palm_trace.npz")["palm_px"][:,0]
    assert max(x)>x[0]+2.9 and x[-1]==pytest.approx(x[0]-3.,abs=.01)
    assert (tmp_path/"history"/"identity.png").is_file()
    assert read(p/"world_program.json")["elapsed_s"]==pytest.approx(.2)


def test_conflicting_backward_velocity_without_identity_is_not_applied(monkeypatch):
    import trajectory_harness.identity as identity
    def simulated(frames,times,center):
        if times[0]<times[-1]:
            return dict(complete=False,endpoint_px=None,steps=[dict(quality="lost")])
        step=dict(quality="agreement",template_px_s=[-75.,0.],rigid_px_s=[-76.,0.])
        return dict(complete=True,endpoint_px=[25.,36.],steps=[step])
    monkeypatch.setattr(identity,"follow",simulated)
    monkeypatch.setattr(identity,"template_step",lambda *args:None)
    result,info=estimate(observed(),state(),reference=[50,40])
    assert info["velocity_mode"]=="identity_conflict_fallback"
    assert result==state()


def test_unseen_frames_cannot_change_model_or_head_evidence(tmp_path):
    obs=observed()
    first=tmp_path/"first"
    second=tmp_path/"second"
    first.mkdir()
    second.mkdir()
    fit(obs,Fake(),first)
    obs.frames[-2:]=0
    obs.xy[:]=-77
    fit(obs,Fake(),second)
    for name in ("model.json","head_evidence.json","history_initial_ewr.json","committed.json"):
        assert read(first/name)==read(second/name)
