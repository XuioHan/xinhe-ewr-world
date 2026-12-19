from collections import Counter
from types import SimpleNamespace
import json

import numpy as np

from trajectory_harness.dev20 import FILE, sample
from trajectory_harness.evidence import GUIDES, extract
from .test_base import Fake, observed, read


def test_disjoint_manifest():
    m=read(FILE)
    ids=[r["id"] for r in m["selected"]]
    assert len(set(ids))==len(ids)==20 and not set(ids).intersection(m["excluded"])
    assert all(r["split"]=="train" for r in m["selected"])
    assert Counter(i.split("_traj")[0] for i in ids)==dict(stanford_fetch=15,stanford_franka=5)
    extra=[dict(id=i,split="train") for i in m["excluded"]]+[dict(id="stanford_fetch_traj99999",split="validation")]
    assert {r["id"] for r in sample(extra+m["selected"],m["excluded"])}==set(ids)


def test_bad_evidence_does_not_break_a_valid_reply():
    obj={"cue":"palm","evidence_summary":{"confidence":7}}
    r={}
    extract("update_state",obj,r)
    assert obj=={"cue":"palm"} and r["evidence_status"]=="invalid"


def test_full_audit_and_no_gt_leak(tmp_path,monkeypatch):
    import scripts.run_sol_video as runner
    obs=observed()
    class Audited(Fake):
        def generate(self,role,messages,schema,max_tokens,budget,seed):
            assert not (tmp_path/"trial"/"posthoc.json").exists()
            assert "ground_truth" not in str(messages)
            if role=="query_body_map":
                assert "evidence_summary" not in schema["properties"]
                return SimpleNamespace(content=json.dumps(dict(query_body_map=["palm"]*len(obs.xy[-1]))),
                                       cached=False,metadata={},prompt_tokens=1,completion_tokens=1)
            rep=super().generate(role,messages,schema,max_tokens,budget,seed)
            assert role in GUIDES and "evidence_summary" in schema["required"]
            obj=json.loads(rep.content)
            obj["evidence_summary"]=dict(observation="平移",assumption="匀速",alternative="减速",
                    falsifier="位移减小",uncertainty="手指遮挡",confidence="medium")
            rep.content=json.dumps(obj)
            return rep
    api=Audited()
    monkeypatch.setattr(runner,"inputs",lambda *args:(obs,.5,.1,None))
    monkeypatch.setattr(runner,"compare",lambda *args:None)
    monkeypatch.setattr(runner,"reference",lambda *args:(np.array([.1,.2]),obs.xy[-2:],obs.frames[-2:]))
    args=(tmp_path,[dict(id="trial")],api,SimpleNamespace())
    r=runner.batch(*args)["trial"]
    case=tmp_path/"trial"
    assert r["status"]=="ok"
    audit=read(case/"evidence.json")
    assert audit["stages"]["build"][0]["evidence_summary"]["confidence"]=="medium"
    assert "evidence_summary" not in read(case/"history"/"build_accepted.json")
    post=read(case/"posthoc.json")
    assert len(post["scores"])>=3 and post["gap_256px"]>=-1.e-6
    assert np.isclose(post["scores"][post["selected"]],r["selected"]["ade_256px"])
    assert "平移" in (tmp_path/"review.md").read_text(encoding="utf-8-sig")
    count=len(api.calls)
    runner.batch(*args)
    assert len(api.calls)==count

