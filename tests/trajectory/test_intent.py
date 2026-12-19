import json
from types import SimpleNamespace
import pytest
from trajectory_harness import intent,dev20
from trajectory_harness.loop import POLICY
from .test_base import observed,read,Fake

def test_binding_and_short_sentence(tmp_path):
    rows=[dict(r,cut=r["prefix_frames"]-1) for r in read(dev20.FILE)["selected"]]
    cues=intent.instructions(rows)
    assert len(cues)==20
    path=tmp_path/"labels.json"
    for k,v in [("id",rows[1]["id"]),("cut",-1),("sha256","bad"),("instruction","机械臂向左。速度10。")]:
        group=read(intent.FILE)
        group[0][k]=v
        path.write_text(json.dumps(group),encoding="utf8")
        with pytest.raises(ValueError):
            intent.instructions(rows,path)

def test_only_change_is_command():
    obs=observed()
    ref=intent.make_prompt(obs,.5,POLICY,"")
    for row in read(intent.FILE):
        value=row["instruction"]
        p=intent.make_prompt(obs,.5,POLICY,value)
        assert p[1]["content"].pop()==dict(type="text",text=value)
        assert p==ref and row["id"] not in str(p)

@pytest.mark.parametrize("blind,bad",[(False,False),(True,False),(False,True)])
def test_boundary(tmp_path,blind,bad):
    from trajectory_harness.loop import predict
    line="" if blind else "机械臂往左侧横移。"
    seen=[]
    class Client(Fake):
        def generate(self,role,messages,schema,max_tokens,budget,seed):
            if role!="continuation":
                assert not line or line not in str(messages)
                return super().generate(role,messages,schema,max_tokens,budget,seed)
            seen.append(seed)
            assert "replan" not in self.calls
            assert not line or str(messages).count(line)==1
            assert "history_initial" not in str(messages)
            return SimpleNamespace(content=json.dumps(dict(segments=[dict(end_s=0.8 if bad else .2,
                target_px_s=[-2,0])])),metadata={},cached=False,prompt_tokens=1,completion_tokens=1)
    predict(observed(),.5,tmp_path,Client(),instruction=line)
    c=read(tmp_path/"history"/"candidates.json")
    assert c["condition"]["instruction"]==line
    if bad:
        assert c["condition"]["outcome"]=="fallback" and seen==[0,1]
        assert c["selected"]==c["provisional"]
    else:
        assert c["selected"]==("blind" if blind else "instructed") and seen==[0]
        assert c["candidates"][-1]["score"] is None
