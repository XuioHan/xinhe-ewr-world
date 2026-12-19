"""Public, concise evidence summaries. They never become executable fields."""
import json
from typing import Literal
from pydantic import Field, ValidationError
from .schema import Contract
from .forecast import save_json

GUIDES={
    "continuation":"Briefly state visible support and uncertainty for the continuation.",
    "replan":"Identify a specific measured residual and explain its relevance at the cut.",
    "build":"Identify the palm landmark, measured displacement with frame times, and any assumed contact.",
    "hypotheses":"Distinguish plans by a visible cue. In each candidate.evidence give a short testable prediction and a falsifying observation.",
    "revise":"Cite a specific measured residual or score. Name the changed parameter or explain why it is unchanged.",
    "update_state":"Identify the last reliable landmark and the frame interval supporting its velocity. Note possible occlusion or identity switch.",
    "choose_future":"Compare the chosen ID with the strongest alternative, citing observed motion or a supplied score."
}
STAGES={"continuation":"未来运动预测","build":"场景与运动建模","hypotheses":"候选假设","revise":"历史修正",
        "update_state":"切点状态","choose_future":"候选选择","replan":"切点再建模"}
LABELS={"observation":"观测依据","assumption":"关键假设","alternative":"其他可能",
        "falsifier":"可推翻假设的观测","uncertainty":"局限","confidence":"自评置信度"}


class Evidence(Contract):
    observation: str = Field(min_length=1,max_length=240)
    assumption: str = Field(min_length=1,max_length=180)
    alternative: str = Field(min_length=1,max_length=180)
    falsifier: str = Field(min_length=1,max_length=180)
    uncertainty: str = Field(min_length=1,max_length=180)
    confidence: Literal["low","medium","high"]


def add_evidence(role,prompt,schema):
    if role not in GUIDES:
        return prompt,schema
    schema=dict(schema,required=[*schema.get("required",[]),"evidence_summary"],properties={**schema["properties"],"evidence_summary":Evidence.model_json_schema()})
    note=(" Include a concise public evidence_summary in Chinese, with one short factual sentence per field. "
          "Separate observed facts from assumptions. Use only the supplied observations. "
          "If support is absent, state that explicitly. No private thoughts or step-by-step reasoning. "
          +GUIDES[role])
    return [dict(prompt[0],content=prompt[0].get("content","")+note),*prompt[1:]],schema


def extract(role,data,record):
    if role not in GUIDES or not isinstance(data,dict):
        return
    raw=data.pop("evidence_summary",None)
    if raw is None:
        record["evidence_status"]="missing"
        return
    try:
        parsed=Evidence.model_validate(raw)
    except ValidationError:
        record["evidence_status"]="invalid"
    else:
        record.update(evidence_status="ok",evidence_summary=parsed.model_dump())


def read(path):
    return json.loads(path.read_text(encoding="utf8")) if path.is_file() else {}


def summarize(folder,result):
    hist=folder/"history"
    stages={}
    for role in STAGES:
        attempts=[]
        for file in sorted(hist.glob(role+"_[0-9]*.json"),key=lambda p:int(p.stem.rsplit("_",1)[1])):
            r=read(file)
            attempts.append(dict(file=file.name,**{k:r[k] for k in
                ("evidence_status","evidence_summary","error","normalization","seed") if k in r}))
        if attempts:
            stages[role]=attempts
    pool=read(hist/"candidates.json") or read(hist/"validation.json") or read(hist/"committed.json")
    fields=("id","evidence","score","ade","fde","tail_px","cut_penalty","rank_cost","fallback_cost","unsupported_stop","validation_error","forecast_error","geometry_rejected")
    candidates=[{k:c[k] for k in fields if k in c} for c in pool.get("candidates",[])]
    after=read(folder/"posthoc.json")
    for c in candidates:
        c["suffix_ade"]=after.get("scores",{}).get(c["id"])
    s=read(hist/"selection.json")
    comparison={k:result.get(k,{}).get("ade_256px") for k in
                ("history_initial","history_revision","before","selected")}
    landmark=read(folder/"landmarks.json")
    chosen=landmark.get("runs",{}).get("selected",{})
    record=dict(id=folder.name,status=result["status"],stages=stages,manual=result.get("manual_palm",{}),
                palm=chosen.get(landmark.get("palm"),{}),
                objects={k:v for k,v in chosen.items() if k!=landmark.get("palm")},
                contact_log=read(folder/"forecasts"/"selected"/"report.json").get("geometry",{}).get("interaction",{}).get("events",[]),
                candidates=candidates,decision=s.get("future"),diagnosis=s.get("diagnosis"),
                revision=s.get("reason"),guard=s.get("guard"),choice_evidence=(pool.get("replan") or {}).get("evidence") or pool.get("choice_evidence"),
                ade=comparison,visible=result.get("selected",{}).get("visible"),
                error=result.get("error"),next_stage=result.get("next_stage"))
    save_json(folder/"evidence.json",record)
    return record


def text(v):
    if v is None:
        return "—"
    if isinstance(v,float):
        return f"{v:.2f}"
    return str(v).replace("\n"," ").replace("|","／").replace("<","＜").replace(">","＞").replace("[","［")


def report(out,records,total):
    lines=["# Sol v1.4 Intent20 实验记录","",f"已记录 {len(records)}/{total} 条。置信度是模型自评。ADE 越低越好，缺失值不计作零。","",
           "|轨迹|状态|历史原始 → 修正候选|正式对照 → 最终|选中方案|有效点时刻|",
           "|---|---|---|---|---|---|"]
    detail=[]
    for r in records.values():
        a=r["ade"]
        future=r["decision"] or {}
        main=f'{text(a["before"])} → {text(a["selected"])}'
        history=f'{text(a["history_initial"])} → {text(a["history_revision"])}'
        lines.append(f'|{r["id"]}|{r["status"]}|{history}|{main}|{text(future.get("selected"))}|{text(r["visible"])}|')
        detail.extend(["","## "+r["id"],""])
        if future.get("condition"):
            instruction=future["condition"]
            detail.extend(["动作指令　"+text(instruction["instruction"] or "无指令对照"),"","执行结果　"+text(instruction["outcome"]),""])
        if r["error"] or r["next_stage"]:
            detail.extend([text(r["error"] or r["next_stage"]),""])
        if r["manual"]:
            vals=r["manual"]
            label=vals["selected"]
            detail.extend(["人工估读掌心位移 ADE（对照、最终、静止）　"+" / ".join(text(vals[k]["ade_256px"]) for k in ("before","selected","stationary")),
                           "","人工参考转向、停止、再启动　"+" / ".join(x["status"] for x in label["events"].values()),""])
        if r["palm"]:
            m=r["palm"]
            detail.extend([f'独立掌心跟踪　{m["visible"]}/{m["total"]}　ADE {text(m["ade_256px"])}　终点误差 {text(m["fde_256px"])}　方向余弦 {text(m["direction_cosine"])}',
                           "", "转向、停止、再启动　"+" / ".join(x["status"] for x in m["events"].values()),"",
                           "再建模前初选　"+text(future.get("provisional"))+"　再建模　"+text((future.get("replan") or {}).get("outcome")),""])
            detail.extend(["- "+text(k)+"　跟踪 "+str(v["visible"])+"/"+str(v["total"])+"　位移 ADE "+text(v["ade_256px"])+"　推移线索 "+v["push_proxy"]["status"] for k,v in r["objects"].items()])
            detail.extend(["","模拟接触事件　"+text(r["contact_log"]),""])
        for role,attempts in r["stages"].items():
            detail.extend(["### "+STAGES[role],""])
            for attempt in attempts:
                detail.append("- "+attempt["file"]+"　"+text(attempt.get("error") or "结构与执行检查通过"))
                for k,v in attempt.get("evidence_summary",{}).items():
                    detail.append("  - "+LABELS[k]+"　"+text(v))
                if not attempt.get("evidence_summary"):
                    detail.append("  - 无可用补充说明，原回复保留在阶段记录中。")
            detail.append("")
        if r["candidates"]:
            detail.extend(["### 前缀评分与最终选择","","|方案|回测分|切点罚分|弱跟踪代价|后段路程 px|后缀 ADE（事后）|可检验依据|过滤原因|","|---|---|---|---|---|---|---|---|"])
            for c in r["candidates"]:
                why=c.get("forecast_error") or c.get("validation_error") or ("几何退化" if c.get("geometry_rejected") else None)
                detail.append(f'|{c["id"]}|{text(c.get("score"))}|{text(c.get("cut_penalty"))}|{text(c.get("fallback_cost"))}|{text(c.get("tail_px"))}|{text(c.get("suffix_ade"))}|{text(c.get("evidence"))}|{text(why)}|')
            detail.extend(["", "历史修正判定　"+text(r["revision"])+"　"+text(r["diagnosis"]),"",
                           "切点风险　"+text((r["guard"] or {}).get("risk")),"",
                           "最终选择　"+text(future.get("selected"))+"　"+text(future.get("reason"))+"　"+text(r["choice_evidence"]),""])
    path=out/"review.md"
    tmp=out/"review.md.tmp"
    tmp.write_text("\n".join(lines+detail)+"\n",encoding="utf-8-sig")
    tmp.replace(path)

