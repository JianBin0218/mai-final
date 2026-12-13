"""Reassess the attribution of lost full credit using separately scored reference, answer and scope."""
from collections import Counter, defaultdict
from statistics import mean
import json
import sys

from changed_replies import compare_graders
from component_contrasts import ci
from intake import OUT
from shared_gate import write_fixed
from trace_cost import digest, read


def summarize(rows):
    if not rows:return dict(n=0)
    deltas={}
    for judge in ("codex","phi"):
        bins=defaultdict(list)
        for row in rows:bins[row["stratum"]].append(row[judge])
        vals=[v for vs in bins.values() for v in vs]
        deltas[judge]=dict(gained=vals.count(1),lost=vals.count(-1),delta=mean(vals),paired_interval=list(map(float,ci(bins))))
    transitions=Counter((r["codex"],r["phi"]) for r in rows)
    return dict(n=len(rows),reads=sum(r["read"] for r in rows),phi_route_fully=sum(r["route_grade"]=="fully" for r in rows),
        phi_replay_fully=sum(r["replay_grade"]=="fully" for r in rows),deltas=deltas,
        paired_grades=[dict(codex=a,phi=b,n=n) for (a,b),n in sorted(transitions.items())])


def run(model):
    p=OUT/model
    scores=read(p/"grades.json");assert scores["input_sha256"]==digest(p/"grade_input.jsonl")
    graded={r["id"]:r for r in scores["scores"]}
    sessions=p/"sessions.jsonl";trace=read(p/"trace_audit.json")
    assert digest(sessions)==trace["sessions_sha256"]
    idx=read(p/"grade_index.json");assert idx["stamp"]==trace["stamp"]
    byindex={(r["key"],r["row"]):r for r in idx["rows"]}
    manual={r["key"]:r for r in read(p/"changed_reply_semantics.json")["cases"]}
    joint={r["key"]:r for r in read(OUT/"route_agreement_all.json")["cases"]}
    assert manual.keys()==joint.keys()
    cases={}
    for c in map(json.loads,sessions.read_text().splitlines()):
        k=c["key"]
        if k not in manual:continue
        r=manual[k];pair={x["arm"]:(i,x) for i,x in enumerate(c["rows"])
            if x["arm"] in ("fact","listen") and x["history"]=="human" and x["seed"]==17}
        a,b=[byindex[k,pair[m][0]] for m in ("fact","listen")]
        assert a["reference"]==b["reference"] and a["context"] is None and b["context"] is None
        ga,gb=[graded[x["answer"]] for x in (a,b)]
        d=int(ga["label"]=="fully")-int(gb["label"]=="fully")
        if not r["same"]: assert r["a"]==a["answer"] and r["b"]==b["answer"]
        src=joint[k]
        cases[k]=dict(stratum=r["stratum"],first=src["first"],second=src["second"],codex=r["full_credit_change"],phi=d,
            read=pair["fact"][1]["encoded"],route_grade=ga["label"],replay_grade=gb["label"],
            reference=graded[a["reference"]]["label"],stable=ga["both_orders_agree"] and gb["both_orders_agree"])
    assert cases.keys()==manual.keys()
    groups={"all":list(cases.values()),"random":[r for r in cases.values() if r["stratum"]=="probability"]}
    for lab in ("DETAIL","REUSE","NEW","UNCLEAR"):
        groups["both_"+lab]=[r for r in cases.values() if r["first"]==lab and r["second"]=="AUDIO/"+lab]
    groups["both_require_audio"]=[r for r in cases.values() if r["first"] in ("DETAIL","NEW") and r["second"] in ("AUDIO/DETAIL","AUDIO/NEW")]
    result={}
    for k,rows in groups.items():
        result[k]=dict(all=summarize(rows),determinate=summarize([r for r in rows if r["reference"]=="determinate"]),
                       determinate_order_stable=summarize([r for r in rows if r["reference"]=="determinate" and r["stable"]]))
    write_fixed(p/"independent_outcomes.json",dict(inputs={name:digest(p/name) for name in ("sessions.jsonl","grades.json","grade_index.json","changed_reply_semantics.json")},
        scope=digest(OUT/"route_agreement_all.json"),cases=cases,groups=result))
    compare_graders(model)
    from context_validity import compare as compare_context
    compare_context(model)
    from context_audit.summary import compare as compare_review
    compare_review(model)
    for key in ("all","both_DETAIL","both_REUSE"):print(model,key,result[key]["all"])


if __name__=="__main__":run(sys.argv[1])
