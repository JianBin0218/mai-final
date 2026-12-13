"""Check shared gate decisions and attribute reference-polarity changes on matched turns."""
from collections import Counter
from itertools import combinations
import sys

from trace_cost import read,digest
from intake import OUT
from grade_packets import literal_bit
import json


def write_fixed(path,obj):
    if path.exists():assert read(path)==obj
    else:
        stage=path.with_suffix(".part")
        stage.write_text(json.dumps(obj,indent=2)+"\n")
        stage.replace(path)


def signature(r):
    return (r["action"],r["ref"],tuple(r.get("facts",[])))


def records(model):
    p=OUT/model/"sessions.jsonl"
    assert digest(p)==read(OUT/model/"trace_audit.json")["sessions_sha256"]
    items={}
    for case in map(json.loads,p.read_text().splitlines()):
        rows={(x["history"],x["arm"]):x for x in case["rows"]
              if x["history"] in ("human","native") and x["seed"]==17 and x["arm"] in ("fact","listen")}
        assert len(rows)==4 and case["key"] not in items
        items[case["key"]]=rows
    assert len(items)==432
    return items


def summarize(model):
    cpu={r["key"]:r["decisions"]["full"] for r in read(OUT/"components_test.json")["rows"]}
    labels={r["key"]:r for r in read(OUT/"complete_source_audit.json")["rows"]}
    cases=records(model)
    assert set(cases)==set(cpu)
    counts=Counter();polarity=Counter();scopes=Counter()
    for k,rs in cases.items():
        h=rs["human","fact"]; n=rs["native","fact"]; base=rs["human","listen"]
        counts["cpu_gpu_decision_citations_agree"]+=signature(cpu[k])==signature(h)
        if k not in labels:continue
        scopes[h["action"],n["action"]]+=1
        if h["action"]==n["action"]=="reuse":
            counts["same_answer_given_both_reuse"]+=h["reply"].strip().casefold()==n["reply"].strip().casefold()
        if labels[k]["uncomplicated"]:
            truth=int(labels[k]["meaning"]=="yes")
            hit=h["action"]=="reuse"
            assert h["action"] in ("read","reuse","clarify")
            polarity[hit,"n"]+=1
            polarity[hit,"fact"]+=int(literal_bit(h["reply"])==truth)
            polarity[hit,"listen"]+=int(literal_bit(base["reply"])==truth)
    obj=dict(sessions_sha=digest(OUT/model/"sessions.jsonl"),cpu_sha=digest(OUT/"components_test.json"),
             n=len(cases),acoustic=len(labels),checks=dict(counts),
             acoustic_transitions=[dict(human=a,native=b,n=v) for (a,b),v in sorted(scopes.items())],
             human_polarity=[dict(reused=h,n=polarity[h,"n"],cached_policy=polarity[h,"fact"],listen=polarity[h,"listen"]) for h in (False,True)])
    write_fixed(OUT/model/"shared_gate.json",obj);print(obj)


def compare():
    models=("voxtral","qwen","dasheng")
    data={m:records(m) for m in models}
    results=[]
    for a,b in combinations(models,2):
        assert set(data[a])==set(data[b])
        for h in ("human","native"):
            identical=joint=replies=reads=0
            for k in data[a]:
                x,y=(data[m][k][h,"fact"] for m in (a,b))
                identical+=signature(x)==signature(y)
                if x["action"]==y["action"]=="reuse":
                    joint+=1;replies+=x["reply"]==y["reply"]
                if x["action"]==y["action"]=="read":reads+=1
            results.append(dict(models=[a,b],history=h,n=len(data[a]),identical_action_citations=identical,
                                joint_reuse=joint,identical_reused_replies=replies,joint_read=reads))
    write_fixed(OUT/"cross_reader_gate.json",dict(inputs={m:digest(OUT/m/"sessions.jsonl") for m in models},rows=results))


if __name__=="__main__":
    if sys.argv[1]=="compare":compare()
    else:summarize(sys.argv[1])
