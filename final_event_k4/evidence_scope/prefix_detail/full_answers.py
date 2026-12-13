"""Apply the sealed main-study reference, context and full-answer grader to the writer intervention."""
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from grade_packets import grade_key
from intake import CACHE,OUT
from shared_gate import write_fixed
from trace_cost import digest,read

MODELS=("qwen","dasheng","voxtral")


def main_grader_stamp():
    parts=[OUT/name for name in ("grade.py","judge_weights.json","grade_packets.py")]
    return hashlib.sha256(b"".join(p.read_bytes() for p in parts)).hexdigest()


def build(models):
    seal=read(HERE/"frozen.json");stamp=digest(HERE/"frozen.json")
    raw=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    items={s["key"]:s for s in read(OUT/"sample.json")["samples"] if s["split"]=="test"}
    bank={};links={}
    def add(kind,**fields):
        key,packet=grade_key(kind,**fields)
        request=dict(id=key,**packet)
        assert bank.setdefault(key,request)==request
        return key
    for model in models:
        data=read(HERE/(model+".json"));assert data["stamp"]==stamp and data["model"]==model
        assert [r["key"] for r in data["rows"]]==seal["keys"]
        links[model]={}
        original=OUT/model/"grade_input.jsonl"
        reference_bank={r["id"] for r in map(json.loads,original.read_text().splitlines())}
        for group in data["rows"]:
            key=group["key"];s=items[key];n=s["turn"];turns=raw[s["release_id"]]
            history=[[r["question"],r["answer"]] for r in turns[:n]];q=turns[n]["question"];ref=turns[n]["answer"]
            source=add("reference",history=history,question=q,reference=ref)
            assert source in reference_bank
            conditions={}
            for c,row in group["conditions"].items():
                actual=row["history"];assert [v[0] for v in actual]==[v[0] for v in history]
                context=add("context",original=history,actual=actual,question=q)
                answers={f"{a['arm']}/{a['seed']}":add("answer",history=history,question=q,reference=ref,response=a["reply"]) for a in row["finals"]}
                assert len(answers)==6
                if c=="brief" and group["baseline"]["same_prefix"]:
                    assert context in reference_bank or actual==history
                    if group["baseline"]["same_final"]==6:
                        assert set(answers.values())<=reference_bank
                conditions[c]=dict(context=context,answers=answers)
            links[model][key]=dict(reference=source,conditions=conditions)
    return bank,links


def grade_all():
    from grade import Grader, GUIDES
    stamp=main_grader_stamp()
    assert stamp==read(HERE/"full_grade_admission.json")["grader"]
    manifest=read(HERE/"full_grade_admission.json");assert digest(HERE/"full_answers.py")==manifest["script"]
    bank,links=build(MODELS)
    root=CACHE.parent/"grades"/stamp
    # Main-study labels are authoritative for any identical packet.
    known={}
    for model in MODELS:
        result=read(OUT/model/"grades.json")
        assert result["grader"]==stamp and result["input_sha256"]==digest(OUT/model/"grade_input.jsonl")
        for r in result["scores"]:
            assert known.setdefault(r["id"],r)==r
    separate=CACHE.parent/"detail_grades"/stamp;separate.mkdir(parents=True,exist_ok=True)
    scores={};net=None
    for task,guide in GUIDES.items():
        ids=sorted((i for i,r in bank.items() if r["task"]==task),
                   key=lambda i:hashlib.sha256(("blind-order/"+i).encode()).hexdigest())
        missing=[i for i in ids if i not in known and not (separate/(i+".json")).exists()]
        if missing and net is None:net=Grader()
        for ix in range(0,len(missing),6):
            batch=[bank[i] for i in missing[ix:ix+6]]
            for request,decision in zip(batch,net.score(batch),strict=True):
                i=request["id"]
                write_fixed(separate/(i+".json"),dict(id=i,task=task,**decision))
        for i in ids:
            if i in known:
                assert read(root/(i+".json"))==known[i]
                row=known[i]
            else:row=read(separate/(i+".json"))
            assert row["id"]==i and row["task"]==task and row["label"] in guide[1]
            scores[i]=row
    assert set(scores)==set(bank)
    write_fixed(HERE/"full_grades.json",dict(grader=stamp,archives={m:digest(HERE/(m+".json")) for m in MODELS},
              main={m:digest(OUT/m/"grades.json") for m in MODELS},reused=len(set(bank)&set(known)),links=links,scores=scores,
              device=os.environ["CUDA_VISIBLE_DEVICES"]))
    print("Full-answer review complete",len(scores),"unique packets",flush=True)


if __name__=="__main__":
    if sys.argv[1]=="inventory":
        bank,links=build([sys.argv[2]])
        print(sys.argv[2],len(links[sys.argv[2]]),"recordings",dict(Counter(p["task"] for p in bank.values())))
    else:
        assert sys.argv[1:]==["phi4_text","full_detail"]
        grade_all()
