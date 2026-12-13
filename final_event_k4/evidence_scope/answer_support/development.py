"""Calibrate an answer-specific cache filter exclusively on old development recordings."""
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from check import D,FactReader,score,decision,torch
from intake import OUT,CACHE
from calibrate import load_review
from sample import rank


def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fixed(p,data):
    if p.exists():assert read(p)==data
    else:
        stage=p.with_suffix(".pending");stage.write_text(json.dumps(data,indent=2)+"\n");stage.replace(p)


def data():
    with (D/"development.csv").open() as f: truth={r["key"]:r for r in csv.DictReader(f)}
    audits=load_review()
    assert set(truth)=={k for k,v in audits.items() if v["form"]=="BINARY" and v["route"]=="REUSE"}
    for k,r in truth.items():
        assert int(audits[k]["fact"]) in list(map(int,r["citations"].split("+")))
    return audits,truth


def fit():
    audits,truth=data()
    src=read(CACHE/"CAP.json");samples={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="dev"}
    torch.set_num_threads(2);model=FactReader("cpu")
    stamp=sha(D/"check.py");dest=CACHE.parent/"answer_support"/stamp/"development";dest.mkdir(exist_ok=True,parents=True)
    scores={}
    for k in sorted(audits):
        s=samples[k];turns=src[s["release_id"]];i=s["turn"]
        p=dest/(k+".json")
        if not p.exists():fixed(p,score(model,[(r["question"],r["answer"]) for r in turns[:i]],turns[i]["question"]))
        scores[k]=read(p)
    def assess(keys,variant,t):
        good=bad=miss=0;per={}
        for k in keys:
            x=decision(scores[k],variant,t);r=truth.get(k)
            ok=bool(x and r and x["answer"]==r["answer"] and set(map(int,r["citations"].split("+")))<=set(x["facts"]))
            good+=ok;bad+=bool(x and not ok);miss+=bool(r and not ok)
            per[k]="correct" if ok else "unsafe" if x else "defer"
        return dict(good=good,unsafe=bad,miss=miss,rows=per)
    def select(keys,variant):
        grid=[0,.25,.5,1,2,4,8,16,1000]
        def value(t):
            a=assess(keys,variant,t);return a["good"]-2*a["unsafe"],-a["unsafe"],a["good"],t
        return max(grid,key=value)
    folds={k:int(rank("calibration/"+k)[:8],16)%5 for k in audits}
    out={}
    for v in ("absolute","attributed"):
        t=select(audits,v);held={}
        for f in range(5):
            a=[k for k in folds if folds[k]!=f];b=[k for k in folds if folds[k]==f]
            cutoff=select(a,v)
            held[str(f)]=dict(threshold=cutoff,**assess(b,v,cutoff))
        out[v]=dict(threshold=t,all_dev=assess(audits,v,t),heldout=held)
    fixed(D/"frozen.json",dict(inputs={str(p):sha(p) for p in (D/"development.csv",D/"development.py",D/"check.py",D/"PROTOCOL.md",
                       OUT/"sample.json",OUT/"fact_reader.py",OUT/"actions.py",OUT/"second_dev.csv",OUT/"calibration_review.csv")},
                       variants=out))
    for v,r in out.items():
        print(v,r["threshold"],{m:sum(a[m] for a in r["heldout"].values()) for m in ("good","unsafe","miss")},flush=True)

if __name__=="__main__":fit()
