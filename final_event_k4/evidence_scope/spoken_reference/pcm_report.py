"""Blind replies across readers and reconstruct finite-turn policies from timed arm outcomes."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import numpy as np

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"spoken_repairs"))
sys.path.insert(0,str(D.parent))
from intake_meetings import read,fixed,sha
MODELS=("qwen","dasheng","voxtral")


def bank(available=False, only=None):
    sources={v["key"]:v for v in read(D/"transfer_sample.json")["rows"]}
    with (D/"transfer_review.csv").open() as f:review={v["key"]:v for v in csv.DictReader(f) if v["kind"]!="exclude"}
    packets={};banks={}
    stamp=hashlib.sha256((sha(D/"pcm_media.json")+sha(D/"transfer_sample.json")+sha(D/"PCM.md")+sha(D/"pcm_eval.py")).encode()).hexdigest()
    for model in MODELS:
        if only and model!=only:continue
        path=D/f"pcm_{model}.json"
        if available and not path.exists():continue
        data=read(path);assert data["stamp"]==stamp and data["model"]==model
        rows={}
        for case in data["results"]:
            k=case["key"];assert k not in rows
            arms={};rows[k]=arms
            for r in case["answers"]:
                item=dict(question=sources[k]["query"]["text"],target=review[k]["target_or_reason"],reply=r["reply"])
                ident=hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()[:16]
                assert ident not in packets or packets[ident]==item
                packets[ident]=item;arms[r["arm"]]=dict(id=ident,**r)
            assert set(arms)=={"prefix","previous","actual","shifted"}
        assert set(rows)==set(review);banks[model]=rows
    return dict(sorted(packets.items())),banks


def report(mode,model_name=None):
    assert mode in ("unreviewed","pack","one","report")
    if mode=="one":assert model_name in MODELS
    packets,banks=bank(available=mode=="unreviewed",only=model_name)
    if mode=="unreviewed":
        path=D/"pcm_grades.csv"
        seen=set()
        if path.exists():
            with path.open() as f:seen={r["key"] for r in csv.DictReader(f)}
        for k,v in packets.items():
            if k not in seen:print(k,v["question"],v["target"],v["reply"],sep=" | ")
        return
    if mode!="one":fixed(D/"pcm_blind.json",packets)
    if mode=="pack":
        print(len(packets),"unique masked replies")
        return
    with (D/"pcm_grades.csv").open() as f: reviewed=list(csv.DictReader(f))
    grade={r["key"]:r["verdict"] for r in reviewed}
    assert len(grade)==len(reviewed) and packets.keys()<=grade.keys()
    if mode!="one":assert grade.keys()==packets.keys()
    assert set(grade.values())<={"full","partial","wrong","abstain"}
    routes=read(D/"transfer_results.json")["rows"];out={}
    for model,rows in banks.items():
        out[model]={}
        for category in ("reference","repetition","all"):
            keys=sorted(k for k,r in routes.items() if category=="all" or r["kind"]==category)
            arms={};out[model][category]=arms
            for policy in ("prefix","previous","actual","shifted","learned","surface"):
                counts=Counter();times=[];wait=[];gaps=defaultdict(list)
                for k in keys:
                    c=routes[k]
                    arm=("actual" if c["route"][policy] else "previous") if policy in ("learned","surface") else policy
                    selected=rows[k][arm];ok=int(grade[selected["id"]]=="full")
                    counts[grade[selected["id"]]]+=1
                    counts["requests"]+=int(arm=="actual");counts["bytes"]+=selected["bytes"]
                    counts["reads"]+=selected["reads"];counts["blocks"]+=selected["blocks"]
                    times.append(selected["ms"]);wait.append(c["conditions"]["actual"]["wait"] if arm=="actual" else 0)
                    gaps[c["meeting"]].append([ok-int(grade[rows[k][b]["id"]]=="full") for b in ("previous","actual")])
                rooms=list(gaps);ns=np.array([len(gaps[g]) for g in rooms])
                sums=np.array([np.sum(gaps[g],axis=0) for g in rooms])
                ix=np.random.default_rng(2026).integers(0,len(rooms),(10000,len(rooms)))
                ds=sums[ix].sum(1)/ns[ix].sum(1)[:,None]
                arms[policy]=dict(n=len(keys),counts=counts,mean_reader_ms=statistics.mean(times),
                                  mean_human_wait_seconds=statistics.mean(wait),rooms=len(rooms),
                                  contrasts={b:dict(delta=sums[:,j].sum().item()/len(keys),ci=np.quantile(ds[:,j],[.025,.975]).tolist())
                                             for j,b in enumerate(("previous","actual"))})
    if mode=="one":
        fixed(D/f"pcm_summary_{model_name}.json",dict(input=sha(D/f"pcm_{model_name}.json"),rows=out[model_name],
              grades={k:grade[k] for k in packets}))
        return
    for model in MODELS:
        previous=D/f"pcm_summary_{model}.json"
        if previous.exists():
            interim=read(previous)
            assert interim["input"]==sha(D/f"pcm_{model}.json") and interim["rows"]==out[model]
            assert all(grade[k]==v for k,v in interim["grades"].items())
    fixed(D/"pcm_summary.json",dict(inputs={k:sha(D/f"pcm_{k}.json") for k in MODELS},grade=sha(D/"pcm_grades.csv"),rows=out))

if __name__=="__main__":
    report(*sys.argv[1:])
    if sys.argv[1] in ("one","report"):
        from recovery import run as recover
        for model in (MODELS if sys.argv[1]=="report" else [sys.argv[2]]):recover(model)
    if sys.argv[1]=="report":
        from requester_report import run
        run("pcm")
