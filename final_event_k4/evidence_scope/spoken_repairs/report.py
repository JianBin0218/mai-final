"""Blind semantic review using the pre-model auditory target and paired uncertainty by meeting."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from statistics import mean,median
import sys

import numpy as np
from intake_meetings import HERE, read, sha, fixed

ARMS=("request","last_transcript","full_transcript","asr_matched","asr_shifted","matched","shifted")
MODELS=("voxtral","qwen","dasheng")


def bank(available=False,models=MODELS):
    records=read(HERE/"windows.json")["cases"]
    gold={r["key"]:r for r in records}
    packets={};joins=[]
    expected=hashlib.sha256((sha(HERE/"windows.json")+sha(HERE/"asr.json")+sha(HERE/"evaluate_spoken.py")).encode()).hexdigest()
    for m in models:
        path=HERE/(m+".json")
        if available and not path.exists():continue
        data=read(path)
        assert data["model"]==m and {r["key"] for r in data["results"]}==set(gold)
        assert data["stamp"]==expected and len(data["results"])==len(gold)
        for case in data["results"]:
            k=case["key"];r=gold[k]
            assert case["stamp"]==expected and sorted(a["arm"] for a in case["answers"])==sorted(ARMS)
            for a in case["answers"]:
                cue=dict(question=r["question"],target=r["reference"],answer=a["reply"])
                id=hashlib.sha256(json.dumps([k,cue],sort_keys=True).encode()).hexdigest()[:20]
                if id in packets:assert packets[id]==cue
                packets[id]=cue
                joins.append(dict(key=k,meeting=r["meeting"],model=m,arm=a["arm"],id=id,ms=a["ms"],reads=a["audio_reads"]))
    return packets,joins


def clustered(pairs):
    sums=[sum(p) for p in pairs.values()]
    ns=[len(p) for p in pairs.values()]
    rng=np.random.default_rng(2026)
    ix=rng.integers(0,len(ns),(10000,len(ns)))
    sampled=np.asarray(sums)[ix].sum(1)/np.asarray(ns)[ix].sum(1)
    low,high=np.quantile(sampled,[.025,.975])
    return dict(n=sum(ns),meetings=len(ns),delta=sum(sums)/sum(ns),lo=float(low),hi=float(high))


def main(mode):
    models=(sys.argv[2],) if mode=="one" else MODELS
    assert set(models)<=set(MODELS)
    packets,joins=bank(available=mode=="unreviewed",models=models)
    if mode=="unreviewed":
        path=HERE/"reply_review.csv"
        seen=set()
        if path.exists():
            with path.open() as f:seen={r["id"] for r in csv.DictReader(f)}
        for k,v in sorted(packets.items()):
            if k not in seen:print(k,v["question"],v["target"],v["answer"],sep=" | ")
        return
    if mode=="pack":
        fixed(HERE/"blind.json",dict(items=[dict(id=k,**p) for k,p in sorted(packets.items())]))
        print(len(packets),"blinded unique responses");return
    if mode=="show":
        for k,v in list(sorted(packets.items()))[int(sys.argv[2]):int(sys.argv[3])]:
            print(k,v["question"],"|",v["target"],"|",v["answer"])
        return
    with (HERE/"reply_review.csv").open() as f: review=list(csv.DictReader(f))
    by={r["id"]:r["grade"] for r in review}
    assert len(by)==len(review) and set(packets)<=set(by) and set(by.values())<={"supported","partial","conflict","nonanswer"}
    if mode!="one":assert set(by)==set(packets)
    reports=[]
    for m in models:
        sub=[r for r in joins if r["model"]==m]
        base={r["key"]:r for r in sub if r["arm"]=="matched"}
        for arm in ARMS:
            group=[r for r in sub if r["arm"]==arm]
            metrics=defaultdict(lambda:defaultdict(list))
            for x in group:
                b=base[x["key"]];g=x["meeting"]
                metrics["fully_supported"][g].append(int(by[x["id"]]=="supported")-int(by[b["id"]]=="supported"))
                metrics["latency_ms"][g].append(x["ms"]-b["ms"])
            reports.append(dict(model=m,arm=arm,grades=dict(Counter(by[x["id"]] for x in group)),
                                audio_reads=sum(x["reads"] for x in group),mean_ms=mean(x["ms"] for x in group),
                                median_ms=median(x["ms"] for x in group),paired_against_matched={k:clustered(v) for k,v in metrics.items()}))
    if mode=="one":
        name=models[0]
        fixed(HERE/("report_"+name+".json"),dict(input=sha(HERE/(name+".json")),grades={k:by[k] for k in sorted(packets)},summaries=reports))
        print(name,len(packets),"reviewed responses on",len({r["key"] for r in joins}),"requests")
        return
    for name in models:
        early=HERE/("report_"+name+".json")
        if early.exists():
            rec=read(early);assert rec["input"]==sha(HERE/(name+".json"))
            assert rec["summaries"]==[r for r in reports if r["model"]==name]
            assert all(by[k]==v for k,v in rec["grades"].items())
    fixed(HERE/"report.json",dict(inputs={m:sha(HERE/(m+".json")) for m in MODELS},review_sha=sha(HERE/"reply_review.csv"),
                                summaries=reports))
    print(len(reports),"speech repair conditions")


if __name__=="__main__":main(sys.argv[1])
