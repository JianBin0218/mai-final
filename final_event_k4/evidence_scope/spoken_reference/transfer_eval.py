"""Verify frozen discovery scores, then apply identical quote and intent selection to held-out meetings."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

import numpy as np
import torch

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D))
from quote import select,transcripts,read,sha,fixed
from fact_reader import FactReader


def extracts(rows,i,k):
    q=rows[i]
    prior=[r for r in rows[:i] if q["start"]-45<=r["start"] and r["end"]<=q["start"]]
    after=[r for r in rows[i+1:] if q["start"]<=r["start"]<=q["end"]+20][:12]
    actual=select(after,q["speaker"])
    from itertools import groupby
    chunks=[list(g) for _,g in groupby(rows,key=lambda r:r["speaker"])]
    far=[g for g in chunks if max(r["end"] for r in g)<q["start"]-90 or g[0]["start"]>q["end"]+90]
    shifted=min(far,key=lambda g:(abs(len(g)-len(actual)),hashlib.sha256(f"{k}/{g[0]['id']}".encode()).digest()))
    return prior[-9:],dict(previous=select(prior,q["speaker"],True),actual=actual,shifted=shifted)


def predict(model,earlier,q):
    questions=("Is the listener asking to hear what someone just said again?",
               "Is the listener asking the other person to identify a specific referent?")
    earlier=earlier[:]
    while True:
        prefix="Earlier conversation:\n"+"\n".join(r["text"] for r in earlier)+"\nListener asks: "+q["text"]+"\n"
        prompts=[prefix+s+" Answer yes or no." for s in questions]
        if max(len(model.tok.encode(p,verbose=False)) for p in prompts)<=512:break
        earlier.pop(0)
    repeat,identify=model.verifies(prompts)
    return dict(repeat=repeat,identify=identify,learned=int(identify>repeat),
                surface=int(bool(re.search(r"\bwhich\b",q["text"],re.I))))


def reviewed():
    with (D/"transfer_review.csv").open() as f:
        return {r["key"]:r for r in csv.DictReader(f) if r["kind"]!="exclude"}


@torch.inference_mode()
def run():
    for line in (D/"transfer_before.sha256").read_text().splitlines():
        digest,path=line.split();assert sha(Path(path))==digest
    torch.set_num_threads(2);model=FactReader("cpu")
    transcripts_by_meeting=transcripts();original=read(D/"quote_cases.json")
    frozen=read(D/"turn_route.json")["rows"]
    new=reviewed();blind={};results={}
    assert not {k.split("-")[0] for k in original} & {k.split("-")[0] for k in new}
    for k in (*original,*new):
        m,num=k.split("-");rows=transcripts_by_meeting[m]
        i=next(i for i,r in enumerate(rows) if r["id"]==int(num));q=rows[i]
        earlier,options=extracts(rows,i,k);route=predict(model,earlier,q)
        if k in original:
            assert route==frozen[k]
            assert all([r["id"] for r in g]==original[k]["conditions"][name]["segments"] for name,g in options.items())
            continue
        record=dict(route=route,meeting=m,kind=new[k]["kind"],conditions={})
        for name,segments in options.items():
            answer=" ".join(r["text"] for r in segments)
            item=dict(question=q["text"],target=new[k]["target_or_reason"],reply=answer)
            ident=hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()[:16]
            assert ident not in blind or blind[ident]==item
            blind[ident]=item
            record["conditions"][name]=dict(id=ident,segments=[r["id"] for r in segments],words=len(answer.split()),
                wait=max(0,max((r["end"] for r in segments),default=q["end"])-q["end"]) if name=="actual" else 0)
        results[k]=record
    fixed(D/"transfer_blind.json",dict(sorted(blind.items())))
    fixed(D/"transfer_results.json",dict(reproduced=len(original),script=sha(Path(__file__)),
          sample=sha(D/"transfer_sample.json"),review=sha(D/"transfer_review.csv"),rows=results))
    print("Verified original",len(original),"new",len(results),"unique packets",len(blind))


def report():
    records=read(D/"transfer_results.json")["rows"]
    with (D/"transfer_grades.csv").open() as f: grades={r["key"]:r["verdict"] for r in csv.DictReader(f)}
    assert grades.keys()==read(D/"transfer_blind.json").keys() and set(grades.values())<={"full","partial","wrong","abstain"}
    summary={}
    for category in ("reference","repetition","all"):
        summary[category]={}
        group={k:r for k,r in records.items() if category=="all" or r["kind"]==category}
        for policy in ("previous","actual","shifted","surface","learned","oracle"):
            counts=Counter(n=len(group),requests=0,correct=0);contrasts=defaultdict(list);waits=[]
            clustered=defaultdict(list)
            for k,r in group.items():
                options=r["conditions"]
                prev,nxt=[int(grades[options[s]["id"]]=="full") for s in ("previous","actual")]
                if policy in ("previous","actual","shifted"):name=policy
                else:
                    ask=nxt and not prev if policy=="oracle" else r["route"][policy]
                    name="actual" if ask else "previous"
                ok=int(grades[options[name]["id"]]=="full")
                counts["correct"]+=ok;counts["requests"]+=name=="actual";waits.append(options[name]["wait"])
                for base,v in (("previous",prev),("actual",nxt)):contrasts[base].append(ok-v)
                clustered[r["meeting"]].append([ok-prev,ok-nxt])
            # Resample meetings jointly. Repeated questions from one meeting travel together.
            rooms=list(clustered);rng=np.random.default_rng(2026)
            ix=rng.integers(0,len(rooms),size=(10000,len(rooms)))
            sums=np.array([np.sum(clustered[m],axis=0) for m in rooms]);ns=np.array([len(clustered[m]) for m in rooms])
            draw=sums[ix].sum(axis=1)/ns[ix].sum(axis=1)[:,None]
            summary[category][policy]=dict(**counts,meetings=len(rooms),mean_wait=statistics.mean(waits),
                paired={b:dict(gains=v.count(1),losses=v.count(-1),delta=statistics.mean(v),
                               ci=np.quantile(draw[:,j],[.025,.975]).tolist()) for j,(b,v) in enumerate(contrasts.items())})
    fixed(D/"transfer_summary.json",dict(summary=summary,results_sha=sha(D/"transfer_results.json"),grade_sha=sha(D/"transfer_grades.csv")))
    for k,arms in summary.items():print(k,[(m,r["correct"],r["requests"]) for m,r in arms.items()])


if __name__=="__main__":
    if sys.argv[1]=="run":run()
    elif sys.argv[1]=="report":report()
    else:
        for k,v in read(D/"transfer_blind.json").items():print(k,v["question"],v["target"],v["reply"],sep=" | ")
