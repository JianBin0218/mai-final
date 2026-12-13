"""Pair policies by recording; keep reviewer coverage, history types, sampling, costs and seeds visible."""
import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
from intake import OUT
from replay_attribution import report as report_replay_attribution

ARMS = ("listen", "frozen", "topic", "fact")
SEEDS = (17, 23, 41)


def csv_out(path, rows):
    assert rows
    with path.open("w") as f:
        writer=csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def labels():
    def reviewed(name):
        return {r["key"]:dict(domain=r["domain"],route=r["action"],ref=r["ref"],form=r["form"],
                              facts=[e["row"] for e in r["evidence"]])
                for r in json.loads((OUT/name).read_text())["rows"]}
    manual=reviewed("review_audit_test.json")
    random_audit=reviewed("random_audit.json")
    complete=reviewed("complete_audit.json")
    meanings={r["key"]:r for r in json.loads((OUT/"complete_source_audit.json").read_text())["rows"]}
    assert set(meanings)=={k for k,v in complete.items() if v["domain"]=="AUDIO"}
    for cohort in (manual,random_audit,complete):
        for k,lab in cohort.items():
            m=meanings.get(k)
            if m and m["uncomplicated"]:
                lab["uncomplicated_bit"]=int(m["meaning"]=="yes")
    auto={}
    for r in json.loads((OUT/"structured_test.json").read_text())["rows"]:
        a=r["labels"]
        if a is not None:
            auto[r["key"]]=dict(domain=a["domain"],route=a["route"],ref=a["ref"],form=a["form"],
                                facts=[e["row"] for e in a["evidence"]])
    consensus={k:v for k,v in manual.items() if k in auto and
               all(v[f]==auto[k][f] for f in ("domain","route","form"))}
    return dict(complete_blind_review=complete, independent_audit=manual, full_probability_audit=random_audit, structured_certificates=auto, agreement_only=consensus)


@lru_cache(maxsize=24)
def bootstrap_indices(n,seed):
    return np.random.default_rng(seed).integers(0,n,(10000,n),dtype=np.int16)


def interval(paired,seed=2026):
    n=len(paired)
    if not n:return None,None,None
    values=np.array(paired,dtype=float)
    draws=values[bootstrap_indices(n,seed)].mean(axis=1)
    lo,hi=np.quantile(draws,[.025,.975])
    return float(values.mean()),float(lo),float(hi)


def rates(pred, label, index, grades, history):
    ref=grades[index["reference"]]["label"]
    grade=grades[index["answer"]]["label"]
    valid=label is not None
    audio=valid and label["domain"]=="AUDIO"
    route=label["route"] if valid else None
    action=pred["action"]
    factual=route in ("NEW","DETAIL","REUSE")
    explicit=index["human_bit"] is not None
    compatible=index["context"] is None or grades[index["context"]]["label"]=="compatible"
    read=int(action=="read")
    main=audio and factual and label["form"]=="BINARY" and ref=="determinate" and explicit
    semantic=audio and factual and ref=="determinate"
    open_ok=semantic and label["form"]=="OPEN"
    decision=valid and history=="human"
    facts=set(pred.get("facts",[]))
    return dict(ms=pred["ms"],read=read,encode=int(pred["encoded"]),clarify=int(action=="clarify"),
       source_binary=int(index["model_bit"]==index["human_bit"]) if explicit else None,
       audio_binary=int(index["model_bit"]==index["human_bit"]) if main else None,
       compatible_audio_binary=int(index["model_bit"]==index["human_bit"]) if main and compatible else None,
       human_meaning_binary=int(index["model_bit"]==label["uncomplicated_bit"])
                           if audio and "uncomplicated_bit" in label else None,
       audio_semantic=int(grade=="fully") if semantic else None,
       compatible_audio_semantic=int(grade=="fully") if semantic and compatible else None,
       open_full=int(grade=="fully") if open_ok else None,open_partial=int(grade=="partial") if open_ok else None,
       open_ungradable=int(grade=="ungradable") if open_ok else None,
       compatible=int(compatible),
       ref_correct=int(pred["ref"]==label["ref"]) if decision and audio and label["ref"]>0 and pred["arm"]!="listen" else None,
       grounded_reuse=int(action=="reuse" and set(label["facts"])<=facts)
                      if decision and audio and route=="REUSE" and label["facts"] else None,
       false_reuse=int(action=="reuse") if decision and audio and route in ("DETAIL","NEW") else None,
       unnecessary_read=read if decision and audio and route=="REUSE" else None,
       false_clarify=int(action=="clarify") if decision and audio and factual else None,
       ambiguity_clarify=int(action=="clarify") if decision and route=="UNCLEAR" else None)


def analyze(model):
    folder=OUT/model
    stamp=json.loads((folder/"audit.json").read_text())
    sessions=folder/"sessions.jsonl"
    assert hashlib.sha256(sessions.read_bytes()).hexdigest()==stamp["prediction_sha256"]
    grade_file=json.loads((folder/"grades.json").read_text())
    assert hashlib.sha256((folder/"grade_input.jsonl").read_bytes()).hexdigest()==grade_file["input_sha256"]
    grades={r["id"]:r for r in grade_file["scores"]}
    idx=json.loads((folder/"grade_index.json").read_text())
    assert idx["stamp"]==stamp["stamp"]
    index={(r["key"],r["row"]):r for r in idx["rows"]}
    inputs={r["key"]:r for r in json.loads((OUT/"sample.json").read_text())["samples"] if r["split"]=="test"}
    assessed=labels()
    estimates=defaultdict(dict)
    rollcost=[]
    flow=[]
    for line in sessions.open():
        bundle=json.loads(line);key=bundle["key"];item=inputs[key];stratum=item["stratum"];n=item["turn"]
        selected=[(i,r) for i,r in enumerate(bundle["rows"]) if r["turn"]==n]
        for source,lab in assessed.items():
            gold=lab.get(key)
            if gold is None:
                continue
            info=index[key,selected[0][0]]
            ref=grades[info["reference"]]["label"]
            flow.append(dict(model=model,source=source,key=key,stratum=stratum,domain=gold["domain"],
                             route=gold["route"],form=gold["form"],reference=ref,explicit=info["human_bit"] is not None))
            scopes=["all","domain_"+gold["domain"]]
            if gold["domain"]=="AUDIO":scopes.append("audio_"+gold["route"])
            for i,r in selected:
                values=rates(r,gold,index[key,i],grades,r["history"])
                for scope in scopes:
                    group=(source,stratum,scope,r["history"],r["arm"],r["seed"])
                    estimates[group][key]=values
        # Report all recordings even when no annotation was valid.
        for i,r in selected:
            values=rates(r,None,index[key,i],grades,r["history"])
            group=("all_acoustic_inputs",stratum,"all",r["history"],r["arm"],r["seed"])
            estimates[group][key]=values
        for arm in ARMS:
            seq=[r for r in bundle["rows"] if r["history"]=="rollout" and r["arm"]==arm]
            if seq:
                assert [r["turn"] for r in seq]==list(range(n+1))
                rollcost.append(dict(model=model,key=key,stratum=stratum,arm=arm,turns=n+1,
                                     ms=sum(r["ms"] for r in seq),encodes=sum(r["encoded"] for r in seq),
                                     reads=sum(r["action"]=="read" for r in seq)))
    # Collapsing writer seeds within a recording retains the correct independent unit.
    for g in list(estimates):
        if g[-2:]!=("frozen",17):
            continue
        siblings=[estimates[(*g[:-1],s)] for s in SEEDS if (*g[:-1],s) in estimates]
        if len(siblings)!=len(SEEDS):
            continue
        assert all(set(rows)==set(siblings[0]) for rows in siblings)
        combined={}
        for k,v in siblings[0].items():
            combined[k]={m:statistics.mean(z[k][m] for z in siblings) if v[m] is not None else None for m in v}
        estimates[(*g[:-1],"mean")]=combined
    totals=[];comparisons=[]
    for g,rs in estimates.items():
        source,stratum,scope,hist,arm,seed=g
        for metric in next(iter(rs.values())):
            valid=[k for k,v in rs.items() if v[metric] is not None]
            if not valid:
                continue
            vals=[rs[k][metric] for k in valid]
            row=dict(model=model,assessment=source,stratum=stratum,scope=scope,history=hist,arm=arm,
                     seed=seed,metric=metric,n=len(valid))
            totals.append(dict(**row,mean=statistics.mean(vals),median=statistics.median(vals)))
            opponents = ("listen","frozen","topic") if arm=="fact" else (("listen",) if arm!="listen" else ())
            for base in opponents:
                base_seed="mean" if base=="frozen" and (*g[:4],base,"mean") in estimates and metric!="ms" else 17
                baseline=estimates[(*g[:4],base,base_seed)]
                assert set(rs)==set(baseline)
                joint=[k for k in valid if baseline[k][metric] is not None]
                if not joint:
                    continue
                delta,lo,hi=interval([rs[k][metric]-baseline[k][metric] for k in joint])
                comparisons.append(dict(row,n=len(joint),baseline=base,baseline_seed=base_seed,delta=delta,lo=lo,hi=hi))
    csv_out(folder/"natural_summary.csv",totals)
    csv_out(folder/"paired_policies.csv",comparisons)
    csv_out(folder/"actual_rollout_cost.csv",rollcost)
    csv_out(folder/"coverage.csv",flow)
    report_replay_attribution(model)
    print(model,len(flow),"assessed source memberships;",len(totals),"outcome cells",flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("model");analyze(p.parse_args().model)
