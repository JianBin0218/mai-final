"""Blind source and answer meaning review for binary transfer. Estimate paired differences by video."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from statistics import mean

from experiment import HERE, read, sealfile, sha, sources
from component_contrasts import ci


def identities():
    samples,dialogs=sources()
    review=read(HERE/"prefix_review.json")
    assert review["sample_sha"]==sha(HERE/"sample.json")
    eligible={}
    for r,s in zip(review["rows"],samples,strict=True):
        assert r["key"]==s["key"]
        if (r["domain"],r["form"],r["route"])==("AUDIO","BINARY","REUSE"):
            turns=dialogs[s["release_id"]]
            eligible[r["key"]]=(s,turns,r)
    return eligible


def source_sheet():
    for k,(s,turns,r) in identities().items():
        t=turns[s["turn"]]
        print(k,t["question"],"|",t["answer"])
        for i in r["support"]:
            p=turns[i-1];print(" ",p["question"],"|",p["answer"])


def opaque(k,reply):
    return hashlib.sha256(json.dumps([k,reply],ensure_ascii=False).encode()).hexdigest()[:16]


def answer_sheet(eligible):
    pred=read(HERE/"predictions.json")
    assert pred["prefix_review_sha"]==sha(HERE/"prefix_review.json")
    assert {r["key"] for r in pred["rows"]}==set(eligible)
    packets={}
    for r in pred["rows"]:
        k=r["key"];s,turns,_=eligible[k];question=turns[s["turn"]]["question"]
        for v in r["by_source"].values():
            for tag in ("free","restricted","corrected","masked","masked_free"):
                reply=v[tag];code=opaque(k,reply)
                pair=(question,reply)
                if code in packets:assert packets[code]==pair
                packets[code]=pair
    return packets


def rows(name):
    with (HERE/name).open() as f:return list(csv.DictReader(f))


def evaluate():
    eligible=identities();packets=answer_sheet(eligible)
    source=rows("source_review.csv");ref={r["key"]:r for r in source}
    assert set(ref)==set(eligible) and len(ref)==len(source)
    assert all(r["polarity"] in ("yes","no","uncertain") and r["agreement"] in ("consistent","conflict","uncertain") and r["note"] for r in source)
    review=rows("meaning_review.csv");meaning={r["id"]:r["polarity"] for r in review}
    assert len(review)==len(meaning) and set(meaning)==set(packets)
    assert set(meaning.values())<={"yes","no","uncertain"}
    pred=read(HERE/"predictions.json")["rows"]
    report=[];pairs=[]
    for cohort in ("consistent","all_determinate","all_eligible"):
        for support in ("oracle","rank2"):
            for method in ("free","restricted","corrected","masked","masked_free","yes","no"):
                group=defaultdict(list);cells=Counter();conf=Counter()
                for r in pred:
                    k=r["key"];g=ref[k]
                    if cohort=="consistent" and g["agreement"]!="consistent":continue
                    if g["polarity"]=="uncertain" and cohort!="all_eligible":continue
                    v=r["by_source"][support]
                    outcome=method if method in ("yes","no") else meaning[opaque(k,v[method])]
                    baseline=meaning[opaque(k,v["free"])]
                    target=g["polarity"]
                    # For the all-eligible sensitivity count uncertain references as unevaluable, not abstention hits.
                    if target=="uncertain":
                        cells["ungradable"]+=1;continue
                    hit=int(outcome==target);base=int(baseline==target)
                    conf[target+"/n"]+=1;conf[target+"/hits"]+=hit
                    cells.update(dict(n=1,candidate=hit,free=base,wins=int(hit>base),losses=int(hit<base),abstains=int(outcome=="uncertain")))
                    group[r["stratum"]].append(hit-base)
                    pairs.append(dict(cohort=cohort,support=support,method=method,key=k,target=target,output=outcome,free=baseline))
                if not group:continue
                delta=(cells["candidate"]-cells["free"])/cells["n"]
                lo,hi=ci(group)
                report.append(dict(cohort=cohort,support=support,method=method,counts=cells,by_polarity=conf,
                                   delta=delta,lo=float(lo),hi=float(hi)))
    obj=dict(reviewed_prefixes=144,eligible=len(eligible),distinct_answers=len(meaning),
             source_coverage=dict(Counter(r["agreement"]+"/"+r["polarity"] for r in source)),
             inputs={n:sha(HERE/n) for n in ("sample.json","prefix_review.json","predictions.json","source_review.csv","meaning_review.csv")},
             summaries=report,pairs=pairs)
    sealfile(HERE/"results.json",obj)
    for r in report:
        if r["cohort"]=="consistent" and r["support"]=="oracle":
            print(r["method"],dict(r["counts"]),r["delta"],r["lo"],r["hi"],dict(r["by_polarity"]))


if __name__=="__main__":
    import sys
    mode=sys.argv[1]
    if mode=="sources":source_sheet()
    elif mode=="answers":
        for code,(question,reply) in sorted(answer_sheet(identities()).items()):
            print(code,question,"|",reply)
    elif mode=="report":evaluate()
    else:raise ValueError(mode)
