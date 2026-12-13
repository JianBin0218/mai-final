"""Pair complete transcript quotes, acoustic answers and fixed acquisition decisions by request."""
from collections import Counter
import csv
from pathlib import Path
import sys
import numpy as np

from pcm_report import bank, read, fixed, sha, D
from budget_control import analyze


def run(model):
    routes=read(D/"transfer_results.json")["rows"]
    media=read(D/"pcm_media.json")
    assert media["stamp"]==sha(D/"transfer_results.json")
    clips={r["key"]:r for r in media["cases"]}
    _,banks=bank(only=model)
    rows=banks[model]
    assert clips.keys()==rows.keys()==routes.keys()
    with (D/"transfer_grades.csv").open() as f:
        quotes={r["key"]:r["verdict"] for r in csv.DictReader(f)}
    with (D/"pcm_grades.csv").open() as f:
        responses={r["key"]:r["verdict"] for r in csv.DictReader(f)}
    trace={}
    for k,r in routes.items():
        assert r["conditions"]["actual"]["segments"] and r["meeting"]==clips[k]["meeting"]
        quote=quotes[r["conditions"]["actual"]["id"]]=="full"
        actual=responses[rows[k]["actual"]["id"]]=="full"
        previous=responses[rows[k]["previous"]["id"]]=="full"
        prefix=responses[rows[k]["prefix"]["id"]]=="full"
        ask=bool(r["route"]["learned"])
        trace[k]=dict(kind=r["kind"],meeting=r["meeting"],segments=r["conditions"]["actual"]["segments"],
                      quote=quote,actual=actual,previous=previous,prefix=prefix,ask=ask,
                      routed=actual if ask else previous)
    result={}
    for kind in ("all","reference","repetition"):
        subset=[c for c in trace.values() if kind=="all" or c["kind"]==kind]
        n=len(subset)
        counts=Counter(n=n)
        grouped={}
        for c in subset:
            q,a,p,h=c["quote"],c["actual"],c["previous"],c["ask"]
            counts["both_full"]+=q and a
            counts["quote_only_full"]+=q and not a
            counts["reader_only_full"]+=a and not q
            counts["neither_full"]+=not q and not a
            counts["acquisition_gains"]+=a and not p
            counts["gains_selected"]+=a and not p and h
            counts["acquisition_losses"]+=p and not a
            counts["losses_selected"]+=p and not a and h
            counts["full_without_waveform_and_with_response"]+=c["prefix"] and a
            counts["full_routed"]+=c["routed"]
            counts["full_previous"]+=p
            counts["full_actual"]+=a
            grouped.setdefault(c["meeting"],[]).append(int(q)-int(a))
        assert counts["gains_selected"]-counts["losses_selected"]==counts["full_routed"]-counts["full_previous"]
        assert counts["acquisition_gains"]-counts["acquisition_losses"]==counts["full_actual"]-counts["full_previous"]
        totals=np.array([sum(v) for v in grouped.values()])
        sizes=np.array([len(v) for v in grouped.values()])
        ix=np.random.default_rng(2026).integers(0,len(sizes),(10000,len(sizes)))
        delta=totals[ix].sum(axis=1)/sizes[ix].sum(axis=1)
        result[kind]=dict(counts=counts,meetings=len(sizes),quote_minus_reader=float(totals.sum()/n),
                          meeting_bootstrap_ci=np.quantile(delta,[.025,.975]).tolist())
    quota=analyze(routes,lambda k,a:trace[k][a])
    assert quota["observed"]==result["all"]["counts"]["full_routed"]
    path=D/f"recovery_{model}.json"
    fixed(path,dict(inputs={p.name:sha(p) for p in (D/"transfer_results.json",D/"transfer_grades.csv",
                    D/"pcm_media.json",D/f"pcm_{model}.json",Path(__file__))},
                    acoustic_grades={i:responses[i] for i in sorted({v["id"] for r in rows.values() for v in r.values()})},
                    note="Observed first response to the original human request. The transcript quotes that speaker; the waveform can include overlapping voices. The audio reader also sees earlier conversation.",
                    groups=result,quota_control=quota,requests=trace))
    print(model,result["all"],quota["mean_random"])


if __name__=="__main__":run(sys.argv[1])
