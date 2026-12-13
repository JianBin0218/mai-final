"""Exact random routing controls with the same number of human turns per repair class."""
from collections import Counter
import csv
import itertools
import math
from pathlib import Path
import sys

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"spoken_repairs"))
sys.path.insert(0,str(D.parent))
from intake_meetings import read,sha,fixed


def distribution(deltas,quota):
    bins=Counter(deltas);mass=Counter()
    for wins in range(min(bins[1],quota)+1):
        for losses in range(min(bins[-1],quota-wins)+1):
            tied=quota-wins-losses
            if tied<=bins[0]:
                mass[wins-losses]+=math.comb(bins[1],wins)*math.comb(bins[-1],losses)*math.comb(bins[0],tied)
    assert sum(mass.values())==math.comb(len(deltas),quota)
    return mass


def analyze(cases,full):
    total=Counter({0:1});base=0;achieved=0;quotas={}
    for kind in ("reference","repetition"):
        keys=[k for k,r in cases.items() if r["kind"]==kind]
        quota=sum(cases[k]["route"]["learned"] for k in keys);quotas[kind]=quota
        base+=sum(full(k,"previous") for k in keys)
        achieved+=sum(full(k,"actual" if cases[k]["route"]["learned"] else "previous") for k in keys)
        group=distribution([int(full(k,"actual"))-int(full(k,"previous")) for k in keys],quota)
        pooled=Counter()
        for (a,i),(b,j) in itertools.product(total.items(),group.items()):pooled[a+b]+=i*j
        total=pooled
    den=sum(total.values())
    expected=base+sum(x*w for x,w in total.items())/den
    return dict(n=len(cases),quotas=quotas,observed=achieved,reference_previous=base,mean_random=expected,
                attainable_min=base+min(total),attainable_max=base+max(total),
                tail_at_least=sum(w for x,w in total.items() if x+base>=achieved)/den,
                tail_at_most=sum(w for x,w in total.items() if x+base<=achieved)/den,
                number_of_allocations=den,random_full_counts={k+base:v for k,v in sorted(total.items())})


def run():
    cases=read(D/"transfer_results.json")["rows"]
    with (D/"transfer_grades.csv").open() as f:
        grades={r["key"]:r["verdict"] for r in csv.DictReader(f)}
    result=analyze(cases,lambda k,m:grades[cases[k]["conditions"][m]["id"]]=="full")
    assert result["observed"]==read(D/"transfer_summary.json")["summary"]["all"]["learned"]["correct"]
    fixed(D/"budget_control.json",dict(inputs={p.name:sha(p) for p in [D/n for n in
           ("transfer_results.json","transfer_grades.csv","transfer_summary.json","budget_control.py")]},text=result))
    if (D/"pcm_summary.json").exists():
        from pcm_report import bank
        packets,banks=bank()
        with (D/"pcm_grades.csv").open() as f:
            pg={r["key"]:r["verdict"] for r in csv.DictReader(f)}
        audio={m:analyze(cases,lambda k,a:pg[md[k][a]["id"]]=="full") for m,md in banks.items()}
        fixed(D/"pcm_budget_control.json",dict(summary_sha=sha(D/"pcm_summary.json"),models=audio))
    print(result)

if __name__=="__main__":run()
