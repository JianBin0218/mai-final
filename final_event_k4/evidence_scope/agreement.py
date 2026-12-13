"""Measure independent model-based annotation agreement without treating either rater as a human expert."""
import argparse
from collections import Counter
import csv
import json
from intake import OUT
from review import selected

def main(split, rater):
    with (OUT / f"second_{split}.csv").open() as f:
        review={r["key"]:r for r in csv.DictReader(f)}
    ratings=json.loads((OUT / f"{rater}_{split}.json").read_text())["rows"]
    ref={r["key"]:r["labels"] for r in ratings}
    assert set(review)=={r["key"] for r in selected(split)}
    assert set(review) <= set(ref)
    report={}
    for field in ("domain","route","reuse","form","ref","fact"):
        pairs=[]
        for key,a in review.items():
            b=ref[key]
            if b is None: continue
            if field=="fact" and (a["route"]!="REUSE" or b["route"]!="REUSE"): continue
            if field=="ref" and (a["route"] not in ("DETAIL","REUSE") or b["route"] not in ("DETAIL","REUSE")): continue
            if field=="reuse":pairs.append((a["route"]=="REUSE",b["route"]=="REUSE"))
            else:pairs.append((str(a[field]),str(b[field])))
        aa=Counter(x for x,_ in pairs);bb=Counter(y for _,y in pairs);n=len(pairs)
        agree=sum(x==y for x,y in pairs);expected=sum(aa[k]*bb[k] for k in aa)/n**2 if n else 0
        report[field]=dict(agreed=agree,n=n,kappa=(agree/n-expected)/(1-expected) if n and expected<1 else None,
                           confusion={f"{x} / {y}":v for (x,y),v in Counter(pairs).items()})
    if rater == "gemma_labels":
        out=OUT/f"agreement_{split}.json"
    else:
        out=OUT/f"agreement_{rater}_{split}.json"
        report["coverage"]=dict(reviewed=len(review), valid=sum(ref[k] is not None for k in review),
            invalid_keys=[k for k in review if ref[k] is None],
            route_disagreements=[dict(key=k, first=a["route"], second=ref[k]["route"])
                                 for k,a in review.items() if ref[k] and a["route"]!=ref[k]["route"]])
    out.write_text(json.dumps(report,indent=2)+"\n")
    for k,v in report.items():
        if k!="coverage":print(k,v["agreed"],"/",v["n"],"kappa",v["kappa"])

if __name__=="__main__":
    pars=argparse.ArgumentParser()
    pars.add_argument("split",choices=["dev","test"])
    pars.add_argument("--rater", choices=["gemma_labels","witness","structured"], default="gemma_labels")
    args=pars.parse_args()
    main(args.split, args.rater)

