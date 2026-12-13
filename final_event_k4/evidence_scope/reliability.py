"""Assess how evidence-certificate failures and source sampling affect independent agreement."""
from collections import Counter
import csv
import json
import sys
from intake import OUT

DOMAINS={"AUDIO","VISUAL","OTHER"}
ROUTES={"REUSE","DETAIL","NEW","UNCLEAR"}


def core(row):
    if row["labels"] is not None:
        return row["labels"]
    raw=row["attempts"][-1]
    try:
        data=json.JSONDecoder().raw_decode(raw[raw.index("{"):])[0]
        assert data["domain"] in DOMAINS and data["route"] in ROUTES and data["form"] in ("BINARY","OPEN")
        return data
    except (ValueError,IndexError,TypeError,KeyError,AssertionError):
        return None


def comparison(pairs,eligible):
    if not pairs:return dict(n=0,eligible=eligible)
    a=Counter(x for x,_ in pairs);b=Counter(y for _,y in pairs);n=len(pairs)
    agree=sum(x==y for x,y in pairs);chance=sum(a[k]*b[k] for k in a)/(n*n)
    return dict(n=n,eligible=eligible,agreed=agree,agreement=agree/n,
                kappa=(agree/n-chance)/(1-chance) if chance<1 else None,
                agreement_lower=agree/eligible,agreement_upper=(agree+eligible-n)/eligible,
                confusion={f"{k[0]}/{k[1]}":v for k,v in sorted(Counter(pairs).items())})


def evaluate(split,rater="witness"):
    source=json.loads((OUT/f"{rater}_{split}.json").read_text())
    rated={r["key"]:r for r in source["rows"]}
    with (OUT/f"second_{split}.csv").open() as f:
        panels={"fixed_blind_audit":{r["key"]:r for r in csv.DictReader(f)}}
    if split=="test":
        panels["probability_all"]={r["key"]:dict(r,route=r["action"]) for r
                                 in json.loads((OUT/"random_audit.json").read_text())["rows"]}
        panels["complete_blind_review"]={r["key"]:dict(r,route=r["action"]) for r in
                                          json.loads((OUT/"complete_audit.json").read_text())["rows"]}
    stats={}
    for name,review in panels.items():
        assert set(review)<=set(rated)
        for group in ("all","audio_by_independent_reviewer"):
            chosen=[(first,rated[k]) for k,first in review.items() if group=="all" or first["domain"]=="AUDIO"]
            for mode in ("strict_certificate","declared_label"):
                seen=[(a,r["labels"] if mode=="strict_certificate" else core(r)) for a,r in chosen]
                scores={}
                for field in ("domain","route","reuse","form","clarify"):
                    def get(a):
                        if field=="reuse":return a["route"]=="REUSE"
                        if field=="clarify":return a["route"]=="UNCLEAR"
                        return a[field]
                    scores[field]=comparison([(get(a),get(b)) for a,b in seen if b],len(chosen))
                stats["/".join((name,group,mode))]=scores
    n=len(rated);valid=sum(r["labels"] is not None for r in rated.values())
    obj=dict(rater_source=source["source"],records=n,valid=valid,declared=sum(core(r) is not None for r in rated.values()),stats=stats)
    (OUT/(f"reliability_{split}.json" if rater=="witness" else f"reliability_{rater}_{split}.json")).write_text(json.dumps(obj,indent=2)+"\n")
    print(split,valid,"certificates out of",n)
    for k,x in stats.items():
        if "/all/" in k:print(k,x["reuse"]["agreed"],"/",x["reuse"]["n"],"eligible",x["reuse"]["eligible"])

if __name__=="__main__":
    evaluate(*sys.argv[1:])
