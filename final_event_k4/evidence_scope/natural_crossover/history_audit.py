import csv
from collections import Counter
from hashlib import sha256
import json
import sys
from select_pairs import HERE, CACHE, read, fixed, digest


def packets():
    data=read(CACHE/"CAP.json")
    bank={}
    for pair in read(HERE/"panel.json")["pairs"]:
        for side,c in enumerate(pair["cases"]):
            src=data[c["release"]]
            prev=[(r["question"],r["answer"]) for r in src[:c["turn"]]]
            q=src[c["turn"]]["question"]
            assert q==pair["question"]
            k=sha256(json.dumps([prev,q],ensure_ascii=False).encode()).hexdigest()[:16]
            assert k not in bank
            bank[k]=(prev,q,pair["id"],side)
    return bank


def main(cmd,start,end):
    bank=packets()
    if cmd=="show":
        for key in sorted(bank)[start:end]:
            prev,q,_,_=bank[key]
            print(key,q)
            for i,(x,y) in enumerate(prev,1):print(i,x,"|",y)
        return
    assert cmd=="seal"
    with (HERE/"history_review.csv").open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==len(bank) and {r["id"] for r in rows}==set(bank)
    for r in rows:
        prev,q,pair,side=bank[r["id"]]
        assert r["support"] in ("yes","no","missing","conflict") and r["reason"]
        quotes=[int(v) for v in r["turns"].split("+") if v]
        assert bool(quotes)==(r["support"]!="missing") and all(1<=v<=len(prev) for v in quotes)
        r.update(pair=pair,side=side,agrees_with_source=None if r["support"] not in ("yes","no") else (r["support"]=="yes")==bool(side))
    fixed(HERE/"history_audit.json",dict(panel_sha=digest(HERE/"panel.json"),review_sha=digest(HERE/"history_review.csv"),rows=rows))
    print(Counter((r["support"],r["agrees_with_source"]) for r in rows))


if __name__=="__main__":
    main(sys.argv[1],*(map(int,sys.argv[2:]) if len(sys.argv)>2 else (0,40)))
