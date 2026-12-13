"""Recover the proposition implied by the cited replacement replies and compare it to the source reply."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json

from prefix_transfer import panel
from intake import OUT, CACHE
from trace_cost import read, digest


def code(*parts):
    return sha256(json.dumps(parts,ensure_ascii=False).encode()).hexdigest()[:20]


def csv_index(path):
    if not path.exists():return {}
    with path.open() as src:
        rows=list(csv.DictReader(src))
    items={r["id"]:r for r in rows}
    assert len(items)==len(rows)
    return items


def main(model, mode):
    reviewing=mode!="report"
    packets=panel(model,"reusable",available=reviewing)
    reviews=csv_index(OUT/"prefix_transfer_review.csv")
    claims=csv_index(OUT/"prior_claim_review.csv")
    checks=csv_index(OUT/"prior_claim_agreement.csv")
    sample={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test"}
    original=read(CACHE/"CAP.json")
    rows=[]; to_show={}
    for ident,(p,key) in packets.items():
        if ident[:16] not in reviews and reviewing:continue
        r=reviews[ident[:16]]
        if r["prior"]!="supported":continue
        marked=[int(n) for n in r["rows"].split("+")]
        support=[p["actual"][n-1] for n in marked]
        claim_id=code("claim",p["question"],support)
        if mode=="claims":
            if claim_id not in claims:to_show[claim_id]=(p["question"],support)
            continue
        if claim_id not in claims and reviewing:continue
        claim=claims[claim_id]["proposition"]
        assert claim.strip()
        s=sample[key]
        ref=original[s["release_id"]][s["turn"]]["answer"]
        agreement_id=code("compare",p["question"],claim,ref)
        if mode=="compare":
            if agreement_id not in checks:to_show[agreement_id]=(p["question"],claim,ref)
            continue
        judgement=checks[agreement_id]
        assert judgement["verdict"] in ("agrees","conflicts","uncertain") and judgement["reason"]
        rows.append(dict(key=key,context=ident,claim_id=claim_id,agreement_id=agreement_id,
                         claim=claim,reference=ref,verdict=judgement["verdict"],reason=judgement["reason"]))
    for k,vals in sorted(to_show.items()):
        print(k,*vals,sep=" | ")
    if mode!="report":return
    audits=read(OUT/model/"prefix_transfer_reusable.json")
    assert {r["source_key"] for r in audits["rows"] if r["prior"]=="supported"}=={r["key"] for r in rows}
    result=dict(review_sha=digest(OUT/model/"prefix_transfer_reusable.json"),model=model,
                eligible=len(audits["rows"]),counts=dict(Counter(r["verdict"] for r in rows)),rows=rows)
    target=OUT/model/"prior_claims_reusable.json"
    if target.exists():assert read(target)==result
    else:
        tmp=target.with_suffix(".part");tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(target)
    print(result["counts"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=("voxtral","qwen","dasheng"))
    p.add_argument("mode",choices=("claims","compare","report"))
    args=p.parse_args()
    main(args.model,args.mode)
