"""Audit power of the earlier answers before revealing natural target replies."""
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from intake import CACHE
from trace_cost import digest,read
from sample import rank

MASK="No reply was recorded."


def fixed(p,obj):
    if p.exists():assert read(p)==obj
    else:
        tmp=p.with_suffix(".part")
        tmp.write_text(json.dumps(obj,indent=2)+"\n");tmp.replace(p)


def rows():
    sample=read(D/"sample.json")
    assert all(digest(Path(p))==h for p,h in sample["inputs"].items())
    src=read(CACHE/"CAP.json")
    return sorted(sample["cases"],key=lambda s:rank("specific-answer-blind/"+s["key"])),src


def review(path):
    with path.open() as f:items=list(csv.DictReader(f))
    result={r["key"]:r for r in items}
    assert len(items)==len(result)
    return result


def interventions(history,proofs):
    witnesses={i for p in proofs for i in p}
    other=[i for i in range(1,len(history)+1) if i not in witnesses]
    if len(other)<len(witnesses):return {}
    def lengths(ids):return sorted(len(history[i-1][1].split()) for i in ids)
    gold=lengths(witnesses)
    foil=min(combinations(other,len(witnesses)),key=lambda subset:
             (sum(abs(x-y) for x,y in zip(gold,lengths(subset))),subset))
    return dict(witness=sorted(witnesses),control=list(foil))


def main(cmd,first=0,last=100):
    source,src=rows()
    if cmd=="prefix":
        for s in source[first:last]:
            turns=src[s["release"]];n=s["turn"]
            print(s["key"],turns[n]["question"])
            for j,x in enumerate(turns[:n],1):print(j,x["question"],"|",x["answer"])
        return
    if cmd=="seal":
        votes=review(D/"prefix_review.csv")
        assert set(votes)=={s["key"] for s in source}
        collected=[]
        for s in source:
            k=s["key"];v=votes[k]
            assert v["domain"] in ("audio","visual","mixed","other") and v["form"] in ("binary","open")
            assert v["need"] in ("reuse","new","unclear") and v["note"]
            proof=[[int(i) for i in p.split("+")] for p in v["proof"].split("|") if p]
            assert bool(proof)==(v["need"]=="reuse")
            assert all(1<=i<=s["turn"] for p in proof for i in p)
            assert (v["bit"] in ("yes","no"))==(v["need"]=="reuse" and v["form"]=="binary")
            history=[(x["question"],x["answer"]) for x in src[s["release"]][:s["turn"]]]
            m=interventions(history,proof) if v["domain"]=="audio" and v["form"]=="binary" and proof else {}
            collected.append(dict(**v,proofs=proof,edits=m))
        fixed(D/"prefix_audit.json",dict(sample=digest(D/"sample.json"),reviews=digest(D/"prefix_review.csv"),records=collected))
        return
    sealed=read(D/"prefix_audit.json")
    assert sealed["reviews"]==digest(D/"prefix_review.csv")
    if cmd=="targets":
        for s in source[first:last]:
            r=src[s["release"]][s["turn"]]
            print(s["key"],r["question"],r["answer"],sep=" | ")
    elif cmd=="edits":
        for s,v in zip(source,sealed["records"],strict=True):
            if v["edits"]:
                print(s["key"],v["edits"],v["note"])
    elif cmd=="join":
        refs=review(D/"source_review.csv")
        edited=review(D/"edits_review.csv")
        assert set(refs)=={s["key"] for s in source}
        assert set(edited)=={r["key"] for r in sealed["records"] if r["edits"]}
        for k,r in edited.items():
            assert r["hidden"] in ("requires_read","residual","uncertain") and r["control"] in ("supported","lost","uncertain") and r["note"]
        for r in refs.values():assert r["meaning"] in ("yes","no","open","uncertain") and r["note"]
        fixed(D/"references.json",dict(prefix=digest(D/"prefix_audit.json"),reviews=digest(D/"source_review.csv"),
              edited_sha=digest(D/"edits_review.csv"),targets=refs,edited=edited))
    else:raise ValueError(cmd)

if __name__=="__main__":main(sys.argv[1],*map(int,sys.argv[2:]))
