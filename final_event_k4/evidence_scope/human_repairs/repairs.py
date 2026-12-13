"""Find and review observed human requests for clarification and the user's next turn."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from intake import CACHE, OUT

# Search both sides: a question from the observer, or an explicit repair from the user.
ASK = re.compile(r"\b(which (?:one|ones|person|man|woman|boy|girl|sound|noise|room|object|guy|lady)|(?:who|what|which|where|when) (?:one )?(?:do|did|are|were|would|exactly did) you (?:mean|refer|talk|ask|say)|(?:do|did|are) you (?:mean|referring|asking about|talking about)|(?:could|can) you (?:clarify|specify|be more specific|explain|rephrase|repeat)|(?:what|which|who) [a-z ]{0,32}(?:you mean|are you referring|are you asking)|(?:what|who) (?:are|is) (?:you|it) referring|(?:don t|dont|not sure i|do not) (?:understand|follow) (?:the|your|what you)|(?:unclear|confused) (?:what|about)|more specific)\b",re.I)
FIX = re.compile(r"\b(?:i (?:meant|mean to ask|was asking about|am referring to|was referring to|m referring to|mean the (?:one|first|other|second|man|woman|boy|girl))|(?:sorry|no) (?:i mean|i meant|let me)|the one (?:who is|who was|with the|on the (?:right|left)|in the (?:red|blue|black|white)))\b",re.I)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def fixed(path, obj):
    if path.exists():
        assert read(path)==obj
    else:
        path.write_text(json.dumps(obj,indent=2)+"\n")


def collect():
    original=read(CACHE/"CAP.json")
    assert sha(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    mapping={v:k for k,v in read(CACHE/"dict_charades_mapping.json").items()}
    used={r["video"] for path in (OUT/"sample.json",OUT/"polar_readout/sample.json") for r in read(path)["samples"]}
    records=[]
    for release,turns in original.items():
        for i,(t,following) in enumerate(zip(turns,turns[1:])):
            signals=[name for name,regex,string in (("observer",ASK,t["answer"]),("user",FIX,following["question"])) if regex.search(string)]
            if signals:
                video=mapping[release]
                records.append(dict(key=f"{video}-{i}",release_id=release,video=video,turn=i,
                                    heldout=video not in used,signals=signals))
    fixed(HERE/"candidates.json",dict(original_videos=len(original),previously_used=len(used),
          eligible_videos=len(set(mapping[r] for r in original)-used),sha256=sha(CACHE/"CAP.json"),
          rows=sorted(records,key=lambda r:r["key"])))
    return records


def audit():
    manifest=read(HERE/"candidates.json"); records=manifest["rows"]
    with (HERE/"review.csv").open() as f: reviews=list(csv.DictReader(f))
    assert [r["key"] for r in reviews]==[r["key"] for r in records]
    for r in reviews:
        assert r["observer"] in ("referent","meaning","user_only","other") and r["uptake"] in ("resolved","partial","none")
        assert r["scope"] in ("visual","audio","mixed","other","na") and r["reason"].strip()
        if r["observer"]=="other":assert r["uptake"]=="none"
    data=[dict(s,**{k:v for k,v in r.items() if k!="key"}) for s,r in zip(records,reviews,strict=True)]
    counts=Counter((x["heldout"],x["observer"],x["uptake"],x["scope"]) for x in data)
    obj=dict(inputs={p.name:sha(p) for p in (HERE/"candidates.json",HERE/"review.csv")},
             counts=[dict(heldout=h,observer=o,uptake=u,scope=s,n=n) for (h,o,u,s),n in sorted(counts.items())],
             rows=data)
    fixed(HERE/"observed.json",obj)
    print([(x["key"],x["observer"],x["uptake"],x["scope"],x["heldout"]) for x in data if x["observer"]!="other"])


def main(a):
    if a.cmd=="collect":
        print("Retrieved",len(collect()),"candidate transitions");return
    if a.cmd=="audit":audit();return
    originals=read(CACHE/"CAP.json")
    for r in read(HERE/"candidates.json")["rows"][a.first:a.last]:
        turns=originals[r["release_id"]];t=turns[r["turn"]];n=turns[r["turn"]+1]
        print(r["key"],t["question"],"|",t["answer"],"|",n["question"],"|",n["answer"])


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cmd",choices=("collect","show","audit"))
    p.add_argument("first",nargs="?",type=int,default=0);p.add_argument("last",nargs="?",type=int,default=1000)
    main(p.parse_args())
