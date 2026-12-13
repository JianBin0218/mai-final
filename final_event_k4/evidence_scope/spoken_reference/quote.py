"""Score verbatim observed turns without supplying either the answer key or later turns to selection."""
from collections import Counter
import csv
import hashlib
from itertools import groupby
import json
from pathlib import Path
import statistics
import sys

D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"spoken_repairs"))
sys.path.insert(0,str(D.parent))
from intake_meetings import HERE, transcripts, read, sha, fixed


def select(turns,speaker,last=False):
    chunks=[list(group) for who,group in groupby(turns,key=lambda r:r["speaker"]) if who!=speaker]
    return (chunks[-1] if last else chunks[0]) if chunks else []


def collect():
    at=transcripts()
    with (D/"open_reference.csv").open() as f:
        opens={r["key"]:r["reference"] for r in csv.DictReader(f) if r["gradeable"]=="yes"}
    gold={**{k:("identity",v) for k,v in opens.items()},**{r["key"]:("repetition",r["reference"]) for r in read(HERE/"windows.json")["cases"]}}
    assert len(gold)==15
    blind={};cases={}
    for k,(kind,target) in gold.items():
        m,number=k.split("-");rows=at[m];i=next(i for i,r in enumerate(rows) if r["id"]==int(number));q=rows[i]
        prior=[r for r in rows[:i] if q["start"]-45<=r["start"] and r["end"]<=q["start"]]
        after=[r for r in rows[i+1:] if q["start"]<=r["start"]<=q["end"]+20][:12]
        actual=select(after,q["speaker"])
        earlier=select(prior,q["speaker"],True)
        chunks=[list(g) for _,g in groupby(rows,key=lambda r:r["speaker"])]
        far=[g for g in chunks if max(r["end"] for r in g)<q["start"]-90 or g[0]["start"]>q["end"]+90]
        shifted=min(far,key=lambda g:(abs(len(g)-len(actual)),hashlib.sha256(f"{k}/{g[0]['id']}".encode()).digest()))
        cases[k]=dict(kind=kind,meeting=m,conditions={})
        for method,segs in (("previous",earlier),("actual",actual),("shifted",shifted)):
            reply=" ".join(r["text"] for r in segs)
            item=dict(question=q["text"],target=target,reply=reply)
            ident=hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest()[:16]
            assert ident not in blind or blind[ident]==item
            blind[ident]=item
            cases[k]["conditions"][method]=dict(id=ident,segments=[r["id"] for r in segs],words=len(reply.split()),
                bytes=len(reply.encode()),wait_seconds=max(0,max((r["end"] for r in segs),default=q["end"])-q["end"]) if method=="actual" else None)
    fixed(D/"quote_blind.json",dict(sorted(blind.items())))
    fixed(D/"quote_cases.json",cases)
    print(len(gold),len(blind))


def report():
    cases=read(D/"quote_cases.json")
    with (D/"quote_grades.csv").open() as f: grades={r["key"]:r["verdict"] for r in csv.DictReader(f)}
    assert grades.keys()==read(D/"quote_blind.json").keys()
    assert set(grades.values())<={"full","partial","wrong","abstain"}
    result={}
    for kind in ("identity","repetition"):
        records=[r["conditions"] for r in cases.values() if r["kind"]==kind]
        section={}
        for method in ("previous","actual","shifted"):
            counts=Counter(grades[r[method]["id"]] for r in records)
            section[method]=dict(grades=counts,mean_words=statistics.mean(r[method]["words"] for r in records),
                mean_bytes=statistics.mean(r[method]["bytes"] for r in records))
            if method=="actual":section[method]["median_wait"]=statistics.median(r[method]["wait_seconds"] for r in records)
        for base in ("previous","shifted"):
            diffs=[int(grades[r["actual"]["id"]]=="full")-int(grades[r[base]["id"]]=="full") for r in records]
            section["versus_"+base]=dict(gained=diffs.count(1),lost=diffs.count(-1),tied=diffs.count(0))
        result[kind]=section
    fixed(D/"quote_summary.json",dict(rows=result,inputs={p.name:sha(p) for p in [D/n for n in
                ("quote.py","QUOTE.md","open_reference.csv","quote_cases.json","quote_grades.csv","quote_blind.json")]+[HERE/"windows.json"]}))
    print(result)


if __name__=="__main__":
    if sys.argv[1]=="collect":collect()
    elif sys.argv[1]=="show":
        for k,v in read(D/"quote_blind.json").items():print(k,v["question"],v["target"],v["reply"],sep=" | ")
    else:report()
