"""Measure whether human or automatic transcript windows retain predeclared lexical anchors."""
from collections import defaultdict
import json
import re
import sys
from statistics import mean

from intake_meetings import HERE, read, sha, fixed


def words(s):return " "+re.sub(r"[\W_]+"," ",s.casefold()).strip()+" "


def hits(text,groups):
    t=words(text)
    return [any(words(a) in t for a in alternatives) for alternatives in groups]


def check_references():
    data=read(HERE/"windows.json")["cases"]
    terms=read(HERE/"anchors.json")
    assert {r["key"] for r in data}==set(terms)
    for r in data:
        p=[x["text"] for x in r["history"] if x["id"] in r["prior_ids"]]
        assert all(hits(" ".join(p),terms[r["key"]])),(r["key"],p)
    return data,terms


def run():
    data,terms=check_references()
    asr=read(HERE/"asr.json");assert asr["config"]["windows_sha"]==sha(HERE/"windows.json")
    ix={(r["key"],r["kind"]):r for r in asr["rows"]}
    assert len(ix)==2*len(data)
    result=[]
    for sample in data:
        k=sample["key"];row={"key":k,"meeting":sample["meeting"]}
        for kind,spans in (("manual_full",sample["history"]),("manual_last",sample["history"][-1:])):
            txt=" ".join(v["text"] for v in spans)
            row[kind]=dict(terms=hits(txt,terms[k]),bytes=len(txt.encode()))
        for kind in ("matched","shifted"):
            a=ix[k,kind];assert a["sha256"]==sample["wave"][kind]["sha256"]
            row[kind]=dict(terms=hits(a["text"],terms[k]),ms=a["ms"],bytes=a["text_bytes"])
        result.append(row)
    summary={}
    for kind in ("matched","shifted","manual_full","manual_last"):
        summary[kind]=dict(n=len(result),all_terms=sum(all(r[kind]["terms"]) for r in result),
                           mean_asr_ms=mean(r[kind]["ms"] for r in result) if kind in ("matched","shifted") else None,
                           mean_text_bytes=mean(r[kind]["bytes"] for r in result))
    from report import clustered
    pairs=defaultdict(list)
    for r in result:
        pairs[r["meeting"]].append(int(all(r["matched"]["terms"]))-int(all(r["shifted"]["terms"])))
    contrast=dict(**clustered(pairs),wins=sum(v==1 for g in pairs.values() for v in g),
                  losses=sum(v==-1 for g in pairs.values() for v in g))
    fixed(HERE/"anchor_contrast.json",contrast)
    out=dict(anchors_sha=sha(HERE/"anchors.json"),asr_sha=sha(HERE/"asr.json"),rows=result,summary=summary)
    fixed(HERE/"anchor_recovery.json",out)
    print(summary)


if __name__=="__main__":
    if sys.argv[1:]==["references"]:
        print(len(check_references()[0]),"human target spans cover all specified lexical anchors")
    else:run()
