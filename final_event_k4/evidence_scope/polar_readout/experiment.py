"""Disjoint natural-dialogue confirmation of answer-conditioned binary readout."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from intake import OUT, CACHE, SOUND
from sample import rank

GENERAL=re.compile(r"\b(?:any|some|the video (?:have|has)|there|with|hear) (?:audio|sound|sounds|noise|noises|anything)\b",re.I)
SPECIFIC=re.compile(r"\b(?:background|other|else|music|talk|talking|voice|voices|speaking|speech|tv|radio|except|besides|only|during|after|before)\b",re.I)
STOP=set("a an the and in on at all do does is are was were there you can could i it he she they of any video clip".split())
GROUPS=("general","similar","other")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sealfile(path,obj):
    if path.exists():assert read(path)==obj
    else:path.write_text(json.dumps(obj,indent=2)+"\n")


def words(s):
    return set(re.findall(r"[a-z]+",s.lower()))-STOP


def sampler():
    original=read(CACHE/"CAP.json")
    mapping={v:k for k,v in read(CACHE/"dict_charades_mapping.json").items()}
    used={r["video"] for r in read(OUT/"sample.json")["samples"]}
    bins={g:{} for g in GROUPS}
    for release,turns in original.items():
        video=mapping[release]
        if video in used or int(rank("split/"+video)[:8],16)%4==0:continue
        prev=[];sound_before=False
        for i,t in enumerate(turns):
            q=t["question"]
            if i and sound_before and SOUND.search(q):
                current=words(q)
                similar=any(len(current&other)/max(1,len(current|other))>=.20 for other in prev)
                group="general" if GENERAL.search(q) and not SPECIFIC.search(q) else "similar" if similar else "other"
                bins[group].setdefault(video,[]).append(dict(video=video,release_id=release,turn=i,key=f"{video}-{i}",stratum=group))
            if SOUND.search(q):prev.append(words(q))
            sound_before |= bool(SOUND.search(q) or SOUND.search(t["answer"]))
    result=[]
    for group in GROUPS:
        eligible=sorted(set(bins[group])-used,key=lambda v:rank("polar/clip/"+group+"/"+v))
        assert len(eligible)>=48
        for v in eligible[:48]:
            used.add(v);result.append(min(bins[group][v],key=lambda r:rank("polar/turn/"+r["key"])))
    assert len(result)==len({r["video"] for r in result})==144
    obj=dict(inputs={p.name:sha(p) for p in (HERE/"PROTOCOL.md",HERE/"decoder.py",Path(__file__),OUT/"sample.json",CACHE/"CAP.json")},
             samples=sorted(result,key=lambda r:rank("polar/blind/"+r["key"])))
    sealfile(HERE/"sample.json",obj)


def sources():
    sealed=read(HERE/"sample.json")
    for p in (HERE/"PROTOCOL.md",HERE/"decoder.py",Path(__file__),CACHE/"CAP.json",OUT/"sample.json"):
        assert sha(p)==sealed["inputs"][p.name]
    return sealed["samples"],read(CACHE/"CAP.json")


def main(a):
    if a.command=="draw":
        sampler();return
    sample,dialogs=sources()
    if a.command=="show":
        for r in sample[a.start:a.stop]:
            print(r["key"])
            turns=dialogs[r["release_id"]]
            for j,t in enumerate(turns[:r["turn"]],1):print(j,t["question"],"|",t["answer"])
            print("Q>",turns[r["turn"]]["question"])
        return
    with (HERE/"prefix_review.csv").open() as f:rows=list(csv.DictReader(f))
    assert [r["key"] for r in rows]==[r["key"] for r in sample]
    for r,s in zip(rows,sample,strict=True):
        assert r["domain"] in ("AUDIO","VISUAL","OTHER") and r["form"] in ("BINARY","OPEN")
        assert r["route"] in ("REUSE","DETAIL","NEW","UNCLEAR") and r["rationale"].strip()
        r["support"]=[] if r["support"]=="0" else [int(x) for x in r["support"].split("+")]
        assert bool(r["support"])==(r["route"]=="REUSE") and all(1<=i<=s["turn"] for i in r["support"])
    sealfile(HERE/"prefix_review.json",dict(sample_sha=sha(HERE/"sample.json"),csv_sha=sha(HERE/"prefix_review.csv"),rows=rows))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("draw","show","seal"))
    p.add_argument("start",nargs="?",type=int,default=0);p.add_argument("stop",nargs="?",type=int,default=144)
    main(p.parse_args())
