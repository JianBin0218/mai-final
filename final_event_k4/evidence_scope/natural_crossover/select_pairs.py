from collections import defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from intake import CACHE, OUT
from trace_cost import read, digest


def fixed(path,obj):
    if path.exists():
        assert read(path)==obj
    else:
        stage=path.with_suffix(".part")
        stage.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+"\n")
        stage.replace(path)


def order(text):
    return sha256(("avsd-verbatim-cross/v1/"+text).encode()).hexdigest()


def classify(q):
    scope=r"(?: (?:in|on|from|during) (?:the|this) (?:video|clip|recording))?"
    for name,expressions in (
        ("sound",(r"is there (?:any )?(?:sound|sounds|noise|audio)(?: at all)?",r"(?:do|can) you hear (?:anything|any sound|any sounds|any noise|any noises|sound)(?: at all)?")),
        ("music",(r"is there (?:any )?music(?: playing)?",r"(?:do|can) you hear (?:any )?music")),
        ("speech",(r"is (?:anyone|anybody) (?:speaking|talking)",r"is there (?:anyone|anybody) (?:speaking|talking)",r"(?:do|can) you hear (?:anyone|anybody) (?:speaking|talking)",r"is there (?:any )?(?:speaking|talking|speech)"))):
        if any(re.fullmatch(pattern+scope,q) for pattern in expressions):
            return name
    return None


def select():
    mapping={v:k for k,v in read(CACHE/"dict_charades_mapping.json").items()}
    source=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    used={r["video"] for path in (OUT/"sample.json",OUT/"polar_readout/sample.json") for r in read(path)["samples"]}
    used.update(r["video"] for r in read(OUT/"human_repairs/candidates.json")["rows"])
    used.update(r["key"].split("-")[0] for r in read(OUT/"human_repairs/decisions.json")["rows"])
    groups=defaultdict(lambda:defaultdict(list))
    for release,dialogue in source.items():
        video=mapping[release]
        if video in used:
            continue
        for j,t in enumerate(dialogue[1:],1):
            q=t["question"];a=t["answer"];kind=classify(q)
            polar=re.match(r"^(yes|no)\b",a)
            if not kind or not polar or re.search(r"\b(think|maybe|probably|unsure|guess|sure|possibly|uncertain|tell|seems)\b",a):
                continue
            key=f"{video}-{j}"
            groups[(kind,q)][int(polar[1]=="yes")].append(dict(key=key,video=video,release=release,turn=j,reply=a))
    selected=[]
    for kind in ("sound","music","speech"):
        by={q:{s:sorted(v,key=lambda r:order(r["key"])) for s,v in sides.items()} for (k,q),sides in groups.items() if k==kind and len(sides)==2}
        count=0
        while count<12:
            initial=count
            for q in sorted(by,key=order):
                avail=[[r for r in by[q][s] if r["video"] not in used] for s in (0,1)]
                if not all(avail):
                    continue
                a=avail[0][0]
                b=next((r for r in avail[1] if r["video"]!=a["video"]),None)
                if not b:
                    continue
                selected.append(dict(id=f"{kind}-{count+1:02d}",kind=kind,question=q,cases=[a,b]))
                used.update([a["video"],b["video"]]);count+=1
                if count==12:break
            if count==initial:break
    fixed(HERE/"candidates.json",dict(source_sha=digest(CACHE/"CAP.json"),selection_sha=digest(Path(__file__)),pairs=selected))
    for pair in selected:
        print(pair["id"],pair["question"],*[x["reply"] for x in pair["cases"]],sep=" | ")


def seal():
    raw=read(HERE/"candidates.json")
    assert raw["selection_sha"]==digest(Path(__file__))
    with (HERE/"review.csv").open() as src:
        review=list(csv.DictReader(src))
    assert [r["id"] for r in review]==[r["id"] for r in raw["pairs"]]
    accepted=[]
    for r,p in zip(review,raw["pairs"],strict=True):
        assert r["verdict"] in ("accept","drop") and r["reason"]
        if r["verdict"]=="accept":
            accepted.append(p)
    vids=[c["video"] for p in accepted for c in p["cases"]]
    assert len(set(vids))==len(vids)
    fixed(HERE/"panel.json",dict(files={p.name:digest(p) for p in (HERE/"candidates.json",HERE/"review.csv",HERE/"PROTOCOL.md")},pairs=accepted))
    print(len(accepted),"pairs",len(vids),"recordings")


if __name__=="__main__":
    {"select":select,"seal":seal}[sys.argv[1]]()
