import csv
from hashlib import sha256
from pathlib import Path
import re
import sys
from collections import Counter, defaultdict
from memory import HERE, CROSS, OUT, CACHE, classify, fixed, read, digest

def rank(s):
    return sha256(("audio-byte-transfer/one/"+s).encode()).hexdigest()


def group(q):
    narrow=classify(q)
    if narrow:return "narrow",narrow
    if re.search(r"\b(music|song|songs|singing|instrumental)\b",q):return "adjacent","music"
    if re.search(r"\b(speech|speak|speaks|speaking|talk|talking|talks|voices|conversation)\b",q):return "adjacent","speech"
    if re.search(r"\b(audio|sound|sounds|audible|noise|noises|hear|hearing|heard)\b",q):return "adjacent","sound"
    return None


def select():
    mapping={v:k for k,v in read(CACHE/"dict_charades_mapping.json").items()}
    src=read(CACHE/"CAP.json")
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    used={r["video"] for path in (OUT/"sample.json",OUT/"polar_readout/sample.json") for r in read(path)["samples"]}
    used.update(r["video"] for r in read(OUT/"human_repairs/candidates.json")["rows"])
    used.update(r["key"].split("-")[0] for r in read(OUT/"human_repairs/decisions.json")["rows"])
    used.update(r["video"] for p in read(CROSS/"candidates.json")["pairs"] for r in p["cases"])
    by=defaultdict(list);prior=len(used)
    for release,turns in src.items():
        video=mapping[release]
        if video in used:continue
        for j,r in enumerate(turns[1:],1):
            g=group(r["question"])
            if g:
                k=f"{video}-{j}";by[g].append(dict(key=k,video=video,release=release,turn=j,group=g[0],kind=g[1]))
    cases=[]
    for label in ("adjacent","narrow"):
        for kind in ("music","speech","sound"):
            batch=[]
            for r in sorted(by[label,kind],key=lambda v:rank(v["key"])):
                if r["video"] in used:continue
                used.add(r["video"]);batch.append(r)
                if len(batch)==12:break
            assert len(batch)>=2
            for j,r in enumerate(batch):
                r["donor"]=batch[(j+1)%len(batch)]["video"]
            cases.extend(batch)
    fixed(HERE/"sample.json",dict(source_sha=digest(CACHE/"CAP.json"),previous_recordings=prior,
         selection_sha=digest(Path(__file__)),freeze_sha=digest(HERE/"frozen.json"),cases=cases))
    print(Counter((r["group"],r["kind"]) for r in cases),len({r["video"] for r in cases}))


def review(op,start,stop):
    rows=read(HERE/"sample.json")["cases"];src=read(CACHE/"CAP.json")
    ordered=sorted(rows,key=lambda r:rank("review/"+r["key"]))
    if op=="show":
        for r in ordered[start:stop]:
            turns=src[r["release"]];n=r["turn"]
            print(r["key"],turns[n]["question"],turns[n]["answer"],sep=" | ")
        return
    with (HERE/"source_review.csv").open() as f:
        votes=list(csv.DictReader(f))
    assert [v["key"] for v in votes]==[r["key"] for r in ordered]
    assert all(v["meaning"] in ("yes","no","open","uncertain","mixed") and v["reason"] for v in votes)
    fixed(HERE/"references.json",dict(review_sha=digest(HERE/"source_review.csv"),sample_sha=digest(HERE/"sample.json"),rows=votes))
    print(Counter(v["meaning"] for v in votes))


if __name__=="__main__":
    if sys.argv[1]=="select":select()
    else:review(sys.argv[1],*(map(int,sys.argv[2:]) if len(sys.argv)>2 else (0,100)))
