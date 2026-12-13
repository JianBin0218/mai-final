"""Draw independent natural sound follow-ups without opening their target answers."""
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent/"polar_readout"))
from experiment import GENERAL,SPECIFIC,words,SOUND,OUT,CACHE,read,sha,rank,sealfile

MENTION=re.compile(r"\b(?:heard|hear|audible|sound|sounds|noises|noise|audio|silent|silence|no sound)\b",re.I)


def draw():
    inputs=[OUT/"sample.json",OUT/"polar_readout/sample.json",OUT/"human_repairs/candidates.json",
            OUT/"natural_crossover/candidates.json",OUT/"acoustic_memory/sample.json"]
    a,b,c,d,e=map(read,inputs)
    used={r["video"] for r in a["samples"]+b["samples"]+c["rows"]+e["cases"]}
    used.update(r["video"] for pair in d["pairs"] for r in pair["cases"])
    source=read(CACHE/"CAP.json");mapping={v:k for k,v in read(CACHE/"dict_charades_mapping.json").items()}
    pool=defaultdict(list)
    for release,turns in source.items():
        video=mapping[release]
        if video in used or int(rank("split/"+video)[:8],16)%4==0:continue
        prior=[];reply_mention=False
        for j,t in enumerate(turns):
            q=t["question"]
            if j>=2 and SOUND.search(q):
                w=words(q)
                overlap=max((len(w&before)/max(1,len(w|before)) for before in prior),default=0)
                group=("general" if GENERAL.search(q) and not SPECIFIC.search(q) and reply_mention else
                       "similar" if overlap>=.2 else "scoped" if SPECIFIC.search(q) and (prior or reply_mention) else "other")
                pool[group].append(dict(key=f"{video}-{j}",video=video,turn=j,release=release,group=group))
            if SOUND.search(q):prior.append(words(q))
            reply_mention|=bool(MENTION.search(t["answer"]))
    rows=[];prior_used=len(used);available={}
    for group in ("general","similar","scoped","other"):
        available[group]=len({r["video"] for r in pool[group]}-used)
        n=0
        for r in sorted(pool[group],key=lambda x:rank("specific-answer-v1/"+x["key"])):
            if r["video"] in used:continue
            used.add(r["video"]);rows.append(r);n+=1
            if n==20:break
    assert len(rows)==len({r["video"] for r in rows})
    p=D/"sample.json"
    sealfile(p,dict(inputs={str(f):sha(f) for f in [*inputs,CACHE/"CAP.json",Path(__file__),D/"CONFIRMATION.md"]},
                    used=prior_used,available=available,cases=rows))
    print(prior_used,available,Counter(r["group"] for r in rows))


if __name__=="__main__":draw()
