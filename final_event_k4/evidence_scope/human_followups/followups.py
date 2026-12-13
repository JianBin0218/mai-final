import csv
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
sys.path.insert(0,str(HERE.parent/"natural_crossover"))
from select_pairs import classify
from intake import CACHE,OUT
from trace_cost import read,digest
from shared_gate import write_fixed
from component_contrasts import ci


def rank(value):
    return sha256(("avsd-next-question-v1/"+value).encode()).hexdigest()


def norm(s):
    return " ".join(re.findall(r"[a-z0-9]+",s.lower()))


def select():
    files=[("sample.json","samples"),("polar_readout/sample.json","samples"),("human_repairs/candidates.json","rows"),
           ("acoustic_memory/sample.json","cases"),("answer_support/sample.json","cases")]
    used={r["video"] for f,key in files for r in read(OUT/f)[key]}
    cross=OUT/"natural_crossover/candidates.json"
    used.update(r["video"] for p in read(cross)["pairs"] for r in p["cases"])
    sources=read(CACHE/"CAP.json")
    index={v:k for k,v in read(CACHE/"dict_charades_mapping.json").items()}
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    records=[]
    for rel,turns in sources.items():
        video=index[rel]
        if video in used:continue
        for j,t in enumerate(turns[:-1]):
            q=norm(t["question"]);bit=re.match(r"^(yes|no)\b",norm(t["answer"]))
            if not bit or not classify(q):continue
            hist=tuple((norm(x["question"]),norm(x["answer"])) for x in turns[:j])
            records.append(dict(key=f"{video}-{j}",video=video,release=rel,turn=j,question=q,history=hist,opening=bit[1]))
    chosen=set();pairs=[];coverage={}
    for group in ("same_history","same_position"):
        buckets=defaultdict(lambda:defaultdict(list))
        for r in records:
            if r["video"] not in chosen:
                buckets[(r["question"],r["turn"],r["history"] if group=="same_history" else ())][r["opening"]].append(r)
        candidates=[]
        for cells in buckets.values():
            for a in cells["yes"]:
                for b in cells["no"]:
                    if a["video"]==b["video"] or (group=="same_position" and a["history"]==b["history"]):continue
                    candidates.append((rank(group+a["key"]+b["key"]),a,b))
        count=0
        for _,a,b in sorted(candidates,key=lambda x:x[0]):
            if {a["video"],b["video"]}&chosen:continue
            chosen.update((a["video"],b["video"]))
            pairs.append(dict(group=group,keys=[a["key"],b["key"]]));count+=1
            if count==32:break
        coverage[group]=dict(eligible_pairs=len(candidates),selected=count)
    selected_keys={k for p in pairs for k in p["keys"]}
    cases={r["key"]:{k:v for k,v in r.items() if k!="history"} for r in records if r["key"] in selected_keys}
    assert len(cases)==len(chosen)==2*len(pairs) and not(chosen&used)
    write_fixed(HERE/"sample.json",dict(protocol=digest(HERE/"PROTOCOL.md"),selector=digest(Path(__file__)),
        screen_sources={str(p):digest(p) for p in [cross,*(OUT/f for f,_ in files),CACHE/"CAP.json",CACHE/"dict_charades_mapping.json",OUT/"natural_crossover/select_pairs.py"]},
        excluded=len(used),candidates=len(records),coverage=coverage,pairs=pairs,cases=cases))
    print(coverage)


def show(which):
    raw=read(CACHE/"CAP.json");s=read(HERE/"sample.json")
    for k in sorted(s["cases"],key=lambda k:rank(which+k)):
        r=s["cases"][k]; t=raw[r["release"]]; j=r["turn"]
        if which=="next":
            print(k,t[j]["question"],t[j+1]["question"],sep=" | ")
        elif which=="before":
            print(k,[(x["question"],x["answer"]) for x in t[:j]],t[j+1]["question"],sep=" | ")
        else: print(k,t[j]["question"],t[j]["answer"],sep=" | ")


if __name__=="__main__":
    if sys.argv[1]=="select":select()
    else:show(sys.argv[1])
