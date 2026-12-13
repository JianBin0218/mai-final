"""Blind semantic agreement of proposed cached answers, including non-literal responses."""
import csv
from pathlib import Path
import sys
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from grade_packets import grade_key
from intake import CACHE
from trace_cost import read,digest
sys.path.insert(0,str(D))
from audit import fixed,MASK


def packets():
    source=read(CACHE/"CAP.json")
    sample={r["key"]:r for r in read(D/"sample.json")["cases"]}
    review={r["key"]:r for r in read(D/"prefix_audit.json")["records"]}
    blind={};records=[]
    for r in read(D/"policy_test.json")["rows"]:
        k=r["key"];s=sample[k];t=source[s["release"]];i=s["turn"]
        for name,cond in r["conditions"].items():
            mask=review[k]["edits"].get(name,[])
            hist=[[a["question"],MASK if n in mask else a["answer"]] for n,a in enumerate(t[:i],1)]
            for policy,v in cond["methods"].items():
                if v["action"]!="reuse":continue
                id,item=grade_key("answer",history=hist,question=t[i]["question"],reference=t[i]["answer"],response=v["reply"])
                assert id not in blind or blind[id]==item
                blind[id]=item;records.append(dict(key=k,condition=name,arm=policy,id=id))
    return dict(sorted(blind.items())),records,review


def run(mode):
    blind,rows,review=packets()
    if mode=="show":
        for k,item in blind.items():print(k[:18],item["question"],item["reference"],item["response"],sep=" | ")
        return
    with (D/"cache_review.csv").open() as f:by={r["id"]:r for r in csv.DictReader(f)}
    assert {k[:18] for k in blind}==set(by)
    assert all(r["grade"] in ("fully","partial","contradicts","ungradable","nonanswer") and r["reason"] for r in by.values())
    from collections import Counter,defaultdict
    summary=defaultdict(Counter);labels={}
    for r in rows:
        meta=review[r["key"]];grade=by[r["id"][:18]]["grade"]
        labels[r["id"]]=grade
        if r["condition"]=="intact" and (meta["domain"],meta["form"])==("audio","binary"):
            summary[r["arm"]][grade]+=1
    fixed(D/"cache_meaning.json",dict(input=digest(D/"policy_test.json"),review_sha=digest(D/"cache_review.csv"),grades=labels,summary=summary))
    print(summary)
if __name__=="__main__":run(sys.argv[1])
