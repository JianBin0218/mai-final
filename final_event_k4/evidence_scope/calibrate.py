"""Fit a conservative citation threshold on source-disjoint development prefixes only."""
import csv
from itertools import product
import json
import math
from hashlib import sha256

from actions import fact_action
from intake import CACHE, OUT
from sample import rank


def load_review():
    labels={}
    for name in ("second_dev.csv","calibration_review.csv"):
        with (OUT/name).open() as f:
            for r in csv.DictReader(f):
                assert r["key"] not in labels
                labels[r["key"]]=r
    return labels


def main():
    labels=load_review();all_scores={r["key"]:r for r in json.loads((OUT/"fact_dev.json").read_text())}
    sample=json.loads((OUT/"sample.json").read_text())["samples"]
    data=json.loads((CACHE/"CAP.json").read_text())
    dev={r["key"]:data[r["release_id"]][r["turn"]]["question"] for r in sample if r["split"]=="dev"}
    assert set(all_scores)==set(dev) and set(labels)<=set(dev)
    assert all("facts" in c for r in all_scores.values() for c in r["candidates"])
    joint={"TE074-9":{7,8}}
    def covered(k,b):
        return joint.get(k,{int(labels[k]["fact"])}) <= set(b.get("facts",[]))
    def select(keys):
        trial=[]
        for mask,threshold in product((.5,1.),[i/20 for i in range(-2,22)]):
            cfg=dict(mask_weight=mask,rank_weight=.25,joint_penalty=.12,reuse_threshold=threshold,
                     clarify_threshold=.90,rank_gap=.12,topic_threshold=.38)
            events=[(k,labels[k],fact_action(all_scores[k],cfg,dev[k])) for k in keys]
            positives=sum(a["route"]=="REUSE" for _,a,_ in events)
            negatives=len(events)-positives
            matches=sum(a["route"]=="REUSE" and b["action"]=="reuse" and covered(k,b) for k,a,b in events)
            false=sum(b["action"]=="reuse" and (a["route"]!="REUSE" or not covered(k,b)) for k,a,b in events)
            value=matches/max(1,positives)-false/max(1,negatives)
            trial.append((value,-false,threshold,mask,cfg))
        return max(trial,key=lambda t:t[:4])[-1]
    # Optimize on all annotated domains: the policy does not see an oracle audio domain flag.
    folds={k:int(rank("calibration/"+k)[:8],16)%5 for k in labels}
    held=[]
    for f in range(5):
        cfg=select([k for k in labels if folds[k]!=f])
        for k in labels:
            if folds[k]==f:
                held.append(dict(key=k,gold=labels[k]["route"],gold_fact=int(labels[k]["fact"]),
                                 **fact_action(all_scores[k],cfg,dev[k])))
    settings=select(list(labels))
    settings.update(development_only=True,reviewed=len(labels),source="Two development-only Codex readings; no test annotations or acoustic answers",
                    inputs={n:sha256((OUT/n).read_bytes()).hexdigest() for n in
                            ("fact_dev.json","second_dev.csv","calibration_review.csv","actions.py","fact_reader.py")})
    (OUT/"settings.json").write_text(json.dumps(settings,indent=2)+"\n")
    (OUT/"calibration_oof.json").write_text(json.dumps(held,indent=2)+"\n")
    print("Fit using",len(held),"source-disjoint development items; five-fold held-out decisions archived.")
    print("Out-of-fold reuse:",sum(r["action"]=="reuse" for r in held),"of",len(held))


if __name__=="__main__":
    main()

