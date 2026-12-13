"""Score answer changes to a matched original-query replay beyond yes/no polarity."""
import csv
import json
import sys
from collections import defaultdict
from statistics import mean
from changed_replies import normalize
from component_contrasts import ci
from grade_packets import grade_key
from intake import CACHE, OUT
from shared_gate import write_fixed
from trace_cost import SEEDS, digest, read


def main(model,operation):
    folder=OUT/model
    p=folder/"original_query_all.json"
    report=read(p)
    assert digest(folder/"sessions.jsonl")==report["archive_sha"]
    assert digest(CACHE/"CAP.json")==read(OUT/"intake.json")["sha256"]["CAP.json"]
    samples={s["key"]:s for s in read(OUT/"sample.json")["samples"] if s["split"]=="test"}
    src=read(CACHE/"CAP.json")
    cases={r["key"]:r for r in map(json.loads,(folder/"sessions.jsonl").read_text().splitlines())}
    packets={};links=[]
    for item in report["cases"]:
        if item["arm"] not in ("frozen","topic"):continue
        k=item["key"];s=samples[k];n=s["turn"]
        pair=dict(key=k,arm=item["arm"],seed=item["seed"],stratum=item["stratum"])
        if item["answer_changed"]:
            turns=src[s["release_id"]]
            h=[[r["question"],r["answer"]] for r in turns[:n]]
            turn=turns[n]
            rows={(r["arm"],r["seed"]):r for r in cases[k]["rows"] if r["history"]=="human" and r["turn"]==n}
            a=rows[item["arm"],item["seed"]];b=rows["listen",17]
            assert a["acoustic_query"]!=b["acoustic_query"]==turn["question"]
            if normalize(a["reply"])!=normalize(b["reply"]):
                for tag,row in (("current",a),("original",b)):
                    ident,packet=grade_key("answer",history=h,question=turn["question"],reference=turn["answer"],response=row["reply"])
                    packets[ident]=packet;pair[tag]=ident
        links.append(pair)
    with (OUT/"changed_reply_review.csv").open() as f:
        grades={r["id"]:r for r in csv.DictReader(f)}
    if operation=="pending":
        for ident,packet in sorted(packets.items()):
            if ident[:18] not in grades:
                print(ident[:18],packet["question"],packet["reference"],packet["response"],sep=" | ")
        return
    stats=[]
    for arm,seed in [("topic",17),*[("frozen",s) for s in (*SEEDS,"mean")]]:
        data=defaultdict(list);gains=0;losses=0;changes=0
        for row in links:
            if row["arm"]!=arm or (seed!="mean" and row["seed"]!=seed):continue
            delta=0
            if "current" in row:
                changes+=1
                delta=int(grades[row["original"][:18]]["grade"]=="fully")-int(grades[row["current"][:18]]["grade"]=="fully")
            data[row["key"]].append(delta);gains+=delta==1;losses+=delta==-1
        assert len(data)==186 and all(len(v)==(3 if seed=="mean" else 1) for v in data.values())
        strata=defaultdict(list)
        for k,v in data.items():strata[samples[k]["stratum"]].append(mean(v))
        scale=3 if seed=="mean" else 1
        stats.append(dict(arm=arm,seed=seed,n=186,changed_text=changes/scale,full_gains=gains/scale,full_losses=losses/scale,
                          paired_interval=list(map(float,ci(strata)))))
    write_fixed(folder/"original_query_semantics.json",dict(input_sha=digest(p),reviews={k:grades[k[:18]] for k in sorted(packets)},
                rows=links,summary=stats))
    print(model,stats[0],stats[-1])


if __name__=="__main__":main(*sys.argv[1:])
