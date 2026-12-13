"""Replace only the prompt of archived final-turn reads, holding history and routing fixed."""
import argparse
from collections import defaultdict
import json
from statistics import mean

from component_contrasts import ci
from grade_packets import literal_bit
from intake import CACHE, OUT
from shared_gate import write_fixed
from trace_cost import ARMS, SEEDS, digest, read


def one(model, scope):
    stamp=digest(OUT/"frozen.json")
    folder=OUT/model
    items={r["key"]:r for r in read(OUT/"sample.json")["samples"] if r["split"]=="test"}
    labels={r["key"]:r for r in read(OUT/"complete_source_audit.json")["rows"]}
    if scope=="random":
        archive=folder/"probability_outcomes.json"
        manifest=read(archive)
        assert manifest["freeze_sha"]==stamp
        sessions=[]
        for key,h in manifest["checkpoints"].items():
            path=CACHE.parent/"scores"/stamp/model/(key+".json")
            assert digest(path)==h
            sessions.append(read(path))
        assert len(sessions)==144
    else:
        archive=folder/"sessions.jsonl"
        assert digest(archive)==read(folder/"audit.json")["prediction_sha256"]
        sessions=list(map(json.loads,archive.read_text().splitlines()))
        assert len(sessions)==432
    details=[]
    for case in sessions:
        k=case["key"]
        assert case["stamp"]==stamp
        if k not in labels:continue
        s=items[k]
        gold=labels[k]
        # A human-history question and its original reference stay paired in this control.
        records={(r["arm"],r["seed"]):r for r in case["rows"] if r["history"]=="human" and r["turn"]==s["turn"]}
        direct=records["listen",17]
        assert direct["action"]=="read" and direct["encoded"]
        for (arm,seed),r in records.items():
            rerun=r["action"]=="read"
            changed=rerun and r["acoustic_query"]!=direct["acoustic_query"]
            # Numerical nondeterminism on identical prompts must not generate artificial intervention effects.
            answer=direct["reply"] if changed else r["reply"]
            row=dict(key=k,stratum=s["stratum"],arm=arm,seed=seed,read=int(rerun),rewritten=int(changed),
                     answer_changed=int(answer!=r["reply"]),same_input_mismatch=int(rerun and not changed and r["reply"]!=direct["reply"]))
            if gold["uncomplicated"]:
                bit=int(gold["meaning"]=="yes")
                row.update(current=int(literal_bit(r["reply"])==bit),original=int(literal_bit(answer)==bit))
            details.append(row)
    groups=[]
    for arm in ARMS:
        seeds=SEEDS if arm=="frozen" else (17,)
        for seed in ([*seeds,"mean"] if arm=="frozen" else seeds):
            chosen=defaultdict(list)
            for r in details:
                if r["arm"]==arm and (seed=="mean" or seed==r["seed"]):chosen[r["key"]].append(r)
            assert len(chosen)==(15 if scope=="random" else 186)
            stats=defaultdict(list)
            for key,rows in chosen.items():
                assert len(rows)==(3 if seed=="mean" else 1)
                if "current" in rows[0]:
                    stats[items[key]["stratum"]].append(mean(r["original"]-r["current"] for r in rows))
            def total(field):
                return sum(mean(r[field] for r in rows) for rows in chosen.values() if field in rows[0])
            gains=sum(mean(max(0,r["original"]-r["current"]) for r in rows) for rows in chosen.values() if "current" in rows[0])
            losses=sum(mean(max(0,r["current"]-r["original"]) for r in rows) for rows in chosen.values() if "current" in rows[0])
            groups.append(dict(arm=arm,seed=seed,n=len(chosen),binary=sum(map(len,stats.values())),gains=gains,losses=losses,
                               paired_interval=list(map(float,ci(stats))),**{f:total(f) for f in
                               ("read","rewritten","answer_changed","same_input_mismatch","current","original")}))
    obj=dict(sample=scope,archive_sha=digest(archive),labels_sha=digest(OUT/"complete_source_audit.json"),
             method="Paired final human-prefix turn. Keep actual skip and unchanged-input responses. For changed read queries substitute the observed direct replay with identical history, source and reader. No estimate of revised policy latency or counterfactual later turns.",summary=groups,cases=details)
    write_fixed(folder/("original_query_"+scope+".json"),obj)
    for r in groups:
        if r["seed"]=="mean" or r["arm"]=="topic":print(model,scope,r)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=("qwen","dasheng","voxtral"))
    p.add_argument("scope",choices=("random","all"))
    a=p.parse_args()
    one(a.model,a.scope)
