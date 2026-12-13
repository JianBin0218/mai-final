"""Match all models and bootstrap independent groups of four original sources."""
import csv
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path("final_event_k4")
ARMS = ("question_choices", "question", "audio_only", "full_audio", "text_only")
GROUPS = 32
draws = np.random.default_rng(20261209).integers(GROUPS, size=(10000,GROUPS))

def interval(values):
    v = np.asarray(values, dtype=float)
    assert v.shape==(GROUPS,)
    return dict(estimate=v.mean(), ci95=np.quantile(v[draws].mean(1),[.025,.975]).tolist())

def correct(r):
    return r["yes"] == r["predicted_yes"]

def summarize(rows):
    rows = list(rows)
    groups = defaultdict(dict)
    for r in rows:
        g, event, order = (int(r[k]) for k in ("group","event","order"))
        a,b = map(int,r["slots"])
        assert bool(int(r["yes"])) == (event in (a,b))
        assert r["predicted_yes"] == str(int((float(r["logit_B"])>float(r["logit_A"]))==bool(order)))
        k = a,b,event,order
        assert k not in groups[g]
        groups[g][k] = r
    assert set(groups)==set(range(GROUPS))
    measures = defaultdict(list)
    for g in range(GROUPS):
        d = groups[g]
        assert len(d)==32
        hits = {key:correct(r) for key,r in d.items()}
        measures["accuracy"].append(np.mean(list(hits.values())))
        measures["yes_recall"].append(np.mean([hits[k] for k,r in d.items() if r["yes"]=="1"]))
        measures["no_recall"].append(np.mean([hits[k] for k,r in d.items() if r["yes"]=="0"]))
        pairs, strict_pairs = [], []
        for e in range(4):
            for fixed in ((2,3) if e<2 else (0,1)):
                both = []
                for o in (0,1):
                    keys = [(j,fixed,e,o) for j in (0,1)] if e<2 else [(fixed,j,e,o) for j in (2,3)]
                    assert {d[k]["yes"] for k in keys}=={"0","1"}
                    both.append(all(hits[k] for k in keys))
                pairs.extend(both)
                strict_pairs.append(all(both))
        measures["matched_pair_both_correct"].append(np.mean(pairs))
        measures["matched_pair_both_layouts_correct"].append(np.mean(strict_pairs))
        joint, strict_joint = [], []
        for a in (0,1):
            for b in (2,3):
                all_four=[all(hits[a,b,e,o] for e in range(4)) for o in (0,1)]
                joint.extend(all_four)
                strict_joint.append(all(all_four))
        measures["same_clip_all_four_correct"].append(np.mean(joint))
        measures["same_clip_all_four_both_layouts"].append(np.mean(strict_joint))
    denoms=dict(accuracy=1024,yes_recall=512,no_recall=512,matched_pair_both_correct=512,
                matched_pair_both_layouts_correct=256,same_clip_all_four_correct=256,
                same_clip_all_four_both_layouts=128)
    return {k:dict(**interval(v), correct=round(float(np.mean(v))*denoms[k]), denominator=denoms[k])
            for k,v in measures.items()}, measures

def analyze_run(directory=ROOT):
    run = json.loads((directory/"run.json").read_text())
    clipdata = json.loads((ROOT/"clips.json").read_text())["test"]
    all_paths={c["path"] for c in clipdata}
    assert len(all_paths)==128
    by_arm={}
    metrics={}
    primary={}
    keys=None
    for arm in ARMS:
        rows=list(csv.DictReader((directory/f"scores-{arm}.csv").open()))
        matched=[r for r in rows if r["condition"]=="matched"]
        by_arm[arm]=matched
        items={(r["path"],r["event"],r["order"],r["yes"]) for r in matched}
        assert len(matched)==len(items)==1024 and (keys is None or keys==items)
        keys=items
        metrics[arm],primary[arm]=summarize(matched)
    blind=defaultdict(list)
    for r in by_arm["audio_only"]:
        blind[r["path"]].append(r)
    assert set(blind)==all_paths
    assert all(len(rs)==8 and len({r["category"] for r in rs})==4 and
               len({r["latent_hash"] for r in rs})==1 for rs in blind.values())
    assert len({rs[0]["latent_hash"] for rs in blind.values()})==128
    assert run["evaluation"]["audio_only"]["unique_writer_outputs_computed"]==128
    cross=[r for r in csv.DictReader((directory/"scores-question_choices.csv").open()) if r["condition"]=="crossed"]
    metrics["question_choices_crossed"],primary["question_choices_crossed"]=summarize(cross)
    idx={(r["path"],r["event"],r["order"]):r for r in by_arm[ARMS[0]]}
    keep_slot=0
    for r in cross:
        base=idx[r["path"],r["event"],str(1-int(r["order"]))]
        assert r["latent_hash"]==base["latent_hash"]
        keep_slot+=r["predicted_yes"]!=base["predicted_yes"]
    contrasts={}
    for a,b in [*combinations(ARMS[:3],2),*( (a,"text_only") for a in ARMS[:4]),
                ("question_choices","question_choices_crossed")]:
        contrasts[f"{a} - {b}"]={k:interval(np.subtract(primary[a][k],primary[b][k]))
                                 for k in ("matched_pair_both_correct","accuracy","same_clip_all_four_correct")}
    obj=dict(metrics=metrics, contrasts=contrasts, blind_reuse=dict(writes=128,unique_hashes=128,
        reads=1024,questions_per_clip=4,option_layouts=2),crossed_keep_letter=dict(count=keep_slot,total=len(cross)))
    return obj, primary

def main():
    obj, _ = analyze_run()
    (ROOT/"analysis.json").write_text(json.dumps(obj, indent=2))
    for arm,m in obj["metrics"].items():
        print(arm,[(k,m[k]["correct"],m[k]["denominator"]) for k in ("accuracy","matched_pair_both_correct","same_clip_all_four_correct","same_clip_all_four_both_layouts")])
    for name,comp in obj["contrasts"].items(): print(name, comp["matched_pair_both_correct"])

if __name__=="__main__":
    main()
