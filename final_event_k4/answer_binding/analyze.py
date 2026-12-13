"""Portable replay from compressed per-quartet logits and fixed design."""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from design import PLAN, MODELS, SEEDS, prompts, read, save, sha, wanted

ROOT = Path(__file__).resolve().parent
ARMS = ("original", "edit", "sham")
ALL = ("full",) + ARMS
FORMS = ("canonical", "present", "absent")


def decision(pair, order):
    a,b = pair
    assert math.isfinite(a) and math.isfinite(b)
    # Layout zero offers yes (or the first named alternative) as A.
    return int(int(b > a) == order)


def checks(c, item):
    assert item["path"] == c["path"] and len(item["states"]) == 12
    writers, readers = prompts(c)
    assert set(item["full"]) == set(readers)
    states = {(s["seed"],s["w"]): s for s in item["states"]}
    assert set(states) == {(seed,w) for seed in SEEDS for w in range(4)}
    for (seed,w),s in states.items():
        d = states[seed,w^1]
        assert c["bits"][w]+c["bits"][w^1] == 1
        assert math.isclose(abs(s["shift"]), abs(s["control"]), abs_tol=1e-6)
        assert abs(s["coord"]["canonical"] + s["shift"] - d["coord"]["canonical"]) < 5e-4
        assert abs(s["shift"] + d["shift"]) < 1e-6
        assert set(s["coord"]) == set(writers)
        assert all(math.isfinite(x) for x in s["coord"].values())
        assert set(s["logits"]) == set(s["hashes"]) == set(ARMS)
        for arm in ARMS:
            assert set(s["logits"][arm]) == {key for key in readers if wanted(key,w)}
            assert len(bytes.fromhex(s["hashes"][arm])) == 32
        assert s["hashes"]["original"] != d["hashes"]["original"]
        for t,r in s["ridge"].items():
            assert int(t)//2 != w//2 and set(r)==set(ARMS+("center",))
            assert all(math.isfinite(x) for x in r.values())
    return states


def records(c, item):
    states = checks(c,item)
    bits = c["bits"]
    for (seed,w),s in states.items():
        truth = bits[w]
        b = (w & 2) ^ 2
        # Target order is determined by the construction label, never by the logits.
        other = [b+1-bits[b], b+bits[b]]
        assert [bits[i] for i in other] == [1,0]
        logits = dict(full=item["full"], **s["logits"])
        def pred(arm, target, layout, task="canonical"):
            return decision(logits[arm][f"{task}/{target}/{layout}"],layout)

        for o in (0,1):
            row = dict(domain=c["domain"],group=c["group"],fold=c["fold"],path=c["path"],
                       seed=seed,writer=w,truth=truth,layout=o)
            v = {}
            for task in FORMS:
                sign = s["coord"][task] > 0
                v[task+"_axis_presence"] = sign == truth
                v[task+"_axis_truth"] = sign == (truth ^ int(task == "absent"))
                v[task+"_axis_yes"] = sign
            v["axis_both"] = v["canonical_axis_truth"] and (states[seed,w^1]["coord"]["canonical"] > 0) != truth
            v["axis_polarity_flip"] = v["present_axis_yes"] != v["absent_axis_yes"]
            v["axis_present_absent_correct"] = v["present_axis_truth"] and v["absent_axis_truth"]
            v["move"] = abs(s["shift"])
            for arm in ALL:
                y,n = [pred(arm,t,o) for t in other]
                v[arm+"_same"] = y==n
                v[arm+"_both"] = (y,n)==(1,0)
                v[arm+"_acc"] = (1+y-n)/2
                v[arm+"_old"] = y==n==truth
                v[arm+"_writer_acc"] = pred(arm,w,o)==truth
                v[arm+"_writer_both"] = pred(arm,w,o)==truth and pred(arm,w^1,o)!=truth
                v[arm+"_identity"] = pred(arm,b,o,"identity")==bits[b]
                v[arm+"_identity_flip"] = pred(arm,b,o,"identity")!=pred("original",b,o,"identity")
                v[arm+"_flip"] = sum(pred(arm,t,o)!=pred("original",t,o) for t in other)/2
                for task in FORMS:
                    answers = [pred(arm,t,o,task) for t in other]
                    v[arm+"_"+task+"_correct"] = sum(a==(bits[t]^int(task=="absent")) for t,a in zip(other,answers))/2
                    v[arm+"_"+task+"_donor"] = sum(a!=truth for a in answers)/2
                    v[arm+"_"+task+"_yes"] = sum(answers)/2
                if arm in ("edit","sham"):
                    for key,targets in (("joint",other),("own",[w,w^1])):
                        v[arm+"_"+key] = all(pred("original",t,o)==truth and pred(arm,t,o)!=truth for t in targets)
                    v[arm+"_reverse"] = all(pred("original",t,o)==truth and pred(arm,t,1-o)!=truth for t in other)
                    v[arm+"_cross"] = all(pred("original",t,o^j)==truth and pred(arm,t,o^j)!=truth for j,t in enumerate(other))
                    v[arm+"_strict"] = all(pred("original",t,i)==truth and pred(arm,t,i)!=truth
                                            for t in other for i in (0,1))
            for k in ("joint","own","reverse","cross","strict","identity_flip","identity","flip",
                      "present_donor","absent_donor","canonical_donor"):
                v["diff_"+k] = v["edit_"+k] - v["sham_"+k]
            for k in ("both","acc","identity","writer_acc"):
                v["loss_"+k] = v["full_"+k] - v["original_"+k]
            # Ratio diagnostics on the subset with an exact training stem.
            vals = defaultdict(list)
            for k,r in s["ridge"].items():
                t=int(k)
                for arm,score in r.items():
                    vals[arm].append((score>0)==bits[t])
                vals["flip"].append((r["original"]>0)!=(r["edit"]>0))
                vals["native_flip"].append(pred("original",t,o)!=pred("edit",t,o))
                vals["native_acc"].append(pred("original",t,o)==bits[t])
                vals["flip_diff"].append(vals["native_flip"][-1]-vals["flip"][-1])
            row["eligible"] = len(s["ridge"])
            for k in ("original","edit","sham","center","flip","native_flip","native_acc","flip_diff"):
                v["ridge_"+k] = sum(vals[k]) / max(row["eligible"],1)
            yield row,{k:float(x) for k,x in v.items()}


def measure(records,domain):
    info = [r for r,v in records]
    keys = list(records[0][1])
    x = np.array([[v[k] for k in keys] for _,v in records])
    ids = np.array([r["group"] for r in info])
    fold = np.array([r["fold"] for r in info])
    seed = np.array([r["seed"] for r in info])
    eligible = np.array([r["eligible"] for r in info])
    weights = np.ones_like(x)
    weights[:, [k.startswith("ridge_") for k in keys]] = eligible[:,None]
    gids = sorted(set(ids))
    n = 32 if domain=="ESC" else 40
    assert len(gids)==n and len(info)==n*4*4*3*2
    blocks = np.stack([np.flatnonzero(ids==g) for g in gids])
    strata = fold[blocks[:,0]]
    assert (fold[blocks]==strata[:,None]).all()
    avg = lambda ix: np.sum((x*weights)[ix],axis=0)/weights[ix].sum(axis=0)
    num = (x*weights)[blocks].sum(axis=1)
    den = weights[blocks].sum(axis=1)
    rng = np.random.default_rng(20261212)
    draw = np.zeros((10000,n),dtype=int)
    for f in sorted(set(strata)):
        keep=np.flatnonzero(strata==f)
        assert len(keep)==(32 if domain=="ESC" else 4)
        draw[:,keep]=rng.multinomial(len(keep), np.ones(len(keep))/len(keep),len(draw))
    assert (draw@den > 0).all()
    samples = (draw@num)/(draw@den)
    report = np.vstack((avg(slice(None)),np.quantile(samples,[.025,.975],axis=0))).T
    est = dict(zip(keys, report.tolist()))
    per_seed = {s:dict(zip(keys,avg(seed==s).tolist())) for s in SEEDS}
    asserts = dict(full=est["full_acc"][1]>.5 and est["loss_both"][1]>0,
                   positive_effect=est["diff_joint"][1]>0,
                   polarity=all(est["full_"+t+"_correct"][1]>.5 for t in ("present","absent")),
                   positive_writer=est["present_axis_truth"][1]>.5,
                   identity=est["full_identity"][1]>.5)
    return dict(groups=n, states=len(info)//2, layouts=len(info), eligible=int(eligible.sum()//2),
                counts={k:int(x[:,keys.index(k)].sum()) for k in ("edit_joint","sham_joint",
                        "edit_strict","sham_strict","original_both","full_both")},
                checks=asserts, estimates=est, seeds=per_seed)


def replay(m):
    design=read(ROOT/"design.json")
    assert design["protocol"]==PLAN==sha(ROOT/"PROTOCOL.md")
    for name,val in design["scripts"].items():
        assert sha(ROOT/name)==val
    meta=read(ROOT/m/"complete.json")
    assert meta["design"]==sha(ROOT/"design.json") and m==meta["model"]
    assert len(meta["groups"])==72
    clips = {c["path"]:c for c in design["clips"]}
    by_domain=defaultdict(list)
    used=set()
    for name,checksum in meta["groups"].items():
        file=ROOT/m/name
        assert sha(file)==checksum
        batch=json.loads(gzip.decompress(file.read_bytes()))
        assert batch["model"]==m and batch["design"]==meta["design"]
        assert len(batch["clips"])==4
        for item in batch["clips"]:
            c=clips[item["path"]]
            assert (c["domain"],c["group"])==(batch["domain"],batch["group"])
            assert list(prompts(c))==design["prompts"][c["path"]]
            assert c["path"] not in used
            used.add(c["path"])
            by_domain[c["domain"]].extend(records(c,item))
    assert used==set(clips)
    result={k:measure(v,k) for k,v in by_domain.items()}
    save(ROOT/m/"summary.json",result)
    with (ROOT/m/"trials.csv").open("w",newline="") as f:
        writer=None
        for block in by_domain.values():
            for row,values in block:
                if writer is None:
                    writer=csv.DictWriter(f,fieldnames=list(row)+list(values))
                    writer.writeheader()
                writer.writerow({**row,**values})
    for d,r in result.items():
        print(m,d,r["counts"],r["checks"])
        for metric in ("diff_joint","diff_strict","loss_both","ridge_flip_diff","diff_present_donor",
                       "diff_absent_donor","absent_axis_truth","full_identity","original_identity"):
            print(metric, *(round(100*f,2) for f in r["estimates"][metric]))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",choices=MODELS)
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError("Please enable Python assertions.")
    for model in ([args.model] if args.model else MODELS):
        replay(model)
