"""Select one recipe per backbone on the old development set. No new recording is opened."""
import argparse
from pathlib import Path
import numpy as np
from paired import HERE, BUILD, read, sha, summary
from sources import freeze
from pairing import MODELS, SEEDS

ARMS = ("fixed", "current", "repeat", "prior", "alternate")
PILOTS = ("wider", "varied")
EPOCHS = (1, 2, 4, 6)


def verified(m, name, epoch, arm):
    root = BUILD/m/name/arm
    trace = read(root/"trace.json")
    meta = trace["settings"]
    assert meta["model"]==m and meta["name"]==name and trace["blind"]==(arm=="blind")
    for k,v in dict(epochs=6,batch=24,eval_batch=16,lr=.0004,bias_lr=.004,locality=4.,dense=False).items():
        assert meta[k]==v
    row = trace["records"][epoch]
    assert row["epoch"]==epoch and "pred" in row
    assert sha(root/f"ep{epoch:02}.pt")==row["checkpoint"]
    path = root/f"ep{epoch:02}.npz"
    assert sha(path)==row["pred"]
    with np.load(path,allow_pickle=False) as group:
        value = group["logits"]
    assert value.shape==(128,4,2,2) and np.isfinite(value).all()
    score = float(summary(value)["redirect_pair"].mean())
    assert abs(score*100-row["development"]["redirect_pair"]) <= .005001
    return score, meta, row


def select(m):
    rows = []
    for name in PILOTS:
        for ep in EPOCHS:
            p,meta,info = verified(m,name,ep,"blind")
            assert meta["seed"]==SEEDS[0] and meta["extra"] and meta.get("varied",False)==(name=="varied")
            rows.append(dict(name=name,epoch=ep,rate=p,predictions=info["pred"]))
    best = max(rows,key=lambda r:(r["rate"],-r["epoch"],-PILOTS.index(r["name"])))
    return dict(training=best["name"],epoch=best["epoch"],candidates=rows)


def choice(m):
    return read(BUILD/m/"choice.json")


def corpus(m,arm):
    if arm=="repeat":
        return "repeat"
    selected = choice(m)["training"]
    if arm=="alternate":
        return next(k for k in PILOTS if k!=selected)
    return selected


def identify(m, seed, arm):
    item = choice(m)
    assert seed in SEEDS and arm in ARMS
    name = corpus(m,arm) if arm=="alternate" else item["training"]
    if seed != SEEDS[0] or arm in ("repeat","prior"):
        name += f"_{arm}_{seed}" if arm in ("repeat","prior") else f"_{seed}"
    return name, item["epoch"], "current" if arm=="current" else "blind"


def validate(m, seed, arm):
    name,ep,key = identify(m,seed,arm)
    p,config,row = verified(m,name,ep,key)
    assert config["seed"]==seed and config.get("stop_epoch",ep)==ep
    assert config["extra"]==(arm!="repeat")
    assert config.get("varied",False)==(corpus(m,arm)=="varied")
    assert config.get("prior_only",False)==(arm=="prior")
    return p,row


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("models",nargs="+",choices=MODELS)
    args = p.parse_args()
    for m in args.models:
        selection = select(m)
        freeze(BUILD/m/"choice.json",selection)
        print(m,selection["training"],selection["epoch"],[(r["name"],r["epoch"],r["rate"]*100)
              for r in selection["candidates"]])
        for arm in ("fixed","current"):
            validate(m,SEEDS[0],arm)
