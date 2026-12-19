"""Audit the earlier 80 recordings, select stopping points, and export only development decisions."""
import argparse
import shutil
import numpy as np

from cohorts import HERE,read,sha,get_scores
from natural_fit import (ARMS, CACHE, OUT, DEV, SEEDS, PILOT, MODELS, EPOCHS, correct_rates, select,
                         pilot_dir, verify)
from sources import freeze

SIMPLE = ("wide","expand","partial","sharpen","soften","rare",
          "wide_2.0","partial_2.0","wide_0.5","partial_0.5")
DEVELOP = OUT/"development"


def copy_exact(source,dest):
    if dest.exists():
        assert sha(source)==sha(dest)
    else:
        dest.parent.mkdir(parents=True,exist_ok=True)
        temp = dest.with_suffix(".part")
        shutil.copyfile(source,temp)
        assert sha(temp)==sha(source)
        temp.replace(dest)


def publish(m):
    """Preserve all inspected checkpoints of the pilot, plus the chosen checkpoint of each other fit."""
    root = DEVELOP/m
    epoch = select(m)["epoch"]
    copy_exact(CACHE/m/"field"/"encoder.json",root/"encoder.json")
    for suffix in (".npz",".json"):
        copy_exact(CACHE/m/"field"/("pilot"+suffix),root/("pilot"+suffix))
    for a in ARMS:
        for s in SEEDS:
            src,dest = pilot_dir(m,a,s),root/f"{a}-{s}"
            copy_exact(src/"fit.json",dest/"fit.json")
            for e in (EPOCHS if s==PILOT else (epoch,)):
                verify(m,a,s,e)
                for suffix in (".npz",".json","-dev.npz","-dev.json"):
                    name = f"epoch{e:02}"+suffix
                    copy_exact(src/name,dest/name)
                verify(m,a,s,e,dest)


def average(rows,values):
    assert values.shape[1:] == (len(rows),4,2,2)
    estimates = [correct_rates(rows,v) for v in values]
    return {k:float(np.mean([r[k] for r in estimates])) for k in estimates[0]}


def shifted(values,bias):
    """Increase the yes-minus-no margin by one scalar in both layouts. Keep native tie rules."""
    assert values.shape[-2:]==(2,2)
    return values+float(bias)*np.eye(2)


def calibration(rows,values):
    curve = [dict(bias=i*.25,**average(rows,shifted(values,i*.25))) for i in range(-12,13)]
    chosen = max(curve,key=lambda r:(r["pair"],-abs(r["bias"]),-r["bias"]))
    return dict(chosen=chosen,grid=curve)


def reference(m):
    rows = read(DEV)["recordings"]
    assert len(rows)==80
    root = HERE/"evidence/human"
    old,meta = get_scores(root/f"{m}-questions.npz")
    data,record = get_scores(root/f"{m}-reference.npz")
    index = {r["key"]:r for r in rows}
    keys = record["identity"]["keys"]
    assert meta["ingestion"]==record and set(keys)==set(index) and len(keys)==len(index)==80
    rows = [index[k] for k in keys]
    assert record["identity"]["seeds"]==list(SEEDS)
    assert record["identity"]["waves"]==[r["wave"] for r in rows]
    w = np.stack([old[f"width-{s}"] for s in SEEDS])
    values = dict(wide=w,quarter=old["quarter"][None],native=data["native"][None],text=data["text"][None])
    return dict(archive={k:average(rows,x) for k,x in values.items()},
                calibration={k:calibration(rows,values[k]) for k in ("wide","native","quarter")},
                files=[meta["scores"],record["scores"]])


def analytical(m,root):
    values,meta = get_scores(root/"pilot.npz")
    assert meta["source"]==sha(DEV) and meta["seed"]==PILOT and meta["calls_per_request"]==1
    assert meta["script"]==sha(HERE/"natural_pilot.py") and set(values)==set(SIMPLE)
    rows = read(DEV)["recordings"]
    scores = {k:correct_rates(rows,values[k]) for k in SIMPLE}
    choice = max(SIMPLE,key=lambda k:scores[k]["pair"])
    encoder = read(root/"encoder.json")
    assert meta["encoder"]==sha(root/"encoder.json")
    assert encoder["audio"]==[r["wave"] for r in rows] and encoder["model"]==m
    previous,report = get_scores(HERE/f"evidence/human/{m}-questions.npz")
    old = report["ingestion"]
    index = {r["key"]:i for i,r in enumerate(rows)}
    order = [index[k] for k in old["identity"]["keys"]]
    assert [encoder["audio"][i] for i in order]==old["identity"]["waves"]
    v = values["wide"][order]
    w = previous[f"width-{PILOT}"]
    delta = dict(previous=old["device"],pilot=encoder["device"],choices=int(v.size//2),
                 flips=int((v.argmax(-1)!=w.argmax(-1)).sum()),
                 changed_features=sum(encoder["hashes"][j]!=old["features"][i] for i,j in enumerate(order)))
    return dict(seed=PILOT,candidates=scores,selected=choice,archive=meta["scores"],replay=delta)


def model(m,local):
    root = CACHE/m/"fits" if local else DEVELOP/m
    choice = select(m,root)
    epoch = choice["epoch"]
    values = {}
    rows = read(DEV)["recordings"]
    for a in ARMS:
        fits = []
        for seed in SEEDS:
            d = root/f"{a}-{seed}"
            record = verify(m,a,seed,epoch,d)
            fits.append(dict(seed=seed,**record))
        logits = np.stack([get_scores(root/f"{a}-{s}"/f"epoch{epoch:02}-dev.npz")[0]["logits"]
                           for s in SEEDS])
        values[a] = dict(fits=fits,summary=average(rows,logits))
    return dict(reference=reference(m),simple=analytical(m,CACHE/m/"field" if local else root),
                stop=choice,fitted=values)


def decisions(local=False):
    models = {m:model(m,local) for m in MODELS}
    # One objective for both readers. Equal weight for each model, then fit. Prefer the simpler loss on a tie.
    rates = {a:float(np.mean([data["fitted"][a]["summary"]["pair"] for data in models.values()])) for a in ARMS}
    return dict(models=models,mean_development=rates,objective=max(ARMS,key=lambda a:rates[a]),
                recordings=80,source=sha(DEV),seeds=list(SEEDS))


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("baseline","pilot","local","export","check"))
    p.add_argument("--models",nargs="+",default=MODELS,choices=MODELS)
    args = p.parse_args()
    if args.action in ("baseline","pilot"):
        for m in args.models:
            if args.action=="baseline":
                row = reference(m)
                print(m,row["archive"],"chosen shifts",{k:v["chosen"] for k,v in row["calibration"].items()})
            else:
                result = analytical(m,CACHE/m/"field")
                print(m,"simple",result["selected"],result["candidates"][result["selected"]])
                choice = select(m)
                print(m,"epoch",choice["epoch"])
                for row in choice["candidates"]:
                    print(row["epoch"],{a:x["development"] for a,x in row["arms"].items()})
    else:
        target = OUT/"development.json"
        if args.action=="export":
            for m in MODELS:
                publish(m)
            freeze(target,decisions(local=True))
        result = decisions(local=args.action=="local")
        if args.action!="local":
            assert read(target)==result
        print(result["objective"],result["mean_development"])
        for m,item in result["models"].items():
            print(m,"simple",item["simple"]["selected"],"epoch",item["stop"]["epoch"],
                  {a:v["summary"] for a,v in item["fitted"].items()})
