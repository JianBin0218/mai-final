"""Secondary contrast on the same support recordings. Only this experiment reads their labels."""
import argparse
import numpy as np
from cohorts import HERE, read, sha, get_scores
from natural_dev import copy_exact
from natural_fit import (CACHE, DEV, OUT, CONFIG, PILOT, SEEDS, MODELS, EPOCHS, WIDTH, correct_rates)
from natural_teach import examples, teacher, SUPPORT
from sources import freeze

LABELS = OUT/"support_labels.json"
LABELLED = ("labels","labels_delta")
DELTA = .25
DEVELOP = OUT/"supervised"
CHOICES = OUT/"supervised.json"


def project():
    rows,_ = examples()
    selected = read(OUT/"sources.json")["support"]
    assert len(rows)==len(selected)==472
    result=[]
    for c,r in zip(rows,selected,strict=True):
        assert c["key"]==r["key"] and r["stems"]==c["stems"] and r["split"]=="train"
        assert r["bits"]==[int(x>=2) for x in r["yes"]]
        result.append(dict(key=c["key"],bits=r["bits"]))
    return dict(support=SUPPORT,rows=result)


def targets():
    labels=read(LABELS)
    assert labels["support"]==SUPPORT
    assert [c["key"] for c in labels["rows"]]==[f"s{i:03}" for i in range(472)]
    y=np.array([c["bits"] for c in labels["rows"]],np.int64).reshape(-1)
    count=np.bincount(y)
    assert count.tolist()==[778,1110]
    weight=len(y)/(2*count[y])
    assert np.allclose(np.bincount(y,weights=weight),944.)
    return y.astype("f4"),weight.astype("f4")


def folder(m,arm,seed,local):
    assert m in MODELS and arm in LABELLED and seed in SEEDS
    base=CACHE/m/"supervised" if local else DEVELOP/m
    return base/f"{arm}-{seed}"


def identity(m,arm,seed):
    files=["natural_label","natural_supervised","natural_train","natural_fit","four","full_width","read_fixed"]
    return dict(model=m,arm=arm,seed=seed,config=CONFIG,penalty=DELTA if arm=="labels_delta" else 0.,
                labels=sha(LABELS),support=SUPPORT,development=sha(DEV),teacher=sha(OUT/f"{m}-teacher.npz"),
                weights=sha(HERE/f"evidence/writers/{m}-{seed}.npz"),
                inputs={s:sha(HERE/(s+".py")) for s in files})


def verify(m,arm,seed,epoch,local=True):
    d=folder(m,arm,seed,local)
    info=read(d/"fit.json")
    assert info["identity"]==identity(m,arm,seed)
    assert [e["epoch"] for e in info["epochs"]]==list(range(1,info["completed"]+1))
    assert 0<epoch<=info["completed"]<=CONFIG["epochs"]
    row=info["epochs"][epoch-1]
    assert row["steps"]==472*4//CONFIG["batch"]
    data,proof=get_scores(d/f"epoch{epoch:02}.npz")
    assert set(data)=={"key","gain","offset"} and proof["epoch"]==epoch
    assert all(v.shape==(4,WIDTH[m]) and v.dtype==np.float32 and np.isfinite(v).all() for v in data.values())
    assert proof["scores"]==row["checkpoint"] and proof["identity"]==info["identity"]
    out,meta=get_scores(d/f"epoch{epoch:02}-dev.npz")
    assert meta["scores"]==row["scores"] and meta["source"]==sha(DEV) and meta["writer"]==row["checkpoint"]
    assert set(out)=={"logits"} and out["logits"].shape==(80,4,2,2) and np.isfinite(out["logits"]).all()
    assert correct_rates(read(DEV)["recordings"],out["logits"])==row["development"]
    return row


def select(m,local=True):
    curve=[]
    for e in EPOCHS:
        fits={a:verify(m,a,PILOT,e,local) for a in LABELLED}
        mean=float(np.mean([v["development"]["pair"] for v in fits.values()]))
        curve.append(dict(epoch=e,fits=fits,pair=mean))
    epoch=max(curve,key=lambda v:(v["pair"],-v["epoch"]))["epoch"]
    return dict(seed=PILOT,epoch=epoch,curve=curve)


def summary(m,local=False):
    teacher(m)
    choice=select(m,local)
    fits={}
    for a in LABELLED:
        data=[dict(seed=s,**verify(m,a,s,choice["epoch"],local)) for s in SEEDS]
        avg={f:float(np.mean([v["development"][f] for v in data])) for f in ("pair","hit","fp")}
        fits[a]=dict(fits=data,summary=avg)
    return dict(stop=choice,fitted=fits)


def publish(m):
    choice=select(m)
    for a in LABELLED:
        for s in SEEDS:
            src,dst=folder(m,a,s,True),folder(m,a,s,False)
            copy_exact(src/"fit.json",dst/"fit.json")
            for e in (EPOCHS if s==PILOT else (choice["epoch"],)):
                verify(m,a,s,e)
                for suffix in (".npz",".json","-dev.npz","-dev.json"):
                    name=f"epoch{e:02}"+suffix
                    copy_exact(src/name,dst/name)
    assert summary(m,True)==summary(m)


def decisions(local=False):
    assert project()==read(LABELS)
    return dict(models={m:summary(m,local) for m in MODELS},labels=sha(LABELS),penalty=DELTA)


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("project","pilot","local","export","check"))
    p.add_argument("--models",nargs="+",default=MODELS,choices=MODELS)
    args=p.parse_args()
    if args.action=="project":
        freeze(LABELS,project())
        print("Label projection",np.bincount(targets()[0].astype(int)),sha(LABELS))
    elif args.action=="pilot":
        for m in args.models:
            chosen=select(m)
            print(m,"chosen common epoch",chosen["epoch"])
            for r in chosen["curve"]:
                print(r["epoch"],[v["development"] for v in r["fits"].values()])
    else:
        if args.action=="export":
            for m in MODELS:
                publish(m)
            freeze(CHOICES,decisions(local=True))
        result=decisions(local=args.action=="local")
        if args.action!="local":
            assert result==read(CHOICES)
        for m,q in result["models"].items():
            print(m,q["stop"]["epoch"],{a:v["summary"] for a,v in q["fitted"].items()})
