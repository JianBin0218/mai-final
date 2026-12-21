"""Immutable decisions for the post-review experiment. NumPy only."""
from budget_audio import K,HERE,BUILD,WORK,OUT,CORPORA,read,sha
from pairing import SEEDS,MODELS
from sources import freeze
from cohorts import write_scores,get_scores
from paired import summary
from pathlib import Path
import numpy as np

DESIGN=HERE/"review_protocol.md"
PROTOCOL="d9f06324dc72218c938b7f564629b1715d4ab6e0afdd664fc95f0e7bbb90186a"
OLD_FITS=tuple(range(1009,1019))
LAB_FITS=tuple(range(2009,2019))
PILOT=SEEDS[0]
STOPS=(1,2,4,6)
EQUAL=("varied",2)
COUNT=1344*4
BATCH=24
STEPS=COUNT//BATCH
assert len(set(OLD_FITS+LAB_FITS+SEEDS))==26 and STEPS==224


def schedule_check(arr,n_epochs):
    assert arr.shape==(n_epochs,STEPS,BATCH,2)
    layout=None
    for i,row in enumerate(arr.reshape(n_epochs,-1,2)):
        ids,orders=row.T
        assert np.array_equal(np.sort(ids),np.arange(COUNT))
        assert np.isin(orders,[0,1]).all()
        by_id=orders[np.argsort(ids)]
        if layout is None:
            layout=by_id
        assert np.array_equal((layout+i)%2,by_id)


def path(m,corpus,seed,epoch):
    assert m in MODELS and corpus in CORPORA and seed in SEEDS and epoch in STOPS
    return OUT/m/f"matched-{corpus}-{seed}-ep{epoch}.npz"


def inputs(m):
    assert sha(DESIGN)==PROTOCOL
    assert (OUT/f"{m}-encoder.json").is_file()
    files=[K/"coupling/training.json",K/"coupling/train.py",K/"coupling/fit_design.json",K/"run.py",
           HERE/"budget_train.py",HERE/"budget_design.py",HERE/"budget_audio.py",
           HERE/"screen.py",HERE/"training_sources.json",OUT/f"{m}-encoder.json"]
    return dict(protocol=PROTOCOL,files={str(p):sha(p) for p in files},model=m,
                batch=BATCH,steps=STEPS,labels_per_epoch=COUNT,learning_rate=.001,seed_list=list(SEEDS))


def decide(rows):
    assert [(r["corpus"],r["epoch"]) for r in rows]==[(c,e) for c in CORPORA for e in STOPS]
    choice=max(rows,key=lambda r:(r["M"],-r["epoch"],-CORPORA.index(r["corpus"])))
    return dict(corpus=choice["corpus"],epoch=choice["epoch"],candidates=rows)


def dev_rate(z):
    assert z.shape==(128,4,2,2) and np.isfinite(z).all()
    return float(summary(z)["match_pair"].mean()*100.)


def check_snapshot(m,c,seed,ep,proof=None):
    data,meta=get_scores(path(m,c,seed,ep))
    assert (meta["model"],meta["corpus"],meta["seed"],meta["epoch"])==(m,c,seed,ep)
    assert meta["updates"]==STEPS*ep and meta["questions"]==COUNT*ep
    if proof is not None:
        assert meta["input"]==proof
    assert set(data)=={"tokens","scale","bias","dev"}
    width={"qwen":4096,"dasheng":3584}[m]
    for k in ("tokens","scale","bias"):
        assert data[k].shape==((4,width) if k=="tokens" else (width,))
        assert np.isfinite(data[k]).all() and data[k].dtype==np.float32
    assert dev_rate(data["dev"])==meta["M"]
    return meta


def screen(m):
    hp=inputs(m)
    outcome={}
    for method in ("blind","current","matched"):
        rows=[]
        for c in CORPORA:
            for ep in STOPS:
                if method=="matched":
                    p=check_snapshot(m,c,PILOT,ep,hp)
                    rate,stamp=p["M"],p["scores"]
                else:
                    folder=BUILD/m/c/method
                    f=folder/f"ep{ep:02d}.npz"
                    stamp=sha(f)
                    assert read(folder/"trace.json")["records"][ep]["pred"]==stamp
                    with np.load(f,allow_pickle=False) as block:
                        rate=dev_rate(block["logits"])
                rows.append(dict(corpus=c,epoch=ep,M=rate,hash=stamp))
        outcome[method]=decide(rows)
    assert variant(outcome,"blind")==EQUAL
    assert variant(outcome,"current")==("varied",4 if m=="qwen" else 2)
    return outcome


def variant(selection,key="matched"):
    return selection[key]["corpus"],selection[key]["epoch"]


def selected(m):
    return read(OUT/f"{m}-choice.json")


def jobs(m,selection):
    # Complete the equal-exposure comparison and the independent choice.
    early=variant(selection)
    for seed in SEEDS[1:]:
        for c in CORPORA:
            epochs=sorted({e for name,e in (EQUAL,early) if name==c})
            if epochs:
                yield c,seed,epochs
