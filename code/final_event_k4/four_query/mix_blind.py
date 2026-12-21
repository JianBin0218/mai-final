"""Lock the audio-only input control separately from the mixed writer grid."""
from pathlib import Path
import sys
import numpy as np

import mix_design as base
from mix_design import (ROOT, WORK, HERE, SEEDS, MODELS, N, BATCH, sha, digest,
                        read, freeze, get_scores, initial, archived, order, weights)


OUT=ROOT/"blind"
LOCAL=WORK/"blind"
PLAN=HERE/"mix_blind.md"
PROTOCOL="0e78a3736ab6bbf3fc28bbe3e9ca6ce0b5e7d3c5ec6c46b4344ce5065af7488a"
DESIGN=OUT/"design.json"
LOCK=OUT/"lock.json"
ARMS=("omit","blind")


def params(m,s,arm):
    assert m in MODELS and s in SEEDS and arm in ARMS
    return weights(m,0,s) if arm=="omit" else OUT/m/f"blind-{s}.npz"


def inputs(m,s):
    before=archived(m,s)
    data,meta=get_scores(initial(m,s))
    assert {key:digest(val) for key,val in data.items()}==meta["input"]["initial"]==before["initial"]
    schedule=order(m,s).reshape(N,BATCH,2)
    assert all(entry["micro"]==BATCH for entry in before["devices"])
    return dict(model=m,seed=s,initial=before["initial"],order=before["order"],
                initialization=sha(initial(m,s)),schedule=digest(schedule),
                matched=before["scores"],updates=N,batch=BATCH,questions=N*BATCH)


def design():
    assert sha(PLAN)==PROTOCOL
    main=base.verify()
    files=[HERE/"mix_blind.py",HERE/"mix_blind_fit.py",Path("b3_latent.py"),Path("b2_mixtures.py")]
    return dict(protocol=PROTOCOL,primary=main,files={str(f):sha(f) for f in files},
                training={m:{str(s):inputs(m,s) for s in SEEDS} for m in MODELS})


def verify():
    assert read(DESIGN)==design()
    return sha(DESIGN)


def spec(m,s,key):
    ref=read(DESIGN)["training"][m][str(s)]
    assert ref==inputs(m,s)
    return dict(**ref,design=key,stem=None)


def check_fit(m,s,key):
    data,row=get_scores(params(m,s,"blind"))
    assert row["input"]==spec(m,s,key)
    assert row["updates"]==N and row["questions"]==N*BATCH==10752
    devs=row["devices"]
    assert devs and devs[0]["first"]==1
    for r in devs:
        assert 1<=r["first"]<=N and (r["first"]-1)%16==0
        assert "uuid" not in r and len(r["device_sha256"])==64
    trace=np.asarray(row["trace"])
    assert trace.shape==(N,3) and np.isfinite(trace).all()
    assert (trace>=0).all() and (trace[:,1]<=BATCH).all()
    assert set(data)=={"tokens","scale","bias"}
    width={"qwen":4096,"dasheng":3584}[m]
    for name,v in data.items():
        assert v.dtype==np.float32 and np.isfinite(v).all()
        assert v.shape==((4,width) if name=="tokens" else (width,))
    return row


def build():
    import mix_lock, mix_between
    main=mix_lock.locked()
    between=mix_between.locked()
    key=verify()
    files=[PLAN,DESIGN,HERE/"mix_blind_infer.py",HERE/"mix_blind_stats.py"]
    training=[]
    for m in MODELS:
        for s in SEEDS:
            check_fit(m,s,key)
            for role in ARMS:
                p=params(m,s,role)
                files.extend([p,p.with_suffix(".json")])
                if role=="blind":
                    training.append(p)
    assert len(training)==12 and set(training)==set(OUT.glob("*/blind-*.npz"))
    assert not list(OUT.glob("*/*.part"))
    return dict(primary=main,refinement=between,design=key,
                files={str(p):sha(p) for p in files})


def locked():
    assert build()==read(LOCK)
    return sha(LOCK)


if __name__=="__main__":
    mode,=sys.argv[1:]
    assert mode in ("design","test","lock","check")
    if mode=="design":
        OUT.mkdir(exist_ok=True,parents=True)
        freeze(DESIGN,design())
    print("Verified matched writer starts, label orders and microbatch size",verify())
    if mode in ("lock","check"):
        if mode=="lock":
            freeze(LOCK,build())
        print("Verified no-question control lock",locked())
