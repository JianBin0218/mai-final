"""Separate lock and CPU replay for the development-only grid refinement.

The seven-arm primary experiment never imports this module. The mask uses
whole-quartet prefixes and the original full-cross bijection. At every shared
fraction a consistency check compares the entire array against the old rule.
"""
import sys
import numpy as np

import mix_design as base
from mix_design import (ROOT, HERE, WORK, COUNT, BATCH, N, GRID, SEEDS, PILOT, MODELS,
                        read, sha, freeze, get_scores, digest, archived, dev_summary,
                        initial, order)
from measures import BITS

DEST=ROOT/"between"
LOCAL=WORK/"between"
EXTRA=(5,6,7)
PLAN="864e03ac8096013fcfd4ec4427a5a4e3e046e5c1a4287b4a358770bc1c0ff892"
DESIGN=DEST/"design.json"
LOCK=DEST/"lock.json"
assert not set(EXTRA).intersection(GRID)


def name(k):
    assert k in EXTRA
    return f"early{k:02d}"


def file(m,s,k):
    return DEST/m/f"{name(k)}-{s}.npz"


def marker(m):
    return DEST/f"{m}-choice.json"


def assignment(s,k):
    assert s in SEEDS and k in GRID+EXTRA
    rng=np.random.default_rng(2026122100+s)
    mask=np.zeros((7,48),bool)
    for row in mask:
        row[rng.permutation(48)[:3*k]]=True
    use=mask.ravel().repeat(16)
    j=np.arange(COUNT)
    cross=base.assignment(s,16)
    a=np.where(use,cross,j).astype("<i2")
    assert np.array_equal((a!=j),np.tile(use,(2,1)))
    assert np.array_equal(a[0,use]^1,a[1,use])
    truth=np.tile(BITS.flatten().astype(int),7*48)
    for w in a:
        assert np.array_equal(np.sort(w),j)
        assert np.array_equal(w//4,j//4)
        assert np.array_equal(w//2!=j//2,use)
        assert np.all(np.bincount(2*truth[w[use]]+truth[j[use]],minlength=4)==168*k//2)
    assert use.sum()*2==672*k
    if k in GRID:
        assert np.array_equal(a,base.assignment(s,k))
    return a


def design():
    assert sha(HERE/"mix_between.md")==PLAN
    original=base.verify()
    observation={}
    for k in (0,1,2,4,8):
        z=base.validate("qwen",PILOT,k,original)
        observation[str(k)]=dict(scores=z["scores"],dev=z["dev"])
    assert observation["4"]["dev"]["M"]==74.21875 and observation["8"]["dev"]["P"]==59.5703125
    rules={}
    for s in SEEDS:
        prior=np.zeros(COUNT,bool)
        configs={}
        for k in sorted(GRID+EXTRA):
            a=assignment(s,k)
            use=a[0]!=np.arange(COUNT)
            assert (use|~prior).all()
            prior=use
            configs[str(k)]=digest(a)
        rules[str(s)]=configs
    return dict(protocol=PLAN,primary=original,observed=observation,assignments=rules,
                files={str(HERE/p):sha(HERE/p) for p in ("mix_between.py","mix_between_fit.py")})


def verify():
    assert read(DESIGN)==design()
    return sha(DESIGN)


def inputs(m,s,k,lock):
    assert m in MODELS and s in SEEDS and k in EXTRA
    ref=archived(m,s)
    a=assignment(s,k)
    assert digest(a)==read(DESIGN)["assignments"][str(s)][str(k)]
    return dict(design=lock,model=m,seed=s,k=k,initial=ref["initial"],reference=ref["scores"],
                order=ref["order"],cross=672*k,original=2*COUNT-672*k,assignment=digest(a))


def validate(m,s,k,lock):
    vals,meta=get_scores(file(m,s,k))
    assert meta["input"]==inputs(m,s,k,lock)
    assert meta["steps"]==N and meta["questions"]==2*COUNT==10752
    trace=np.asarray(meta["trace"])
    assert trace.shape==(N,3) and np.isfinite(trace).all() and (trace[:,0]>=0).all()
    assert (trace[:,1]>=0).all() and (trace[:,1]<=BATCH).all()
    assert (trace[:,2]>=0).all()
    assert meta["devices"] and meta["devices"][0]["first"]==1
    assert all(1<=r["first"]<=N and (r["first"]-1)%16==0 for r in meta["devices"])
    assert set(meta["input"]["initial"])=={"tokens","scale","bias"}
    if s==PILOT:
        assert dev_summary(vals.pop("dev"))==meta["dev"]
    else:
        assert meta["dev"]=={}
    width={"qwen":4096,"dasheng":3584}[m]
    assert set(vals)=={"bias","scale","tokens"}
    for key,v in vals.items():
        assert v.shape==((4,width) if key=="tokens" else (width,))
        assert v.dtype==np.float32 and np.isfinite(v).all()
    return meta


def choose(m,lock):
    old=base.choose(m,base.verify())
    assert old==read(ROOT/f"{m}-choice.json")
    new=[dict(k=k,**validate(m,PILOT,k,lock)["dev"]) for k in EXTRA]
    grid=sorted(old["grid"]+new,key=lambda r:r["k"])
    eligible=[v for v in grid if v["M"]>=grid[0]["M"]-5]
    best=min(eligible,key=lambda r:(-r["P"],-r["M"],r["k"]))
    assert (best["k"] in EXTRA) == (best["k"]!=old["selected"])
    return dict(model=m,design=lock,primary=old["selected"],extra=new,selected=best["k"])


def build():
    d=verify()
    from mix_lock import locked as primary_locked
    primary=primary_locked()
    files=[DESIGN,HERE/"mix_between.md"]
    choices={}
    for m in MODELS:
        c=choose(m,d)
        assert c==read(marker(m))
        choices[m]=c
        files.extend([marker(m),ROOT/f"{m}-choice.json"])
        for k in EXTRA:
            for s in (SEEDS if k==c["selected"] else (PILOT,)):
                validate(m,s,k,d)
                path=file(m,s,k)
                files.extend([path,path.with_suffix(".json")])
                assert not (path.with_suffix(".npz.part")).exists()
    expected={p for p in files if p.suffix==".npz"}
    assert set(DEST.glob("*/early*.npz"))==expected
    files.extend([HERE/"mix_between_stats.py",HERE/"mix_between_infer.py"])
    return dict(design=d,primary=primary,choices=choices,files={str(p):sha(p) for p in files})


def locked():
    assert build()==read(LOCK)
    return sha(LOCK)


if __name__=="__main__":
    mode,=sys.argv[1:]
    assert mode in ("design","test","lock","check")
    if mode=="design":
        DEST.mkdir(exist_ok=True,parents=True)
        freeze(DESIGN,design())
    print("verified nested masks at all ten fractions",verify())
    if mode in ("lock","check"):
        if mode=="lock":
            freeze(LOCK,build())
        print("expanded choices",locked(),read(LOCK)["choices"])
