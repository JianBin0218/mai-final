"""Numerical tests for directional scoring, ties, paired resampling and label separation."""
import numpy as np
from rates import analyze, columns, B, FIT_SEED, GROUP_SEED
from integrity import OUT, screen_sources, check_logits
from measures import BITS


def toy():
    rng = np.random.default_rng(61)
    g,n = 17,6
    data = dict(matched=rng.integers(-3,4,size=(g,n,4,4,4,2,2)),
                intervention=rng.integers(-2,3,size=(g,n,4,4,5,2,2)),
                fixed=rng.integers(-1,2,size=(g,n,4,4,2,2)),original=np.zeros((g,1,4,4,2,2)))
    toy = check_logits(data)
    assert (toy["original"]["P"]==0).all() and (toy["original"]["single"]==.5).all()
    result = analyze(data)["all"]
    v = columns(toy)
    groups = np.random.default_rng(GROUP_SEED).integers(g,size=(B,g))
    seeds = np.random.default_rng(FIT_SEED).integers(n,size=(B,n))
    for k in ("P","delta_M","delta_P","vs_original","cue_vs_earlier","single"):
        x = v[k][groups].mean((1,2))*100.
        y = v[k][groups[:,:,None],seeds[:,None,:]].mean((1,2))*100.
        assert np.allclose(np.percentile(x,[2.5,97.5]),result["source"][k][1:])
        assert np.allclose(np.percentile(y,[2.5,97.5]),result["crossed"][k][1:])
    # Flipping the selected development recipe never flips the meaning of either contrast.
    data.update(repeat=data["intervention"][:,:,:,:,3],alternate=data["intervention"][:,:,:,:,4])
    v = check_logits(data)
    a = columns(v,"varied")
    b = columns(dict(v,fixed=v["alternate"],alternate=v["fixed"]),"wider")
    for key in ("wider","varied","coverage","duration"):
        assert np.array_equal(a[key],b[key])
    assert np.array_equal(a["duration"]+a["coverage"],a["vs_repeat"])
    from rates import macro
    classes = [[dict(target=f"c{(i+j)%8}") for j in range(4)] for i in range(g)]
    report = macro(data,classes)
    assert len(report["P"]["by_label"])==8
    return g


def shortcut():
    # A writer transmits the original answer perfectly. A second writer keeps the whole event set.
    v = np.zeros((1,6,4,4,4,2,2))
    for i in range(4):
        for j in range(4):
            for order in (0,1):
                choice = order if BITS[i,j] else 1-order
                v[:,:,i,j,:,order,choice] = 1.
    fixed = np.stack([v[:,:,:,i,i] for i in range(4)],axis=3)
    data = dict(matched=v,fixed=fixed)
    rates = check_logits(data)
    assert np.all(rates["matched"]["M"]==1.) and np.all(rates["matched"]["P"]==0.)
    assert np.all(rates["matched"]["single"]==.5)
    assert np.all(rates["fixed"]["P"]==1.) and np.all(rates["fixed"]["M"]==1.)


if __name__=="__main__":
    assert __debug__
    shortcut()
    g = toy()
    plan = screen_sources(OUT/"parents.json")
    print("Agreement shortcut, ties, independent enumeration and direct two-way resampling passed",
          g,"simulated groups,",B,"draws and",len(plan),"proposed quartets")
