"""CPU estimates from decisions. Keep recordings and training runs on distinct axes."""
import numpy as np
from paired import summary
from measures import behavioral, OTHER, W, pred, BITS
from pairing import SEEDS

B = 20_000
GROUP_SEED = 2026121410
FIT_SEED = 2026121411
FIELDS = dict(M="match_pair",P="redirect_pair",single="redirect",both="both_correct",yes="yes")


def metrics(v):
    """Per-quartet, per-fit. Ordinary option scores with ties selecting the first letter."""
    g,n = v.shape[:2]
    assert n in (1,len(SEEDS)) and np.isfinite(v).all()
    if v.ndim==7:
        assert v.shape[2:]==(4,4,4,2,2)
        values = behavioral(v.reshape(-1,4,4,4,2,2))
    else:
        assert v.shape[2:]==(4,4,2,2)
        values = summary(v)
    return {k:values[field].reshape(g,n) for k,field in FIELDS.items()}


def interventions(v):
    """Substitute either earlier cue, leaving its companion reader suffix unchanged."""
    g,n = v.shape[:2]
    assert v.shape==(g,n,4,4,5,2,2)
    full = np.repeat(v[:,:,:,:,0][:,:,:,None],4,axis=3)
    for q in range(4):
        for j,initial in enumerate(OTHER[q]):
            full[:,:,:,initial,q] = v[:,:,:,q,1+j]
    return dict(current=v[:,:,:,:,0],earlier=full,neutral=v[:,:,:,:,3],no_content=v[:,:,:,:,4])


def transform(logits):
    observed = {}
    for key,v in logits.items():
        if key=="intervention":
            for k,value in interventions(v).items():
                observed[k] = metrics(value)
        else:
            observed[key] = metrics(v)
    # For a blind write the same answer appears in original and redirected cells.
    if "current" in observed:
        assert np.array_equal(observed["earlier"]["M"],observed["current"]["M"])
    for k,v in observed.items():
        if k not in ("matched","earlier"):
            assert np.array_equal(v["P"],v["M"])
    return observed


def columns(observed):
    new = observed["fixed"]
    old = observed["matched"]
    out = {k:v for k,v in new.items()}
    for key,row in observed.items():
        if key!="fixed":
            for field in ("M","P","single","both","yes"):
                out[f"{key}_{field}"] = row[field]
            out[f"vs_{key}"] = new["P"]-row["P"]
    out["delta_P"] = new["P"]-old["P"]
    out["delta_M"] = new["M"]-old["M"]
    if "current" in observed:
        for key in ("earlier","neutral","no_content"):
            out["cue_vs_"+key] = observed["current"]["P"]-observed[key]["P"]
    return out


def resampling(n,seed):
    indices = np.random.default_rng(seed).integers(n,size=(B,n))
    hist = np.zeros((B,n),dtype=np.int16)
    np.add.at(hist,(np.arange(B)[:,None],indices),1)
    assert np.all(hist.sum(1)==n)
    return hist.astype(np.float64)


def summarize(data,chosen=None,seeds=slice(None)):
    """The crossed bootstrap draws one seed mix per draw, shared across recordings and arms."""
    all_groups = len(data["P"])
    if chosen is None:
        chosen = np.arange(all_groups)
    arrays = [np.broadcast_to(v,(all_groups,len(SEEDS)))[chosen,seeds] for v in data.values()]
    z = np.stack(arrays,axis=2).astype(np.float64)
    g,s,k = z.shape
    assert np.isfinite(z).all() and g>1 and s>0 and np.all(z*64==np.round(z*64))
    group = resampling(g,GROUP_SEED)
    fits = resampling(s,FIT_SEED)
    const = (group@z.sum(axis=1))/(g*s)
    crossed = np.zeros_like(const)
    for i in range(s):
        crossed += (group@z[:,i]) * fits[:,i,None]
    crossed /= g*s
    point = z.sum((0,1))/(g*s)
    def intervals(values):
        table = np.vstack([point,np.percentile(values,[2.5,97.5],axis=0)]).T*100.
        return dict(zip(data,table.tolist()))
    source = intervals(const)
    both = intervals(crossed)
    per_seed = dict(zip(data,(z.mean(axis=0).T*100).tolist()))
    return dict(groups=g,seeds=list(SEEDS[seeds]),source=source,crossed=both,
                by_seed=per_seed,passes=decision(source),passes_crossed=decision(both))


def decision(table):
    return bool(table["delta_P"][1]>0 and table["delta_M"][1]>=-5 and table["single"][1]>50)


def analyze(logits,strict=None):
    observed = transform(logits)
    data = columns(observed)
    full = summarize(data)
    result = dict(all=full,without_pilot=summarize(data,seeds=slice(1,None)))
    if strict is not None:
        strict = np.asarray(strict,dtype=bool)
        assert len(strict)==len(data["P"])
        if strict.sum()>1:
            result["strict"] = summarize(data,chosen=np.flatnonzero(strict))
    return result
