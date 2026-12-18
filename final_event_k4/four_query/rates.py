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


def columns(observed,recipe=None):
    new = observed["fixed"]
    old = observed["matched"]
    out = {k:v for k,v in new.items()}
    for key,row in observed.items():
        if key!="fixed":
            for field in ("M","P","single","both","yes"):
                out[f"{key}_{field}"] = row[field]
            out[f"vs_{key}"] = new["P"]-row["P"]
    if recipe is not None:
        assert recipe in ("wider","varied")
        alternate = observed["alternate"]["P"]
        regular,cropped = (new["P"],alternate) if recipe=="wider" else (alternate,new["P"])
        out["wider"] = regular
        out["varied"] = cropped
        out["coverage"] = regular-observed["repeat"]["P"]
        out["duration"] = cropped-regular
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


def analyze(logits,strict=None,recipe=None):
    observed = transform(logits)
    data = columns(observed,recipe)
    full = summarize(data)
    result = dict(all=full,without_pilot=summarize(data,seeds=slice(1,None)))
    if strict is not None:
        strict = np.asarray(strict,dtype=bool)
        assert len(strict)==len(data["P"])
        if strict.sum()>1:
            result["strict"] = summarize(data,chosen=np.flatnonzero(strict))
    return result


def macro(values,parents):
    """Give one vote to each target class. Omit each class's entire quartets as a further check."""
    from measures import pred, BITS, W, OTHER
    names = np.array([[r["target"] for r in group] for group in parents])
    assert names.shape==(len(values["fixed"]),4)
    labels = sorted(set(names.flatten().tolist()))
    def paired(v):
        ok = pred(v)==BITS[None,None,:,:,None]
        total = np.empty_like(ok)
        for name in range(4):
            total[:,:,:,name] = ok[:,:,:,name] & ok[:,:,np.arange(4)^(2 if name<2 else 1),name]
        return total.mean(axis=(1,2,4))
    h = values["matched"]
    match = paired(h[:,:,:,W,W])
    early = np.mean([paired(h[:,:,:,OTHER[:,j],W]) for j in (0,1)],axis=0)
    fixed = paired(values["fixed"])
    rates = metrics(h)
    assert np.allclose(fixed.mean(1),metrics(values["fixed"])["P"].mean(1),atol=1.e-14,rtol=0.)
    assert np.allclose(match.mean(1),rates["M"].mean(1)) and np.allclose(early.mean(1),rates["P"].mean(1))
    output = {}
    for k,row in dict(P=fixed,matched_M=match,matched_P=early,delta_M=fixed-match,delta_P=fixed-early).items():
        by_label = {key:float(row[names==key].mean()*100.) for key in labels}
        leave = [float(row[~np.any(names==key,axis=1)].mean()*100.) for key in labels]
        output[k] = dict(average=float(np.mean(list(by_label.values()))),by_label=by_label,
                         drop_one_range=[min(leave),max(leave)])
    return output


def pair_changes(logits):
    """Descriptive after the primary test. Count each pair once, starting at its positive clip."""
    from itertools import permutations
    clip,q = np.nonzero(BITS)
    twin = clip ^ np.where(q<2,2,1)
    assert len(q)==8 and not BITS[twin,q].any()
    old = pred(logits["matched"])
    new = pred(logits["fixed"])
    original = old[:,:,clip,q,q] & ~old[:,:,twin,q,q]
    fixed = new[:,:,clip,q] & ~new[:,:,twin,q]
    redirected = np.stack([old[:,:,clip,k,q] & ~old[:,:,twin,k,q] for k in OTHER[q].T],axis=-1)
    a = metrics(logits["matched"])
    b = metrics(logits["fixed"])
    assert np.array_equal(original.mean((2,3)),a["M"])
    assert np.array_equal(redirected.mean((2,3,4)),a["P"])
    assert np.array_equal(fixed.mean((2,3)),b["M"]) and np.array_equal(b["P"],b["M"])

    def count(earlier,later):
        assert earlier.shape==later.shape and earlier.shape[1]==len(SEEDS)
        hit = int((earlier & later).sum())
        gain = int((~earlier & later).sum())
        loss = int((earlier & ~later).sum())
        miss = int((~earlier & ~later).sum())
        assert hit+gain+loss+miss==earlier.size
        # Pairings between training runs are arbitrary. Report the range over all 6! alignments.
        n = len(SEEDS)
        cross = (earlier.swapaxes(0,1).reshape(n,-1).astype(np.int64) @
                 (~later).swapaxes(0,1).reshape(n,-1).T)
        assert cross.trace()==loss
        losses = [int(cross[np.arange(n),perm].sum()) for perm in permutations(range(n))]
        return dict(total=earlier.size,kept=hit,lost=loss,gained=gain,neither=miss,
                    lost_range=[min(losses),max(losses)])
    return dict(original=count(original,fixed),
                redirected=count(redirected,np.broadcast_to(fixed[...,None],redirected.shape)))


def orientation_loss(before,after):
    """Worst loss under either consistent pairing of the two names with each slot's two sounds."""
    target = BITS[None,None,:,:,None]
    def options(v):
        ok = pred(v)==target
        scores = []
        for k in (0,2):
            a,b = (0,1) if k==0 else (0,2)
            c,d = (2,3) if k==0 else (1,3)
            orig = ok[:,:,(a,b),k:k+2]
            twin = ok[:,:,(c,d),k:k+2]
            axes = (1,2,3,4)
            scores.append(np.stack([(orig&twin).sum(axes),((~orig)&(~twin)).sum(axes)],axis=1))
        return np.stack(scores,axis=1)
    assert before.shape[1:]==(6,4,4,2,2)
    after = np.broadcast_to(after,before.shape)
    loss = options(before)-options(after)
    top = int(loss.max(-1).sum())
    total = pred(before).size//2
    actual = int(loss[:,:,0].sum())
    assert top>=actual
    observed = metrics(before)["M"].mean()-metrics(after)["M"].mean()
    assert abs(observed-actual/total)<1.e-14
    return dict(total=total,worst=top,actual=actual,U=100*top/total,loss=100*actual/total)
