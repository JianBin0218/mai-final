"""Recount every target pair from the two option scores.

Shape of each output is (quartets, targets, fits). Average both choices
of the fixed background and both option layouts before any resampling.
"""
from collections import Counter
from itertools import product
import numpy as np
from mix_design import OUT, SEEDS, MODELS, get_scores, read
from measures import BITS, behavioral
from review_cues import gain, grids


def yes(v):
    assert np.isfinite(v).all() and v.shape[-2:]==(2,2)
    # A tie selects A. A means yes for layout 0 and no for layout 1.
    return np.logical_xor(v[...,0]>=v[...,1],np.array([False,True]))


def recount(raw,role):
    """Build a positive and negative file explicitly, independently of grids()."""
    n,ns=raw.shape[:2]
    assert ns==len(SEEDS)
    answer=yes(raw)
    is_early=role not in ("cued","fixed")
    targets=[]
    for t in range(4):
        cols=slice(t//2*2,t//2*2+2)
        cues=[2,3] if t<2 else [0,1]
        def lookup(i,target,which):
            if role=="fixed":
                return answer[:,:,i,target]
            if role=="cued":
                return answer[:,:,i,target,which]
            writing=target if which==0 else cues[which-1]
            return answer[:,:,i,writing,target]
        def table(i):
            return np.stack([lookup(i,t,w) for w in range(3)],axis=2)
        def directions(i):
            fields=np.stack([lookup(i,j,w)==BITS[i,cues[w-1]]
                             for j in (t,t^1) for w in (1,2)],axis=2)
            return fields.all(2).astype(int)-(~fields).all(2).astype(int)
        def repeats(i):
            return np.stack([lookup(i,t,w)==lookup(i,q,0)
                             for w,q in enumerate(cues,1)],2).mean(2)
        totals={}
        for h in (0,1):
            pos,neg=((2*t+h,2*(1-t)+h) if t<2 else (2*h+t-2,2*h+3-t))
            assert BITS[pos,t] and not BITS[neg,t]
            assert np.array_equal(BITS[pos,cues],BITS[neg,cues])
            a,b=table(pos),table(neg)
            hit=a & ~b
            now=hit[:,:,0].astype(float)
            early=hit[:,:,1:].mean(2)
            diff=now-early
            left,right=directions(pos),directions(neg)
            event=(left!=0)|(right!=0)
            same=(a[:,:,1]==a[:,:,2]) & (b[:,:,1]==b[:,:,2])
            rest=~(event|same)
            assert not np.any(event&same)
            assert np.all(early[~same]<=.5)
            assert np.array_equal(early[same],early[same].astype(bool))
            oracle=(a[:,:,1:].any(2) & (~b[:,:,1:]).any(2)).astype(float)
            single=.5*(a[:,:,1:].mean(2)+(~b[:,:,1:]).mean(2))
            original=.5*(a[:,:,0].astype(float)+(~b[:,:,0]).astype(float))
            fields=dict(M=now,P=early,gain=diff,S=(left+right)/2,single=single,
                        original_single=original,repeat=(repeats(pos)+repeats(neg))/2,
                        rate_E=event,rate_B=rest,rate_I=same,
                        gain_E=event*diff,gain_B=rest*diff,gain_I=same*diff,
                        outside=(~event)*diff,D=same*(1-early),q=same*early,
                        won_I=same*now*(1-early),lost_I=same*(1-now)*early,
                        oracle=oracle,vs_oracle=now-oracle,certificate=now+same*(1-early)-1)
            for name,v in fields.items():
                assert v.shape==(n,ns,2)
                totals[name]=totals.get(name,0.)+.5*v.mean(-1)
        targets.append(totals)
    terms={k:np.stack([t[k] for t in targets],axis=1) for k in targets[0]}
    reduced={k:v.mean(1) for k,v in terms.items()}
    # Independent original calculation, with the file order fixed.
    direct=gain(grids(raw,"equal" if is_early else role))
    for k in set(reduced)&set(direct):
        assert np.array_equal(reduced[k],direct[k]),k
    if is_early:
        alt=behavioral(raw.reshape(n*ns,4,4,4,2,2))
        for k,r in (("M","match_pair"),("P","redirect_pair"),("S","S"),
                    ("single","redirect"),("original_single","match")):
            assert np.array_equal(reduced[k].ravel(),alt[r]),k
    assert np.array_equal(terms["rate_I"],terms["q"]+terms["D"])
    assert np.array_equal(terms["gain_I"],terms["won_I"]-terms["lost_I"])
    assert np.array_equal(terms["outside"],terms["gain_B"]+terms["gain_I"])
    assert np.all(terms["certificate"]<=terms["gain_I"])
    assert np.all(terms["gain_I"]<=terms["D"])
    assert np.all(reduced["P"]+reduced["D"]+abs(reduced["S"])<=1)
    return terms


def labels(groups):
    names=np.array([[c["target"] for c in g] for g in groups])
    assert names.shape==(len(groups),4) and all(len(set(x))==4 for x in names)
    return names


def by_name(names,terms):
    keys=sorted(set(names.ravel()))
    return {str(c):{k:round(float(100*v[names==c].mean()),10)
                    for k,v in terms.items()} for c in keys}


def inverse_frequency(names):
    counts=Counter(names.ravel())
    w=np.array([[1/counts[x] for x in g] for g in names])
    assert np.isclose(w.sum(),len(counts))
    return w


def identification(terms,names):
    """Finite-sample bounds using success mass and the invariant failure mass."""
    m,p,s,d,q,j=(float(terms[k].mean()) for k in ("M","P","S","D","q","gain_I"))
    from review_region import interval
    from mix_theory import bounds
    old=interval(m,p,s)
    new=bounds(m,p,d)
    full=max(-q,m+d-1),min(d,m-q)
    # Knowing the target-specific margins tightens intersection bounds.
    # These margins use no direction statistic or two-column argument.
    lo=hi=0.
    for name in sorted(set(names.ravel())):
        mask=names==name
        weight=mask.mean()
        M,D,Q=(terms[k][mask].mean() for k in ("M","D","q"))
        lo+=weight*max(-Q,M+D-1)
        hi+=weight*min(D,M-Q)
    seq=[old[0],new[0],full[0],lo,j,hi,full[1],new[1],old[1]]
    assert np.all(np.diff(seq)>=-1.e-12),seq
    def pp(pair):
        return np.round(100*np.array(pair),10).tolist()
    return dict(MPS=pp(old),MPSD=pp(new),MPSDq=pp(full),
                by_target=pp((lo,hi)),observed=round(j*100,10))


def reference():
    names=labels(read(OUT/"parents.json")["groups"])
    archive=read(OUT/"controlled.json")["splits"]["confirmation"]["models"]
    for m in MODELS:
        z,proof=get_scores(OUT/f"{m}-confirmation.npz")
        assert proof["scores"]==archive[m]["scores"]
        for name in ("cued","equal","fixed"):
            a=recount(z[name],name)
            if name=="cued":
                for k in ("M","P","gain","gain_I","outside"):
                    assert abs(a[k].mean()*100-archive[m]["all"]["cued"][k]["mean"])<1e-8
                print(m,identification(a,names))


if __name__=="__main__":
    reference()
