"""Numerical check of the crossed empirical bootstrap for Cued outside E.

This cross-check integrates over all fit multiplicities and all resampled
quartets. It checks simulation error. It cannot improve the population
calibration from six fits. The primary 20,000-draw decisions do not change.
"""
from itertools import product
import sys
import numpy as np
from mix_design import ROOT, OUT, MODELS, SEEDS, read, sha, freeze, get_scores
from mix_metrics import recount
from review_exact import masses, powers, smooth, invert


def law(values):
    """Return the distribution of the sum of integer scores."""
    g,n=values.shape
    assert values.dtype.kind=='i'
    rep,w=masses(n)
    hist=rep@values.T
    lo,hi=int(hist.min()),int(hist.max())
    width=hi-lo+1
    offsets=np.arange(len(hist))[:,None]*width
    a=np.bincount((hist-lo+offsets).ravel(),minlength=len(hist)*width).reshape(-1,width)
    assert np.all(a.sum(1)==g)
    length=(width-1)*g+1
    size=smooth(length)
    # Use modest batches. Each row encodes the conditional law for one quartet.
    v=np.zeros(size//2+1,dtype=complex)
    for i in range(0,len(a),32):
        z=np.fft.rfft(a[i:i+32]/g,n=size,axis=1)
        v+=w[i:i+32]@powers(z,g)
    pdf=np.fft.irfft(v,n=size)[:length]
    assert abs(pdf.sum()-1.)<1.e-10 and pdf.min()>-1.e-12
    pdf=np.maximum(pdf,0)
    pdf/=pdf.sum()
    support=np.arange(g*lo,g*hi+1)
    assert abs(support@pdf-values.sum())<1.e-7
    return support,pdf


def interval(v):
    units=np.rint(32*v).astype(np.int64)
    assert np.array_equal(units/32,v)
    grid,pdf=law(units)
    ci=invert(pdf[None,:],grid[0],32*units.size)
    return dict(crossed=ci[0].round(10).tolist(),
                below_zero=round(float(pdf[grid<0].sum()),10),
                nonpositive=round(float(pdf[grid<=0].sum()),10))


def study(x):
    v=recount(x,"cued")["outside"].mean(1)
    assert v.shape[1]==len(SEEDS)
    return dict(all=interval(v),
                omit={str(s):interval(np.delete(v,i,1)) for i,s in enumerate(SEEDS)})


def brute_check():
    # Complete enumeration, including duplicate orderings, on a small example.
    u=np.array([[1,0,-1],[0,1,1],[-2,0,1]],dtype=int)
    grid,p=law(u)
    z=[u[np.ix_(a,b)].sum() for a,b in product(product(range(3),repeat=3),repeat=2)]
    q=np.bincount(z-grid[0],minlength=len(grid))/len(z)
    np.testing.assert_allclose(p,q,atol=1.e-12,rtol=0)
    grid,p=law(np.zeros((6,5),int))
    assert grid.tolist()==[0] and np.isclose(p[0],1)


def compute(old_only=False):
    brute_check()
    out={}
    for label,base,suffix in (("previous",OUT,"confirmation"),("new",ROOT,"new")):
        if old_only and label=="new":
            continue
        out[label]={}
        for m in MODELS:
            x,info=get_scores(base/f"{m}-{suffix}.npz")
            row=study(x["cued"])
            print(label,m,row["all"]["crossed"],[q["crossed"][0] for q in row["omit"].values()])
            out[label][m]=dict(scores=info["scores"],**row)
    return out


if __name__=="__main__":
    mode,=sys.argv[1:]
    assert mode in ("old","save","check")
    result=compute(mode=="old")
    if mode!="old":
        path=ROOT/"law.json"
        if mode=="save":
            freeze(path,result)
        assert result==read(path)
        print("verified full bootstrap distribution",sha(path))
