"""Full discrete bootstrap law for the original six natural-audio fits.

This post hoc audit isolates the effect of fit alignment. All 50 exchange
groups have weight one. One group contributes 16 binary outcomes per fit.
Use floating-point polynomial convolution to integrate the complete distribution
over the ordered bootstrap draws. No fitted model or SciPy installation needed.
"""
from itertools import combinations_with_replacement,permutations,product
from math import factorial,prod
import sys
import numpy as np
from review_human import sample,archive_check,score,exchange_groups,MODELS,SEEDS,freeze,OUT,sha,NAT


def masses(n):
    c=np.array([np.bincount(v,minlength=n) for v in combinations_with_replacement(range(n),n)])
    w=np.array([factorial(n)//prod(factorial(x) for x in row) for row in c])
    assert w.sum()==n**n
    return c,w/n**n


def smooth(n):
    return min(2**i*3**j*5**k for i in range(15) for j in range(10) for k in range(7)
               if 2**i*3**j*5**k>=n)


def powers(z,n):
    r=np.ones_like(z)
    while n:
        if n%2:
            r*=z
        n//=2
        if n:
            z*=z
    return r


def invert(pdf,start,den):
    assert pdf.min()>-1.e-10 and np.max(np.abs(pdf.sum(1)-1))<1.e-9
    cdf=pdf.cumsum(1)
    q=[]
    for level in (.025,.975):
        k=np.argmax(cdf>=level,axis=1)
        assert np.min(np.abs(cdf-level))>1.e-11
        q.append((start+k)*100/den)
    return np.stack(q,1)


def mixture(a,b):
    g,n=a.shape
    assert a.shape==b.shape and n<=6
    c,w=masses(n)
    align=np.array(list(permutations(range(n))))
    lookup={tuple(row):i for i,row in enumerate(c)}
    # Pair Lab j with reference align[j]. The latter receives the count of j.
    inverse=align.argsort(axis=1)
    x=c@a.T
    y=c@b.T
    low=int((x.min(0)-y.max(0)).min())
    high=int((x.max(0)-y.min(0)).max())
    width=high-low+1
    size=g*(width-1)+1
    fft=smooth(size)
    offsets=width*np.arange(len(c))[:,None]
    independent=np.zeros(fft//2+1,dtype=complex)
    pmf=np.zeros((len(align),size))
    for i,row in enumerate(x):
        # Each histogram is a conditional distribution for a single exchange.
        # An integer change of one corresponds to 100 / (16*n*g) pp in a draw.
        h=np.bincount((offsets+row-y-low).ravel(),minlength=width*len(c)).reshape(-1,width)
        assert (h.sum(1)==g).all()
        z=powers(np.fft.rfft(h/g,n=fft,axis=1),g)
        independent+=w[i]*(w@z)
        coupled=np.array([lookup[tuple(r)] for r in c[i][inverse]])
        assert coupled[0]==i
        used,where=np.unique(coupled,return_inverse=True)
        parts=np.fft.irfft(z[used],n=fft,axis=1)[:,:size]
        pmf+=w[i]*parts[where]
    pdf=np.fft.irfft(independent,n=fft)[:size]
    scale=16*g*n
    start=g*low
    expected=(a-b).sum()
    assert abs(pdf@(np.arange(size)+start)-expected)<1.e-8
    assert np.max(np.abs(pmf@(np.arange(size)+start)-expected))<1.e-8
    return (align,invert(pmf,start,scale),invert(pdf[None],start,scale)[0],pdf,start)


def toy():
    a=np.array([[10,8],[7,6],[1,4]])
    b=np.array([[4,5],[6,7],[8,7]])
    align,coupled,iv,pdf,start=mixture(a,b)
    ordered=[]
    paired=[[] for _ in align]
    for rows in product(range(3),repeat=3):
        for left in product(range(2),repeat=2):
            hit=a[list(rows)][:,list(left)].sum()
            for right in product(range(2),repeat=2):
                ordered.append(hit-b[list(rows)][:,list(right)].sum())
            for j,perm in enumerate(align):
                paired[j].append(hit-b[list(rows)][:,perm[list(left)]].sum())
    assert len(ordered)==432
    raw=np.bincount(np.array(ordered)-start,minlength=len(pdf))/len(ordered)
    np.testing.assert_allclose(pdf,raw,atol=1.e-13,rtol=0)
    for counts,target in ((paired,coupled),(ordered,iv)):
        np.testing.assert_allclose(np.quantile(counts,[.025,.975],axis=-1,method="inverted_cdf").T*100/96,target)
    print("All 432 ordered draws reproduced.",flush=True)


def results(m):
    rows,swap=sample("original")
    ids=exchange_groups(rows,swap)
    data=archive_check(m)
    def counts(method):
        r=score(rows,method,data[method])["M"]
        z=8*r[ids].sum(1)
        assert z.shape==(50,6) and np.array_equal(z,z.astype(int))
        return z.astype(int)
    a,b=counts("lab"),counts("matched")
    align,iv,ind,_,_=mixture(a,b)
    lower=iv[:,0]
    return dict(model=m,seeds=list(SEEDS),n_groups=50,prior=sha(NAT/"results.json"),
                mean=float((a-b).mean()*100/16),paired=iv[0].tolist(),independent=ind.tolist(),
                alignment_count=len(align),passing=int((lower>=-5).sum()),boundary=int((lower==-5).sum()),
                lower_range=[float(lower.min()),float(lower.max())],
                by_alignment=[dict(reference=[SEEDS[i] for i in row],limits=limits.tolist())
                              for row,limits in zip(align,iv,strict=True)])


if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in ([],["complete"])
    toy()
    if len(sys.argv)>1:
        for m in MODELS:
            d=results(m)
            freeze(OUT/f"{m}-six-law.json",d)
            print({k:v for k,v in d.items() if k!="by_alignment"},flush=True)
