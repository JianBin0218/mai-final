"""Seed-level outcomes, training flags and the single-retry calculation. CPU only."""
from itertools import product
from math import comb
import sys
import numpy as np

from review_stability import (STUDY,OUT,PROTOCOL,REF,SUP,MODEL,SPLITS,OLD_FITS,LAB_FITS,
                              check,ledger,load,check_human,output,read,freeze,sha)
from review_human import score,sample,exchange_groups,estimate,Draw,DRAWS,RNG


def upper_limit(k,n):
    """One-sided 95% upper limit under an independent, common seed-failure probability."""
    assert 0<=k<=n
    if k==n:
        return 1.
    def cdf(p):
        return sum(comb(n,j)*p**j*(1-p)**(n-j) for j in range(k+1))
    lo,hi=0.,1.
    for _ in range(70):
        mid=(lo+hi)/2
        if cdf(mid)>.05:
            lo=mid
        else:
            hi=mid
    assert abs(cdf(hi)-.05)<1.e-10
    return hi


def retry(y,count,flag):
    """All ordered pairs of distinct positions in each resampled n-tuple.

    y gives the paired rate per fit for that row of recording draws. If k
    first positions are flagged, each unflagged fit retains all n-1 of its
    own starts. A second position inherits k starts, less its own flag.
    """
    n=len(flag)
    assert n>=2 and count.shape==y.shape and y.shape[-1]==n
    assert np.all(count.sum(-1)==n) and np.isin(flag,[0,1]).all()
    weighted=y*count
    first=weighted.sum(-1)/n
    shift=((count@flag)*first-weighted@flag)/(n-1)
    return first,first+shift


def test():
    # Exhaustively check repeats of an identity in bootstrap samples,
    # including the all-flagged and none-flagged cases.
    for n in range(2,6):
        index=np.array(list(product(range(n),repeat=n)))
        count=np.stack([np.bincount(v,minlength=n) for v in index])
        y=np.broadcast_to(np.arange(n,dtype=float)**2/n**2,count.shape)
        for mask in product((0,1),repeat=n):
            h=np.asarray(mask,dtype=float)
            a,b=retry(y,count,h)
            actual=np.stack([y[0,np.where(h[index[:,i]],index[:,j],index[:,i])]
                             for i in range(n) for j in range(n) if i!=j],axis=1)
            np.testing.assert_allclose(y[0,index].mean(1),a,atol=1.e-14)
            np.testing.assert_allclose(actual.mean(1),b,atol=1.e-14)
    for n in (10,30):
        assert abs(upper_limit(0,n)-(1-.05**(1/n)))<1.e-14
        assert np.all(np.diff([upper_limit(k,n) for k in range(n+1)])>0)
    print("All ordered retry decisions, repeated seed indices and binomial limits checked.")


def resample(x,draw,flag,side):
    """Recreate the registered mean before applying the counterfactual retry."""
    n=x.shape[1]
    assert n==draw.fits
    mask=np.array(flag,dtype=np.float64)
    by_group=x[draw.groups].mean(1)
    plain=retry(by_group.mean(0),np.ones(n),mask)
    per_fit=draw.G@by_group/len(by_group)
    one=retry(per_fit,np.ones_like(per_fit),mask)
    count=draw.M if side=="matched" else draw.L
    two=retry(per_fit,count,mask)
    return [(float(plain[j]),one[j],two[j]) for j in (0,1)]


def summary(items):
    n=len(items)
    failed=[r["seed"] for r in items if r["flag"]]
    k=len(failed)
    return dict(n=n,flags=failed,fraction=k/n,upper95=upper_limit(k,n),attempts=1+k/n)


def deltas(matrix):
    def take(a,b):
        return tuple(x-y for x,y in zip(a,b,strict=True))
    out={}
    for k,left,right in [("original","lab","M"),("new","lab","P"),("adapt","lab","wide")]:
        before=take(matrix[left][0],matrix[right][0])
        after=take(matrix[left][1],matrix[right][1])
        out[k]=dict(first=Draw.result(before),retry=Draw.result(after),shift=Draw.result(after,before))
    return out


def evaluate(split,data,records,registered=None):
    rows,swaps=sample(split)
    count=len(records["wide"])
    groups=exchange_groups(rows,swaps)
    draw=Draw(groups,count,np.ones(len(rows)))
    if registered is None:
        registered=estimate(rows,swaps,data)
    result=dict(standard=registered,per_fit={},retry_effects={})
    matrix={}
    for system,metric,note in (("matched","M","M"),("matched","P","P"),("wide","M","wide"),("lab","M","lab")):
        source=records["reference" if system=="matched" else "wide"]
        x=score(rows,system,data[system])[metric]
        assert x.shape==(len(rows),count)
        result["per_fit"][note]=(x.mean(0)*100).round(10).tolist()
        matrix[note]=resample(x,draw,[r["flag"] for r in source],system)
        first,after=matrix[note]
        assert Draw.result(first)==registered["summary"][system][metric]
        result["retry_effects"][note]=dict(retry=Draw.result(after),shift=Draw.result(after,first))
    result["contrasts"]=deltas(matrix)
    for k,d in result["contrasts"].items():
        assert d["first"]==registered["contrasts"][k]
    return result


def report():
    identity=check()
    result=dict(design=PROTOCOL,lock=identity,draws=DRAWS,random=RNG,samples={})
    batches=(("ten",OLD_FITS,LAB_FITS),("thirty",REF,SUP))
    for tag,ref,sup in batches:
        records=ledger(ref,sup)
        report=result["samples"][tag]=dict(timing={k:summary(records[k]) for k in ("reference","wide")},
            training={k:[{f:v for f,v in r.items() if f in ("train","flag","seed","development")}
                         for r in records[k]] for k in ("reference","wide")})
        for split in SPLITS:
            prior=None
            if tag=="ten":
                data,stamp=check_human(MODEL,split)
                key="ten" if split=="original" else "stress"
                prior=read(OUT/"human.json")["models"][MODEL][key]["standard"]
            else:
                data,stamp=load(split,identity),sha(output(split))
            report[split]=evaluate(split,data,records,prior)
            report[split]["scores"]=stamp
            print(tag,split,report[split]["contrasts"]["original"],flush=True)
        print(tag,report["timing"],flush=True)
    return result


def audit():
    from review_human_test import standard
    identity=check()
    z=read(STUDY/"results.json")
    assert z["lock"]==identity and z["draws"]==DRAWS
    for split in SPLITS:
        item=z["samples"]["thirty"][split]
        assert item["scores"]==sha(output(split))
        standard(load(split,identity),*sample(split),item["standard"],DRAWS)
        print("Verified independently",split,"30 fits",flush=True)


if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in ([],["complete"],["audit"])
    test()
    if sys.argv[1:]==["complete"]:
        freeze(STUDY/"results.json",report())
    elif sys.argv[1:]==["audit"]:
        audit()
