"""Fit replication and natural-audio sensitivity analyses, from frozen A/B scores.

The first 100 recordings and the 20-file stress test remain separate. Fit
resampling across the two independently trained families is independent,
while a Wide checkpoint and its Lab descendant share an index.
"""
from itertools import product
from functools import lru_cache
from math import lgamma, log
from pathlib import Path
import sys
import numpy as np
from budget_design import (K,HERE,OUT,OLD_FITS,LAB_FITS,SEEDS,MODELS,PROTOCOL,read,sha,freeze,get_scores)

NAT=HERE/"evidence/natural"
RNG=dict(exchanges=2026122002,lab=2026122003,reference=2026122004)
DRAWS=100000
VARIABLE=("matched","wide","lab","swap_lab")
METHODS=(*VARIABLE,"text","native")
DIFF={
    "original":("lab","M","matched","M"),
    "new":("lab","P","matched","P"),
    "text":("lab","P","text","P"),
    "sound":("lab","P","swap_lab","P"),
    "raw":("lab","P","native","P"),
    "adapt":("lab","P","wide","P"),
}


def sample(which):
    if which=="stress":
        a=read(OUT/"stress_audio.json")
        return a["recordings"],a["swaps"]
    assert which=="original"
    return read(NAT/"sources.json")["recordings"],read(NAT/"audio.json")["swaps"]["recordings"]


def earlier(m):
    first,_=get_scores(NAT/f"{m}-test-ingest.npz")
    second,_=get_scores(NAT/f"{m}-test-read.npz")
    data=dict(matched=first["matched"],text=first["text"][:,None],native=first["native"][:,None])
    for key,root in (("wide","wide"),("lab","labels"),("swap_lab","swap_labels")):
        data[key]=np.stack([second[f"{root}-{s}"] for s in SEEDS],1)
    return data


def joined(first,second):
    for k in ("text","native"):
        assert np.array_equal(first[k],second[k])
    return {k:(np.concatenate([first[k],second[k]],axis=1) if k in VARIABLE else first[k]) for k in METHODS}


def seen_stems():
    rows=read(NAT/"sources.json")["support"]+read(K/"reuse/field.json")["recordings"]
    return {q for c in rows for q in c["stems"]}


def pairs(row,omit=None):
    omit=omit or set()
    allowed=[i for i,q in enumerate(row["stems"]) if q not in omit]
    return [(p,n) for p,n in product(allowed,repeat=2) if row["bits"][p] and not row["bits"][n]]


def score(rows,method,v,layout="mean",omit=None):
    """Four stems, arbitrary mixture of positive and negative labels.

    For every opposite-label pair, the two remaining questions are equally
    weighted as possible writers. Average layouts before aggregating files.
    Only the novel-stem check weights by the count of remaining question pairs.
    """
    expected=(len(rows),v.shape[1])+((4,) if method=="matched" else ())+ (4,2,2)
    assert v.shape==expected and np.isfinite(v).all()
    assert method in METHODS and layout in ("mean","both")
    yes=v.argmax(-1)==np.array([0,1])
    results=[]
    for c,z in zip(rows,yes,strict=True):
        truth=np.array(c["bits"],dtype=bool)
        assert 0<truth.sum()<4
        diag=z[:,np.arange(4),np.arange(4)] if method=="matched" else z
        hits=diag==truth[None,:,None]
        original=[]
        redirected=[]
        for p,n in pairs(c,omit):
            own=hits[:,p]&hits[:,n]
            original.append(own)
            for w in set(range(4))-{p,n}:
                later=(z[:,w,p]&~z[:,w,n]) if method=="matched" else own
                redirected.append(later)
        def combine(values):
            if not values:
                return np.zeros(len(z))
            val=np.stack(values,-1)
            return (val.all(1).mean(1) if layout=="both" else val.mean((1,2)))
        assert len(redirected)==2*len(original)
        results.append(dict(M=combine(original),P=combine(redirected),single=hits.mean((1,2)),
                            balanced=.5*(hits[:,truth].mean((1,2))+hits[:,~truth].mean((1,2)))))
    out={k:np.stack([q[k] for q in results]) for k in results[0]}
    if method!="matched":
        assert np.array_equal(out["M"],out["P"])
    return out


def exchange_groups(rows,swap):
    keys=[r["key"] for r in rows]
    assert set(keys)==set(swap) and len(set(keys))==len(rows)
    labels=sorted((k,swap[k]) for k in keys if k<swap[k])
    assert all(swap[a]==b and swap[b]==a for a,b in labels)
    assert sorted(k for pair in labels for k in pair)==sorted(keys)
    return np.array([(keys.index(a),keys.index(b)) for a,b in labels])


def resample(n,seed,draws):
    return np.random.default_rng(seed).multinomial(n,[1/n]*n,draws).astype(np.float64)


class Draw:
    def __init__(self,groups,fits,weights,draws=DRAWS):
        self.groups=groups
        self.weights=weights
        self.fits=fits
        g=len(groups)
        self.G=resample(g,RNG["exchanges"],draws)
        self.L=resample(fits,RNG["lab"],draws)
        self.M=resample(fits,RNG["reference"],draws)
        self.mass=self.G@weights[groups].sum(1)
        assert (self.mass>0).all()

    def boot(self,x,which):
        v=x[self.groups]*self.weights[self.groups][:,:,None]
        z=v.sum(1)
        total=self.weights[self.groups].sum()
        avg=z.sum(0)/total
        bygroup=(self.G@z)/self.mass[:,None]
        if x.shape[1]==1:
            samples=bygroup[:,0]
        else:
            assert x.shape[1]==self.fits
            weights=self.M if which=="matched" else self.L
            samples=(weights*bygroup).sum(1)/self.fits
        return avg.mean(),bygroup.mean(1),samples

    @staticmethod
    def result(a,b=None):
        if b is not None:
            a=tuple(l-r for l,r in zip(a,b,strict=True))
        def bounds(t):
            return np.round(np.percentile(t*100,[2.5,97.5]),10).tolist()
        return dict(mean=round(100*float(a[0]),10),exchanges=bounds(a[1]),independent=bounds(a[2]))


@lru_cache(None)
def mc_ranks(draws):
    """Central 99% rank bracket for a simulation of the 2.5th percentile.

    The empirical-law quantile is fixed. Binomial tails bound the Monte Carlo
    error of this order statistic, with ties giving conservative coverage.
    This is not another confidence interval for the scientific estimand.
    """
    assert draws>=1000
    tau=.025
    # Only the lower part of the binomial distribution is needed.
    k=np.arange(int(draws*tau*2)+100)
    logs=np.array([lgamma(draws+1)-lgamma(i+1)-lgamma(draws-i+1) for i in k])
    cdf=np.exp(logs+k*log(tau)+(draws-k)*log(1.-tau)).cumsum()
    a,b=map(int,np.searchsorted(cdf,[.005,.995]))
    assert cdf[a-1]<.005<=cdf[a] and cdf[b-1]<.995<=cdf[b]
    return a,b+1


def precision(x,y,left,right):
    """Independent fits. Report the impact of deleting any one fit on the observed difference."""
    samples=(x[2]-y[2])*100
    a,b=mc_ranks(len(samples))
    limits=np.sort(samples)[[a-1,b-1]]
    def excluding_fits(block):
        v=block.mean(0)
        return (v.sum()-v)/(len(v)-1)
    def span(v):
        return np.round(np.array([v.min(),v.max()])*100,10).tolist()
    return dict(rank_one_based=[a,b],mc99_lower=np.round(limits,10).tolist(),
                omit_one_lab_mean=span(excluding_fits(left)-right.mean()),
                omit_one_reference_mean=span(left.mean()-excluding_fits(right)))


def verdict(record,mode):
    contrasts=record["contrasts"]
    lower={k:v[mode][0] for k,v in contrasts.items()}
    single=record["summary"]["lab"]["single"][mode][0]
    rules=dict(P=lower["new"]>0,M=lower["original"]>=-5,single=single>50,
               text=lower["text"]>0,sound=lower["sound"]>0)
    return dict(criteria=rules,task=all(rules.values()),wide_gain=lower["adapt"]>0,
                raw_retention=lower["raw"]>=-5,
                margins={str(k):lower["original"]>=-k for k in (3,5,10)})


def estimate(rows,swap,data,kind="standard",draws=DRAWS):
    assert kind in ("standard","both_layouts","novel_stems","intact","unanimous")
    assert set(data)==set(METHODS)
    group=exchange_groups(rows,swap)
    if kind=="intact":
        strict=np.array([not (r["older_author"] or r["fsd_author"]) for r in rows])
        group=group[strict[group].all(1)]
        assert len(group)==24
    omit=seen_stems() if kind=="novel_stems" else set()
    counts=np.array([len(pairs(row,omit)) for row in rows],dtype=float)
    if kind=="unanimous":
        assert len(rows)==100
        # Keep the exact question identity per recording. A repeated stem can
        # receive different votes on two files.
        rows=[dict(r,stems=[s if a in (0,3) else None for s,a in zip(r["stems"],r["yes"],strict=True)])
              for r in rows]
        omit={None}
        counts=np.array([len(pairs(row,omit)) for row in rows],dtype=float)
    layout="both" if kind=="both_layouts" else "mean"
    weights=counts if omit else np.ones(len(rows))
    if kind=="novel_stems":
        assert counts.sum()==251 and (counts>0).sum()==88
    fits=data["lab"].shape[1]
    draw=Draw(group,fits,weights,draws)
    chosen=group.ravel()
    result=dict(n_files=int((counts[chosen]>0).sum()),pairs=int(counts[chosen].sum()),
                groups=len(group),fits=fits,summary={},contrasts={})
    samples={}
    for k,z in data.items():
        values=score(rows,k,z,layout,omit)
        samples[k]={}
        result["summary"][k]={}
        for metric in ("M","P","single","balanced"):
            if metric in ("single","balanced") and (kind not in ("standard","intact") or k=="matched"):
                continue
            estimates=draw.boot(values[metric],k)
            samples[k][metric]=estimates
            result["summary"][k][metric]=draw.result(estimates)
    for name,(a,u,b,v) in DIFF.items():
        result["contrasts"][name]=draw.result(samples[a][u],samples[b][v])
    if kind=="standard" and draws>=1000:
        left=score(rows,"lab",data["lab"])["M"]
        right=score(rows,"matched",data["matched"])["M"]
        result["precision"]=precision(samples["lab"]["M"],samples["matched"]["M"],left,right)
    if kind in ("standard","intact"):
        result["decision"]={k:verdict(result,k) for k in ("exchanges","independent")}
    return result


def archive_check(m):
    """Reconstruct every archived per-fit M and P used by the replication."""
    rows,swap=sample("original")
    data=earlier(m)
    prior=read(NAT/"results.json")["models"][m]["evaluation"]["full"]["summary"]
    for method,z in data.items():
        old=prior[method.replace("lab","labels")]
        new=score(rows,method,z)
        for left,right in (("M","match_pair"),("P","redirect_pair")):
            np.testing.assert_allclose(new[left].mean(0)*100,old[right]["per_seed"],atol=1.e-10,rtol=0)
    return data


def expanded_reference(m,split,rows,swap,lab):
    """Contrast ten Lab fits with the separately fitted six larger Matched writers."""
    from review_lock import read_output
    data,_=read_output(m,split)
    group=exchange_groups(rows,swap)
    human=Draw(group,len(LAB_FITS),np.ones(len(rows)))
    ref=Draw(group,len(SEEDS),np.ones(len(rows)))
    assert np.array_equal(human.G,ref.G)
    lab_rate=score(rows,"lab",lab)["M"]
    own=human.boot(lab_rate,"lab")
    out={}
    for key in ("equal","selected"):
        stats=score(rows,"matched",data[key])
        a=ref.boot(stats["M"],"matched")
        b=ref.boot(stats["P"],"matched")
        out[key]=dict(M=ref.result(a),P=ref.result(b),cue_gain=ref.result(a,b),
                      Lab_minus_M=human.result(own,a),precision=precision(own,a,lab_rate,stats["M"]))
    return out


def report():
    from review_lock import check_human,verify
    verify("natural")
    out=dict(protocol=PROTOCOL,random=RNG,draws=DRAWS,matched=list(OLD_FITS),lab=list(LAB_FITS),models={})
    for m in MODELS:
        d=out["models"][m]={}
        old=archive_check(m)
        fresh,identity=check_human(m,"original")
        stress,other=check_human(m,"stress")
        d.update(original_hash=identity,stress_hash=other)
        d["expanded"]={split:expanded_reference(m,split,*sample(split),data["lab"])
                       for split,data in (("original",fresh),("stress",stress))}
        for tag,data in [("six",old),("ten",fresh),("sixteen",joined(old,fresh)),("stress",stress)]:
            split="stress" if tag=="stress" else "original"
            rows,swap=sample(split)
            kinds=["standard","both_layouts"]
            if split=="original":
                kinds.extend(["intact","novel_stems","unanimous"])
            d[tag]={k:estimate(rows,swap,data,k) for k in kinds}
    decisions={}
    for cohort in ("six","ten","sixteen","stress"):
        decisions[cohort]={k:all(out["models"][m][cohort]["standard"]["decision"][mode][k]
                           for m in MODELS for mode in ("exchanges","independent"))
                           for k in ("task","wide_gain","raw_retention")}
    out["decisions"]=decisions
    return out


if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="complete":
        result=report()
        freeze(OUT/"human.json",result)
        print(result["decisions"])
        for m,v in result["models"].items():
            for k in ("six","ten","sixteen","stress"):
                t=v[k]["standard"]
                print(m,k,t["contrasts"]["original"],"lab",t["summary"]["lab"]["P"]["mean"])
    else:
        for m in MODELS:
            data=archive_check(m)
            for kind in ("standard","both_layouts","intact","novel_stems","unanimous"):
                d=estimate(*sample("original"),data,kind)
                print(m,kind,d["n_files"],d["pairs"],d["contrasts"]["original"])
