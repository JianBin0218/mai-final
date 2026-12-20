"""Natural-file transfer. Keep the 100-file and 20-file samples separate."""
from itertools import product
import sys

import numpy as np
from mix_lock import ROOT, OUT, MODELS, SEEDS, locked, results, arm, read, sha, freeze
from mix_metrics import yes
from review_human import sample, exchange_groups, score, RNG, DRAWS
from cohorts import get_scores


def rates(rows, raw):
    """Independent answer-pair calculation. Shape is files x fits per metric."""
    answer=yes(raw)
    assert answer.shape==(len(rows),len(SEEDS),4,4,2)
    values=[]
    for row,x in zip(rows,answer,strict=True):
        truth=np.array(row["bits"],dtype=bool)
        pos=np.flatnonzero(truth)
        neg=np.flatnonzero(~truth)
        own=x[:,np.arange(4),np.arange(4)]==truth[None,:,None]
        hits=x==truth[None,None,:,None]
        orig=[]
        late=[]
        one=[]
        for i,j in product(pos,neg):
            orig.append(own[:,i]&own[:,j])
            for c in sorted({0,1,2,3}-{i,j}):
                a,b=hits[:,c,i],hits[:,c,j]
                late.append(a&b)
                one.extend((a,b))
        reduce=lambda seq:np.stack(seq,2).mean((1,2))
        values.append(dict(M=reduce(orig),P=reduce(late),balanced_followup=reduce(one),
                           single_own=own.mean((1,2))))
    fields={k:np.stack([v[k] for v in values]) for k in values[0]}
    ref=score(rows,"matched",raw)
    for field in ("M","P"):
        np.testing.assert_allclose(fields[field],ref[field],atol=1e-14,rtol=0)
    fields["gain"]=fields["M"]-fields["P"]
    return fields


def compute_sample(m,split,raw,choice):
    rows,swaps=sample(split)
    group=exchange_groups(rows,swaps)
    old,meta=get_scores(OUT/f"{m}-{split}.npz")
    assert meta["scores"]==read(OUT/"human.json")["models"][m][split+"_hash"]
    z=old["equal"]
    rates_by_arm={r:rates(rows,a) for r,a in raw.items()}
    baseline=rates_by_arm[arm(0)]
    previous=rates(rows,z)
    comparison={k:round(float((baseline[k]-previous[k]).mean()*100),10) for k in baseline}
    changed=int(np.count_nonzero(yes(z)!=yes(raw[arm(0)])))
    def sample_weights(n,stream):
        return np.random.default_rng(RNG[stream]).multinomial(n,[1/n]*n,DRAWS).astype(np.float64)
    ge=sample_weights(len(group),"exchanges")
    def analysis(start):
        n=len(SEEDS)-start
        f=sample_weights(n,"reference")
        def summary(x):
            pair=x[:,start:][group].mean(1)
            assert pair.shape==(len(group),n)
            z=(ge@pair)*(100/(len(group)*n))
            def ci(y):
                return np.percentile(y,[2.5,97.5]).round(10).tolist()
            return dict(mean=round(float(100*pair.mean()),10),
                        by_seed=(100*pair.mean(0)).round(10).tolist(),
                        exchanges=ci(z.sum(1)),paired=ci((f*z).sum(1)))
        def summarize(fields):
            return {k:summary(v) for k,v in fields.items()}
        out={}
        for key in ("selected","compromise"):
            tag=arm(choice[key])
            out[key]=dict(arm=tag,level=summarize(rates_by_arm[tag]),
                          difference=summarize({k:x-baseline[k] for k,x in rates_by_arm[tag].items()}))
        return dict(seeds=list(SEEDS[start:]),baseline=summarize(baseline),**out)
    return dict(files=len(rows),swaps=len(group),primary=analysis(1),all_six=analysis(0),
                archived_zero_shift=comparison,changed_answers=changed,calls=int(yes(z).size))


def prior_checks():
    """Recover the simple baselines behind Table 14 and the review comment."""
    rows,swap=sample("stress")
    old=read(OUT/"human.json")["models"]
    stable=read(OUT/"stability/results.json")["samples"]["thirty"]["stress"]
    truth=np.array([row["bits"] for row in rows],dtype=bool)
    assert truth.sum()==54 and truth.size==80
    all_yes=truth.mean(1)
    groups=exchange_groups(rows,swap)
    def counts(n,key):
        return np.random.default_rng(RNG[key]).multinomial(n,[1/n]*n,DRAWS).astype(np.float64)/n
    blocks=counts(len(groups),"exchanges")
    out={}
    for m,n in [("qwen",10),("dasheng",10),("qwen",30)]:
        path=OUT/(f"{m}-stress.npz" if n==10 else "stability/stress.npz")
        data,meta=get_scores(path)
        if n==10:
            record=old[m]["stress"]["standard"]
            assert meta["scores"]==old[m]["stress_hash"]
        else:
            record=stable["standard"]
            assert meta["scores"]==stable["scores"]
        hits=yes(data["lab"])==truth[:,None,:,None]
        single=hits.mean((2,3))
        balanced=.5*((hits*truth[:,None,:,None]).sum(2)/truth.sum(1)[:,None,None]
                    +(hits*~truth[:,None,:,None]).sum(2)/(~truth).sum(1)[:,None,None]).mean(-1)
        fits=counts(n,"lab")
        def estimate(x):
            vals=((blocks@x[groups].mean(1))*fits).sum(1)
            return dict(mean=round(float(100*x.mean()),10),
                        independent=np.percentile(100*vals,[2.5,97.5]).round(10).tolist())
        for k,x in (("single",single),("balanced",balanced)):
            w=estimate(x)
            assert all(v==record["summary"]["lab"][k][q] for q,v in w.items())
        out[f"{m}-{n}"]=dict(single=estimate(single),balanced=estimate(balanced),
              above_always_yes=estimate(single-all_yes[:,None]),
              text=record["contrasts"]["text"],criteria=record["decision"]["independent"]["criteria"])
    return dict(always_yes=100*float(all_yes.mean()),positive=int(truth.sum()),questions=int(truth.size),lab=out)


def compute():
    key=locked()
    samples={}
    for m in MODELS:
        choice=read(ROOT/f"{m}-choice.json")
        samples[m]={}
        for split in ("original","stress"):
            raw=results(m,split,key)
            row=compute_sample(m,split,raw,choice)
            samples[m][split]=dict(scores=sha(ROOT/f"{m}-{split}.npz"),**row)
            print(m,split,"replication", {k:v["mean"] for k,v in row["primary"]["selected"]["difference"].items()})
    return dict(lock=key,seed=RNG,draws=DRAWS,models=samples,previous=prior_checks())


if __name__=="__main__":
    mode,=sys.argv[1:]
    if mode=="old":
        print(prior_checks())
    else:
        assert mode in ("save","check")
        output=compute()
        p=ROOT/"natural.json"
        if mode=="save":
            freeze(p,output)
        assert read(p)==output
        print("verified",sha(p))
