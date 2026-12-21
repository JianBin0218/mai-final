"""Independent audit of natural-question pairs and uncertainty. CPU and NumPy only.

The test uses scalar A/B comparisons (including ties), literal enumeration over
all earlier prompts and both layouts, and a second reduction for the bootstrap.
No optimizer or backbone is loaded.
"""
from itertools import combinations,product
import sys
import numpy as np
from review_human import (score,sample,archive_check,estimate,joined,seen_stems,MODELS,OUT,read)
from review_scope import natural


def pair_test(row,logits,matched,both=False,eligible=None):
    assert len(row["bits"])==4
    def hit(w,t,o):
        a,b=logits[w,t,o] if matched else logits[t,o]
        letter=int(b>a)
        return (letter==o)==bool(row["bits"][t])
    keep=set(range(4)) if eligible is None else set(eligible)
    M=[]
    P=[]
    counters=dict(E=[],I=[],B=[],oracle=[],F=[],R=[])
    for u,v in combinations(sorted(keep),2):
        if row["bits"][u]==row["bits"][v]:
            continue
        a,b=[w for w in range(4) if w not in (u,v)]
        diag=[hit(u,u,o) and hit(v,v,o) for o in (0,1)]
        M.append(all(diag) if both else sum(diag)/2)
        for w in (a,b):
            post=[hit(w,u,o) and hit(w,v,o) for o in (0,1)]
            P.append(all(post) if both else sum(post)/2)
        if not matched or sum(row["bits"])!=2:
            continue
        for o in (0,1):
            def answer(w,t):
                return row["bits"][t] if hit(w,t,o) else 1-row["bits"][t]
            artifact=[answer(w,t)==row["bits"][w] for w,t in product((a,b),(u,v))]
            F=all(artifact)
            R=not any(artifact)
            I=all(hit(a,t,o)==hit(b,t,o) for t in (u,v))
            assert not (I and (F or R))
            oracle=all(hit(a,t,o) or hit(b,t,o) for t in (u,v))
            delta=int(diag[o])-sum(hit(w,u,o) and hit(w,v,o) for w in (a,b))/2
            for k,mask in (("E",F or R),("I",I),("B",not(F or R or I))):
                counters[k].append(delta*mask)
            for k,val in (("oracle",oracle),("F",F),("R",R)):
                counters[k].append(val)
    def avg(z):
        return float(sum(z))/len(z) if z else 0.
    return (avg(M),avg(P)),{("gain_"+k if k in ("E","I","B") else k):avg(v) for k,v in counters.items()}


def test_files(rows,method,raw,both=False,omit=None):
    omit=omit or set()
    grid=method=="matched"
    want=np.empty((*raw.shape[:2],2))
    detailed=grid and not both and not omit and all(sum(r["bits"])==2 for r in rows)
    if detailed:
        results=natural(rows,raw)
    for i,row in enumerate(rows):
        eligible=[j for j,t in enumerate(row["stems"]) if t not in omit]
        for j,fit in enumerate(raw[i]):
            numbers,more=pair_test(row,fit,grid,both,eligible)
            want[i,j]=numbers
            if detailed:
                for key,v in more.items():
                    assert results[key][i,j]==v,(i,j,key,results[key][i,j],v)
    values=score(rows,method,raw,"both" if both else "mean",omit)
    np.testing.assert_allclose(want,np.stack([values["M"],values["P"]],-1),atol=1.e-14,rtol=0)
    return want


def toy():
    rng=np.random.default_rng(42)
    rows=[dict(stems=list("abcd"),bits=v) for v in product((0,1),repeat=4) if 0<sum(v)<4]
    balanced=[r for r in rows if sum(r["bits"])==2]
    for method in ("matched","lab"):
        for block in (rows,balanced):
            shape=(len(block),7)+((4,) if method=="matched" else ())+ (4,2,2)
            raw=rng.integers(-1,2,size=shape).astype(np.float32)
            for both in (True,False):
                for omit in (set(),{"a"},{"b","c","d"}):
                    test_files(block,method,raw,both,omit)
            # Always answer the annotation for the queried question.
            data=np.array([r["bits"] for r in block])
            flip=np.where(data[...,None]==1,[0,1],[1,0])
            correct=np.eye(2)[flip]
            raw[:]=correct.reshape((len(block),)+(1,)*(raw.ndim-4)+(4,2,2))
            assert np.all(test_files(block,method,raw)==1.)
    print("All 14 nonconstant label vectors, unbalanced pairs, tied choices and omitted stems passed.")


def counts(n,seed,total):
    return np.random.default_rng(seed).multinomial(n,np.repeat(1./n,n),total).astype(np.float64)


def direct_boot(groups,weights,x,order,draws):
    """Collapse the fit axis by hand in blocks, then apply group counts."""
    n=len(groups)
    g=counts(n,2026122002,draws)
    f=x.shape[1]
    fit=counts(f,order,draws) if f>1 else np.ones((draws,1))
    den=weights[groups].sum(1)
    values=(x*weights[:,None])[groups].sum(1)
    observed=values.sum()/(den.sum()*f)
    per_group=values.mean(1)
    exchange=g@per_group/(g@den)
    cross=np.empty(draws)
    for i in range(0,draws,1024):
        ix=slice(i,i+1024)
        block=fit[ix]@values.T/f
        cross[ix]=(block*g[ix]).sum(1)/(g[ix]@den)
    return observed,exchange,cross


def audit_delta(target,left,right):
    diff=[x-y for x,y in zip(left,right,strict=True)]
    expected=[diff[0]*100,*np.quantile(diff[1]*100,[.025,.975]),*np.quantile(diff[2]*100,[.025,.975])]
    actual=[target["mean"],*target["exchanges"],*target["independent"]]
    np.testing.assert_allclose(expected,actual,rtol=0,atol=2.e-8)


def group_ids(rows,swap):
    positions={r["key"]:i for i,r in enumerate(rows)}
    indices=[(positions[k],positions[swap[k]]) for k in sorted(swap) if k<swap[k]]
    assert sorted(j for pair in indices for j in pair)==list(range(len(rows)))
    return np.array(indices)


def standard(data,rows,swap,out,draws):
    unit=np.ones(len(rows))
    groups=group_ids(rows,swap)
    assert out["groups"]==len(groups) and out["n_files"]==len(rows)
    stats={}
    for k,v in data.items():
        obs=test_files(rows,k,v)
        for j,metric in enumerate(("M","P")):
            if j and k!="matched":
                stats[k,metric]=stats[k,"M"]
            else:
                stats[k,metric]=direct_boot(groups,unit,obs[...,j],2026122004 if k=="matched" else 2026122003,draws)
            check=out["summary"][k][metric]
            audit_delta(check,stats[k,metric],(0.,0.,0.))
    for name,k,metric in (("original","matched","M"),("new","matched","P"),("adapt","wide","P"),
                          ("sound","swap_lab","P"),("text","text","P"),("raw","native","P")):
        audit_delta(out["contrasts"][name],stats["lab","P"],stats[k,metric])
    return stats["lab","M"]


def conditions(rows,swap,data,kind,out,draws):
    """Independently weight requested target pairs, retaining whole paired clusters."""
    indices=group_ids(rows,swap)
    if kind=="intact":
        bad={i for i,r in enumerate(rows) if r["older_author"] or r["fsd_author"]}
        indices=np.array([g for g in indices if bad.isdisjoint(g)])
    forbidden=seen_stems() if kind=="novel_stems" else set()
    num=[]
    lab=[]
    base=[]
    for i,r in enumerate(rows):
        allowed=[j for j,t in enumerate(r["stems"]) if t not in forbidden and
                 (kind!="unanimous" or r["yes"][j] in (0,3))]
        pos=sum(int(r["bits"][j]) for j in allowed)
        num.append(pos*(len(allowed)-pos))
        for values,k in ((lab,"lab"),(base,"matched")):
            values.append([pair_test(r,z,k=="matched",kind=="both_layouts",allowed)[0][0] for z in data[k][i]])
    w=np.array(num,dtype=float)
    assert out["pairs"]==w[indices].sum() and out["n_files"]==(w[indices]>0).sum()
    if kind not in ("novel_stems","unanimous"):
        w[:]=1
    left=direct_boot(indices,w,np.array(lab),2026122003,draws)
    right=direct_boot(indices,w,np.array(base),2026122004,draws)
    audit_delta(out["contrasts"]["original"],left,right)


def test_complete():
    from review_lock import check_human,read_output
    results=read(OUT/"human.json")
    cue=read(OUT/"natural_cues.json")
    assert results["draws"]==cue["draws"]==100000
    draws=results["draws"]
    for m in MODELS:
        original=archive_check(m)
        ten,_=check_human(m,"original")
        stress,_=check_human(m,"stress")
        record=results["models"][m]
        for key,vals in (("six",original),("ten",ten),("sixteen",joined(original,ten)),("stress",stress)):
            split="stress" if key=="stress" else "original"
            rows,swap=sample(split)
            part=record[key]
            own=standard(vals,rows,swap,part["standard"],draws)
            for k,v in part.items():
                if k!="standard":
                    conditions(rows,swap,vals,k,v,draws)
            if key in ("ten","stress"):
                info,_=read_output(m,split)
                for name in ("equal","selected"):
                    extra=test_files(rows,"matched",info[name])
                    bounds=record["expanded"][split][name]
                    each=[direct_boot(group_ids(rows,swap),np.ones(len(rows)),extra[...,j],2026122004,draws) for j in (0,1)]
                    audit_delta(bounds["Lab_minus_M"],own,each[0])
                    audit_delta(bounds["cue_gain"],each[0],each[1])
                    if split=="original":
                        assert cue["models"][m][name]["gain"]["mean"]==bounds["cue_gain"]["mean"]
            print(m,key,"verified against the archive",flush=True)


if __name__=="__main__":
    assert __debug__
    toy()
    if "--complete" in sys.argv:
        test_complete()
    else:
        for model in MODELS:
            vals=archive_check(model)
            rows,swap=sample("original")
            reference=estimate(rows,swap,vals,draws=500)
            standard(vals,rows,swap,reference,500)
            for name in ("novel_stems","unanimous","intact","both_layouts"):
                conditions(rows,swap,vals,name,estimate(rows,swap,vals,kind=name,draws=500),500)
            print(model,"legacy fits, exchange clusters and independent fit draws verified.")
