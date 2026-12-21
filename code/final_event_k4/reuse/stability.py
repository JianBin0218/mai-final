"""Sensitivity of the frozen chooser on the 32 old groups only.

This does not reselect a deployed method. A bootstrap frequency describes how
often this particular sample would make the same choice under reweighting.
It does not give the probability that a future test will pass.
"""
import os
from collections import Counter
import numpy as np
from worker import A
from design import MODELS,locked,sha,save,read
from measures import pred
from orientation import logits_free
from positions import candidates,SIZES
from retention import CANDIDATES,blocks,two,ceilings
from retention_report import development
from position_report import batch

GROUPS=32
FITS=6
REPEATS=20000
SEED=2026121471


def counts(y):
    assert y.shape[:2]==(2*GROUPS,FITS)
    result=np.stack([logits_free(y[:,i:i+1]) for i in range(FITS)],axis=-1)
    assert np.array_equal(result.sum(2),two(y))
    return result


def select(delta,g,s):
    """For each reweighting use the same fits for every group and arm."""
    assert delta.shape[1:]==(2*GROUPS,2,FITS)
    assert g.shape[1]==GROUPS and s.shape==(len(g),FITS)
    assert (g>=0).all() and (s>=0).all() and (g.sum(1)>0).all() and (s.sum(1)>0).all()
    # Repeated groups keep both slots together. The maximum over assignments
    # must be taken after weighting the fits for every slot in each draw.
    if np.array_equal(s,np.ones_like(s)):
        maximum=delta.sum(-1).max(-1).reshape(len(delta),GROUPS,2).sum(-1)
        scores=g@maximum.T
    else:
        table=delta.reshape(-1,FITS)
        chunks=[]
        for i in range(0,len(g),200):
            sub=s[i:i+200]
            margin=(sub@table.T).reshape(len(sub),len(delta),GROUPS,2,2)
            maxima=margin.max(-1).sum(-1)
            chunks.append((g[i:i+200,None]*maxima).sum(-1))
        scores=np.concatenate(chunks)
    totals=(g.sum(1)*s.sum(1)*16)[:,None]
    eligible=scores*20<=totals
    chosen=np.where(eligible.any(1),np.argmax(eligible,axis=1),len(delta))
    return chosen,scores,totals


def one(b,rows,keys,fixed):
    assert set(rows)==set(keys) and 'none' not in keys
    deltas=counts(b)[None]-np.stack([counts(np.broadcast_to(rows[k],b.shape)) for k in keys])
    unit=np.ones((1,GROUPS),dtype=np.int32)
    uniform=np.ones((1,FITS),dtype=np.int32)
    base,loss,n=select(deltas,unit,uniform)
    labels=(*keys,'none')
    assert labels[base[0]]==(fixed or 'none')
    for j,k in enumerate(keys):
        expected=ceilings(b,rows[k])
        assert (loss[0,j],n.item())==(expected['worst'],expected['total'])
    rng=np.random.default_rng(SEED)
    group=rng.multinomial(GROUPS,np.full(GROUPS,1/GROUPS),size=REPEATS)
    seed=rng.multinomial(FITS,np.full(FITS,1/FITS),size=REPEATS)
    variants=dict(omit_group=(unit-np.eye(GROUPS,dtype=int),np.repeat(uniform,GROUPS,0)),
                  omit_fit=(np.repeat(unit,FITS,0),uniform-np.eye(FITS,dtype=int)),
                  groups=(group,np.repeat(uniform,REPEATS,0)),crossed=(group,seed))
    result={}
    for name,(g,s) in variants.items():
        index,scores,total=select(deltas,g,s)
        hist=Counter(labels[i] for i in index)
        assert sum(hist.values())==len(g)
        # One literal paired-trial replay checks axes and tie-breaking.
        gi=np.repeat(np.arange(GROUPS),g[0])
        si=np.repeat(np.arange(FITS),s[0])
        def resample(v):
            return np.broadcast_to(v,b.shape)[np.stack([2*gi,2*gi+1],1).reshape(-1)][:,si]
        loss_exact=[ceilings(resample(b),resample(rows[k])) for k in keys]
        assert all(x['total']==total[0,0] and x['worst']==scores[0,j] for j,x in enumerate(loss_exact))
        hist={k:hist[k] for k in labels}
        out=dict(samples=len(g),selections=hist,same=hist[fixed or 'none'])
        if fixed:
            vals=scores[:,keys.index(fixed)]
            out.update(eligible=int(np.sum(20*vals<=total[:,0])),
                       descriptive_quantiles_pp=np.quantile(vals*100./total[:,0],[.025,.5,.975]).tolist())
        result[name]=out
    print(fixed,'same',[r['same'] for r in result.values()])
    return dict(fixed=fixed,**result)


def model(m):
    b,values=development(m)
    chosen=read(A/'budget_lock.json')[m]['choices']['worst']
    size=one(b,values,CANDIDATES,chosen)
    job,p,_=batch(m,'dev')
    short={k:blocks(pred(y)) for k,y in p.items()}
    short['full']=values[job['policy']+'_1']
    length=one(b,short,candidates(SIZES[m]),read(A/'position_lock.json')[m]['winner'])
    return dict(storage=size,length=length)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    result={m:model(m) for m in MODELS}
    save(A/'stability.json',dict(lock=locked(),dev_groups=GROUPS,seed=SEED,repeats=REPEATS,
        models=result,choices={k:sha(A/(k+'_lock.json')) for k in ('budget','position')}))
