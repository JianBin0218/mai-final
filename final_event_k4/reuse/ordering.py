"""Diagnose ranking and decision failures in the first held-name test.

All label-dependent cutoffs here are diagnostics. Only the separate reference
study uses a deployable cutoff. This file requires no background responses.
"""
import sys
import os
from collections import Counter
import numpy as np
from worker import A
from analyze import trials,read,sha,locked
from sources import save
from metrics import BITS,arms,check_inputs
from calibration import margins
from thresholds import sweep

ROWS,COLS=np.where(BITS)
NEG=ROWS^np.where(COLS<2,2,1)
assert not BITS[NEG,COLS].any()
OFFSETS=('global','question')


def old(m='qwen'):
    tag=locked()
    methods=('rewrite','rebind','direct','full','bf_rebind','q8_rebind')
    v={k:[] for k in methods}
    text=[]
    keys=[]
    for key,clips,enc,dec in trials(m,read(A/'lock.json'),tag):
        if clips[0]['tag']!='unseen':continue
        check_inputs(clips[::2],'seq')
        text.append(clips[0]['stems'])
        keys.append(key)
        z=arms(enc[::2],dec[::2])
        idx=np.arange(4)
        for name in methods:
            v[name].append(margins(z[name][:,:,idx,idx].astype(float)))
    assert len(keys)==64 and len(np.unique(text))==32 and locked()==tag
    return keys,np.array(text),{k:np.stack(y) for k,y in v.items()}


def pairs(x):
    # x [group,fit,file,question,layout]. Output [group,pair,fit,layout].
    assert x.ndim==5 and x.shape[2:]==(4,4,2)
    return [x[:,:,i,COLS].swapaxes(1,2) for i in (ROWS,NEG)]


def hard(y):
    return (y>0)|((y==0)&np.array([True,False]))


def grid_summary(names,x,base):
    p,n=pairs(x)
    labels=names[:,COLS]
    target=hard(p)&~hard(n)
    ordered=p>n
    assert not (target&~ordered).any()
    ceilings={}
    for k in OFFSETS:
        ids=labels if k=='question' else np.zeros_like(labels,dtype=int)
        best=0
        total=0
        thresholds=[]
        for name in np.unique(ids):
            keep=ids==name
            for fit in range(x.shape[1]):
                for layout in range(2):
                    u=sweep(n[keep][:,fit,layout],p[keep][:,fit,layout],layout==0)
                    best+=u['count']
                    total+=u['evidence']
                    if k=='global':
                        thresholds.append(dict(fit=fit,layout=layout,**u))
        assert total==ordered.sum()
        ceilings[k]=dict(n_cuts=int(len(np.unique(ids))*x.shape[1]*2),correct=best,
            paired=100*best/p.size,parameters=thresholds or None)
    assert target.sum()<=ceilings['global']['correct']<=ceilings['question']['correct']<=ordered.sum()
    ret=dict(n=p.size,correct=int(target.sum()),paired=100*target.mean(),ordered=100*ordered.mean(),
             miss=100*(~hard(p)).mean(),false_alarm=100*hard(n).mean(),ceilings=ceilings)
    if x.shape==base.shape:
        a,b=pairs(base)
        reference=hard(a)&~hard(b)
        diff=target.astype(int)-reference
        rows={}
        for text in sorted(set(labels.ravel().tolist())):
            idx=labels==text
            rows[text]=dict(groups=int(idx.sum()//2),base=100*reference[idx].mean(),
                      paired=100*target[idx].mean(),change=100*diff[idx].mean())
        lost=reference&~target
        assert int(diff.sum())==int((~reference&target).sum())-int(lost.sum())
        ret.update(against_rewrite=dict(lost=int(lost.sum()),gained=int((~reference&target).sum()),
            lost_and_still_ordered=int((lost&ordered).sum()),macro_change=float(np.mean([r['change'] for r in rows.values()])),
            declining=sum(bool(r['change']<0.) for r in rows.values()),named=rows))
    return ret


def dependent(names,x):
    p,n=pairs(x)
    labels=names[:,COLS]
    assert all(k>=4 for k in Counter(labels.ravel()).values())
    def report(th):
        hit=hard(p-th)&~hard(n-th)
        return dict(paired=100*float(hit.mean()),correct=int(hit.sum()),total=hit.size)
    quantiles=np.arange(1,20)*.05
    q=np.zeros((19,*p.shape))
    mixed=np.zeros_like(p)
    for g,row in enumerate(labels):
        for j,name in enumerate(row):
            pick=labels==name
            pick[g]=False
            assert pick.sum()>=2 and pick.sum()%2==0
            q[:,g,j]=np.quantile(n[pick],quantiles,axis=0)
            mixed[g,j]=np.median(np.concatenate((n[pick],p[pick])),axis=0)
    return dict(balanced_median=report(mixed),known_negatives={str((i+1)*5):report(z) for i,z in enumerate(q)})


def main():
    keys,names,data=old()
    raw=read(A/'qwen/results.json')
    assert raw['groups']['unseen_seq']==keys
    result={}
    for name,x in data.items():
        s=grid_summary(names,x,data['rewrite'])
        ref=raw['conditions']['unseen_seq']['summary'][name]['match_pair']['mean']
        assert np.isclose(s['paired'],ref,rtol=0.,atol=1.e-10)
        if name in ('rebind','direct','rewrite','full'):
            s['calibration']=dependent(names,x)
        result[name]=s
        print(name,np.round([s['paired'],s['ordered'],*[s['ceilings'][t]['paired'] for t in OFFSETS]],3))
    save(A/'qwen/ordering.json',dict(primary=sha(A/'qwen/results.json'),groups=keys,summary=result))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()
