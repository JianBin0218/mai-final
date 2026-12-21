"""Exact paired accuracy ceilings for a scalar shift of the yes margin.

This diagnostic uses labels at evaluation. It does not fit any deployed rule.
"""
import os
import numpy as np
from worker import A,D
from sources import read,save,sha
from window_report import logs,margins,BITS


def sweep(neg,pos,yes_first):
    neg,pos = np.asarray(neg),np.asarray(pos)
    assert neg.shape==pos.shape and neg.ndim==1 and len(neg)>0
    assert np.isfinite(neg).all() and np.isfinite(pos).all()
    # A pair can succeed only if its positive margin is strictly higher.
    ok=pos>neg
    if not ok.any():return dict(count=0,evidence=0,threshold=0.)
    left,right=neg[ok],pos[ok]
    points,dest=np.unique(np.r_[left,right],return_inverse=True)
    delta=np.zeros(len(points),np.int64)
    np.add.at(delta,dest[:len(left)],1)
    np.add.at(delta,dest[len(left):],-1)
    height=delta.cumsum()
    assert height.min()>=0 and height[-1]==0
    best=height.argmax()
    # A first-option tie is a yes when yes is A and a no when yes is B.
    cut=points[best+int(yes_first)]
    success=((neg<cut)&(cut<=pos)) if yes_first else ((neg<=cut)&(cut<pos))
    assert success.sum()==height[best]
    return dict(count=int(height[best]),evidence=int(ok.sum()),threshold=float(cut))


def grids(a,stems):
    i,j=np.where(BITS)
    r=i^np.where(j<2,2,1)
    assert not BITS[r,j].any()
    assert a.shape==(*stems.shape[:1],4,4,2)
    neg=a[:,r,j].reshape(-1,2)
    pos=a[:,i,j].reshape(-1,2)
    g,t=stems.shape
    labels=dict(global_layout=np.zeros(len(pos),np.int64),
        by_stem=stems[:,j].ravel(),
        by_stem_and_group=np.arange(g*t).reshape(g,t)[:,j].ravel(),
        by_pair=np.arange(len(pos)))
    out={}
    for tag,groups in labels.items():
        reports=[]
        for k in np.unique(groups):
            for layout in (0,1):
                keep=groups==k
                rec=sweep(neg[keep,layout],pos[keep,layout],layout==0)
                reports.append(dict(key=str(k),layout=layout,**rec))
        good=sum(r['count'] for r in reports)
        ordered=sum(r['evidence'] for r in reports)
        assert 0<=good<=ordered<=pos.size
        out[tag]=dict(total=pos.size,success=good,accuracy=100*good/pos.size,
                cuts=len(reports),choices=reports if tag=='global_layout' else None)
    sequence=[r['success'] for r in out.values()]
    assert sequence==sorted(sequence) and sequence[-1]==ordered
    return out


def summarize(m):
    rows=logs(m,'pool')
    stems=np.array([g['clips'][0]['stems'] for g in read(D/'mixtures.json')['FSD'][:len(rows)]])
    ref=read(A/m/'trace/pool/results.json')
    out={}
    for mode in ('direct','rebind'):
        x=np.array([[v['read']['40'][mode] for v in row] for row in rows])
        if mode=='rebind':x=x[:,:,0]
        out[mode]=grids(margins(x),stems)
        assert out[mode]['global_layout']['accuracy']>=ref['results']['40'][mode]['raw']['match_pair']-.00051
    print(m,'point reference',ref['paired_reference']['match_pair'])
    for k,v in out.items():print(k,[(t,round(w['accuracy'],2)) for t,w in v.items()])
    return dict(archive=sha(A/m/'trace/pool/complete.json'),reference=ref['paired_reference']['match_pair'],
                groups=len(rows),stems=len(set(stems.ravel())),results=out)


def test():
    import itertools
    for vals in itertools.product([-1.,0.,1.],repeat=6):
        a,b=np.array(vals).reshape(2,3)
        cut=np.arange(-1.5,1.6,.5)[:,None]
        for first in (False,True):
            hit=((a<cut)&(cut<=b)) if first else ((a<=cut)&(cut<b))
            assert sweep(a,b,first)['count']==hit.sum(1).max()


if __name__ == '__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    test()
    save(A/'threshold_ceilings.json',{m:summarize(m) for m in ('qwen','dasheng')})
