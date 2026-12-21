"""Count shared answer assignments compatible with the pooled threshold.

This is an audit with the aligned source slots, kept separate from the small
unordered-counts checker. Only the benchmark owner needs the raw alignment.
"""
from itertools import product
from math import gcd,log2
import os
import sys

import numpy as np


def distribution(pairs):
    """Polynomial indexed by the loss with respect to the best joint orientation."""
    pairs=[(int(i),int(j)) for i,j in pairs]
    assert pairs and min(min(v) for v in pairs)>=0
    upper=sum(max(t) for t in pairs)
    costs=[abs(i-j) for i,j in pairs]
    stride=max(1,gcd(*costs))
    poly=[1]
    for cost in costs:
        delta=cost//stride
        # Python integers cover all 2^384 keys without modular arithmetic.
        size=len(poly)
        poly.extend([0]*delta)
        for i in reversed(range(size)):poly[i+delta]+=poly[i]
    assert sum(poly)==1<<len(pairs) and poly==poly[::-1]
    return {upper-i*stride:count for i,count in enumerate(poly) if count}


def volume(pairs,cut):
    hist=distribution(pairs)
    hits=sum(int(a) for a,b in pairs)
    other=sum(int(b) for a,b in pairs)
    compatible=sum(v for k,v in hist.items() if k>=cut)
    costs=sorted(abs(int(a)-int(b)) for a,b in pairs)
    peak=max(hist)
    free=sum(sum(costs[:i])<=peak-cut for i in range(1,1+len(costs)))
    return dict(slots=len(pairs),threshold=cut,score=hits,reversed_score=other,
                maximum=peak,maximum_cost=costs[-1],joint_free=free,
                unrestricted=str(1<<len(pairs)),exact=str(hist[hits]),
                compatible=str(compatible),log2=log2(compatible) if compatible else None)


def audit(doc):
    from aggregate_report import A,logits,counts,PARTS,pred,BASE,read,MODELS,sha,FITS,UNIT
    from aggregate_bound import unpack
    proof=read(doc)
    terms=proof['proof']
    combined=[]
    logs={}
    for part,n in PARTS.items():
        pooled=np.zeros((2*n,2),np.int64)
        waves=None
        for m in MODELS:
            directory=A/m/'reserve_write'
            idx=read(directory/'complete.json')
            logs[m]=sha(directory/'complete.json')
            source=read(A/m/('aggregate_'+part+'.json'))
            released=unpack(source)[BASE]
            observed=[]
            order=[]
            for i in range(n):
                key=f'{part}-{i:03d}'
                records=logits(directory,idx,key)
                order.extend(r['wave'] for r in records)
                old=np.stack([r['answers']['matched'] for r in records],axis=1)
                observed.append(counts(pred(old)))
            v=np.concatenate(observed)
            assert v.shape==released.shape
            assert np.all((v==released).all((1,2,3))|(v[:,::-1]==released).all((1,2,3)))
            if waves is not None:assert waves==order
            waves=order
            pooled+=v[...,1].sum(2)
            assert int(v[...,1].sum(2).max(1).sum())==terms['cells'][m+'/'+part]['maximum']
        combined.extend(pooled.tolist())
    results=volume(combined,terms['needed_units'])
    assert results['score']==proof['numerator'] and terms['denominator']==len(combined)*UNIT*FITS*len(MODELS)
    assert results['maximum']<=terms['pooled_upper_units']
    if proof['answer']:
        assert results['score']>=results['threshold']>results['reversed_score']
        assert results['score']-results['maximum_cost']>=results['threshold'] or not proof['one_flip_possible']
    return dict(aggregate=sha(doc),write=logs,**results)


def test():
    from collections import Counter
    rng=np.random.default_rng(12053)
    samples=[[[0,0],[0,0]],[[2,6],[8,2],[8,4]],[[0,2]]*16]
    for n in range(1,11):
        samples.extend(rng.integers(0,33,(6,n,2)).tolist())
    for pairs in samples:
        brute=Counter(map(sum,product(*pairs)))
        assert distribution(pairs)==dict(brute)
        for x in [0,min(brute),max(brute),max(brute)+1,(min(brute)+max(brute))//2]:
            calc=volume(pairs,x)
            assert int(calc['compatible'])==sum(v for k,v in brute.items() if k>=x)
            assert int(calc['exact'])==brute[calc['score']]
    assert distribution([[1,1]]*384)=={384:1<<384}
    print('Exact shared-key counts checked by enumeration and a 384-slot all-tie case.')


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--test' in sys.argv:test()
    else:
        from worker import A
        from design import save
        doc=audit(A/'aggregate_check.json')
        save(A/'key_volume.json',doc)
        print('Compatible assignments',doc['compatible'],'joint maximum',doc['maximum'])
