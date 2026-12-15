"""Independent finite enumerations of every request count, orientation and outcome."""
from itertools import product,combinations
import os
import numpy as np
from correctness import one,graph


def brute(h,f,edges):
    n=len(h)
    # Produce all 2^n subsets, including ones that require making a correct reply wrong.
    choices=np.arange(1<<n)[:,None]>>np.arange(n)&1
    counts=choices.sum(1)
    a=np.where(choices,f,h)
    pairs=np.stack([a[:,u]*a[:,v] for u,v in edges]).T
    lookup={}
    for k in range(n+1):
        which=counts==k
        values={}
        for name,t in [('single',a),('pair',pairs)]:
            rec=t[which].sum(1)
            values[name+'_random']=rec.sum()/(len(rec)*t.shape[1])
            values[name+'_oracle']=rec.max()/t.shape[1]
        fixed=(a[which]>h).mean()
        harmed=(a[which]<h).mean()
        values['random_fixed']=fixed
        values['random_harmed']=harmed
        lookup[k]=values
    return lookup


def check(h,f,edges,all_sets=False):
    n=len(h)
    results=brute(h,f,edges)
    selections=product([0,1],repeat=n) if all_sets else ([1]*k+[0]*(n-k) for k in range(n+1))
    for s in selections:
        chosen=list(s)
        v=one(h,f,chosen,edges)
        for field,item in results[sum(chosen)].items():
            assert v[field]==item,(h,f,edges,s,field,item,v[field])
        predicted=[f[i] if chosen[i] else h[i] for i in range(n)]
        assert v['pair_selective']==sum(predicted[i] and predicted[j] for i,j in edges)/len(edges)
        assert v['single_selective']==sum(predicted)/n


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    # All six balanced truth vectors, including non-adjacent positive members.
    for y in combinations(range(4),2):
        truth=np.isin(np.arange(4),y)
        edges=graph(truth)
        for sample in product([0,1],repeat=8):
            check(list(sample[:4]),list(sample[4:]),edges,True)
    rng=np.random.default_rng(1512)
    cases=12
    base=np.asarray([[a,1-a,b,1-b] for a,b in product([0,1],repeat=2)],bool)
    for problem in range(cases):
        order=base[rng.permutation(4)][:,rng.permutation(4)]
        edges=graph(order)
        assert sorted(v for edge in edges for v in edge)==list(range(16))
        assert all(x%4==y%4 and order.flat[x]!=order.flat[y] for x,y in edges)
        h,f=rng.integers(0,2,(2,16)).tolist()
        if problem in (0,1):
            h=[problem]*16
            f=[1-problem]*16
        if problem==2:f=h[:]
        check(h,f,edges)
    print('Exact expectation and maximum agree on 24,576 four-request cases and',
          cases,'16-request strata, enumerating all 65,536 choices per stratum.')
