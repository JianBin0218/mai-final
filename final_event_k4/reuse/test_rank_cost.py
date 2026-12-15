"""Exact enumeration of subsets and every read order on small examples."""
from itertools import combinations,permutations
import os
import math
import numpy as np
from rank_cost import chance,time_of_decision,evaluate,N
from ordering import pairs,COLS


def subset_test():
    for n in range(1,8):
        v=np.arange(n)
        for m in range(1,n+1):
            sets=np.array(list(combinations(v,m)))
            for k in range(1,m+1):
                expected=chance(n,m,k)
                cut=sets[:,k-1]
                scores=np.arange(n+1)
                good=scores[:,None]>cut
                actual=good.mean(1)
                assert np.allclose(actual,expected)
                both=(good[:,None]&~good[None]).mean(2)
                assert np.allclose(both,np.maximum(expected[:,None]-expected[None],0.))


def order_test():
    for n in range(1,8):
        trials=np.arange(n)[:,None]<np.arange(n+1)
        order=np.array(list(permutations(range(n)))).T
        for k in range(1,n+1):
            steps,theory=time_of_decision(trials[order],k)
            assert np.allclose(steps.mean(0),theory[0],rtol=0.,atol=1.e-12)
            assert (steps.max(0)==n).any()
            assert np.all(steps[:,:k]>=n+1-k) and np.all(steps[:,k:]>=k)


def records():
    rng=np.random.default_rng(131)
    for s in (1,6):
        x=rng.integers(-2,3,(3,s,4,4,2))
        labels=list('abcdef')
        names=np.array([rng.choice(labels,4,replace=False) for _ in x])
        ref=rng.integers(-2,3,(N,s,len(labels),2))
        result=evaluate(x,names,labels,ref)
        p,n=pairs(x)
        queries=np.array([[labels.index(q) for q in row] for row in names])
        good=0
        for subset in combinations(range(N),3):
            cut=np.max(ref[list(subset)],axis=0)[:,queries[:,COLS],:].transpose(1,2,0,3)
            good+=int(((p>cut)&(n<=cut)).sum())
        assert np.isclose(100*good/(p.size*math.comb(N,3)),result['subsets']['3']['expected'],atol=1.e-12)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    subset_test()
    order_test()
    records()
    print('Exact marginal ranks, joint paired rates with ties and every permutation through seven files verified.')
