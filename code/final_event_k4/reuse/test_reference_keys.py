"""Enumerate all keys, group draws and paired fit draws on miniature trials."""
import itertools
import os
import numpy as np
from reference_keys import choices, optimize, fixed, verdict, outcomes


def draw(n):
    return np.array([np.bincount(v,minlength=n) for v in itertools.product(range(n), repeat=n)])


def run():
    assert choices(['a','a','b']) == [True,True,False]
    assert all(choices(['a','b','c'])) and all(choices(['a']*3))
    refs = ['1','two','two']
    x,y = outcomes([dict(text=v) for v in ['one','TWO','two.','five']*6],refs)
    np.testing.assert_equal(x, np.full(6,3))
    np.testing.assert_equal(y, np.array([[1]*6,[2]*6,[2]*6]))
    groups, fits = zip(*itertools.product(draw(2),draw(2)),strict=True)
    groups, fits = np.array(groups), np.array(fits)
    rng=np.random.default_rng(461)
    for shared in (True,False):
        for _ in range(3):
            v = rng.integers(-4,5,size=(8,3,2),dtype=np.int64)
            if shared:v[:,:,1] = v[:,:,0]
            allowed = rng.random((8,3)) < .62
            allowed[:,0] = True
            proof = optimize(v,allowed,groups,fits)
            stats=[]
            for key in itertools.product(*[np.flatnonzero(a) for a in allowed]):
                stats.append(fixed(v[np.arange(8),key],groups,fits))
            for side,fn,sign in [('minimum',np.min,1),('maximum',np.max,-1)]:
                hit=proof[side]
                for name in ('mean','groups'):
                    np.testing.assert_allclose(hit[name],fn([s[name] for s in stats],axis=0))
                sharp=fn([s['crossed'] for s in stats],axis=0)
                assert (sign*(np.asarray(hit['crossed_bound'])-sharp)<=0).all()
                assert (sign*(sharp-hit['crossed'])<=0).all()
                if shared:np.testing.assert_allclose(hit['crossed_bound'],sharp)
                ix=[int(k) for k in hit['key']]
                assert allowed[np.arange(8),ix].all()
                check=fixed(v[np.arange(8),ix],groups,fits)
                assert all(hit[k]==check[k] for k in check)
    v=dict(groups=[-5,2],crossed=[-4,1],crossed_bound=[-6,0])
    assert verdict('full',v)==dict(groups='all',crossed='undetermined')
    assert verdict('matched',v)==dict(groups='counterexample',crossed='counterexample')
    v['crossed_bound']=[-5,0]
    assert verdict('full',v)['crossed']=='all'


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    run()
    print('All admissible keys and draws on six synthetic panels verified.')
