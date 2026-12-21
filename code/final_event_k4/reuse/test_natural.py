"""Check definitions on synthetic assignments, decisions, ties, and two-way swaps."""
import numpy as np
from itertools import combinations
from nat_report import pair_hits,verdict,scoring,invariant,recovery,Clusters


def main():
    rng=np.random.default_rng(577)
    for y in combinations(range(4),2):
        truth=np.array([j in y for j in range(4)])
        logits=rng.integers(-2,3,(6,4,4,2,2))
        out=pair_hits(logits,truth)
        for j,v in enumerate(logits):
            for i in range(4):
                for o in (0,1):
                    yes=lambda t:(v[t,t,o,1]>v[t,t,o,0])==o
                    a=sum(yes(q) for q in range(4) if truth[q] and q!=i)
                    b=sum(not yes(q) for q in range(4) if not truth[q] and q!=i)
                    assert a*b==int(out[j,4*i+o:4*i+4:2].sum())
        current=invariant(logits[:,np.arange(4),np.arange(4)])
        assert np.array_equal(out,pair_hits(current,truth))
        z=scoring(current,truth)
        assert np.array_equal(z['match_pair'],z['redirect_pair'])
    draw=Clusters(['a','a','b','b'],dict(groups=35,seeds=3883,n=500))
    b=np.ones((4,6,16),bool)
    f=np.ones((4,1,16),bool)
    h=f.copy()
    f[:2]=False
    h[2:]=False
    ans=recovery(b,f,h,draw)
    assert ans['counts']==dict(trials=384,opportunities=192,restored=192,displaced=192)
    assert ans['effects']['old']['mean']==0 and ans['effects']['full']['groups']==[-100.,100.]
    assert ans['effects']['other']['groups']==[0.,0.]
    val=lambda x:dict(groups=[x,x])
    test={'x':dict(redirect=val(50.0001))}
    d={'x-'+k:dict(redirect_pair=val(.01),match_pair=val(-5.)) for k in ('matched','text','swap_x')}
    assert verdict(test,d,'x','groups')['passed']
    d['x-matched']['match_pair']=val(-5.0000001)
    assert not verdict(test,d,'x','groups')['passed']
    d['x-matched']['match_pair']=val(-5.)
    d['x-swap_x']['redirect_pair']=val(0.)
    assert not verdict(test,d,'x','groups')['passed']
    print('Natural comparison checked for all six balanced orientations, paired draws, broadcasters and boundary decisions.')


if __name__=='__main__':main()
