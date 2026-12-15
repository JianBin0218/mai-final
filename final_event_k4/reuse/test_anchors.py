"""Test reference separation, option ties and no selection on the omitted examples."""
import numpy as np
from anchors import roster,CHOICES,cross,evaluate,BITS,ARMS


def test():
    info=roster()
    assert len(set(info['bank']))==49
    assert len(set(info['probes']))==19
    assert len({r['path'] for r in info['roster']})==80
    assert len(CHOICES)==50 and CHOICES[0]==('direct',0.,0.)
    z=np.broadcast_to((2*BITS.astype(float)-1.)[...,None],(50,12,4,4,2)).copy()
    result=cross(z)
    for arm in ARMS:
        assert result[arm]['paired']==result[arm]['single']==100.
        assert result[arm]['proposed']['reader']=='direct'
        assert result[arm]['proposed']['a']==result[arm]['proposed']['b']==0.
    y=np.zeros((1,1,4,4,2))
    h,s=evaluate(y,np.zeros((1,2)))
    assert h.item()==0 and s.item()==16
    rng=np.random.default_rng(5)
    z=rng.normal(size=z.shape)
    before=cross(z)
    z[:,4]=rng.normal(size=z[:,4].shape)*1000
    after=cross(z)
    for arm in ARMS:
        for k in ('reader','a','b','offset','fit_hits'):
            assert before[arm]['folds'][4][k]==after[arm]['folds'][4][k]
    print('Anchor bank, pairing, ties, tie breaks, fold isolation OK.')


if __name__=='__main__':test()
