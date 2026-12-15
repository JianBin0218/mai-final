import itertools,unittest
import numpy as np
from retention import blocks,blind,ceilings,two,select,choose,CANDIDATES
from worker import A
from measures import BITS,behavioral
from metrics import independent
from retention_report import measure


class Bounds(unittest.TestCase):
    def test_correct(self):
        y=blocks(np.broadcast_to(BITS[None,None,:,:,None],(3,6,4,4,2)))
        self.assertEqual(y.shape,(6,6,2,2,2,2))
        assert (two(y)==[48,0]).all()
        r=measure(y,{key:y for key in CANDIDATES})
        self.assertEqual(r['old'],100)
        self.assertEqual(set(r['choices'].values()),{'direct_8'})
        r=measure(y,{key:y*False for key in CANDIDATES})
        self.assertEqual(set(r['choices'].values()),{None})
        self.assertEqual(r['table']['rebind_1']['U'],100)
        r=measure(y,{key:~y if key.endswith('_8') else y for key in CANDIDATES})
        self.assertEqual(r['choices']['worst'],'direct_4')

    def test_equivalence(self):
        rng=np.random.default_rng(6)
        for _ in range(10):
            y=rng.integers(2,size=(7,6,4,4,2),dtype=bool)
            v=np.where(y[...,None],np.array([[1.,-1.],[-1.,1.]]),np.array([[-1.,1.],[1.,-1.]]))
            observed=np.stack([behavioral(independent(t))['match_pair'] for t in v])
            self.assertAlmostEqual(observed.mean(),two(blocks(y))[:,0].sum()/y.size*2.)

    def test_all_permutations(self):
        rng=np.random.default_rng(31)
        for _ in range(12):
            a=rng.integers(2,size=(6,6,2,2,2,2),dtype=bool)
            b=rng.integers(2,size=(6,1,2,2,2,2),dtype=bool)
            core=ceilings(a,b)
            maximum=-999
            for flips in itertools.product((False,True),repeat=len(a)):
                m=blind(a,np.array(flips))
                n=blind(b,np.array(flips))
                maximum=max(maximum,int(two(m)[:,0].sum()-two(n)[:,0].sum()*6))
                assert core==ceilings(m,n)
                assert core==ceilings(m[:,:,:,::-1,::-1],n[:,:,:,::-1,::-1])
            self.assertEqual(maximum,core['worst'])
            assert core['worst']<=core['d']

    def test_threshold(self):
        rows={k:dict(total=100,worst=6,changed=11) for k in CANDIDATES}
        assert choose(rows,'worst') is None and choose(rows,'changed') is None
        rows['rebind_8']['worst']=5
        rows['direct_4']['worst']=2
        rows['rebind_4']['changed']=10
        assert choose(rows,'worst')=='rebind_8'
        assert choose(rows,'changed')=='rebind_4'


if __name__=='__main__':unittest.main()
