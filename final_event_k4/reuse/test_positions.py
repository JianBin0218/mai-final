"""Unit tests for the exact partition and the gold-blind capacity choice."""
import itertools,unittest
import numpy as np
from positions import plan,average,uniform,geometry,candidates,lengths,selection
from retention import blind


def err(x,p):
    v=average(x,p)
    return ((x-np.repeat(v,np.diff(p),axis=0))**2).sum()


class Segments(unittest.TestCase):
    def test_optimality(self):
        r=np.random.default_rng(2)
        for t in range(4,10):
            for x in [r.normal(size=(t,5)),r.integers(-1,2,size=(t,5)),np.ones((t,5))]:
                opts=plan(x,list(range(1,t+1)))
                for n,edges in opts.items():
                    best=min(err(x,[0,*q,t]) for q in itertools.combinations(range(1,t),n-1))
                    self.assertAlmostEqual(err(x,edges),best,places=6)
                    self.assertLessEqual(err(x,edges),err(x,uniform(t,n))+1.e-6)
                    self.assertEqual(plan(x,[n])[n],edges)

    def test_causality(self):
        p,att=geometry(2,[0,4,5,8],2)
        self.assertEqual(p.tolist(),[0,1,3,6,8,10,11])
        self.assertTrue(np.all(np.triu(np.isneginf(att),1)==np.triu(np.ones((7,7),bool),1)))
        self.assertTrue(np.all(np.max(att,1)==0.))
        # A suffix row sees the full mass of every segment. A compressed
        # audio row sees the earlier segments and its own earlier half.
        np.testing.assert_allclose(np.exp(att[-1]-att[-1,0]),[1,1,4,1,3,1,1],rtol=2e-6)
        np.testing.assert_allclose(np.exp(att[4]-att[4,0]),[1,1,4,1,2,0,0],rtol=2e-6)

    def test_blind(self):
        for t in (51,256):
            self.assertEqual(lengths(t)[:4],[4,8,16,32])
            row=np.eye(2,dtype=bool)[...,None]
            b=np.broadcast_to(row,(12,6,2,2,2,2))
            x={k:~b for k in candidates(t)}
            self.assertIsNone(selection(b,x,t)[0])
            x['optimal_8']=b
            x['uniform_time_8']=b
            x['uniform_16']=b
            y=selection(b,x,t)
            self.assertEqual(y[0],'uniform_time_8')
            f=np.arange(12)%3==0
            self.assertEqual(y,selection(blind(b,f),{k:blind(v,f) for k,v in x.items()},t))
            x['optimal_time_4']=b[:,:1]
            self.assertEqual(selection(b,x,t)[0],'optimal_time_4')


if __name__=='__main__':unittest.main()
