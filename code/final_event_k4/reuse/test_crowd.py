"""Construct positive, negative and degenerate human-question outcomes."""
import unittest,itertools
import numpy as np
from crowd_report import scoring,stats,Clusters,subset


def logits(b):
    return (np.array(b,dtype=float)[...,None,None]*2-1)*np.array([[1,-1],[-1,1]])


def example(bits):
    z=logits(bits)
    m=np.tile(z[None,:,None],(6,1,4,1,1))
    wrong=-z
    return stats(dict(matched=m,full=z,text=np.zeros_like(z)),
            dict(cross=m,direct=z,swap_direct=wrong,swap_rebind=np.tile(wrong[None],(6,1,1,1))),
            dict(bits=bits))


class Check(unittest.TestCase):
    def test_pairs(self):
        for bits in itertools.product((0,1),repeat=4):
            r=example(bits)
            for a in ('rebind','direct','full','rewrite'):
                self.assertTrue(np.allclose(r[a]['match'],1))
                self.assertTrue(np.allclose(r[a]['redirect'],1))
                if sum(bits)==2:
                    self.assertTrue(np.allclose(r[a]['redirect_pair'],1))
                    self.assertTrue(np.allclose(r[a]['match_pair'],1))
            self.assertTrue(np.allclose(r['swap_direct']['match'],0))
            self.assertTrue(np.allclose(r['text']['redirect'],.5))
            if sum(bits)==2:
                for a in ('matched','q4_early'):
                    self.assertTrue(np.allclose(r[a]['match_pair'],1))
                    self.assertTrue(np.allclose(r[a]['redirect_pair'],0))
                    self.assertTrue(np.allclose(r[a]['redirect'],.5))
                    inv=np.tile(-logits(bits)[None,:,None],(6,1,4,1,1))
                    self.assertTrue(np.allclose(scoring(inv,bits)['redirect_pair'],0))
            else:
                self.assertNotIn('match_pair',r['rebind'])

    def test_resample(self):
        conf=dict(n=1000,groups=99,seeds=100)
        draw=Clusters(['a','b','b'],conf)
        self.assertTrue(np.allclose(draw.ci(np.ones((3,1)))['groups'],100.))
        d=draw.ci(np.array([[1.],[0.],[0.]]))
        self.assertAlmostEqual(d['mean'],100/3)
        self.assertEqual(d['groups'],[0.,100.])
        rows=[dict(bits=[0,1,0,1],key=str(i),author=str(i),earlier=False) for i in range(8)]
        data={r['key']:example(r['bits']) for r in rows}
        swap={str(j):str(j^1) for j in range(8)}
        for p in ('direct','rebind'):
            d=subset(rows,data,p,conf,swap)
            self.assertEqual(d['clusters'],4)
            self.assertTrue(d['tests'][p]['groups']['passed'])
            self.assertTrue(d['tests'][p]['crossed']['passed'])
            self.assertEqual(d['contrasts'][p+'-text']['redirect_pair']['mean'],100.)
if __name__=='__main__':unittest.main()
