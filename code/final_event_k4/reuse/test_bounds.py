"""Test inequalities and check global consistency with the primary scorers."""
import unittest
import numpy as np
from bounds import exhaustive,count,application,bound
from metrics import independent


class Tests(unittest.TestCase):
    def test_exhaustive(self):
        self.assertEqual(exhaustive()['total'],512)
        # The row bound is sharp if all we know is whether each two-answer row
        # is constant and (if constant) its value.
        rows=(((np.arange(16)[:,None]>>np.arange(4))&1)>0).reshape(-1,2,2)
        truth=np.eye(2,dtype=bool)
        collapsed=rows[:,:,0]==rows[:,:,1]
        tag=np.where(collapsed,rows[:,:,0].astype(int),-1)
        p=(rows==truth).all(1).mean(1)
        for i in range(len(rows)):
            eq=(tag==tag[i]).all(1)
            upper=1-collapsed[i].mean()+.5*(collapsed[i].all() and tag[i,0]!=tag[i,1])
            self.assertEqual(p[eq].max(),upper)

    def test_loss(self):
        patterns=np.array([[False,False],[False,True],[True,False],[True,True]])
        for u in patterns:
            for v in patterns:
                for correct in patterns[1:3]:
                    bound=int((u!=v).any() and u[0]!=u[1])
                    loss=int(np.array_equal(correct,u))-int(np.array_equal(correct,v))
                    self.assertLessEqual(loss,bound)

    def test_global(self):
        r=np.random.default_rng(812)
        for _ in range(100):
            v=r.integers(-4,5,size=(6,4,4,4,2,2))
            w=r.integers(-4,5,size=(1,4,4,2,2))
            early=count(v)
            self.assertTrue((early['redirect_pair']<=1-np.abs(early['S'])).all())
            stats=application(v,independent(w))
            self.assertTrue((stats['lower_row_without_new_labels']<=stats['gain']).all())
            stats=application(v,independent(v[:,:,np.arange(4),np.arange(4)]))
            self.assertFalse(stats['loss_cap'].any())
if __name__=='__main__':unittest.main()
