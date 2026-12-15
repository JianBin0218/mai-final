"""Independent complete-answer and event-weighting checks on constructed grids."""
import unittest
import numpy as np
from robustness import BITS,per_group,aggregate,replay,target_scores
from metrics import independent


def logits(y):
    return np.where(y[...,None],np.array([[1.,-1.],[-1.,1.]]),np.array([[-1.,1.],[1.,-1.]]))


class Tests(unittest.TestCase):
    def test_known(self):
        teacher=logits(np.broadcast_to(BITS[None,:,:,None,None],(6,4,4,4,2)))
        sound=independent(logits(np.broadcast_to(BITS[None,:,:,None],(1,4,4,2))))
        row,all4=per_group(teacher,sound)
        assert all((row[k]==1).all() for k in ('old','candidate','delta_new','delta_new_strict','new_rescued'))
        assert all((row[k]==0).all() for k in ('old_new','delta_old','new_lost','old_rescued','old_lost'))
        assert (all4['baseline']==0).all() and (all4['current']==1).all()
        broken=sound.copy()
        broken[0,0,:,0,0]*=-1
        row,all4=per_group(teacher,broken)
        self.assertAlmostEqual(row['candidate'][0,0],.75)
        self.assertAlmostEqual(row['candidate_strict'][0,0],.5)
        self.assertAlmostEqual(all4['current'][0],.875)
        self.assertAlmostEqual(all4['current_strict'][0],.75)

    def test_independent(self):
        rng=np.random.default_rng(9)
        rnd=lambda n:rng.normal(size=n)
        for seeds in (1,6):
            samples=[]
            names=[]
            for i in range(20):
                b=rnd((6,4,4,4,2,2))
                v=independent(rnd((seeds,4,4,2,2)))
                samples.append(per_group(b,v))
                names.append(rng.choice(list('abcdefghi'),4,replace=False))
            out=aggregate(samples,names,replay().Draws(20,dict(groups=100,n=200,seeds=200)))
            self.assertEqual(sum(v['groups'] for v in out['by_event'].values()),80)
            self.assertAlmostEqual(out['macro']['candidate']-out['macro']['old_new'],out['macro']['delta_new'])
            for key in ('delta_new_direction','delta_old_direction'):
                assert sum(v for k,v in out[key].items() if k.startswith('groups_'))==20
                assert sum(v for k,v in out[key].items() if k.startswith('events_'))==9


if __name__=='__main__':unittest.main()
