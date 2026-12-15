"""Check the timing decomposition independently of the archived quartets."""
from itertools import permutations
import unittest
import numpy as np
from binding_effects import observations, numbers, estimates, matrix

Y = np.asarray([[1,0,1,0],[1,0,0,1],[0,1,1,0],[0,1,0,1]],bool)


def expected(p):
    # Use a fixed square and fixed prompts. The production code infers both.
    out = np.zeros((4,p.shape[1]),np.int64)
    for i,j,w0 in ((0,1,0),(2,3,0),(0,2,2),(1,3,2)):
        for w in (w0,w0+1):
            for layout in range(2):
                for fit in range(p.shape[1]):
                    answers = []
                    for k in (2-w0,3-w0):
                        a,b = p[[i,j],fit,w,k,layout]
                        g,h = p[[i,j],fit,k,k,layout] == Y[[i,j],k]
                        out[0,fit] += 2*int(a == Y[i,k] and b == Y[j,k])
                        out[1,fit] += 2*int(g and h)
                        out[3,fit] += int(g)+int(h)
                        answers.append((a,b))
                    # Largest count consistent with the two collision flags and
                    # with the value of any constant row.
                    u,v = zip(*answers)
                    if u[0] != u[1] and v[0] != v[1]:
                        possible = 2
                    elif len(set(u+v))==1:
                        possible = 0
                    else:
                        possible = 1
                    out[2,fit] += 2*possible
    return out


class Tests(unittest.TestCase):
    def test_extremes(self):
        shape = (4,3,4,4,2)
        ideal = np.broadcast_to(Y[:,None,None,:,None],shape)
        copy = np.broadcast_to(Y[:,None,:,None,None],shape)
        for p,expected_counts in ((ideal,[64,64,64,64]),(~ideal,[0,0,64,0]),
                (copy,[0,64,0,64]),(~copy,[0,0,0,0]),(np.ones(shape,bool),[0,0,0,32])):
            np.testing.assert_array_equal(observations(p,Y),np.tile(expected_counts,(3,1)).T)
        d = numbers(copy,~ideal,Y)
        assert (d['timing_raw']==64).all() and (d['net']==0).all()
        assert (d['coding_current']==-64).all() and (d['interaction']==-64).all()

    def test_reorder(self):
        rng = np.random.default_rng(27)
        p = rng.random((4,6,4,4,2))<0.5
        want = expected(p)
        for perm in permutations(range(4)):
            # Both clip IDs and query IDs are exchangeable.
            i = np.array(perm)
            np.testing.assert_array_equal(observations(p[i],Y[i]),want)
            np.testing.assert_array_equal(observations(p[:,:,i][:,:,:,i],Y[:,i]),want)

    def test_ties_and_paired_intervals(self):
        logits = np.zeros((4,3,4,4,2,2))
        tied = matrix([{'arm':q} for q in logits],'arm',3)
        self.assertTrue(tied[...,0].all() and not tied[...,1].any())
        rng = np.random.default_rng(1)
        draws = [{'net':rng.integers(-64,65,3)} for _ in range(9)]
        plan = {'groups':2,'seeds':4,'n':20000}
        report = estimates(draws,plan,3)['net']
        def boot(n,key):
            return np.random.default_rng(plan[key]).multinomial(n,np.ones(n)/n,plan['n'])
        x = np.array([d['net'] for d in draws])*100/(9*3*64)
        vals = boot(9,'groups')@x
        for key,v in [('groups',vals),('crossed',vals*boot(3,'seeds'))]:
            np.testing.assert_allclose(report[key],np.quantile(v.sum(1),[.025,.975]),atol=1e-10)


if __name__=='__main__':
    unittest.main()
