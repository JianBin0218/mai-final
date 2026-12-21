"""Synthetic decisions. No recorded test responses are accessed."""
import itertools
import unittest
import numpy as np
from verdict_report import (hide,swaps,randomized,take,human_counts,ASSIGN,units,
                            MODELS,REPS,Verdict,UNIT,behavioral,BITS)
from crowd_report import scoring
from verdict import tails

CFG=dict(n=REPS,groups=2026121410)


def table(n=6,h=2,negative=False):
    r=np.random.default_rng(15)
    shape=(n,h,2,3 if h==2 else 5)
    scores=np.full(shape,UNIT//2)
    scores[...,2]=UNIT
    scores[:,1:,:,:]=-UNIT//4
    scores[:,1:,:,2]=0
    hint=r.integers(UNIT//2,size=(n,h,2))
    hint[:,0]=UNIT
    key=np.full(n,int(negative))
    return hide(scores,hint,np.arange(n)//2,key,112,CFG)


class Check(unittest.TestCase):
    def test_metric(self):
        rng=np.random.default_rng(0)
        for s in (1,6):
            for i in range(4):
                core=rng.integers(5,size=(s,4,4,4,2,2))
                probs=swaps(core)
                self.assertEqual(probs.shape,(2,2,3))
                # Switching the two option order predictions negates their semantics, even at ties.
                z=core[...,::-1,:]
                self.assertTrue(np.array_equal(swaps(z),probs[:,::-1]))
                for h in itertools.product((0,1),repeat=2):
                    # Independently reverse the files for each targeted variable.
                    ix=np.arange(4)^(2*h[0]+h[1])
                    m=behavioral(core[:,ix])
                    true=[m[f].mean() for f in ('redirect_pair','match_pair','redirect')]
                    np.testing.assert_allclose(probs[np.arange(2),h].mean(0)/UNIT,true,atol=1.e-13)
        good=np.broadcast_to(BITS[None,:,None,:,None,None]*2.-1,(6,4,4,4,2,2))*np.array([[1,-1],[-1,1]])
        self.assertTrue((swaps(good)[:,0]==UNIT).all())

    def test_balanced(self):
        rng=np.random.default_rng(188)
        z={k:rng.normal(size=(s,4,4,2,2)) for k,s in
                [('matched',6),('direct',1),('text',1),('swap_direct',1)]}
        coeff,teacher=human_counts(z,'direct')
        self.assertEqual(coeff.shape,(6,5))
        for i,h in enumerate(ASSIGN):
            report={k:scoring(x,h) for k,x in z.items()}
            self.assertEqual(teacher[i],units(report['matched']['match_pair'].mean()))
            for j,k in enumerate(('matched','matched','direct','text','swap_direct')):
                f='match_pair' if j==1 else ('redirect' if j==2 else 'redirect_pair')
                q=report['direct'][f]
                self.assertEqual(coeff[i,j],units(q.mean() if j==2 else (q-report[k][f]).mean()))

    def test_extrema(self):
        for h,n in [(2,6),(6,4)]:
            raw,key=table(n,h)
            rng=np.random.default_rng(3188)
            v=np.array(raw['scores'])
            v[:]=rng.integers(-190,191,size=v.shape)
            v[...,2]=np.abs(v[...,2])
            raw['scores']=v.tolist()
            gate=Verdict(raw)
            replies=[[0,int(key[0])],[1,int(key[1])]]
            ends,_=gate.given(replies)
            actual=[]
            for suffix in itertools.product(range(h),repeat=n-2):
                full=[*key[:2],*suffix]
                actual.append(gate.lower(gate.v[np.arange(n),full]))
            np.testing.assert_array_equal(ends,[np.min(actual,0),np.max(actual,0)])
            full=gate.v[np.arange(n),key]
            group=np.zeros((n//2,gate.d))
            np.add.at(group,raw['cluster'],full)
            expect=100*np.quantile(gate.w@group,.025,axis=0)/(n*UNIT)
            np.testing.assert_allclose(expect,100*gate.lower(full)/gate.denom,atol=1.e-12)
            self.assertEqual(gate.request(replies)['observed'],2)

    def test_sequential(self):
        for negative in (False,True):
            raw,key=table(10,h=6,negative=negative)
            g=Verdict(raw)
            self.assertEqual(g.status(g.before),'unresolved')
            asked=[]
            def oracle(i):
                self.assertNotIn(i,asked)
                asked.append(i)
                return key[i]
            r=take(g,'guided',oracle)
            self.assertEqual(len(asked),r['observed'])
            self.assertEqual(r['decision'],'fail' if negative else 'pass')
            self.assertEqual(g.request(r['history'][:-1])['decision'],'unresolved')
            rng=np.random.default_rng(13)
            values=randomized(g,key,rng,7)
            rng=np.random.default_rng(13)
            for j in range(len(values)):
                order=rng.permutation(g.widest)
                for t in range(len(order)+1):
                    p=g.request([[int(i),int(key[i])] for i in order[:t]],'widest')
                    if p['decision']!='unresolved':break
                self.assertEqual(t,values[j])
            with self.assertRaises(ValueError):g.request([[2,1],[2,1]])
            with self.assertRaises(ValueError):g.request([[10,1]])
            with self.assertRaises(ValueError):g.request([[1,6]])

    def test_equalities_and_disjoint_witnesses(self):
        raw,key=table()
        g=Verdict(raw,'qwen')
        bound=g.t*g.denom//20
        a=np.stack([bound+np.array([1,0,1])]*2)
        self.assertEqual(g.status(a),'pass')
        for j in range(3):
            v=a.copy()
            v[:,j]-=1
            self.assertEqual(g.status(v),'fail')
        # No completion passes both models, but neither marginal fails by itself.
        raw,key=table(2)
        v=np.array(raw['scores'])
        v[:,:,:,:]=[100,40,170]
        v[0,0,0,0]=-160
        v[0,1,1,0]=-160
        raw['scores']=v.tolist()
        both=Verdict(raw)
        self.assertEqual(both.request([])['decision'],'unresolved')
        for b in (0,1):self.assertEqual(both.request([[0,b]])['decision'],'fail')
        # This is why the marginal failure rule is only sufficient for joint failure.

    def test_ties_and_fixed(self):
        t,key=table(4)
        t['teacher']=np.zeros_like(t['teacher']).tolist()
        g=Verdict(t)
        self.assertEqual(sorted(g.guided()),sorted(g.widest))
        t['scores']=np.full_like(t['scores'],UNIT).tolist()
        g=Verdict(t)
        self.assertEqual(g.request([])['decision'],'pass')
        self.assertEqual(take(g,'guided',None)['observed'],0)
        self.assertFalse(randomized(g,key,None,8).any())
        r=np.random.default_rng(424)
        vals=r.integers(-50000,50000,(20000,19))
        np.testing.assert_allclose(tails(vals)/40,np.quantile(vals,.025,axis=0),rtol=0,atol=1.e-10)


if __name__=='__main__':unittest.main()
