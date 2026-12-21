"""End-to-end positive and negative controls independent of model scores."""
import unittest
import numpy as np
from pairing import ARMS,SEEDS,ORIGINAL,check,schedule,read,D
from measures import BITS,pred,behavioral,intervention,cross
from domestic_results import measure as speech,LABEL
from recount import recount_group
from replay import interpret,summarize,TRIALS,DATA_SEED,RUN_SEED

def vote(is_yes):
    return [[1.,0.],[0.,1.]] if is_yes else [[0.,1.],[1.,0.]]

def fixture():
    examples=[]
    for a,b in ((0,2),(0,3),(1,2),(1,3)):
        bits=[i in [a,b] for i in range(4)]
        full=[[vote(y^(f==2)) for y in bits] for f in range(4)]
        item=dict(full=full,policy={},ref=[])
        sign=[1 if y else -1 for y in bits]
        for arm in ARMS:
            def state(w,change):
                if arm in ('blind','balanced'):
                    return [vote(y) for y in bits]
                return [vote(bits[w]^(arm=='oppose')^change) for _ in range(4)]
            coord=[0]*4 if arm in ('blind','balanced') else [v*(-1 if arm=='oppose' else 1) for v in sign]
            step=[-2*v for v in coord]
            item['policy'][arm]=[dict(seed=s,
                core=[state(w,False) for w in range(4)],
                bridge=[[state(w,c)[2:4] if w<2 else state(w,c)[:2] for c in (True,False)]
                               for w in range(4)],coordinate=coord,shift=step,control=step) for s in SEEDS]
        for s in ORIGINAL:
            def r(w,cond,f):
                return vote(bits[w]^(cond==1)^(f==2))
            step=[-2*v for v in sign]
            item['ref'].append(dict(seed=s,coord=[sign,sign,[-v for v in sign]],shift=step,control=step,
                core=[[[r(w,j,0)]*4 for j in range(3)] for w in range(4)],
                read=[[[[r(w,j,f)]*2 for f in [1,2,3]] for j in range(3)] for w in range(4)],
                write=[[[r(w,0,f)]*4 for w in range(4)] for f in [1,2]],
                ridge=[[[sign[t] for t in range(4) if t//2!=w//2] for _ in range(4)] for w in range(4)]))
        examples.append(item)
    return examples

def ref_check(measures,keys,expected=1.):
    for k in keys.split():
        np.testing.assert_array_equal(measures[k],np.full_like(measures[k],expected),err_msg=k)

class Tests(unittest.TestCase):
    def test_controls(self):
        m=interpret(fixture())
        for a in ('agree','matched','reference'):
            ref_check(m[a],'S F alignment match match_pair strict other_layout nontied gain_joint P adjusted coord_rank')
            ref_check(m[a],'redirect_pair both_correct R H sham_flip',0.)
            ref_check(m[a],'redirect rank',.5)
        ref_check(m['oppose'],'R gain_inverse')
        ref_check(m['oppose'],'S P adjusted alignment',-1.)
        ref_check(m['oppose'],'F gain_joint coord_rank',0.)
        for a in ('balanced','blind','full'):
            ref_check(m[a],'S alignment F R identical',0.)
            ref_check(m[a],'redirect redirect_pair both_correct match match_pair rank')
        ref_check(m['reference'],'present_read direct_read present_rank absent_truth write_sign_change')
        ref_check(m['reference'],'absent_read absent_written_S',-1.)
        ref_check(m['reference'],'absent_rank ridge_flip',0.)
        ref_check(m['reference'],'ridge_edit ridge_both_center native_minus_ridge_flips')
        ref_check(m['full'],'canonical direct present absent')
    def test_constant_and_tie(self):
        for z in ((0,0),(0,1),(1,0)):
            raw=np.broadcast_to(z,(1,4,4,4,2,2))
            res=behavioral(raw)
            ref_check(res,'same_letter')
            ref_check(res,'S F R both_correct match_pair redirect_pair nontied',0.)
        self.assertEqual(pred(np.array([[0,0],[0,0]])).tolist(),[True,False])
    def test_source_pairing(self):
        # For target 0, answer true iff source slot one has its first alternative.
        arr=np.array([[[vote(row[0])]*4 for _ in range(4)] for row in BITS])[None]
        r=behavioral(arr)
        ref_check(r,'redirect match',.5)
        ref_check(r,'redirect_pair match_pair',.25)
        ref_check(r,'both_correct S',0.)
    def test_remainder(self):
        core=np.array([c['policy']['matched'][0]['core'] for c in fixture()])[None]
        b=cross(core)
        ref_check(intervention(b,b,b),'P adjusted interaction',0.)
        ref_check(intervention(b,b,b),'H')
        ref_check(intervention(b,-b,-b),'P')
        ref_check(intervention(b,-b,-b),'H adjusted gain_joint',0.)
    def test_counter_examples(self):
        for reverse in (False,True):
            v=fixture()
            for c in v:
                for item in c['policy']['agree']:
                    for w,p in enumerate(item['core']):
                        if reverse:
                            for t in range(4):
                                p[t][1]=list(reversed(p[t][1]))
                        else:
                            t=2 if w<2 else 0
                            p[t]=[list(reversed(u)) for u in p[t]]
            m=interpret(v)['agree']
            ref_check(m,'strict other_layout S',0.)
    def test_audit(self):
        q=fixture()
        q[0]['ref'][0]['shift'][1]*=-1
        with self.assertRaises(AssertionError):
            interpret(q)
        train=read(D/'training.json')
        seq=schedule(17,train)
        check(seq,train)
        seq[4]['writer']['oppose']=seq[4]['writer']['agree']
        with self.assertRaises(AssertionError):
            check(seq,train)
    def test_speech(self):
        for mode in ('true','follow','reverse'):
            responses=np.array([[[vote(y if mode=='true' else b[w]^(mode=='reverse')) for y in b]
                              for w in [0,1]] for b in LABEL])
            result=speech(responses[None])
            if mode=='true':
                ref_check(result,'speech speech_pair match')
                ref_check(result,'T',0.)
            else:
                ref_check(result,'speech',.5)
                ref_check(result,'speech_pair',0.)
                ref_check(result,'T',1. if mode=='follow' else -1.)

    def test_separate_implementation(self):
        rng=np.random.default_rng(1723)
        f=fixture()
        for i,c in enumerate(f):
            c['path']=f'FSD-00-{i//2}{2+i%2}-seq.wav'
            for rows in [c['policy'][a] for a in ARMS if a!='blind']+[c['ref']]:
                for record in rows:
                    record['core']=rng.integers(-2,3,size=np.shape(record['core'])).tolist()
        values=interpret(f)
        for arm in (*ARMS,'reference'):
            for j in range(len(values[arm]['S'])):
                v=recount_group(f,arm,j)
                for k,a in v.items(): self.assertAlmostEqual(a,values[arm][k][j],msg=(arm,k))

    def test_bootstrap(self):
        a=np.arange(16*6).reshape(16,6)/13
        summary=summarize({'a':a,'b':-a})
        g=np.random.default_rng(DATA_SEED).multinomial(16,[1/16]*16,TRIALS)
        runs=np.random.default_rng(RUN_SEED).multinomial(6,[1/6]*6,TRIALS)
        samples=(g@a*runs).sum(1)/(16*6)
        fixed=(g@a).sum(1)/(16*6)
        q=lambda x:np.quantile(x,[.025,.975])
        np.testing.assert_allclose(summary['a'],[a.mean(),*q(fixed),*q(samples)],atol=1e-9)
        np.testing.assert_allclose(summary['b'],[-a.mean(),*q(-fixed),*q(-samples)],atol=1e-9)

if __name__=='__main__':
    unittest.main()
