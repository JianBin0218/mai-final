"""Exact small-case tests of the natural efficiency baseline, exchange and decisions."""
import itertools
import numpy as np
from field_report import transfer,evaluate_pair,check,question,summarize,CODES
from suffix import fetch
from measures import pred


def exhaustive():
    for truth in itertools.combinations(range(4),2):
        bits=[int(i in truth) for i in range(4)]
        for count in range(5):
            for where in itertools.combinations(range(4),count):
                action=np.array([i in where for i in range(4)])[None,:,None].repeat(2,axis=-1)
                for change in itertools.product((False,True),repeat=4):
                    diff=np.array(change)[None,:,None].repeat(2,axis=-1)
                    z=transfer(action,diff,bits)
                    remaining=[sum(c and i not in s for i,c in enumerate(change))
                               for s in itertools.combinations(range(4),count)]
                    assert z['oracle'][0]==min(remaining)/4
                    assert z['random'][0]==np.mean(remaining)/4
                    assert z['saved'][0]==(4-count)/8
                    hits=[int(change[i] and i not in where) for i in range(4)]
                    triples=[(i,j) for w,i,j in itertools.permutations(range(4),3)
                              if bits[i] and not bits[j]]
                    assert z['exposed'][0]==sum(hits[i] or hits[j] for i,j in triples)/8


def answers(truth,correct,n=1):
    v=np.zeros((n,4,2,2))
    for i,t in enumerate(truth):
        for j in (0,1):v[:,i,j,j if t==correct else 1-j]=4
    return v


def identity():
    rng=np.random.default_rng(550)
    for n,m in ((1,'dasheng'),(6,'qwen')):
        keys=list('abcd')
        swaps=dict(zip(keys,'badc'))
        bits={k:[int(i in ((0,1) if k in 'ac' else (2,3))) for i in range(4)] for k in keys}
        feature={}
        baseline={}
        wave={}
        for k in keys:
            z=answers(bits[k],True,n)
            no=answers(bits[k],False,n)
            # Exchanged file deliberately has the reverse labels. Make 'other'
            # answers wrong on its mate's prompts, but correct on its own prompts.
            other=answers(bits[swaps[k]],False,n)
            if k in 'cd':other=answers(bits[swaps[k]],True,n)
            code=dict(answers=dict(own=z,other=other))
            feature[k]=dict(other=swaps[k],codes={name:code for name in CODES})
            wave[k]=dict(other=swaps[k],codes=dict(opus=code))
            old=np.broadcast_to(no[:,None],(6,4,4,2,2)).copy()
            for i in range(4):old[:,i,i]=z[:,i]
            baseline[k]=dict(scores=dict(matched=old,native=z[0],text=no[0]))
        outcome={k:question(m,k,dict(bits=bits[k]),swaps[k],baseline,feature,wave,3.125) for k in keys}
        for k,(est,eff) in outcome.items():
            assert np.all(est['matched']['match_pair']==1)
            assert np.all(est['matched']['redirect_pair']==0)
            assert np.all(est['selective']['redirect_pair']==1)
            assert np.all(est['swap_selective']['redirect_pair']==int(k in 'cd'))
            assert np.all(eff['saved']==.5) and np.all(eff['drift']==0.)
        limits=dict(saved=30.,drift=2.5,over_random=0.)
        cfg=dict(bootstrap=dict(n=500,groups=902,seeds=2238),limits=limits)
        out=summarize(keys,swaps,outcome,cfg)
        assert out['clusters']==2 and not out['decisions']['groups']['passed']
        assert out['summary']['swap_selective']['redirect_pair']['groups']==[0.,100.]
        for t in (3.125,1.375):
            half=rng.integers(-3,4,(n,4,2,2)).astype(float)
            full=rng.integers(-3,4,(n,4,2,2)).astype(float)
            half[:,0,0,:]=[0,t]
            choice,v=evaluate_pair(half,full,bits['a'],t)
            assert np.array_equal(choice[:,0,0],half[:,0,0])
            for i,j,q in itertools.product(range(n),range(4),range(2)):
                a,b=half[i,j,q]
                assert np.array_equal(choice[i,j,q],(full if abs(a-b)<t else half)[i,j,q])
            assert not fetch(t,t) and np.array_equal(v['drift'],(pred(choice)!=pred(full)).mean((1,2)))
        metrics=dict(saved=dict(groups=[30,50]),drift=dict(groups=[0,2.5]),over_random=dict(groups=[.001,1]))
        assert check(metrics,'groups',limits)['passed']
        metrics['over_random']['groups'][0]=0
        assert not check(metrics,'groups',limits)['passed']


if __name__=='__main__':
    exhaustive()
    identity()
    print('Exact random/oracle, eight triples, group pairing, thresholds and model layouts checked.')
