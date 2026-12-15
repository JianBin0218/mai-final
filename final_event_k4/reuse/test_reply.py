"""Verify the units and writer correspondence before testing on the new human answers."""
from itertools import combinations
import os
import numpy as np
from reply_report import mixed,score_all,compare,ARMS,BASIC,draw_for
from reply_data import cohorts,references
from open_report import normalized
from crowd_report import scoring


def check_joint():
    rng=np.random.default_rng(2026121512)
    total=0
    for positive in combinations(range(4),2):
        truth=[int(i in positive) for i in range(4)]
        for variant in ('matched','writer','direct'):
            fits=1 if variant=='direct' else 6
            for _ in range(12):
                x=rng.integers(-2,3,size=(fits,4,4,2,2))
                s=rng.integers(0,2,size=(6,4,2) if variant=='matched' else (1,1,2))
                z=mixed(x,truth,s)
                assert np.allclose(z['binary'],scoring(x,truth)['redirect_pair'])
                for seed in range(fits):
                    counts=[]
                    for prior in range(4):
                        for y in positive:
                            for n in range(4):
                                if truth[n] or prior in (y,n):continue
                                for layout in (0,1):
                                    both=all(x[seed,prior,k,layout].argmax()==(layout if truth[k] else 1-layout)
                                             for k in (y,n))
                                    for w in range(2):
                                        hit=s[seed,prior,w] if variant=='matched' else s[0,0,w]
                                        counts.append(bool(both and hit))
                    assert len(counts)==32 and sum(counts)/32==z['joint'][seed]
                    total+=len(counts)
    return total


def check_strings():
    def answer(text):return dict(ids=[2203,7],text=text,ended=True)
    flags={}
    for name in ARMS:
        if name=='matched':v=[answer(t) for _ in range(6) for j in range(4) for t in ('3' if j==0 else 'four','Car')]
        else:v=[answer('THREE!'),answer('cars')]
        flags[name]=v
    d=score_all(flags,[['Three','3','two'],['Car','car','train']])
    assert d['matched']['any'].shape==(6,4,2)
    assert np.all(d['matched']['any'].mean(1)==[.25,1])
    assert np.all(d['adaptive']['any']==[1,0])
    assert d['adaptive']['votes'][0,0,0]==2/3
    v={'adaptive-'+name:{'any':{'groups':[1,2]}} for name in (*BASIC,'swap_adaptive')}
    v['adaptive-full']['any']['groups'][0]=-5.
    assert compare('adaptive',v,'groups')['passed']
    v['adaptive-full']['any']['groups'][0]=-5.0001
    assert not compare('adaptive',v,'groups')['passed']
    v['adaptive-full']['any']['groups'][0]=0.
    v['adaptive-text']['any']['groups'][0]=0.
    assert not compare('adaptive',v,'groups')['passed']


def check_inputs():
    clips,swap=cohorts()
    ref=references()
    assert len(clips)==len(ref)==362
    assert all(normalized(t) for q in ref.values() for a in q for t in a)
    for parts,count in [('c',198),('f',80),('w',84),('fw',164)]:
        ids=sorted(k for k in clips if k[0] in parts)
        assert len(ids)==count
        ci=draw_for(ids,swap,dict(n=200,groups=78,seeds=19))
        ones=np.ones((count,1))
        for i,k in enumerate(ids):ones[i]=int(k<swap[k])
        for x in (ones,np.repeat(ones,6,axis=1)):
            stats=ci(x)
            assert all(np.allclose(stats[z],50) for z in ('mean','groups','crossed'))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    check_inputs()
    check_strings()
    print('Exact ties, generated answers, common writer and',check_joint(),'joint trials agree.')
