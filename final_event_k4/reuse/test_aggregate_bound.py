"""Check unordered packets, the fractional bound and the actual percentile rule."""
from fractions import Fraction
from itertools import product
from math import ceil
from one_bit import combine
import os
import numpy as np
from aggregate_bound import (canonical,pack,unpack,weights,certify,lower,endpoints,
                            decision,tails,FITS,UNIT,REPS,BASE,witnesses,evaluate)
from aggregate_report import counts
from metrics import independent
from measures import pred
from verdict_report import swaps


def brute(h,l,c,b):
    """Use exact rationals for all corners and all one-fraction edges."""
    best=sum(h)
    for x in product((0,1),repeat=len(h)):
        spent=sum(i*d for i,d in zip(x,c))
        if spent>b:continue
        score=sum(v if not t else w for v,w,t in zip(h,l,x))
        best=min(score,best)
        for j,bit in enumerate(x):
            if not bit and c[j]>b-spent:
                best=min(best,score+Fraction((l[j]-h[j])*(b-spent),c[j]))
    return ceil(best)


def check_knapsack():
    rng=np.random.default_rng(110317)
    for j in range(55):
        n=1+j%7
        cost=rng.integers(0,193,size=n,dtype=np.int64)
        cost[j%n]=0
        hi=rng.integers(-24576,24577,size=(3,n),dtype=np.int64)
        lo=rng.integers(-24576,24577,size=(3,n),dtype=np.int64)
        levels=np.sort(np.r_[0,rng.integers(0,1+cost.sum(),size=5),cost.sum(),cost.sum()+3]).astype(np.int64)
        estimate=lower(hi,lo,cost,levels)
        for t,x in enumerate(estimate):
            for amt,y in zip(levels,x):
                assert y==brute(hi[t].tolist(),lo[t].tolist(),cost.tolist(),int(amt))
    # Two different rational slopes separated by 1/(190*191).
    high=np.array([[192,191]],np.int64)
    p=lower(high,np.zeros_like(high),np.array([191,190],np.int64),np.array([190],np.int64))
    assert p[0,0]==192


def check_visibility():
    rng=np.random.default_rng(39)
    table={BASE:[],'adaptive':[]}
    for n in (6,1,6):
        baseline=rng.integers(-1,2,(6,4,4,4,2,2))
        current=independent(rng.integers(-1,2,(n,4,4,2,2)))
        for key,value in zip(table,(baseline,current)):
            z=counts(pred(value))
            assert np.array_equal(z.sum(2),swaps(value))
            table[key].append(z)
    table={name:np.concatenate(v) for name,v in table.items()}
    cfg=dict(n=REPS,groups=601,seeds=608)
    packet=pack(table,cfg)
    for flip in product((0,1),repeat=6):
        ix=np.asarray(flip,bool)
        new={k:a.copy() for k,a in table.items()}
        for z in new.values():z[ix]=z[ix,::-1]
        assert pack(new,cfg)==packet
    blind=unpack(packet)
    assert all(np.array_equal(v,canonical(table)[k]) for k,v in blind.items())
    return blind,cfg


def check_envelope(table,cfg):
    # Exhaust every key of these three groups. At every feasible integer floor
    # the bound must enclose the original lower endpoint for every admissible key.
    base=table[BASE][...,1].sum(2)
    n=len(base)
    ref=table[BASE]
    z=table['adaptive'].copy()
    z[...,:2]-=ref[...,:2]
    total=n*UNIT*FITS
    levels=np.arange(1+100*base.max(1).sum()//total,dtype=np.int64)
    for mode in ('groups','crossed'):
        rows,cols=weights(n//2,cfg)
        if mode=='groups':cols=np.ones_like(cols)
        env=np.stack([endpoints(base,z[...,i],(rows,cols),levels) for i in range(3)])
        possible=[[] for _ in levels]
        for key in product((0,1),repeat=n):
            use=(np.arange(n),list(key))
            percent=100*base[use].sum()//total
            for j in range(percent+1):possible[j].append(key)
            exact=np.stack([tails(((rows@z[use][:,:,i])*cols).sum(1)) for i in range(3)])
            assert np.all(env[:,0,percent]<=exact) and np.all(exact<=env[:,1,percent])
            if decision(env[:,0,percent],40*total):assert decision(exact,40*total)
            if not decision(env[:,1,percent],40*total):assert not decision(exact,40*total)
        report=certify(table,'adaptive',cfg,int(levels[-1]),mode,curve=True)
        for j,keys in enumerate(possible):
            fixed=int((np.ptp(np.asarray(keys),axis=0)==0).sum())
            assert report['curve'][j]['forced_slots']==fixed
        pair=witnesses(table,'adaptive',cfg,int(levels[-1]),mode)
        if pair:
            assert pair[0]['passed']!=pair[1]['passed']
            for item in pair:
                assert evaluate(table,'adaptive',cfg,list(map(int,item['key'])),mode)==item
        assert report['largest_possible_floor']==levels[-1]
        try:certify(table,'adaptive',cfg,int(levels[-1]+1),mode)
        except ValueError:pass
        else:raise AssertionError('Infeasible aggregate accepted')


def check_pooling():
    # Exhaust every four-cell vector of rates with small, unequal denominators.
    rng=np.random.default_rng(31336)
    for _ in range(12):
        cells={}
        for j,n in enumerate((11,7,13,6)):
            h=int(rng.integers(2,n+1))
            target=int(rng.integers(1,1+100*h//n))
            cells[j]=n,h,target
        v=combine(cells)
        for scores in product(*(range(h+1) for _,h,_ in cells.values())):
            if sum(scores)*1000>=v['sufficient_tenths']*v['denominator']:
                for j,(n,_,target) in cells.items():
                    assert scores[j]*100>=n*target
                    assert scores[j]*100/n+1e-10>=v['cells'][j]['implied']


def sharp_cases():
    assert decision(np.array([1,-5,51]),100)
    for x in ([0,-5,51],[1,-6,51],[1,-5,50]):assert not decision(np.array(x),100)
    assert tails(np.arange(20000,dtype=np.int64))==499+39*500
    perfect=np.zeros((4,2,FITS,3),np.int64)
    perfect[:,0]=UNIT
    old=perfect.copy()
    old[...,0]=0
    old[...,2]=UNIT//2
    assert old.shape[0]==4
    cfg=dict(n=REPS,groups=100,seeds=101)
    result=certify(unpack(pack({BASE:old,'adaptive':perfect},cfg)),'adaptive',cfg,100)
    assert result['disclosed']['status']=='pass' and result['without_score']['status']=='unresolved'
    assert result['disclosed']['lower']==dict(new=100.,old=0.,single=100.)
    wrong=perfect[:,::-1].copy()
    negative=certify(unpack(pack({BASE:old,'adaptive':wrong},cfg)),'adaptive',cfg,100)
    assert negative['disclosed']['status']=='fail'
    # At an old-score tie, both orientations have equal cost. The new
    # predictions can agree perfectly with either all the labels or none.
    tied=old.copy()
    tied[...,1]=0
    table=unpack(pack({BASE:tied,'adaptive':perfect},cfg))
    pair=witnesses(table,'adaptive',cfg,0)
    assert pair[0]['passed'] and not pair[1]['passed'] and pair[0]['old_percent']==pair[1]['old_percent']==0.
    for item in pair:assert evaluate(table,'adaptive',cfg,list(map(int,item['key'])))==item


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    check_knapsack()
    table,cfg=check_visibility()
    check_envelope(table,cfg)
    sharp_cases()
    check_pooling()
    print('Fractional corners, all 64 hidden keys, group and crossed endpoints, boundaries verified.')
