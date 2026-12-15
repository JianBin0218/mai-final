"""Bound the three fixed reuse endpoints given one aggregate old-score floor.

Standalone CPU calculation. Inputs are integer counts for two unordered
orientations per source slot and the group/fit bootstrap seeds. There is no
answer key, no per-item quality estimate and no logits or training machinery.
"""
import argparse
import json
from pathlib import Path
import numpy as np

UNIT=32
REPS=20000
FITS=6
METRICS=('new','old','single')
BASE='matched'


def canonical(table):
    """Forget which of the two orientations came first, jointly for every system."""
    arrays={k:np.asarray(x) for k,x in table.items()}
    first=arrays[BASE]
    assert first.ndim==4 and first.shape[1:]==(2,FITS,3)
    size=len(first)
    assert size%2==0 and 2<=size<=256
    for k,z in arrays.items():
        assert z.shape==first.shape and np.issubdtype(z.dtype,np.integer)
        assert z.min()>=0 and z.max()<=UNIT
        assert (z.sum(1)[...,0]<=UNIT).all() and (z.sum(1)[...,1]<=UNIT).all()
        if k!=BASE:assert np.array_equal(z[...,0],z[...,1])
        assert np.array_equal(z[...,2].sum(1),np.full((size,FITS),UNIT))
        assert np.all(2*z[...,2]==2*z[...,0]+UNIT-z[...,0].sum(1)[:,None])
    entries=np.concatenate([arrays[k].astype(np.uint8) for k in sorted(arrays)],axis=-1)
    order=np.array([v[0].tobytes()>v[1].tobytes() for v in entries])
    out={}
    for key,raw in arrays.items():
        a=raw.astype(np.uint8)
        a[order]=a[order,::-1]
        out[key]=a
    return out


def pack(table,config):
    assert set(config)=={'n','groups','seeds'} and config['n']==REPS
    values=canonical(table)
    return dict(unit=UNIT,bootstrap=config,slots=len(values[BASE]),
                counts={k:v.tobytes().hex() for k,v in values.items()})


def unpack(info):
    assert set(info)=={'unit','bootstrap','slots','counts'} and info['unit']==UNIT
    table={k:np.frombuffer(bytes.fromhex(raw),np.uint8).reshape(info['slots'],2,FITS,3)
           for k,raw in info['counts'].items()}
    assert pack(table,info['bootstrap'])==info
    return {k:v.astype(np.int64) for k,v in table.items()}


def lower(values,other,cost,budgets):
    """Rows are different resamples. Columns are the same binary source slots.

    Start from each slot's larger old score and allow a budget of lost old
    successes. An adversary switches to cheaper orientations to lower the new
    statistic. Rounding the fractional minimum up is safe for integer outcomes.
    """
    assert values.shape==other.shape and values.ndim==2
    assert all(v.dtype==np.int64 for v in (values,other,cost,budgets))
    assert cost.ndim==budgets.ndim==1 and len(cost)==values.shape[1]
    assert np.all((0<=cost)&(cost<=UNIT*FITS)) and budgets.min()>=0
    free=cost==0
    start=values.sum(1)-np.maximum(0,values[:,free]-other[:,free]).sum(1)
    if free.all():return np.repeat(start[:,None],len(budgets),axis=1)
    benefit=np.maximum(0,values[:,~free]-other[:,~free])
    c=cost[~free]
    # A different rational ratio differs by at least 1/(32*6)^2.
    # Scaling by a larger integer before floor division preserves every strict order.
    order=np.argsort(-((benefit*65536)//c),axis=1)
    price=c[order]
    gain=np.take_along_axis(benefit,order,axis=1)
    spent=np.cumsum(price,axis=1)
    saved=np.cumsum(gain,axis=1)
    rows,n=order.shape
    # Search every row in a single sorted vector by assigning disjoint ranges.
    offset=(int(c.sum())+1)*np.arange(rows,dtype=np.int64)[:,None]
    goal=np.minimum(budgets,c.sum())[None,:]
    ix=np.searchsorted((spent+offset).ravel(),goal+offset,side='left')
    assert ix.max()<rows*n
    # If a budget hits an exact break, no fraction of the last item is returned.
    # Otherwise give back the ceiling of the unusable fraction of its benefit.
    excess=spent.ravel()[ix]-goal
    benefit_lost=excess*gain.ravel()[ix]
    widths=price.ravel()[ix]
    return start[:,None]-saved.ravel()[ix]+(benefit_lost+widths-1)//widths


def weights(n,cfg):
    assert 1<=n<=128 and cfg['n']==REPS
    rows=np.random.default_rng(cfg['groups']).multinomial(n,np.full(n,1/n),REPS)
    fits=np.random.default_rng(cfg['seeds']).multinomial(FITS,np.full(FITS,1/FITS),REPS)
    return rows.repeat(2,axis=1),fits


def tails(x):
    assert x.shape[0]==REPS and x.dtype==np.int64
    t=np.partition(x,(499,500),axis=0)
    return t[499]+39*t[500]


def endpoints(base,criterion,samples,levels):
    """For each floor, bound the same 2.5th percentile on both sides."""
    rows,fits=samples
    k=len(base)
    assert base.shape==(k,2) and base.dtype==np.int64 and criterion.shape==(k,2,FITS)
    assert rows.shape==(REPS,k) and fits.shape==(REPS,FITS)
    total=UNIT*FITS*k
    old=base.argmax(axis=1)
    high=criterion[np.arange(k),old].T
    low=criterion[np.arange(k),1-old].T
    ceiling=base.max(axis=1).sum()
    cost=np.abs(base[:,1]-base[:,0])
    budgets=ceiling-(levels*total+99)//100
    if np.any(budgets<0):raise ValueError('No orientation can attain the stated score.')
    # Every allowable whole-slot loss is a multiple of this gcd.
    step=max(int(np.gcd.reduce(cost)),1)
    budgets-=budgets%step
    both=[]
    for s in range(0,REPS,500):
        hi=(fits[s:s+500]@high)*rows[s:s+500]
        lo=(fits[s:s+500]@low)*rows[s:s+500]
        both.append(np.stack([lower(hi,lo,cost,budgets),-lower(-hi,-lo,cost,budgets)],axis=1))
    z=np.concatenate(both)
    assert np.all(z[:,0]<=z[:,1])
    q=tails(z)
    assert np.all(np.diff(q[0])>=0) and np.all(np.diff(q[1])<=0)
    return q


def decision(points,den):
    y,z,w=points
    return (y>0) & (z*20>=-den) & (w*2>den)


def certify(table,method,config,disclosed=None,kind='groups',curve=False):
    if method==BASE or method not in table:raise ValueError('Unknown candidate.')
    if kind not in ('groups','crossed'):raise ValueError('Unknown resampling mode.')
    ref=table[BASE].astype(np.int64)
    candidate=table[method].astype(np.int64)
    base=ref[...,1].sum(2)
    n=len(base)//2
    total=len(base)*FITS*UNIT
    maximum=int(100*base.max(1).sum()//total)
    levels=np.arange(maximum+1,dtype=np.int64)
    if disclosed is not None and (type(disclosed)!=int or not 0<=disclosed<=maximum):
        raise ValueError('Supply a feasible integer lower bound in percent.')
    rows,reps=weights(n,config)
    samples=(rows,reps if kind=='crossed' else np.ones_like(reps))
    statistic=candidate.copy()
    statistic[...,:2]-=ref[...,:2]
    out=np.stack([endpoints(base,statistic[...,i],samples,levels) for i in range(3)])
    denom=40*total
    passall=decision(out[:,0],denom)
    failany=~decision(out[:,1],denom)
    assert not np.any(passall&failany)
    first=lambda v:int(np.flatnonzero(v)[0]) if v.any() else None
    cost=np.abs(base[:,1]-base[:,0])
    def bounds(i):
        lower,upper=np.moveaxis(out[:,:,i],1,0)
        def named(v):return {name:100*int(q)/denom for name,q in zip(METRICS,v)}
        status='pass' if passall[i] else ('fail' if failany[i] else 'unresolved')
        room=base.max(1).sum()-(total*i+99)//100
        # Each orientation is individually possible iff its cost is affordable.
        fixed=int((cost>room).sum())
        return dict(old_floor=i,lower=named(lower),upper=named(upper),status=status,forced_slots=fixed)
    minpass=first(passall)
    minfail=first(failany)
    result=dict(groups=n,resampling=kind,largest_possible_floor=maximum,
                sufficient_for_pass=minpass,sufficient_for_fail=minfail,without_score=bounds(0))
    if minpass is not None:result['at_sufficient_floor']=bounds(minpass)
    if minfail is not None:result['at_sufficient_floor']=bounds(minfail)
    if disclosed is not None:result['disclosed']=bounds(disclosed)
    if curve:result['curve']=[bounds(int(i)) for i in levels]
    return result


def evaluate(table,method,config,orientation,kind='groups'):
    """Check a hypothetical complete assignment directly, with no relaxation."""
    n=len(table[BASE])//2
    assert len(orientation)==2*n and all(x in (0,1) for x in orientation)
    pick=(np.arange(2*n),np.asarray(orientation,dtype=int))
    baseline=table[BASE][pick].astype(np.int64)
    candidate=table[method][pick].astype(np.int64)
    z=candidate.copy()
    z[...,:2]-=baseline[...,:2]
    rows,fits=weights(n,config)
    assert kind in ('groups','crossed')
    if kind=='groups':fits=np.ones_like(fits)
    scale=UNIT*FITS*2*n
    lower=tails(np.stack([((rows@z[...,i])*fits).sum(1) for i in range(3)],axis=1))
    successes=int(baseline[...,1].sum())
    return dict(key=''.join(str(int(x)) for x in orientation),original_units=successes,denominator=scale,
                old_percent=100*successes/scale,passed=bool(decision(lower,40*scale)),
                lower={key:100*int(x)/(40*scale) for key,x in zip(METRICS,lower)})


def witnesses(table,method,config,disclosed,kind='groups'):
    """Try to exhibit both decisions at exactly the same admissible old score.

    Find the least attainable score meeting the supplied floor. Among keys
    giving this score, take those with extreme point changes on old pairs.
    This is only a search for counterexamples. An unsuccessful search cannot
    establish uniqueness of the decision.
    """
    base=table[BASE][...,1].sum(2).astype(np.int64)
    new=table[method][...,1].sum(2).astype(np.int64)
    n=len(base)
    r=np.arange(n)
    high=base.argmax(1)
    capacity=int(base[r,high].sum()-(n*FITS*UNIT*disclosed+99)//100)
    if not 0<=capacity<=n*FITS*UNIT:raise ValueError('Infeasible old-score constraint.')
    cost=np.abs(base[:,1]-base[:,0])
    candidates=[]
    for direction in (1,-1):
        changes=direction*(new-base)
        extra=changes[r,1-high]-changes[r,high]
        # Values at unreachable costs remain far below any reachable benefit.
        sentinel=-10**9
        value=np.full(capacity+1,sentinel,np.int64)
        value[0]=0
        trace=[]
        for c,gain in zip(cost,extra):
            possible=np.full_like(value,sentinel)
            if c<=capacity:
                prior=value[:capacity+1-c]
                possible[c:]=np.where(prior==sentinel,sentinel,prior+gain)
            trace.append(possible>value)
            value=np.maximum(value,possible)
        room=int(np.flatnonzero(value!=sentinel)[-1])
        target=base[r,high].sum()-room
        x=high.copy()
        for j in reversed(range(n)):
            if trace[j][room]:
                x[j]=1-x[j]
                room-=cost[j]
        assert room==0 and base[r,x].sum()==target
        candidates.append(evaluate(table,method,config,x,kind))
    a,b=candidates
    assert a['original_units']==b['original_units'] and a['old_percent']>=disclosed
    if a['passed']!=b['passed']:return candidates
    return None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('packet',type=Path)
    parser.add_argument('method',choices=('frame','adaptive','half','selective'))
    parser.add_argument('--floor',type=int,help='known lower bound on original Matched pair rate, whole percent')
    parser.add_argument('--crossed',action='store_true')
    args=parser.parse_args()
    entry=json.loads(args.packet.read_bytes())
    d=certify(unpack(entry),args.method,entry['bootstrap'],args.floor,'crossed' if args.crossed else 'groups')
    if args.floor is not None and d['disclosed']['status']=='unresolved':
        d['opposite_examples']=witnesses(unpack(entry),args.method,entry['bootstrap'],args.floor,
                                         'crossed' if args.crossed else 'groups')
    print(json.dumps(d,indent=2,allow_nan=False))


if __name__=='__main__':main()
