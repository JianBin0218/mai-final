"""Question-free reduction of a full four-bit record's active decoder positions."""
from math import log2
import numpy as np

SIZES={'qwen':256,'dasheng':51}
STRATEGIES=('uniform','uniform_time','optimal','optimal_time')
STRESS=('optimal_time_4','optimal_time_16')


def lengths(t):
    assert t>=32
    return sorted({2**p for p in range(2,int(log2(t))+1) if 2**p<t}|{3*t//4})


def candidates(t):
    return [f'{s}_{n}' for n in lengths(t) for s in STRATEGIES]+['full']


def selection(before,rows,t):
    # No access to gold answers or event names. CANDIDATES in retention.py
    # concerns byte divisors, so this routine uses the same bound directly.
    from retention import ceilings
    keys=candidates(t)
    assert before.shape[1]==6 and set(rows)==set(keys)
    results={k:ceilings(before,rows[k]) for k in keys}
    winner=next((k for k in keys if results[k]['worst']*20<=results[k]['total']),None)
    return winner,results


def plan(z,counts):
    """Return the least within-segment sum of squares partition for each count.

    Let p[j] be the sum of rows before j. The within-cell dispersion equals
    the sum of squared norms minus ||p[j]-p[i]||^2/(j-i). The first term sums
    to a constant over all complete partitions. Maximize the second instead.
    """
    x=np.asarray(z,dtype=np.float64)
    assert x.ndim==2 and np.isfinite(x).all() and counts and 0<min(counts)<=max(counts)<=len(x)
    t,d=x.shape
    p=np.zeros((t+1,d))
    np.cumsum(x,axis=0,out=p[1:])
    dot=p@p.T
    q=np.diag(dot)
    sum_sq=q[:,None]+q[None,:]-2*dot
    dt=np.arange(t+1)[None,:]-np.arange(t+1)[:,None]
    gain=np.full_like(dot,-np.inf)
    np.divide(np.maximum(sum_sq,0),dt,out=gain,where=dt>0)
    back=np.zeros((max(counts)+1,t+1),dtype=np.int32)
    prev=np.full(t+1,-np.inf)
    prev[0]=0.
    out={}
    for r in range(1,max(counts)+1):
        scores=prev[r-1:t,None]+gain[r-1:t,r:]
        picks=scores.argmax(0)
        prev[r:]=scores[picks,np.arange(t-r+1)]
        back[r,r:]=picks+r-1
        if r in counts:
            edges=[t]
            for j in range(r,0,-1):edges.append(int(back[j,edges[-1]]))
            assert edges[-1]==0 and np.all(np.diff(edges)<0)
            out[r]=edges[::-1]
    assert set(out)==set(counts)
    return out


def uniform(t,n):
    assert 0<n<=t
    return [j*t//n for j in range(n+1)]


def average(z,edges):
    x=np.asarray(z,dtype=np.float64)
    assert x.ndim==2 and edges[0]==0 and edges[-1]==len(x) and np.all(np.diff(edges)>0)
    return (np.add.reduceat(x,edges[:-1],axis=0)/np.diff(edges)[:,None]).astype(np.float32)


def geometry(pre,edges,tail):
    """For an additive causal mask, one row per query. A row shift keeps max zero."""
    widths=np.diff(edges)
    assert len(widths) and widths.min()>=1 and edges[0]==0
    middle=np.asarray(edges[:-1])+(widths-1)//2
    pos=np.concatenate([np.arange(pre),pre+middle,pre+edges[-1]+np.arange(tail)])
    n=len(pos)
    mask=np.zeros((n,n),np.float32)
    idx=pre+np.arange(len(widths))
    mask[:,idx]=np.log(widths)
    mask[idx,idx]=np.log(1+(widths-1)//2)
    mask[np.triu_indices(n,1)]=-np.inf
    mask-=mask.max(1,keepdims=True)
    return pos,mask
