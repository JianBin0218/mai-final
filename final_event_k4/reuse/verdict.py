"""Certify fixed group-bootstrap decisions with a partially disclosed answer key.

The request procedure accepts only count tables and replies it has asked for.
Numerators are integer with implied denominator 40 * 192 * n_slots.
"""
import argparse
import json
from pathlib import Path
import numpy as np

UNIT=192
TIE=60                      # divisible by 1 through 6
BOUNDARY={'new':0,'old':-1,'single':10,'text':0,'exchanged':0}  # twentieths
REPS=20000


def tails(counts):
    """2.5 percentile, NumPy linear definition. Return 40 times that quantile."""
    assert counts.ndim==2 and len(counts)==REPS
    a=np.partition(counts,(499,500),axis=0)
    v=a[499]+39*a[500]
    assert np.all(v==np.rint(v))
    return v.astype(np.int64)


class Verdict:
    def __init__(self,table,model='joint'):
        if not __debug__:raise RuntimeError('Run with assertions enabled.')
        keys=table['models']
        assert keys==['qwen','dasheng']
        which=[keys.index(model)] if model!='joint' else list(range(len(keys)))
        fields=table['fields']
        assert fields in (list(BOUNDARY),list(BOUNDARY)[:3])
        self.names=[keys[i]+'/'+k for i in which for k in fields]
        self.t=np.array([BOUNDARY[k] for _ in which for k in fields],dtype=np.int64)
        self.strict=np.array([k!='old' for _ in which for k in fields])
        scores=np.asarray(table['scores'])
        assert scores.dtype.kind=='i' and scores.ndim==4
        n,h,m,d=scores.shape
        assert 0<n<=200 and n%2==0 and h==(2 if len(fields)==3 else 6)
        assert (m,d)==(len(keys),len(fields)) and np.abs(scores).max()<=UNIT
        assert (scores[...,2]>=0).all()
        hints=np.array(table['teacher'])
        assert hints.shape==(n,h,m) and hints.dtype.kind=='i'
        assert 0<=hints.min() and hints.max()<=UNIT
        self.v=scores[:,:,which].reshape(n,h,-1)
        self.teacher=hints[:,:,which].sum(-1)
        self.n,self.h,self.d=self.v.shape
        self.mn,self.mx=self.v.min(1),self.v.max(1)
        self.denom=40*n*UNIT
        ids=np.array(table['cluster'])
        assert ids.shape==(n,) and ids.dtype.kind=='i'
        g=n//2
        assert np.array_equal(np.bincount(ids),np.full(g,2))
        self.pairs=ids.argsort(kind='stable').reshape(-1,2)
        rng=np.random.default_rng(table['group_seed'])
        self.w=rng.multinomial(g,np.full(g,1/g),REPS).astype(np.float64)
        self.before=self.endpoints(self.mn,self.mx)
        self.in_play=(self.before[0]*20<self.bar()) & (self.before[1]*20>=self.bar())
        width=((self.mx-self.mn)*self.in_play).sum(-1)
        self.widest=[int(i) for i in np.argsort(-width,kind='stable') if width[i]>0]

    def bar(self):
        # An endpoint must multiply by 20 to meet this integer threshold.
        return self.t*self.denom+self.strict.astype(np.int64)

    def lower(self,a):
        """Leading axis is the slot. Batch any remaining axes for speed."""
        assert a.shape[0]==self.n and a.dtype.kind=='i' and np.abs(a).max()<=UNIT*TIE
        grouped=a[self.pairs].sum(1).reshape(len(self.pairs),-1)
        # Exact integer arithmetic in binary64. Even 40*n*UNIT*TIE < 2**27.
        q=tails(self.w@grouped.astype(np.float64))
        return q.reshape(a.shape[1:])

    def endpoints(self,lo,hi):
        ends=self.lower(np.stack((lo,hi),axis=1))
        assert np.all(ends[0]<=ends[1])
        return ends

    def status(self,ends):
        if np.all(20*ends[0]>=self.bar()):return 'pass'
        if np.any(20*ends[1]<self.bar()):return 'fail'
        return 'unresolved'

    def limits(self,ends):
        return {label:[float(x) for x in v] for label,v in
                zip(self.names,(100*ends.T/self.denom),strict=True)}

    def guided(self):
        """Freeze an order from old-model hints, without looking at the key."""
        if self.status(self.before)!='unresolved':return []
        wins=self.teacher==self.teacher.max(1,keepdims=True)
        proxy=(wins[...,None]*self.v).sum(1)*(TIE//wins.sum(1))[:,None]
        guess=self.lower(proxy)
        miss=20*guess-self.t*self.denom*TIE-self.strict
        # A heuristic only. Approximate a change in quantile by a change in mean.
        if np.all(miss>=0):
            delta=proxy-TIE*self.mn
            need=np.maximum(0,self.bar()-20*self.before[0])*TIE
        else:
            j=int(np.argmin(miss))
            delta=TIE*self.mx-proxy
            need=np.zeros(self.d,dtype=np.int64)
            need[j]=(20*self.before[1,j]-self.bar()[j]+1)*TIE
        progress=20*40*delta
        seq=[]
        left=self.widest.copy()
        while left:
            gains=np.minimum(progress[left],need).sum(1)
            best=left.pop(int(np.argmax(gains)))  # ties by width then row
            seq.append(best)
            need=np.maximum(0,need-progress[best])
        return seq

    def given(self,replies):
        """Sharp endpoints for the individual criteria under the disclosed rows."""
        lo,hi=self.mn.copy(),self.mx.copy()
        seen=set()
        for i,j in replies:
            if (type(i)!=int or type(j)!=int or not 0<=i<self.n or
                not 0<=j<self.h or i in seen):
                raise ValueError('Invalid or repeated disclosure')
            seen.add(i)
            lo[i]=hi[i]=self.v[i,j]
        return self.endpoints(lo,hi),seen

    def request(self,replies,order='guided'):
        ends,seen=self.given(replies)
        status=self.status(ends)
        idx=None
        if status=='unresolved':
            sequence=self.guided() if order=='guided' else self.widest
            idx=next(i for i in sequence if i not in seen)
        return dict(decision=status,observed=len(seen),total=self.n,
                    next_slot=idx,limits=self.limits(ends),count_limits=ends.tolist(),
                    denominator=self.denom)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('table',type=Path)
    parser.add_argument('--model',choices=['joint','qwen','dasheng'],default='joint')
    parser.add_argument('--order',choices=['guided','widest'],default='guided')
    parser.add_argument('--replies',type=Path)
    args=parser.parse_args()
    record=json.loads(args.table.read_text())
    replies=[] if not args.replies else json.loads(args.replies.read_text())
    print(json.dumps(Verdict(record,args.model).request(replies,args.order),indent=2))
