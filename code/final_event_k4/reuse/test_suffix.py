"""Test reading exactly one or two halves, disagreement bounds and matched random costs."""
import io
import itertools
import os
import numpy as np
from suffix import serve,LENGTH
from suffix_report import request,stats,check


def check_streams():
    for n in LENGTH.values():
        for first,order,more in [([3.,1.],0,False),([0,0],1,True),([-1,1],1,False),([1,2],0,True)]:
            source=io.BytesIO(b'x'*(n//2)+b'y'*(n//2))
            calls=[]
            def score(raw):
                assert raw==source.getvalue()[:source.tell()]
                calls.append(len(raw))
                return [3.,1.] if len(raw)==n else first
            y=serve(source,score,n,2.,order)
            assert calls==([n//2,n] if more else [n//2])
            assert y['request_suffix']==more and len(calls)==y['evaluations']
            assert source.tell()==y['bytes_read']==calls[-1]
            assert y['result']['answer']==('yes' if (order==0 if more else order==int(first[0]<first[1])) else 'no')
            prefix=io.BytesIO(b'x'*(n//2))
            try:out=serve(prefix,lambda _:first,n,2.,order)
            except ValueError:assert more
            else:assert not more and out==y


def check_pairs():
    rng=np.random.default_rng(593)
    slots=np.array([[1,0,1,0],[1,0,0,1],[0,1,1,0],[0,1,0,1]],bool)
    for k in [0,1,4,14,16]:
        for h in [0,1,9,16]:
            f=rng.permutation(16)<k
            e=rng.permutation(16)<h
            def pack(a):return np.repeat(a.reshape(4,1,4,1),2,3)
            v=stats(pack(f),pack(e),slots)
            errors=[h-sum(e[j] for j in ids) for ids in itertools.combinations(range(16),k)]
            assert v['fetch'][0]==k/16 and v['half_drift'][0]==h/16
            assert np.isclose(v['random'][0],np.mean(errors)/16)
            assert v['oracle'][0]==min(errors)/16
            assert v['drift'][0]==sum(e&~f)/16
    # Change only the orientations. The bound is independent of the truth.
    for _ in range(30):
        y=rng.integers(2,size=(4,6,4,2)).astype(bool)
        alt=rng.integers(2,size=y.shape).astype(bool)
        take=rng.integers(2,size=y.shape).astype(bool)
        mixed=np.where(take,y,alt)
        bound=stats(take,y!=alt,slots)
        for u,v in itertools.product((True,False),repeat=2):
            truth=slots^[u,u,v,v]
            def paired(z):
                good=z==truth[:,None,:,None]
                return np.stack([good[i,:,q]&good[j,:,q] for i,j in itertools.combinations(range(4),2)
                    if sum(truth[i]!=truth[j])==2 for q in range(4) if truth[i,q]!=truth[j,q]]).mean((0,2))
            assert np.all(abs(paired(y)-paired(mixed))<=bound['exposed'])
    a=rng.normal(size=(4,6,4,2,2))
    t=request(a,1.2)
    for i in range(4):assert np.array_equal(request(a[i],1.2),t[i])
    assert np.array_equal(request(a[...,::-1],1.2),t)
    assert not request(np.array([[1.,0.],[0.,1.]]),1.).any()
    task={'tests':{'selective':{'groups':{'passed':True}}}}
    trial=dict(saved={'groups':[30,45]},drift={'groups':[1,2.5]},over_random={'groups':[.01,1]})
    assert check(task,trial,'groups')['passed']
    trial['over_random']['groups'][0]=0
    assert not check(task,trial,'groups')['passed']


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    check_streams()
    check_pairs()
    print('Checked binary streaming, missing tails, exact ties, oracle, random subsets and pair bounds.')
