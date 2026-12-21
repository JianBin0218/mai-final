"""Verify paired observations and calculate crossover times for the short files."""
import os,sys,random
import numpy as np
from worker import A,D
from design import MODELS,read,save,sha
from latency_report import describe
from factor_design import stamp,profile

METHODS=('frame','factor','opus')
HORIZONS=(1,2,4,8,16)


def verify(m):
    f=A/m/'small_time.json'
    x=read(f)
    policy=profile(m)
    size=read(A/m/'frame_pca.json')['width']
    assert x['model']==m and x['stamp']==stamp() and x['rule']==policy['rule']
    assert x['seed']==17 and x['rng']==2026121473 and x['warmup']==4
    assert all(sha(A/k)==v for k,v in x['code'].items())
    cases=[c for g in read(D/'mixtures.json')['FSD'][:32] for c in g['clips'][::2]]
    rng=random.Random(x['rng'])
    rng.shuffle(cases)
    rows=x['measurements']
    assert len(rows)==len(cases)==128 and len({r['wave'] for r in rows})==128
    for i,c in enumerate(cases[:4]+cases,-4):
        first=list(METHODS)
        rng.shuffle(first)
        second=list(first)
        rng.shuffle(second)
        if i<0:continue
        v=rows[i]
        assert v['wave']==c['wave'] and v['q']==c['stems'][(i%4)^2] and v['layout']==(i//4)%2
        assert v['order']==[first,second] and v['sizes']==dict.fromkeys(METHODS,size)
        assert all(len(v['packets'][k])==64 for k in METHODS)
        assert len(set(v['packets'].values()))==3
        assert all(len(a)==2 and np.isfinite(a).all() for a in v['logits'].values())
    def means(column):
        a=np.array([[v[column][k] for k in METHODS] for v in rows])
        assert np.isfinite(a).all() and np.min(a)>0
        return a
    cost=means('write_ms')
    readout=means('read_ms')
    def report(arr):
        return {k:describe(arr[:,j]) for j,k in enumerate(METHODS)}
    def compare(arr):
        return {k:dict(**describe(arr[:,j]-arr[:,2]),faster=int(np.sum(arr[:,j]<arr[:,2])))
                for j,k in enumerate(METHODS[:2])}
    times={str(h):dict(total=report(cost+h*readout),minus_opus=compare(cost+h*readout)) for h in HORIZONS}
    summary=dict(model=m,source=sha(f),stamp=x['stamp'],bytes=size,n=len(rows),read=policy['rule'],
        selected=policy['small'].split('_')[0],write_ms=report(cost),read_ms=report(readout),
        read_minus_opus_ms=compare(readout),write_minus_opus_ms=compare(cost),
        projected_ms=times,hardware=x['hardware'])
    save(A/m/'small_latency.json',summary)
    k=summary['selected']
    print(m,k,'write',round(summary['write_ms'][k]['median'],1),'read',round(summary['read_ms'][k]['median'],1),
          'minus Opus',*[round(times[str(h)]['minus_opus'][k]['median'],1) for h in HORIZONS])

if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    for name in MODELS:verify(name)
