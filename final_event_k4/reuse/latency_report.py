"""Summarize synchronized service timings and token counts, with no speed-based tuning."""
import os, sys
import numpy as np
from worker import A
from design import read,sha,save,locked,MODELS

def describe(v):
    v=np.asarray(v,dtype=float)
    assert v.ndim==1 and np.isfinite(v).all()
    return dict(mean=float(v.mean()),median=float(np.median(v)),p95=float(np.percentile(v,95)),
                minimum=float(v.min()),maximum=float(v.max()))


def report(m,tag):
    root=A/m
    info=read(root/'latency.json')
    assert info['lock']==tag and info['script']==sha(A/'latency.py') and info['streams']==sha(A/'streams.json')
    rows=info['measurements']
    assert len(rows)==len({r['wave'] for r in rows})==128
    policy=read(A/'lock.json')['choices'][m]['method']
    nbytes=8*read(root/'frame_pca.json')['width']
    groups={r['key'] for r in rows}
    assert len(groups)==32
    for r in rows:
        assert sorted(['ingest_'+k for k in r['ingest_order']]+['read_'+k for k in r['read_order']])==sorted(r['service_ms'])
        assert r['sizes']['q4']==r['sizes']['matched']==nbytes>=r['sizes']['opus']
        assert r['question']!=r['writer'] and r['layout'] in (0,1)
    t={k:np.array([r['service_ms'][k] for r in rows]) for k in rows[0]['service_ms']}
    assert all((v>0).all() for v in t.values())
    dimensions={k:describe([r['sizes'][k] for r in rows]) for k in rows[0]['sizes']}
    total={}
    delta={}
    for name in rows[0]['read_order']:
        base=name.split('_')[0]
        ingest=t.get('ingest_'+base,np.zeros(len(rows)))
        readout=t['read_'+name]
        total[name]={n:describe(ingest+n*readout) for n in (1,2,4,8)}
        if base=='opus':total[name+'_oracle_level']={n:describe(t['ingest_opus_oracle_level']+n*readout) for n in (1,2,4,8)}
    for method in ('direct','rebind'):
        delta[method]={a:describe(t['read_q4_'+method]-t['read_'+a]) for a in ('opus_'+method,'matched','raw_'+method)}
    result=dict(lock=tag,model=m,hardware=info['device'],selected=policy,writer_seed=info['seed'],n=len(rows),
                dimensions=dimensions,stage_ms={k:describe(v) for k,v in t.items()},
                q4_minus_ms=delta,projected_total_ms=total,source=sha(root/'latency.json'))
    save(root/'latency_summary.json',result)
    print(m,policy,'milliseconds', {k:round(v['median'],2) for k,v in result['stage_ms'].items()})

if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    tag=locked()
    for m in MODELS:report(m,tag)
