"""Replay one recording and four binary requests with a client-side byte cache."""
import math
import os
import numpy as np

FACT=np.array([math.factorial(i) for i in range(5)])


def session(half,full,trigger):
    """Correctness and fetch arrays end in query. Each cell averages 24 orders."""
    assert half.shape==full.shape==trigger.shape and half.shape[-1]==4
    assert all(x.dtype==bool for x in (half,full,trigger))
    h=trigger.sum(-1)
    u=(~trigger&half&~full).sum(-1)
    v=(~trigger&full&~half).sum(-1)
    b=u+v
    assert np.all(h+b<=4)
    possible=(~trigger|full).all(-1)&(half|full).all(-1)
    ways=FACT[u]*h*FACT[np.maximum(0,v+h-1)]/FACT[u+v+h]
    answer=np.where(h==0,half.all(-1),possible*ways)
    drift=b/(4*(h+1))
    affected=b/np.maximum(1,b+h)
    delta=answer-full.all(-1)
    assert np.all(abs(delta)<=affected+1.e-12)
    assert np.all(drift<=b/4)
    varying=(h>0)&(b>0)
    verdict=(answer>0)&(answer<1)
    fixed=np.where(trigger,full,half).all(-1)
    assert not (verdict&~varying).any()
    return dict(order=varying*1.,order_success=verdict*1.,fixed=fixed*1.,
                fixed_vs_cached=fixed-answer,extra=np.maximum(0,h-1)/4,
                fetch=h/4,cold_saved=(4-h)/8,cold_drift=b/4,
                saved=(h==0)*.5,repeat=(h>0)*1.,drift=drift,affected=affected,
                half=half.all(-1)*1.,full=full.all(-1)*1.,cached=answer,vs_full=delta)


def observe(half,full,prior,bits,threshold):
    """Keep fits paired, averaging only over layouts and initial query."""
    from measures import pred
    from suffix_report import request
    assert half.shape==full.shape and half.shape[1:]==(4,2,2) and len(half) in (1,6)
    assert prior.shape==(6,4,4,2,2)
    assert all(np.isfinite(v).all() for v in (half,full,prior))
    y=np.asarray(bits,dtype=bool)
    assert y.shape==(4,) and y.sum()==2
    trigger=request(half,threshold).transpose(0,2,1)
    correct=lambda logits:pred(logits).swapaxes(-1,-2)==y
    stats=session(correct(half),correct(full),trigger)
    out={name:x.mean(-1) for name,x in stats.items()}
    out['matched']=correct(prior).all(-1).mean((1,2))
    out['vs_matched']=out['cached']-out['matched']
    return out


def mean(rows):
    return {k:np.stack([r[k] for r in rows]).mean(0) for k in rows[0]}


def estimates(rows,ci,ref):
    out={k:ci(np.stack([r[k] for r in rows])) for k in rows[0]}
    for cold,old in (('fetch','fetch'),('cold_saved','saved'),('cold_drift','drift')):
        for key in ('mean','groups','crossed','per_seed'):
            assert np.allclose(out[cold][key],ref['transfer'][old][key],atol=1e-9,rtol=0)
    assert abs(4*(out['fetch']['mean']-out['extra']['mean'])-out['repeat']['mean'])<1e-9
    assert abs(2*out['saved']['mean']+out['repeat']['mean']-100)<1e-9
    return out


def controlled_rows(m):
    import suffix_report as sr
    from design import read,sha
    root=sr.A/m
    cutoff=sr.verify(False)['models'][m]['threshold']
    stages=['short_prefix','reserve_read','reserve_write']
    indices=[read(root/p/'complete.json') for p in stages]
    data={'repeat':[],'novel':[]}
    for key,clips in sr.groups():
        waves=[v['wave'] for v in clips]
        def take(stage,idx,which):
            rows=sr.logits(root/stage,idx,key)
            assert [r['wave'] for r in rows]==waves
            return [np.asarray(r['answers'][which]) for r in rows]
        scores=[take(*args) for args in zip(stages,indices,('planes','adaptive','matched'),strict=True)]
        group=[observe(*z,c['bits'],cutoff) for z,c in zip(zip(*scores,strict=True),clips,strict=True)]
        data[clips[0]['tag']].append(mean(group))
    assert [len(rows) for rows in data.values()]==[128,64]
    return data,{s:sha(root/s/'complete.json') for s in stages}


def controlled(m):
    import suffix_report as sr
    from design import read,sha
    root=sr.A/m
    ref=read(root/'suffix_results.json')
    docs=read(root/'prefix_results.json')
    assert ref['model']==m and ref['plan']==sha(sr.PLAN)
    assert ref['source']==sha(root/'prefix_results.json') and docs['source']==sha(root/'followup_results.json')
    data,pins=controlled_rows(m)
    for stage in pins:assert pins[stage]==docs['logs'][stage.split('_')[-1]]
    pins['summary']=sha(root/'suffix_results.json')
    return pins,{key:estimates(rows,sr.mainstudy.Draws(len(rows),sr.DRAWS).estimate,ref['conditions'][key])
                 for key,rows in data.items()}


def human(m):
    import field_report as field
    from design import read,sha
    ref=field.A/m/'field_results.json'
    doc=read(ref)
    lock=field.tag()
    assert doc['model']==m and doc['plan']==lock
    cfg=read(field.PLAN)
    clips,swap=field.rows()
    keys=sorted(clips)
    write,readings=[field.access(m,s,lock,clips) for s in ('write','read')]
    for s in ('write','read'):
        assert sha(field.location(m,s)/'complete.json')==doc['inputs'][s]
    data=[]
    for k in keys:
        def feature(name):return np.asarray(readings[k]['codes'][name]['answers']['own'])
        prior=np.asarray(write[k]['scores']['matched'])
        data.append(observe(feature('half'),feature('adaptive'),prior,clips[k]['bits'],cfg['threshold'][m]))
    assert len(data)==80 and doc['clusters']==40
    ci=field.Clusters([min(k,swap[k]) for k in keys],cfg['bootstrap']).ci
    return sha(ref),estimates(data,ci,doc)


if __name__=='__main__':
    from worker import A
    from design import MODELS,save,sha
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    for m in MODELS:
        inputs,out=controlled(m)
        inputs['human'],out['human']=human(m)
        save(A/m/'sessions.json',dict(model=m,protocol=sha(A/'SESSIONS.md'),inputs=inputs,results=out))
        for key,cell in out.items():
            print(m,key,{k:round(v['mean'],4) for k,v in cell.items()})
