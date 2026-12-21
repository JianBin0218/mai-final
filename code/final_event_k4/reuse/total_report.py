"""Compare complete equal-byte collections. No audio, weights or model calls."""
import os
import random
import numpy as np
from worker import A,D
from design import read,sha,save,MODELS
from metrics import independent,summarize,arms,pred
from controls_report import mainstudy as study,read_group
from total_design import stamp,span,RNG,N,spec
from latency_report import describe

SYSTEMS=('code','opus')
FIELDS=('match_pair','redirect_pair','redirect','both_correct')
MODES=('groups','crossed')


def timing(m,tag):
    cfg=spec(m)
    obj=read(A/m/'total_time.json')
    assert obj['model']==m and obj['plan']==tag and obj['settings']==cfg
    assert obj['order_seed']==RNG and obj['writer_seed']==17 and obj['warmup']==4
    rows=obj['rows']
    dev=[c for g in read(D/'mixtures.json')['FSD'][:32] for c in g['clips'][::2]]
    rng=random.Random(RNG)
    rng.shuffle(dev)
    assert len(rows)==len(dev)==128
    for i,c in enumerate(dev[:4]+dev,-4):
        a,b=list(SYSTEMS),list(SYSTEMS)
        rng.shuffle(a)
        rng.shuffle(b)
        if i<0:continue
        v=rows[i]
        assert v['wave']==c['wave'] and v['order']==[a,b] and v['layout']==(i//4)%2
        assert v['stem']==c['stems'][(i%4)^2]
        lo,hi=span(cfg['bytes'],i)
        assert v['sizes']==dict(code=cfg['record'],opus=hi-lo)
        assert all(len(v['packets'][k])==64 for k in SYSTEMS)
        assert all(len(v['logits'][k])==2 and np.isfinite(v['logits'][k]).all() for k in SYSTEMS)
    samples=lambda field:np.array([[r[field][k] for k in SYSTEMS] for r in rows])
    write,access=samples('write_ms'),samples('read_ms')
    def pair(v):
        assert v.shape==(128,2) and v.min()>0
        delta=v[:,0]-v[:,1]
        return dict(code=describe(v[:,0]),opus=describe(v[:,1]),difference=describe(delta),
                    faster=int((delta<0).sum()))
    return dict(source=sha(A/m/'total_time.json'),hardware=obj['hardware'],n=len(rows),
                write=pair(write),read=pair(access),
                total={str(k):pair(write+access*k) for k in (1,4,16)})


def compare(m,tag):
    cfg=spec(m)
    policy=cfg['rule']
    root=A/m
    meta=read(root/'total_read/complete.json')
    assert meta['job']==dict(model=m,plan=tag,rule=policy,codec=cfg['codec'])
    assert len(meta['files'])==80
    repeat='factor_test' if cfg['codec'].startswith('factor_') else 'control_rates'
    earlier=read(root/repeat/'complete.json')
    manifest=read(A/'total_files.json')['models'][m]
    items=manifest['rows']
    conf=read(A/'lock.json')
    rows=[]
    identical=0
    decisions=0
    diff=0.
    frames=0
    sizes=[]
    i=0
    for key,clips,enc,dec in study.trials(m,conf,sha(A/'lock.json')):
        if not key.startswith('familiar-'):continue
        examples=clips[::2]
        baseline=arms(enc[::2],dec[::2])['matched']
        data=read_group(root/'total_read',meta,key,examples)
        old=read_group(root/repeat,earlier,key,examples)
        for c,entry,r in zip(examples,data,old,strict=True):
            assert c['wave']==items[i]['wave']
            h=entry['code']
            z=entry['opus']
            assert z['packet']==items[i]['packet'] and z['bytes']==items[i]['size']
            assert h['bytes']==cfg['record']
            assert all(len(entry[t]['acoustic'])==len(entry[t]['packet'])==64 for t in SYSTEMS)
            sizes.append(z['bytes'])
            if repeat=='factor_test':
                q=r[cfg['codec']]
                assert h['packet']==q['packet']
                original=np.asarray(q['logits'])
            else:
                q=r['div8']
                frames+=int(h['acoustic']==q['acoustic'])
                original=np.array(q[policy])[None]
            current=np.array(h['logits'])
            assert current.shape==original.shape==(6 if policy=='rebind' else 1,4,2,2)
            diff=max(diff,float(np.abs(current-original).max()))
            identical+=int((pred(current)==pred(original)).sum())
            decisions+=pred(current).size
            i+=1
        output=dict(matched=baseline)
        for k in SYSTEMS:
            values=np.stack([v[k]['logits'] for v in data]).swapaxes(0,1)
            assert np.isfinite(values).all()
            output[k]=independent(values)
        measures={}
        for name,u in output.items():
            v=summarize(u,u)
            if name in SYSTEMS:assert np.array_equal(v['match_pair'],v['redirect_pair'])
            measures[name]={f:v[f] for f in FIELDS}
        rows.append(measures)
    assert i==N and len(rows)==80 and sum(sizes)+64==cfg['bytes']
    draws=study.Draws(len(rows),conf['bootstrap'])
    data={k:{f:np.stack([r[k][f] for r in rows]) for f in FIELDS} for k in rows[0]}
    summary={k:{f:draws.estimate(v) for f,v in rec.items()} for k,rec in data.items()}
    contrasts={}
    for a,b in (('code','matched'),('opus','matched'),('code','opus')):
        contrasts[a+'-'+b]={f:draws.estimate(data[a][f]-data[b][f]) for f in FIELDS}
    gain=contrasts['code-opus']['redirect_pair']
    assert gain==contrasts['code-opus']['match_pair']
    tests={}
    for ci in MODES:
        tests[ci]=dict(code=study.decision(summary,contrasts,'code',ci),
                       opus=study.decision(summary,contrasts,'opus',ci),
                       better=gain[ci][0]>0,within_five=gain[ci][0]>=-5)
    cost=timing(m,tag)
    receipt=read(A/'collection_files.json')['models'][m][cfg['codec']]
    assert cfg['bytes']==receipt['total_bytes']<receipt['baseline_bytes']
    out=dict(model=m,plan=tag,source=sha(root/'total_read/complete.json'),archive=receipt,
          opus_range=[min(sizes),max(sizes)],policy=policy,method=cfg['codec'],
          n=len(rows),summary=summary,contrasts=contrasts,timing=cost,tests=tests,
          repeat=dict(reference=sha(root/repeat/'complete.json'),identical=identical,total=decisions,
             maximum_logit_change=diff,same_feature_hash=frames if repeat=='control_rates' else None))
    save(root/'total_results.json',out)
    print(m,cfg['codec'],'feature / opus',*[round(summary[k]['redirect_pair']['mean'],2) for k in SYSTEMS],
        'delta',round(gain['mean'],2),gain['groups'],'repeat',identical,'/',decisions,
        'read, write, projected 4 differences',
        *[round(s['difference']['median'],2) for s in [cost['read'],cost['write'],cost['total']['4']]])
    return tests


def main():
    tag=stamp()
    results={m:compare(m,tag) for m in MODELS}
    combined={}
    for ci in MODES:
        both=lambda key:all(x[ci][key]['passed'] for x in results.values())
        combined[ci]=dict(code=both('code'),opus=both('opus'),
              better=all(x[ci]['better'] for x in results.values()),
              within_five=all(x[ci]['within_five'] for x in results.values()))
    assert tag==stamp()
    save(A/'total_checks.json',dict(plan=tag,models=results,joint=combined))
    print('Whole archives',combined)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()
