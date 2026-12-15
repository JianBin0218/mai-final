"""Replay the one-question suffix rule, without labels or full logits at the decision."""
import gzip
import json
import os
import sys
import numpy as np
from worker import A
from design import MODELS,read,sha,save,freeze
from adaptive_report import values,estimate,cases
from controls_report import mainstudy
from followup_design import DRAWS,groups
from suffix import PLAN,LENGTH,fetch

CODE=('SUFFIX.md','suffix.py','suffix_report.py','test_suffix.py','controls_report.py','analyze.py',
      'adaptive_report.py','metrics.py','prefix_results.py','progressive.py')
ARMS=('adaptive','planes','selective')
KINDS=('groups','crossed')


def logits(folder,index,key):
    p=folder/(key+'.json.gz')
    assert sha(p)==index['files'][p.name]
    v=json.loads(gzip.decompress(p.read_bytes()))
    assert v['key']==key and v['job']==index['job'] and len(v['clips'])==4
    return v['clips']


def gaps(v):
    assert v.shape[-2:]==(2,2) and np.isfinite(v).all()
    return np.abs(v[...,1]-v[...,0])


def calibrate(m):
    root=A/m/'prefix_dev'
    meta=read(root/'complete.json')
    source=read(A/m/'prefix_development.json')
    assert source['log']==sha(root/'complete.json') and len(meta['files'])==16
    data=[]
    for key,g in cases():
        for row,c in zip(logits(root,meta,key),g,strict=True):
            assert row['source']==c['wave']
            data.append(gaps(np.asarray(row['answers']['planes2'],dtype=float)))
    vals=np.stack(data)
    assert vals.shape==(64,6 if m=='qwen' else 1,4,2)
    t=float(np.quantile(vals,.20,method='linear'))
    actions=fetch(vals,t)
    return dict(source=source['log'],n=vals.size,threshold=t,requests=int(actions.sum()))


def static():
    p=read(A/'prefix_confirm.json')
    assert p['lengths']=={m:n//2 for m,n in LENGTH.items()} and p['bootstrap']==DRAWS
    return dict(prefix=sha(A/'prefix_confirm.json'),lengths=LENGTH,bootstrap=DRAWS,
                quantile=.20,code={k:sha(A/k) for k in CODE},limits=dict(saved=30.,drift=2.5,over_random=0.))


def verify(original):
    pin=read(PLAN)
    assert {k:v for k,v in pin.items() if k!='models'}==static()
    if original:assert pin['models']=={m:calibrate(m) for m in MODELS}
    return pin


def stats(action,changed,bits):
    # Shapes are clip x fit x question x layout. One stratum per fit and layout.
    assert action.shape==changed.shape and action.shape[0]==4 and action.shape[2:]==(4,2)
    assert action.dtype==changed.dtype==bool
    missed=changed&~action
    k=action.sum((0,2))
    h=changed.sum((0,2))
    expected=(h*(16-k)/16).mean(-1)/16
    best=np.maximum(0,h-k).mean(-1)/16
    def rate(v):return v.mean((0,2,3))
    d=rate(missed)
    budget=rate(action)
    assert np.all(best<=d) and np.all(best<=expected) and np.all(d<=rate(changed))
    pairs=[]
    for i in range(4):
        for j in range(4):
            diff=np.flatnonzero(bits[i]!=bits[j])
            for t in diff:
                if len(diff)==2 and bits[i,t]:
                    pairs.append(missed[i,:,t]|missed[j,:,t])
    assert len(pairs)==8
    exposed=np.stack(pairs).mean((0,2))
    assert np.all(d<=exposed) and np.all(exposed<=2*d)
    return dict(fetch=budget,saved=(1-budget)/2,half_drift=rate(changed),drift=d,
                random=expected,oracle=best,over_random=expected-d,exposed=exposed)


def request(half,threshold):
    return fetch(gaps(half),threshold)


def evaluate(m,rows,bits,t):
    # action is finalized from half-file scores alone.
    half=np.stack([row['planes'] for row in rows])
    action=request(half,t)
    full=np.stack([row['adaptive'] for row in rows])
    actual=np.where(action[...,None],full,half)
    changed=half.argmax(-1)!=full.argmax(-1)
    assert np.array_equal(actual.argmax(-1)!=full.argmax(-1),changed&~action)
    rates=stats(action,changed,bits)
    measurements=values(m,[dict(r,selective=y) for r,y in zip(rows,actual,strict=True)],ARMS)
    for f in ('redirect','match_pair','redirect_pair'):
        delta=measurements['selective'][f]-measurements['adaptive'][f]
        assert np.all(abs(delta)<=rates['drift' if f=='redirect' else 'exposed'])
    return measurements,rates


def check(perf,extra,mode):
    efficiency=dict(saving=extra['saved'][mode][0]>=30.,agreement=extra['drift'][mode][1]<=2.5,
                    reduction=extra['over_random'][mode][0]>0.)
    task=perf['tests']['selective'][mode]['passed']
    return dict(criteria=efficiency,efficient=all(efficiency.values()),task=task,passed=all(efficiency.values()) and task)


def summarize(m,items,reference):
    draws=mainstudy.Draws(len(items),DRAWS)
    scale=lambda key:draws.estimate(np.stack([v[key] for _,v in items]))
    by={k:scale(k) for k in items[0][1]}
    task=estimate([r for r,_ in items],DRAWS,ARMS)
    for k,x in (('matched','matched'),('adaptive','adaptive'),('planes','planes' if len(items)>16 else 'planes2')):
        for f in ('match_pair','redirect_pair','redirect'):
            assert np.isclose(task['summary'][k][f]['mean'],reference['summary'][x][f]['mean'])
    for k in ('planes','adaptive'):
        task['contrasts']['selective-'+k]={f:draws.estimate(np.stack([r['selective'][f]-r[k][f]
                  for r,_ in items])) for f in ('match_pair','redirect_pair','redirect')}
    checks={mode:check(task,by,mode) for mode in KINDS}
    return dict(n=len(items),transfer=by,task=task,checks=checks)


def study(m,plan,pilot):
    root=A/m
    if pilot:
        names=['adaptive_dev','prefix_dev']
        ref=root/'prefix_development.json'
        earlier=read(ref)
        refs={'development':earlier}
        data=cases()
    else:
        names=['reserve_write','reserve_read','short_prefix']
        ref=root/'prefix_results.json'
        doc=read(ref)
        assert doc['plan']==plan['prefix'] and doc['model']==m
        refs=doc['conditions']
        data=groups()
    indices={}
    for name in names:
        f=root/name/'complete.json'
        indices[name]=read(f)
        if not pilot:assert sha(f)==doc['logs'][name.split('_')[-1]]
    grouped={k:[] for k in refs}
    for key,g in data:
        part='development' if pilot else g[0]['tag']
        logs=[logits(root/name,indices[name],key) for name in names]
        rows=[]
        for i,c in enumerate(g):
            assert all(z[i]['source' if pilot else 'wave']==c['wave'] for z in logs)
            initial={k:v for k,v in logs[0][i]['answers'].items() if k in ('matched','full')}
            complete=logs[1][i]['answers']['adaptive']
            half=logs[-1][i]['answers']['planes2' if pilot else 'planes']
            rows.append(dict(**initial,adaptive=complete,planes=half))
        grouped[part].append(evaluate(m,rows,np.asarray([c['bits'] for c in g]),plan['models'][m]['threshold']))
    result={}
    for part,items in grouped.items():
        assert len(items)==refs[part]['n']
        out=result[part]=summarize(m,items,refs[part])
        print(m,part,{k:round(v['mean'],4) for k,v in out['transfer'].items()},
              'task',round(out['task']['summary']['selective']['match_pair']['mean'],4))
        if not pilot:print(out['checks'])
    save(root/('suffix_development.json' if pilot else 'suffix_results.json'),
         dict(model=m,plan=sha(PLAN),source=sha(ref),conditions=result))
    return result


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--freeze' in sys.argv:
        assert not PLAN.exists() and not any((A/m/'short_prefix').exists() for m in MODELS)
        freeze(PLAN,dict(**static(),models={m:calibrate(m) for m in MODELS}))
    plan=verify('--original' in sys.argv)
    print('Suffix plan',sha(PLAN),{m:v['threshold'] for m,v in plan['models'].items()})
    if '--pilot' in sys.argv:
        for m in MODELS:study(m,plan,True)
    if '--test' in sys.argv:
        reports={m:study(m,plan,False) for m in MODELS}
        decisions={k:{mode:{field:all(reports[m][k]['checks'][mode][field] for m in MODELS)
            for field in ('efficient','task','passed')} for mode in KINDS} for k in ('repeat','novel')}
        save(A/'suffix_checks.json',dict(plan=sha(PLAN),joint=decisions,
             files={m:sha(A/m/'suffix_results.json') for m in MODELS}))
        print('Joint decisions',decisions)
