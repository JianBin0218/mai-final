"""One old file per model. Exercise both branches without choosing by correctness."""
import os
import sys
from worker import A
from design import read,save,sha,MODELS
from suffix import cutoff,LENGTH,decision
from suffix_report import calibrate,gaps,logits,cases
from demo_check import invoke
from plane_pilot import packet,inputs
import numpy as np


def example(m):
    v=calibrate(m)
    assert v['threshold']==cutoff(m)
    d=A/m/'prefix_dev'
    index=read(d/'complete.json')
    candidates=[]
    for key,g in cases():
        for i,(row,c) in enumerate(zip(logits(d,index,key),g,strict=True)):
            x=gaps(np.asarray(row['answers']['planes2']))[0,:,0]-v['threshold']
            candidates.append((min(-x.min(),x.max()),key,i,c))
    margin,key,i,c=max(candidates,key=lambda z:z[0])
    assert margin>.5
    meta=read(inputs(m))['records'][key][i]
    assert meta['source']==c['wave']
    identity={k:meta['files'][k]['sha'] for k in ('planes2','adaptive')}
    return c,identity,packet(m,key,i,'adaptive')


def check(m,execute):
    item,hashes,path=example(m)
    p=A/m/'suffix_example.json'
    if execute:
        assert not p.exists() and sha(path)==hashes['adaptive']
        answers=invoke('selective',m,path,*item['stems'])
        assert answers.pop('record')==str(path)
        doc=dict(study='earlier mixed-confidence development example',source=item['wave'],
                 hashes=hashes,truth=item['bits'],reply=answers)
    else:
        doc=read(p)
        assert doc['source']==item['wave'] and doc['truth']==item['bits'] and doc['hashes']==hashes
        answers=doc['reply']
    assert answers['yes_option']=='A' and answers['model']==m and answers['bytes']==LENGTH[m]
    assert answers['method']==read(A/'lock.json')['choices'][m]['method']
    assert [r['question'] for r in answers['answers']]==item['stems']
    visits=set()
    for r in answers['answers']:
        more=bool(r['first']['gap']<cutoff(m))
        visits.add(more)
        assert r['threshold']==cutoff(m) and r['request_suffix']==more
        assert r['evaluations']==1+int(more) and r['bytes_read']==LENGTH[m]*r['evaluations']//2
        assert r['sha256_read']==hashes['adaptive' if more else 'planes2']
        for name in ('first','result'):assert r[name]==decision(r[name]['scores'],0)
        assert r['answer']==r['result']['answer'] and (more or r['first']==r['result'])
    assert visits=={True,False}
    if execute:save(p,doc)
    print(m,[(r['bytes_read'],r['first']['answer'],r['answer']) for r in answers['answers']])


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    for m in MODELS:
        if not {n for n in MODELS if n in sys.argv} or m in sys.argv:check(m,'--live' in sys.argv)
