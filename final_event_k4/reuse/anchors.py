"""Fixed reference roster and leave-one-group-out analysis for four BF16 inputs."""
import os
import sys
import gzip
import itertools
import json
from pathlib import Path
import numpy as np
from worker import A,D,C
from inventory import VISIBLE
from sources import sha,read,save,digest
from calibration import margins
from measures import BITS
from thresholds import grids
from design import locked

SEED=2026121407
READS=('direct','rebind')
STEPS=(0.,.25,.5,.75,1.)
ARMS=('plain','question','recording','both')
CHOICES=sorted(itertools.product(READS,STEPS,STEPS),
               key=lambda x:((x[1]>0)+(x[2]>0),x[1]>0,x[0]!='direct',x[1],x[2]))


def roster():
    tr=read(D/'training.json')
    stems={q['category']:q['stem'] for z in tr for q in z['questions']}
    assert len(stems)==len(set(stems.values()))==49
    probes=[stems[k] for k in sorted(stems) if k not in VISIBLE.values()]
    assert len(probes)==19
    rng=np.random.default_rng(SEED)
    ids=[int(4*g+rng.integers(4)) for g in rng.permutation(48)[:32]]
    assert len({tr[i]['group'] for i in ids})==32
    records=[dict(index=i,path=tr[i]['path'],key='reference') for i in ids]
    dev=read(D/'mixtures.json')['FSD']
    queries=set()
    for g,group in enumerate(dev[:12]):
        for j,c in enumerate(group['clips'][::2]):
            queries.update(c['stems'])
            records.append(dict(index=4*g+j,key='sample',path=c['path'],stems=c['stems']))
    assert len(records)==80 and len(queries)==19 and queries<=set(stems.values())
    assert not queries&set(probes)
    return dict(seed=SEED,roster=records,probes=probes,bank=sorted(stems.values()),
                settings=read(A/'qwen/trace/pool/complete.json')['job']['settings'])


def job(m):
    names=('anchors.py','anchor_fit.py','ANCHORS.md','thresholds.py','trace_memory.py','reader.py','test_anchors.py')
    assert read(A/m/'trace/pool/complete.json')['job']['settings']==roster()['settings']
    return dict(model=m,primary=locked(),roster=roster(),seed=17,code={k:sha(A/k) for k in names})


def evaluate(values,threshold):
    # A tie chooses A. The last axis contains the two separate option layouts.
    y=values-threshold[:,None,None,None,:]
    f,j=np.where(BITS)
    alt=f^np.where(j<2,2,1)
    pred=y>0
    pred[...,0]|=y[...,0]==0
    y1=pred[:,:,f,j,:]&~pred[:,:,alt,j,:]
    good=pred==BITS[None,None,:,:,None]
    return y1.sum((2,3)),good.sum((2,3,4))


def cross(design):
    rules={}
    for key in ARMS:
        eligible=[i for i,(_,a,b) in enumerate(CHOICES) if
                  (not a or key in ('question','both')) and (not b or key in ('recording','both'))]
        subset=design[eligible]
        n=subset.shape[1]
        assert subset.shape[1:]==(n,4,4,2) and n>=2 and np.isfinite(subset).all()
        def learn(mask):
            data=subset[:,mask]
            th=np.median(data,axis=(1,2,3))
            hits,_=evaluate(data,th)
            j=int(hits.sum(1).argmax())
            method,a,b=CHOICES[eligible[j]]
            return j,dict(reader=method,a=a,b=b,offset=th[j].tolist(),fit_hits=int(hits[j].sum()))
        folds=[]
        for held in range(n):
            j,choice=learn(np.arange(n)!=held)
            val=subset[j:j+1,held:held+1]
            h,s=evaluate(val,np.asarray([choice['offset']]))
            folds.append(dict(group=held,paired=int(h[0,0]),single=int(s[0,0]),**choice))
        paired=sum(z['paired'] for z in folds)
        single=sum(z['single'] for z in folds)
        rules[key]=dict(folds=folds,paired=100*paired/(16*n),single=100*single/(32*n),
                        proposed=learn(np.ones(n,bool))[1])
    return rules


def unpack(m,cache):
    path=A/m/'anchored'
    info=read(path/'complete.json')
    plan=job(m)
    assert plan==info['job']
    cfg=plan['roster']
    rows=[]
    for i in range(20):
        name=f'{i:02d}.json.gz'
        f=path/name
        assert sha(f)==info['files'][name]
        block=json.loads(gzip.decompress(f.read_bytes()))
        assert block['id']==i and block['stamp']==info['stamp'] and len(block['rows'])==4
        assert block['stamp']==digest(json.dumps(plan,sort_keys=True).encode())
        if cache:
            p=C/'anchored'/m/f'{i:02d}.npy'
            assert sha(p)==block['file']
            raw=np.load(p,allow_pickle=False)
            assert raw.dtype==np.uint8 and raw.shape==(4,8*(4096 if m=='qwen' else 3584))
        for j,row in enumerate(block['rows']):
            r=cfg['roster'][4*i+j]
            assert row['path']==r['path']
            expected=np.median(margins(np.asarray(row['probes'])),axis=1)
            assert expected.shape==(2,2)
            # BF16 round-to-nearest with ties to even, including negative values.
            v=expected.astype('<f4').view('<u4')
            bits=((v+32767+((v>>16)&1))>>16).astype('<u2')
            encoded=(bits.astype('<u4')<<16).view('<f4')
            assert np.array_equal(encoded,row['offset'])
            if cache:
                assert digest(raw[j].tobytes())==row['packet']
                assert raw[j,-8:].tobytes()==bits.tobytes()
            assert np.asarray(row['logits']).shape==(2,49 if i<8 else 4,2,2)
            rows.append(row)
    assert len(rows)==80
    return cfg,rows


def report(m,cache):
    cfg,rows=unpack(m,cache)
    bank=np.median(margins(np.array([r['logits'] for r in rows[:32]])),axis=0)
    questions=np.array([r['stems'] for r in cfg['roster'][32:]]).reshape(12,4,4)
    idx=np.array([cfg['bank'].index(q) for q in questions.ravel()]).reshape(questions.shape)
    assert np.all(idx==idx[:,:1]) and bank.shape==(2,49,2)
    values=margins(np.array([r['logits'] for r in rows[32:]])).swapaxes(0,1).reshape(2,12,4,4,2)
    recording=np.array([r['offset'] for r in rows[32:]]).swapaxes(0,1).reshape(2,12,4,1,2)
    design=[]
    for name,a,b in CHOICES:
        r=READS.index(name)
        design.append(values[r]-a*bank[r,idx]-b*recording[r])
    rules=cross(np.array(design))
    oracle={name:grids(values[i],questions[:,0]) for i,name in enumerate(READS)}
    ref=read(A/m/'trace/pool/results.json')['paired_reference']['match_pair']
    out=dict(model=m,source=sha(A/m/'anchored/complete.json'),rules=rules,ceilings=oracle,
             reference=ref,advance=rules['both']['paired']>=ref-5)
    print(m,ref,{k:round(v['paired'],3) for k,v in rules.items()},out['advance'])
    return out


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    out={m:report(m,'--cache' in sys.argv) for m in ('qwen','dasheng')}
    save(A/'anchor_results.json',dict(models=out,expand=all(r['advance'] for r in out.values())))
