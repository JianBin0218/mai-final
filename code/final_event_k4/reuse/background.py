"""Background clips, prompt sources and the exact rank test for Qwen."""
import sys
import os
import json
import gzip
import numpy as np
from worker import A,C,D
from inventory import HELD
from design import SEEDS,locked,read,sha
from sources import freeze
from calibration import margins

ROOT=A/'qwen'
PLAN=A/'background_plan.json'
CODES=('frame','rewrite','adaptive','opus')
N=31
ORDER=24
RNG=2026121440
BYTES=32768
PATH=C/'background/qwen'
PINS=('BACKGROUND.md','ordering.py','thresholds.py','adaptive.py','reader.py','packet_opus.py',
      'adaptive_report.py','inventory.py','calibration.py','background.py','background_run.py',
      'background_score.py','background_dev.py','test_background.py')


def roster():
    data=read(D/'mixtures.json')['FSD']
    rng=np.random.default_rng(RNG)
    rows=[]
    vocab=set()
    for g,d in enumerate(data[:N]):
        j=int(rng.integers(4))
        c=d['clips'][2*j]
        assert c['timing']=='seq' and c['group']==g
        vocab.update(c['stems'])
        rows.append(dict(index=4*g+j,path=c['path'],wave=c['wave']))
    assert len(rows)==len({r['wave'] for r in rows})==N
    return rows,vocab


def old_questions():
    out=sorted('Can you hear '+v+'?' for v in HELD.values())
    assert len(set(out))==32
    return out


def dev_plan():
    rows,vocab=roster()
    q=old_questions()
    assert vocab.isdisjoint(q)
    return dict(model='qwen',primary=locked(),files={k:sha(A/k) for k in PINS},
          lib=read(A/'compact.json')['job']['lib_source'],seed=RNG,bank=rows,order=ORDER,
          seeds=list(SEEDS),questions=q,methods=list(CODES),byte_limit=BYTES)


def stamp():
    assert dev_plan()==read(PLAN)
    return sha(PLAN)


def job(stage):
    key=stamp()
    if stage=='dev':
        cfg=read(PLAN)
        return dict(stage=stage,reference=key,questions=cfg['questions'],methods=cfg['methods'])
    assert stage=='novel'
    from background_confirm import lock
    info,h=lock()
    return dict(stage=stage,reference=key,questions=info['questions'],methods=info['methods'],
             confirm=h,previous=sha(folder('dev')/'complete.json'))


def folder(stage):return ROOT/('background_'+stage)
def packet(method,i):return PATH/method/f'{i:02}.bin'


def cutoff(values,n=N):
    assert n in (3,7,15,31)
    z=np.asarray(values)
    assert len(z)>=n and np.isfinite(z).all()
    rank=3*(n+1)//4
    return np.partition(z[:n],rank-1,axis=0)[rank-1]


def samples(stage,check):
    base=folder(stage)
    ref=read(base/'complete.json')
    plan=job(stage)
    assert ref['job']==plan and len(ref['files'])==N
    q=plan['questions']
    assert len(q)==len(set(q))
    scores={k:[] for k in plan['methods']}
    seen=set()
    for i,case in enumerate(roster()[0]):
        path=base/f'{i:02}.json.gz'
        assert sha(path)==ref['files'][path.name]
        d=json.loads(gzip.decompress(path.read_bytes()))
        assert d['job']==plan and d['source']==case and d['index']==i
        assert scores.keys()==d['scores'].keys()
        if stage=='novel':
            old=folder('dev')/path.name
            assert sha(old)==read(folder('dev')/'complete.json')['files'][path.name]
            before=json.loads(gzip.decompress(old.read_bytes()))
            assert d['feature']==before['feature']
            for k,p in d['files'].items():assert p==before['files'][k]
        assert set(d['files'])==set(scores)-{'rewrite'}
        if check:
            from adaptive_report import verify_packet
            assert sha(C/f'features/qwen/dev/{case["index"]}.pt')==d['feature']
        for k,r in d['files'].items():
            assert len(r['sha'])==64 and r['bytes']==BYTES
            seen.add(r['sha'])
            if check:
                f=packet(k,i)
                assert sha(f)==r['sha']
                verify_packet(f.read_bytes(),'qwen',k)
        for k,v in scores.items():
            x=margins(np.asarray(d['scores'][k],dtype=float))
            assert x.shape==(6,len(q),2)
            v.append(x)
    assert len(seen)==N*(len(scores)-1)
    return q,{k:np.stack(v) for k,v in scores.items()}


def fetch(names,data,k,n=N):
    q,bank=data
    which=[q.index(t) for t in names]
    out=cutoff(bank[k],n)[:,which,:]
    assert out.shape==(6,4,2)
    return out


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--freeze' in sys.argv:freeze(PLAN,dev_plan())
    print('Reference bank',stamp(),N,'cutoff',ORDER,'storage',N*BYTES)
