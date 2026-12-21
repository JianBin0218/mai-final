"""Stage verified literal prefixes, then score and check the earlier 16 transfer groups."""
import gzip
import json
import os
import sys
import numpy as np
from worker import A,C
from design import MODELS,SEEDS,read,save,sha,locked
from sources import freeze,digest
from adaptive_report import setup,cases,values,estimate
from progress_dev import WIDTHS,FILE,SMALL
from measures import pred
from ordering import ROWS,NEG,COLS
import progressive as pc

CODES=[f'{k}{j}' for j in SMALL for k in pc.TAGS]+['adaptive']
PLAN=A/'prefix_plan.json'
CHOICE=A/'prefix_choice.json'
CODE=('plane_pilot.py','plane_read.py','test_plane_pilot.py','progress_dev.py','progressive.py',
      'test_progressive.py','PROGRESSIVE.md','adaptive.py','adaptive_report.py','reader.py')


def design():
    assert read(FILE)['advance']
    return dict(code={p:sha(A/p) for p in CODE},primary=locked(),cpu=sha(FILE),methods=CODES,
        models={m:dict(width=WIDTHS[m],rule=setup(m)['method']) for m in MODELS},
        seeds=list(SEEDS),boot=read(A/'lock.json')['bootstrap'])


def stamp():
    assert read(PLAN)==design()
    return sha(PLAN)


def case(m,key,clips):
    past=A/m/'adaptive_dev'
    log=read(past/'complete.json')
    assert log['job']==setup(m)
    f=past/(key+'.json.gz')
    assert sha(f)==log['files'][f.name]
    rec=json.loads(gzip.decompress(f.read_bytes()))
    assert rec['job']==log['job'] and rec['key']==key
    assert [x['source'] for x in rec['clips']]==[c['wave'] for c in clips]
    return rec


def store_raw(p,data):
    if p.exists():
        assert p.read_bytes()==data
        return
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.part')
    tmp.write_bytes(data)
    tmp.replace(p)


def folder(m):
    return A/m/'prefix_dev'


def inputs(m):
    return A/m/'prefix_inputs.json'


def packet(m,key,i,name):
    return C/'prefix/dev'/m/key/(str(i)+'-'+name+'.bin')


def prepare(m,write):
    pin=stamp()
    out={}
    d=WIDTHS[m]
    for key,g in cases():
        original=case(m,key,g)
        p=C/'adaptive_dev'/m/(key+'.npz')
        assert sha(p)==original['packets']
        with np.load(p,allow_pickle=False) as f:raw=f['adaptive']
        assert raw.shape==(4,8*d) and raw.dtype==np.uint8
        rows=[]
        for i,x in enumerate(raw):
            full=x.tobytes()
            files={}
            for k in pc.TAGS:
                data=pc.permute(full,d,k)
                assert pc.original(data,d)==full
                for j in (*SMALL,1) if k=='planes' else SMALL:
                    tag='adaptive' if j==1 else f'{k}{j}'
                    part=data[:8*d//j]
                    target=packet(m,key,i,tag)
                    if write:store_raw(target,part)
                    assert target.stat().st_size==len(part) and sha(target)==digest(part)
                    h=pc.describe(part,d)
                    assert h['bytes']*j==8*d
                    files[tag]=dict(sha=digest(part),length=len(part),rank=h['rank'])
            assert set(files)==set(CODES)
            rows.append(dict(source=g[i]['wave'],raw=digest(full),files=files))
        out[key]=rows
    assert len(out)==16
    info=dict(plan=pin,model=m,prior=sha(A/m/'adaptive_dev/complete.json'),records=out)
    if write:freeze(inputs(m),info)
    assert info==read(inputs(m))
    print(m,'verified',len(out)*4*len(CODES),'separate files')


def job(m):
    tag=stamp()
    info=read(inputs(m))
    assert info['plan']==tag and info['model']==m and info['prior']==sha(A/m/'adaptive_dev/complete.json')
    return dict(plan=tag,model=m,files=sha(inputs(m)))


def count_rows(rows,arm):
    """Check raw logits and require every paired outcome using source bits independently."""
    z=np.array([v[arm] for v in rows])
    guess=pred(z)
    hit=guess[ROWS,:,COLS]&~guess[NEG,:,COLS]
    assert hit.shape==(8,len(z[0]),2)
    return hit.mean((0,2))


def gate(rates):
    def passing(j):
        return all(r[f'planes{j}']>=r['matched']-5. for r in rates.values())
    keep=[j for j in SMALL if passing(j)]
    return dict(rates=rates,eligible=keep,divisor=keep[0] if keep else None)


def selection():
    rates={}
    for m in MODELS:
        r=read(A/m/'prefix_development.json')
        assert r['plan']==stamp() and r['log']==sha(folder(m)/'complete.json') and r['n']==16
        rates[m]={k:v['match_pair']['mean'] for k,v in r['summary'].items()}
    return dict(pilot=sha(PLAN),**gate(rates))


def report(m):
    config=job(m)
    root=folder(m)
    meta=read(root/'complete.json')
    info=read(inputs(m))
    assert meta['job']==config and len(meta['files'])==16
    scores=[]
    drift=total=0
    for key,g in cases():
        source=case(m,key,g)
        f=root/(key+'.json.gz')
        assert sha(f)==meta['files'][f.name]
        entry=json.loads(gzip.decompress(f.read_bytes()))
        assert entry['key']==key and entry['job']==config
        rows=[]
        for i,(curr,ref) in enumerate(zip(entry['clips'],source['clips'],strict=True)):
            data=info['records'][key][i]
            assert curr['source']==data['source']==ref['source']
            assert curr['hashes']=={k:h['sha'] for k,h in data['files'].items()}
            assert set(curr['answers'])==set(CODES)
            prior=ref['answers']
            u=pred(np.array(prior['adaptive']))
            w=pred(np.array(curr['answers']['adaptive']))
            assert u.shape==w.shape
            drift+=int((w!=u).sum())
            total+=u.size
            merged={k:v for k,v in prior.items() if k in ('matched','full')}
            rows.append(dict(**merged,**curr['answers']))
        group=values(m,rows,CODES)
        for arm in CODES:
            assert np.array_equal(count_rows(rows,arm),group[arm]['match_pair'])
        scores.append(group)
    summary=estimate(scores,read(PLAN)['boot'],CODES)
    pilot=read(A/m/'adaptive_development.json')
    assert pilot['manifest']==sha(A/m/'adaptive_dev/complete.json')
    assert pilot['summary']['matched']==summary['summary']['matched']
    result=dict(plan=stamp(),inputs=sha(inputs(m)),log=sha(root/'complete.json'),
                full_drift=dict(decisions=total,different=drift),**summary)
    save(A/m/'prefix_development.json',result)
    print(m,'paired', {k:round(r['match_pair']['mean'],3) for k,r in result['summary'].items()},
          'full decision changes',drift,'of',total)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--freeze' in sys.argv:freeze(PLAN,design())
    print('Prefix study',stamp())
    if '--write' in sys.argv or '--cache' in sys.argv:
        for m in MODELS:prepare(m,'--write' in sys.argv)
    if '--report' in sys.argv:
        for m in MODELS:report(m)
        choice=selection()
        if '--select' in sys.argv:freeze(CHOICE,choice)
        if '--original' in sys.argv:assert choice==read(CHOICE)
        print('Development decision',choice['eligible'],'selected divisor',choice['divisor'])
