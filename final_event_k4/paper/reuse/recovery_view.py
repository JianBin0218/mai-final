"""Recount the same old and new successes for a compact, offline trial explorer."""
import gzip
import json
from pathlib import Path
import numpy as np

from design import A, MODELS, SEEDS, read, sha
from pair_recovery import COUNTS, decompose
from adaptive_report import cases, setup
from followup_design import PARTS, STAGES, groups, location, job, stamp
from ordering import ROWS, COLS, NEG

NAMES=('matched','frame','adaptive','uniform','opus')


def trim(t):
    return [float(t['mean']), *map(float,t['groups'])]


def datasets(preview):
    if preview:
        return {'screen':list(cases())}
    out={k:[] for k in PARTS}
    for key,g in groups():
        out[g[0]['tag']].append((key,g))
    assert {k:len(v) for k,v in out.items()}==PARTS
    return out


def manifest(m,preview):
    if preview:
        root=A/m/'adaptive_dev'
        meta=read(root/'complete.json')
        study=read(A/m/'adaptive_development.json')
        assert meta['job']==setup(m) and sha(root/'complete.json')==study['manifest']
        from pair_recovery import pilot
        return [(root,meta)],{'screen':study},{'screen':pilot(m)}
    tag=stamp()
    path=A/m/'followup_results.json'
    study=read(path)
    accounting=read(A/m/'pair_recovery.json')
    assert study['plan']==tag and accounting['sources']==dict(scores=sha(path))
    sources=[]
    for stage in STAGES:
        root=location(m,stage)
        meta=read(root/'complete.json')
        assert meta['job']==job(m,stage,tag) and sha(root/'complete.json')==study['pins'][stage]
        sources.append((root,meta))
    return sources,study['conditions'],accounting['cohorts']


def trials(m,key,g,sources,preview):
    assert len(g)==4
    answers=[{} for _ in g]
    files=[]
    for root,meta in sources:
        p=root/(key+'.json.gz')
        assert sha(p)==meta['files'][p.name]
        group=json.loads(gzip.decompress(p.read_bytes()))
        assert group['job']==meta['job']
        for row,record,c in zip(answers,group['clips'],g,strict=True):
            assert record['source' if preview else 'wave']==c['wave']
            assert not set(row)&set(record['answers'])
            row.update(record['answers'])
            if not preview and root==sources[0][0]:
                v=record['files']
                a=v['adaptive']['shape']
                u=v['uniform']['shape']
                assert all(h['bytes']==(32768 if m=='qwen' else 28672) for h in v.values())
                assert a['rank']==len(a['left'])==len(a['right'])
                assert all(x==3 for x in u['left']+u['right'])
                files.append(dict(digest=[v[k]['sha'][:12] for k in NAMES[1:4]],
                    rank=u['rank'],left=a['left'],right=a['right'],extra=a['unused_bits'],
                    frames=a['frames'],axes=a['axes']))
    assert len(files)==(0 if preview else len(g))
    # Four bits per repeated pair. For each alternate initial prompt, retain
    # both binary answers on the substituted files. Native A wins every tie.
    z=np.asarray([r['matched'] for r in answers])
    assert z.shape==(4,6,4,4,2,2) and np.isfinite(z).all()
    yes=z.argmax(-1)==np.arange(2)
    bits=[]
    for i,h,j in zip(ROWS,NEG,COLS,strict=True):
        w=2 if j<2 else 0
        nibble=sum(yes[ix,:,w+a,j,:].astype(int)<<(2*a+side)
                   for a in (0,1) for side,ix in enumerate((i,h)))
        bits.extend(format(b,'x') for b in nibble.flat)
    assert len(bits)==96
    output=[]
    for name in NAMES:
        z=np.array([r[name] for r in answers],float)
        if name=='matched':
            z=np.stack([z[:,:,i,i] for i in range(4)],2)
        n=1 if m=='dasheng' and name!='matched' else len(SEEDS)
        assert z.shape==(4,n,4,2,2) and np.isfinite(z).all()
        # Native rule, with A winning exact logit ties, in each physical option order.
        margin=(z[...,0]-z[...,1])*np.array([1,-1])
        assert np.array_equal(z.argmax(-1)==np.arange(2),
                              np.where(np.arange(2)==0,margin>=0,margin>0))
        output.append(margin.transpose(1,3,0,2).reshape(n,2,16).tolist())
    return dict(scores=output,files=files,prior="".join(bits))


def recount(records,info,table):
    count=len(records)*96
    assert table['trials']==count and table['n']==len(records)
    p=4*ROWS+COLS
    n=4*NEG+COLS
    hit={}
    order=None
    rates={}
    for j,k in enumerate(NAMES):
        z=np.stack([r['scores'][j] for r in records],0)
        z=np.broadcast_to(z,(len(records),len(SEEDS),2,16))
        a=np.where(np.array([True,False])[:,None],z>=0,z>0)
        hit[k]=a[...,p]&~a[...,n]
        if k=='frame':
            order=z[...,p]>z[...,n]
        rate=info['summary'][k]
        assert abs(100*hit[k].mean()-rate['match_pair']['mean'])<1e-10
        if k!='matched':
            assert rate['match_pair']==rate['redirect_pair']
        rates[k]=trim(rate['match_pair'])
    assert hit['matched'].sum()==table['old'] and hit['frame'].sum()==table['frame']
    methods={}
    for k in NAMES[2:]:
        mask=decompose(hit['matched'],hit['frame'],hit[k],order)
        ref=table['methods'][k]
        counts={f:int(mask[f].sum()) for f in COUNTS}
        assert counts==ref['counts']
        net=ref['effects']['net']
        assert abs(100*(hit[k].mean()-hit['frame'].mean())-net['mean'])<1e-10
        tests=info['tests'][k]
        methods[k]=dict(counts=counts,effects={j:trim(v) for j,v in ref['effects'].items()},
            passed=tests['groups']['passed'],crossed=tests['crossed']['passed'],
            original=trim(info['contrasts'][k+'-matched']['match_pair']),
            new=trim(info['contrasts'][k+'-matched']['redirect_pair']),
            single=trim(info['summary'][k]['redirect']))
    return dict(n=count,rates=rates,methods=methods)


def attach(payload,preview):
    def source(key,g):
        b=np.array([c['bits'] for c in g])
        assert np.array_equal(np.stack(np.where(b)),np.stack([ROWS,COLS]))
        assert all(c['stems']==g[0]['stems'] for c in g)
        assert all(b[i,t] and not b[j,t] and (b[i]!=b[j]).sum()==2
                   for i,j,t in zip(ROWS,NEG,COLS))
        return dict(key=key,q=g[0]['stems'],wav=[c['wave'][:12] for c in g],
                    paths=['../../'+str(Path(c['path']).relative_to('final_event_k4')) for c in g])
    shift=None if preview else read(A/'name_shift.json')
    if shift:assert shift['program']==sha(A/'name_shift.py') and shift['unit']==48
    parts=datasets(preview)
    pools={k:dict(sources=[source(key,g) for key,g in rows],models={}) for k,rows in parts.items()}
    for m in MODELS:
        files,reports,tables=manifest(m,preview)
        for k,rows in parts.items():
            records=[trials(m,key,g,files,preview) for key,g in rows]
            pools[k]['models'][m]=dict(records=records,**recount(records,reports[k],tables[k]))
            if shift:
                details=shift['models'][m]
                assert details['report']==sha(A/m/'followup_results.json')
                pools[k]['models'][m]['names']=details['cohorts'][k]
    payload['recovery']=dict(names=NAMES,pools=pools,relations=np.stack([ROWS,NEG,COLS],1).tolist(),
                       pin=sha(A/('followup_choice.json' if preview else 'followup_plan.json'))[:12])
