"""Account for every net gain by tracking the same question on the same pair."""
from collections import defaultdict
import os
import gzip
import sys
import json
import numpy as np
from worker import A
from analyze import Draws
from design import SEEDS,read,save,sha
from calibration import margins
from ordering import hard,pairs,COLS

CANDIDATES=('uniform','adaptive','opus')
CELLS=('restored','displaced','other_gain','other_loss')
COUNTS=(*CELLS,'opportunities','opportunities_ordered','restored_ordered','restored_unordered')


def decompose(old,frame,alternative,ordered):
    """Return disjoint counts and the two additive, signed components."""
    assert old.shape==frame.shape==alternative.shape==ordered.shape
    assert all(v.dtype==np.bool_ for v in (old,frame,alternative,ordered))
    assert not (frame&~ordered).any()
    up=alternative&~frame
    down=frame&~alternative
    broken=old&~frame
    restored=old&up
    extra=(~old&up).astype(int)-(~old&down)
    keep=restored.astype(int)-(old&down)
    net=alternative.astype(int)-frame
    assert np.array_equal(keep+extra,net)
    assert np.array_equal(keep,broken.astype(int)-(old&~alternative))
    return dict(restored=restored,displaced=old&down,other_gain=~old&up,other_loss=~old&down,
                opportunities=broken,opportunities_ordered=broken&ordered,restored_ordered=restored&ordered,
                restored_unordered=restored&~ordered,old_effect=keep,other_effect=extra,net=net)


def directions(rows,stems,cutoffs=None):
    # rows contain [recording, fit, (initial question), question, layout, logit].
    q=np.arange(4)
    x={}
    for name in ('matched','frame',*CANDIDATES):
        y=margins(np.array([[v[name] for v in g] for g in rows],float)).swapaxes(1,2)
        if name=='matched':y=y[:,:,:,q,q]
        assert y.ndim==5 and y.shape[1] in (1,len(SEEDS)) and np.isfinite(y).all()
        p,n=pairs(y)
        x[name]=p,n
    p,n=x['frame']
    hit={name:hard(a)&~hard(b) for name,(a,b) in x.items()}
    if cutoffs is not None:
        c=np.array([[cutoffs[g[j]] for j in COLS] for g in stems],float)
        assert c.shape==p.shape and np.isfinite(c).all()
        hit['frame_rank']=(p>c)&(n<=c)
    shape=(len(rows),8,len(SEEDS),2)
    return {k:np.broadcast_to(v,shape) for k,v in hit.items()},np.broadcast_to(p>n,shape)


def describe(hit,ordered,draw,reference):
    count=hit['matched'].size
    assert count==len(ordered)*96
    for k,x in hit.items():
        expected=reference[k]['match_pair']['mean']
        assert np.isclose(100*x.mean(),expected,atol=1.e-10,rtol=0.),(k,x.mean(),expected)
    out={}
    for name,candidate in hit.items():
        if name in ('matched','frame'):continue
        masks=decompose(hit['matched'],hit['frame'],candidate,ordered)
        detail={k:int(masks[k].sum()) for k in COUNTS}
        assert detail['restored_ordered']+detail['restored_unordered']==detail['restored']
        if name=='frame_rank':assert detail['restored_unordered']==0
        effect={k:draw.estimate(masks[k].mean((1,3))) for k in ('old_effect','other_effect','net')}
        report={k:100*detail[k]/count for k in COUNTS}
        assert np.isclose(report['restored']-report['displaced'],effect['old_effect']['mean'])
        assert np.isclose(report['other_gain']-report['other_loss'],effect['other_effect']['mean'])
        keep={s:effect['old_effect'][s][0]>0 for s in ('groups','crossed')}
        out[name]=dict(counts=detail,rates=report,effects=effect,supports_retention=keep)
    return dict(n=len(ordered),trials=count,old=int(hit['matched'].sum()),
                frame=int(hit['frame'].sum()),methods=out)


def pilot(m):
    from adaptive_report import cases,setup
    root=A/m/'adaptive_dev'
    meta=read(root/'complete.json')
    assert meta['job']==setup(m)
    results=read(A/m/'adaptive_development.json')
    assert results['manifest']==sha(root/'complete.json')
    rows=[]
    labels=[]
    for key,g in cases():
        p=root/(key+'.json.gz')
        assert sha(p)==meta['files'][p.name]
        record=json.loads(gzip.decompress(p.read_bytes()))
        assert [c['source'] for c in record['clips']]==[c['wave'] for c in g]
        rows.append([c['answers'] for c in record['clips']])
        labels.append(g[0]['stems'])
    assert len(rows)==16
    draw=Draws(16,read(A/'lock.json')['bootstrap'])
    return describe(*directions(rows,labels),draw,results['summary'])


def confirmation(m):
    from followup_design import STAGES,PARTS,DRAWS,location,job,groups,stamp,check_gates
    scores=A/m/'followup_results.json'
    tag=stamp()
    full=read(scores)
    assert full['plan']==tag and full['model']==m
    assert check_gates()['adaptive'][m]
    info={}
    for stage in STAGES:
        f=location(m,stage)/'complete.json'
        assert sha(f)==full['pins'][stage]
        info[stage]=read(f)
        assert info[stage]['job']==job(m,stage,tag)
    data=defaultdict(list)
    labels=defaultdict(list)
    for key,g in groups():
        part=g[0]['tag']
        rows=[{} for _ in g]
        for stage in STAGES:
            p=location(m,stage)/(key+'.json.gz')
            assert sha(p)==info[stage]['files'][p.name]
            group=json.loads(gzip.decompress(p.read_bytes()))
            assert group['key']==key and group['job']==info[stage]['job']
            for row,clip,c in zip(rows,group['clips'],g,strict=True):
                assert c['wave']==clip['wave'] and not set(row)&set(clip['answers'])
                row.update(clip['answers'])
        data[part].append(rows)
        labels[part].append(g[0]['stems'])
    rank=None
    pins=dict(scores=sha(scores))
    if m=='qwen' and check_gates()['reference']:
        from background_confirm import lock
        p=A/m/'background_results.json'
        rank=read(p)
        assert rank['plan']==lock()[1] and rank['source']==sha(scores)
        pins['rank']=sha(p)
    cohorts={}
    for key,n in PARTS.items():
        assert len(data[key])==n
        raw=full['conditions'][key]
        ref=dict(raw['summary'])
        cut=None
        if rank:
            cut=rank['cutoffs'][key]['frame']
            ref['frame_rank']=rank['conditions'][key]['summary']['frame_rank']
        table=describe(*directions(data[key],labels[key],cut),Draws(n,DRAWS),ref)
        for method,v in table['methods'].items():
            base=rank['conditions'][key] if method=='frame_rank' else raw
            net=v['effects']['net']
            a,b=ref[method],ref['frame']
            assert np.isclose(net['mean'],a['match_pair']['mean']-b['match_pair']['mean'])
            delta=base['contrasts'].get(method+'-frame')
            if delta is not None:
                for which in ('groups','crossed'):
                    assert np.allclose(net[which],delta['match_pair'][which],atol=1.e-10,rtol=0.)
        cohorts[key]=table
    return dict(sources=pins,cohorts=cohorts)


def show(name,t):
    for k,v in t['methods'].items():
        c=v['counts']
        print(name,k,'/ lost',c['opportunities'],'restored',c['restored'],'displaced',c['displaced'],
              'unordered restored',c['restored_unordered'],'old, other, net',
              np.round([v['effects'][j]['mean'] for j in ('old_effect','other_effect','net')],3))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    for m in ('qwen','dasheng'):
        if '--pilot' in sys.argv:show(m,pilot(m))
        if '--test' in sys.argv:
            out=confirmation(m)
            for name,table in out['cohorts'].items():show(m+' '+name,table)
            save(A/m/'pair_recovery.json',out)
