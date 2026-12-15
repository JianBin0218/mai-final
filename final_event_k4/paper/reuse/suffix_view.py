"""Half/full decisions for the fixed suffix rule. Check all browser-visible trials."""
import numpy as np
from design import A,MODELS,read,sha
from recovery_view import datasets,trim
from suffix_report import logits,verify,PLAN


def validate(data,stats,t,rel):
    z=np.stack(data)
    assert z.ndim==5 and z.shape[-3:]==(2,16,2)
    take=np.abs(z[...,0])<t
    signs=np.where(np.array([True,False])[:,None,None],z>=0,z>0)
    pred,full=signs[...,0],signs[...,1]
    delta=full!=pred
    action=np.where(take,full,pred)
    missed=action!=full
    p,n,q=np.array(rel).T
    at=4*p+q
    other=4*n+q
    frac=lambda x:float(100*np.mean(x))
    def same(observed,ref):
        assert abs(frac(observed)-ref['mean'])<1e-9
    changed=delta.mean(-1)
    f=take.mean(-1)
    control=changed*(1-f)
    result=dict(fetch=f,saved=(1-f)/2,half_drift=delta,drift=missed,
                random=control,oracle=np.maximum(0,changed-f),
                over_random=control-missed.mean(-1),exposed=missed[...,at]|missed[...,other])
    for name,x in result.items():same(x,stats['transfer'][name])
    for name,y in [('planes',pred),('adaptive',full),('selective',action)]:
        raw=stats['task']['summary'][name]
        both=y[...,at]&~y[...,other]
        same(both,raw['match_pair'])
        same(both,raw['redirect_pair'])
        same(np.stack([y[...,at],~y[...,other]]),raw['redirect'])


def attach(db):
    dev=db['pilot']
    pin=verify(True)
    parts=datasets(dev)
    for m in MODELS:
        root=A/m
        f='suffix_development.json' if dev else 'suffix_results.json'
        score=read(root/f)
        ref=root/('prefix_development.json' if dev else 'prefix_results.json')
        assert score['source']==sha(ref) and score['plan']==sha(PLAN)
        short=root/('prefix_dev' if dev else 'short_prefix')
        complete=short if dev else root/'reserve_read'
        heads,tails=[read(d/'complete.json') for d in (short,complete)]
        t=pin['models'][m]['threshold']
        output={}
        for name,items in parts.items():
            stats=score['conditions']['development' if dev else name]
            sources=db['recovery']['pools'][name]['sources']
            series=[]
            for (key,clips),c in zip(items,sources,strict=True):
                assert c['key']==key and c['wav']==[j['wave'][:12] for j in clips]
                def margins(data,k):
                    assert [v['source' if dev else 'wave'] for v in data]==[x['wave'] for x in clips]
                    z=np.asarray([v['answers'][k] for v in data])
                    assert z.shape==(4,6 if m=='qwen' else 1,4,2,2) and np.isfinite(z).all()
                    return ((z[...,0]-z[...,1])*[1,-1]).transpose(1,3,0,2).reshape(-1,2,16)
                a=logits(short,heads,key)
                b=a if dev else logits(complete,tails,key)
                series.append(np.stack([margins(a,'planes2' if dev else 'planes'),margins(b,'adaptive')],-1))
            validate(series,stats,t,db['recovery']['relations'])
            rates=stats['task']['summary']
            output[name]=dict(groups=np.asarray(series).tolist(),
                    indicators={k:trim(v) for k,v in stats['transfer'].items()},
                    paired={k:trim(rates[k]['redirect_pair']) for k in ('matched','planes','selective','adaptive')},
                    tests=stats['checks'])
        if not dev:
            output['human']=independent(db,m,t)
            sessions=read(root/'sessions.json')
            assert sessions['inputs']['summary']==sha(root/'suffix_results.json')
            assert sessions['inputs']['human']==sha(root/'field_results.json')
            for key,cell in sessions['results'].items():
                output[key]['session']={k:trim(cell[k]) for k in
                    ('saved','repeat','drift','affected','matched','half','full','cached','fixed','extra','order')}
            for key,measurement in usefulness(m).items():
                output[key]['accuracy']=measurement
                p=measurement['estimates']['pair_selective'][0]
                assert abs(output[key]['paired']['selective'][0]-p)<1e-9
        db['models'][m]['suffix']=dict(threshold=t,sets=output,lock=sha(PLAN)[:12])


def usefulness(m):
    f=A/m/'correctness.json'
    data=read(f)
    assert data['sources']==dict(human=sha(A/m/'field_results.json'),controlled=sha(A/m/'suffix_results.json'))
    def pack(entry):
        v=entry['estimates']
        keys=['pair_'+name for name in ('random','oracle','selective','change_random')]
        return dict(passed=entry['advantage'],estimates={k:trim(v[k]) for k in keys+['fixed','harmed']},
                    crossed=v['pair_change_random']['crossed'])
    return {k:pack(v) for k,v in data['results'].items()}


def independent(db,m,t):
    from pathlib import Path
    from field_report import access,tag,location,rows
    doc=read(A/m/'field_results.json')
    assert doc['plan']==tag() and t==doc['threshold']
    assert doc['inputs']['read']==sha(location(m,'read')/'complete.json')
    clips,swap=rows()
    rec=access(m,'read',doc['plan'],clips)
    sources=[]
    score=[]
    for key in sorted(clips):
        c=clips[key]
        item=rec[key]
        assert item['other']==swap[key]
        file=Path(c['path']).relative_to('final_event_k4')
        assert file.parts[:4]==('cache','reuse','field','audio') and '..' not in file.parts
        sources.append(dict(key=key,wav=[c['wave'][:12]],paths=['../../'+str(file)],
                            q=c['stems'],bits=c['bits'],sec=c['duration']))
        def margin(arm):
            z=np.asarray(item['codes'][arm]['answers']['own'])
            assert z.shape==(6 if m=='qwen' else 1,4,2,2) and np.isfinite(z).all()
            return ((z[...,0]-z[...,1])*[1,-1]).transpose(0,2,1)
        score.append(np.stack((margin('half'),margin('adaptive')),axis=-1))
    assert db.setdefault('field',sources)==sources
    z=np.stack(score)
    assert z.shape==(80,6 if m=='qwen' else 1,2,4,2)
    yes=np.where(np.array([True,False])[:,None,None],z>=0,z>0)
    take=np.abs(z[...,0])<t
    a=doc['summary']
    truth=np.array([s['bits'] for s in sources],dtype=bool)[:,None,None,:]
    assert (truth.sum(-1)==2).all()
    half,full=yes[...,0],yes[...,1]
    sel=np.where(take,full,half)
    def match(x,v):assert abs(x.mean()*100-v['mean'])<1e-9
    for key,response in (('half',half),('adaptive',full),('selective',sel)):
        correct=response==truth
        both=(correct&truth).sum(-1)*(correct&~truth).sum(-1)/4
        match(correct,a[key]['redirect'])
        match(both,a[key]['redirect_pair'])
    v=doc['transfer']
    match(sel!=full,v['drift'])
    match((half!=full).mean(-1)*(1-take.mean(-1)),v['random'])
    match(take,v['fetch'])
    d=doc['decisions']['groups']
    checks=dict(efficient=d['efficiency']['passed'],task=d['tests']['selective']['passed'])
    return dict(groups=z.tolist(),indicators={k:trim(x) for k,x in v.items()},
                paired={u:trim(a[w]['redirect_pair']) for u,w in [('matched','matched'),('planes','half'),
                         ('selective','selective'),('adaptive','adaptive')]},tests=dict(groups=checks))
