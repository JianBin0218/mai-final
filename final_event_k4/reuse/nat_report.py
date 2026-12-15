"""Blind replay of the preselected natural-recording comparison. Keep target and source explicit."""
import os,sys,gzip,json
import numpy as np
from worker import A
from design import MODELS,read,save,sha
from crowd_design import stamp
from crowd_report import Clusters,invariant,scoring,observations,FIELDS,IDX
from measures import pred
from nat_protocol import CODES,STEPS,location,tag,job,PLAN
from nat_audio import SIZES,rows,path,verify,NAME
ALL=CODES+('opus',)


def pair_hits(v,bits):
    # Explicitly enumerate the two candidates for each omitted writing prompt.
    p=pred(v)
    valid=np.asarray(bits,bool)
    assert valid.shape==(4,) and valid.sum()==2
    diag=p[:,IDX,IDX]
    a=[]
    for i in range(4):
        for y in np.flatnonzero(valid):
            for n in np.flatnonzero(~valid):
                if i not in (n,y):a.append(diag[:,y]&~diag[:,n])
    hits=np.concatenate(a,-1)
    assert hits.shape==(len(v),16)
    assert np.array_equal(hits.mean(1),scoring(v,bits)['match_pair'])
    return hits


def recovery(b,f,h,draw):
    assert b.shape[1:]==(6,16) and f.shape==h.shape and f.shape[0]==len(b)
    lost=b&~f
    fixed=lost&h
    displaced=b&f&~h
    net=h.astype(float)-f
    total=(fixed.astype(float)-displaced)
    assert np.array_equal(total,net*b)
    n=b.size
    counts=dict(trials=n,opportunities=int(lost.sum()),restored=int(fixed.sum()),displaced=int(displaced.sum()))
    effects={k:draw.ci(v.mean(-1)) for k,v in dict(old=total,other=net*(~b),full=net).items()}
    assert np.isclose(effects['old']['mean'],100*(counts['restored']-counts['displaced'])/n)
    assert np.isclose(effects['old']['mean']+effects['other']['mean'],effects['full']['mean'])
    return dict(counts=counts,effects=effects)


def access(model,lock,stage):
    folder=location(model,stage)
    meta=read(folder/'complete.json')
    assert meta['job']==job(model,stage,lock) and len(meta['files'])==198
    out={}
    for name,digest in meta['files'].items():
        p=folder/name
        assert sha(p)==digest
        obj=json.loads(gzip.decompress(p.read_bytes()))
        k=obj['key']
        assert k+'.json.gz'==name and obj['job']==meta['job']
        if stage=='write':assert obj['result']==meta['archive'][k]
        out[k]=obj['result']
    return out


def inputs(model,lock,cache):
    v,swap=rows()
    data=[access(model,lock,s) for s in STEPS]
    assert all(set(u)==set(v) for u in data)
    written,features,wave=data
    stream=read(NAME)['files']
    encoded=A/model/'crowd_encode'
    decoded=A/model/'crowd_decode'
    archive=read(encoded/'complete.json')['archive']
    by_target={}
    counts=dict(same_feature=0,same_file=0,total=0,changed=0,changed_swap=0)
    for key,c in v.items():
        a=written[key]
        assert a['wave']==c['wave']==stream[key]['wave']
        assert features[key]['other']==wave[key]['other']==swap[key]
        assert set(a['codes'])==set(features[key]['codes'])==set(CODES)
        assert set(wave[key]['codes'])=={'opus'}
        enc=json.loads(gzip.decompress((encoded/(key+'.json.gz')).read_bytes()))
        assert enc['frames']==a['frames']
        counts['same_feature']+=int(a['features']==enc['features'])
        counts['same_file']+=int(a['codes']['frame']['file']==archive[key])
        spec=stream[key]['codes'][model]
        w=wave[key]['codes']['opus']
        assert w['pcm']==spec['pcm'] and w['file']==spec['file']
        for k in ALL:
            if k=='opus':continue
            z=a['codes'][k]
            assert z['file']==features[key]['codes'][k]['file'] and z['bytes']==SIZES[model]
            if cache:
                p=path(model,key,k)
                assert sha(p)==z['file'] and p.stat().st_size==SIZES[model]
                from adaptive import layout
                if k!='frame':
                    info=layout(p.read_bytes(),SIZES[model]//8)[0]
                    assert info['rank']==z['rank'] and info['frames']==a['frames']
                else:assert int.from_bytes(p.read_bytes()[-2:],'little')==a['frames']
        assert len({x['file'] for x in a['codes'].values()})==3
    assert len({written[key]['codes'][k]['file'] for key in v for k in CODES})==198*3
    for key,c in v.items():
        bits=c['bits']
        other=swap[key]
        enc=json.loads(gzip.decompress((encoded/(key+'.json.gz')).read_bytes()))
        dec=json.loads(gzip.decompress((decoded/(key+'.json.gz')).read_bytes()))['scores']
        old=np.array(enc['scores']['matched'])
        scores=dict(matched=old)
        previous={'own':np.array(dec['direct'])[None] if model=='dasheng' else np.array(dec['cross'])[:,IDX,IDX],
            'other':np.array(dec['swap_direct'])[None] if model=='dasheng' else np.array(dec['swap_rebind'])}
        for name in ALL:
            files=wave if name=='opus' else features
            # An exchanged prediction for question key comes from its mate with key's prompts.
            for prefix,src,question in (('',key,'own'),('swap_',other,'other')):
                u=np.asarray(files[src]['codes'][name]['answers'][question])
                assert u.shape==(6 if model=='qwen' else 1,4,2,2) and np.isfinite(u).all()
                scores[prefix+name]=invariant(u)
                if name=='frame':
                    ref=previous[question]
                    if question=='own':counts['total']+=int(pred(ref).size)
                    counts['changed' if question=='own' else 'changed_swap']+=int(np.count_nonzero(pred(ref)!=pred(u)))
        by_target[key]=scores
    return by_target,counts


def verdict(summary,contrasts,k,mode):
    def low(against,field='redirect_pair'):
        return contrasts[k+'-'+against][field][mode][0]
    lim=dict(new=low('matched'),old=low('matched','match_pair'),single=summary[k]['redirect'][mode][0],
             text=low('text'),exchanged=low('swap_'+k))
    return dict(lower=lim,passed=lim['new']>0 and lim['old']>=-5 and lim['single']>50
                           and lim['text']>0 and lim['exchanged']>0)


def report(m,lock,cache):
    plan=read(PLAN)
    v,swap=rows()
    policy=plan['policy'][m]
    prev=read(A/m/'crowd_results.json')
    assert prev['stamp']==stamp()
    earlier=prev['subsets']['primary']
    archive,_=observations(m,stamp(),read(A/'crowd.json'),cache)
    scores,counts=inputs(m,lock,cache)
    labels=[min(k,swap[k]) for k in v]
    draw=Clusters(labels,plan['bootstrap'])
    assert len(set(labels))==99 and len(labels)==198
    counts_by_clip={}
    for key,c in v.items():
        record={k:scoring(z,c['bits']) for k,z in scores[key].items()}
        record.update(text=archive[key]['text'],earlier=archive[key][policy])
        counts_by_clip[key]=record
        for field in FIELDS:
            assert np.array_equal(record['matched'][field],archive[key]['matched'][field])
        for name,z in record.items():
            if name!='matched':assert np.array_equal(z['match_pair'],z['redirect_pair'])
    data={k:{f:np.stack([z[k][f] for z in counts_by_clip.values()]) for f in FIELDS}
          for k in next(iter(counts_by_clip.values()))}
    summary={k:{f:draw.ci(x) for f,x in seq.items()} for k,seq in data.items()}
    for k,p in [('earlier',policy),('matched','matched'),('text','text')]:
        assert summary[k]==earlier['summary'][p]
    delta={}
    for name in ALL:
        for ref in ['matched','text','swap_'+name,'earlier']+(['uniform','frame','opus'] if name=='adaptive' else []):
            delta[name+'-'+ref]={f:draw.ci(data[name][f]-data[ref][f]) for f in FIELDS}
    decisions={}
    for mode in ('groups','crossed'):
        checks={k:verdict(summary,delta,k,mode) for k in ALL}
        wins={k:delta['adaptive-'+k]['redirect_pair'][mode][0]>0 for k in ('frame','uniform','opus')}
        previous=earlier['tests'][policy][mode]
        repair=bool(checks['adaptive']['passed'] and wins['frame'] and previous['lower']['old']< -5
                     and checks['frame']['lower']['old']< -5)
        decisions[mode]=dict(checks=checks,above=wins,repair=repair,
             near_opus=delta['adaptive-opus']['redirect_pair'][mode][0]>=-5)
    b,f,h=[np.stack([pair_hits(scores[key][k],v[key]['bits']) for key in v])
           for k in ('matched','frame','adaptive')]
    restored=recovery(b,f,h,draw)
    assert restored['effects']['full']==delta['adaptive-frame']['match_pair']
    result=dict(plan=lock,policy=policy,model=m,n=198,clusters=99,
        manifests={s:sha(location(m,s)/'complete.json') for s in STEPS},reference=sha(A/m/'crowd_results.json'),
        replay=counts,summary=summary,contrasts=delta,tests=decisions,restored=restored)
    print(m,'original, Frame, constant, adaptive, Opus',
        {k:round(summary[k]['match_pair']['mean'],3) for k in ('matched',*ALL)})
    print('Adaptive',decisions['groups'],restored['counts'])
    save(A/m/'natural_results.json',result)
    return result


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    cache='--cache' in sys.argv
    verify(cache)
    token=tag()
    reports={m:report(m,token,cache) for m in MODELS}
    checks={}
    for mode in ('groups','crossed'):
        checks[mode]={k:all(r['tests'][mode]['checks'][k]['passed'] for r in reports.values()) for k in ALL}
        checks[mode]['qwen_repair']=reports['qwen']['tests'][mode]['repair']
    assert token==tag()
    save(A/'natural_checks.json',dict(plan=token,tests=checks,files={m:sha(A/m/'natural_results.json') for m in MODELS}))
    print(checks)
