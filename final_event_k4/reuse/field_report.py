"""Replay the committed natural transfer test, including both exchange directions."""
import collections
import gzip
import json
import os
import sys
import numpy as np
from worker import A
from design import MODELS,read,save,sha
from sources import digest
from crowd_report import Clusters,invariant,scoring,FIELDS
from nat_report import verdict
from measures import pred
from suffix_report import request
from field_design import CODES,STEPS,PLAN,tag,location,job
from field_data import SIZES,rows,path,verify,WAVES,DATA

ALL=CODES+('opus','selective')
KINDS=('groups','crossed')


def transfer(action,changed,bits):
    # k and h are computed separately for each writer fit and option order.
    assert action.shape==changed.shape and action.shape[1:]==(4,2)
    assert action.dtype==changed.dtype==bool
    missed=changed&~action
    k=action.sum(1)
    h=changed.sum(1)
    expected=(h*(4-k)/4).mean(-1)/4
    best=np.maximum(0,h-k).mean(-1)/4
    def rate(v):return v.mean((1,2))
    d=rate(missed)
    budget=rate(action)
    assert np.all(best<=d) and np.all(best<=expected) and np.all(d<=rate(changed))
    # Each yes/no target pair occurs twice among the eight omitted-prompt triples.
    pairs=[missed[:,y]|missed[:,n] for y,b in enumerate(bits) if b
           for n,c in enumerate(bits) if not c]
    assert len(pairs)==4 and sum(bits)==2
    exposed=np.stack(pairs).mean((0,2))
    assert np.all(d<=exposed) and np.all(exposed<=2*d)
    return dict(fetch=budget,saved=(1-budget)/2,half_drift=rate(changed),drift=d,
                random=expected,oracle=best,over_random=expected-d,exposed=exposed)


def evaluate_pair(half,full,bits,threshold):
    action=request(half,threshold)
    selected=np.where(action[...,None],full,half)
    diff=pred(half)!=pred(full)
    assert np.array_equal(pred(selected)!=pred(full),diff&~action)
    rates=transfer(action,diff,bits)
    for field in FIELDS:
        delta=scoring(invariant(selected),bits)[field]-scoring(invariant(full),bits)[field]
        assert np.all(abs(delta)<=rates['exposed' if field.endswith('pair') else 'drift']+1.e-12)
    return selected,rates


def access(m,stage,lock,keys):
    folder=location(m,stage)
    meta=read(folder/'complete.json')
    assert meta['job']==job(m,stage,lock) and len(meta['files'])==len(keys)
    result={}
    for name,sig in meta['files'].items():
        p=folder/name
        assert sha(p)==sig
        obj=json.loads(gzip.decompress(p.read_bytes()))
        k=obj['key']
        assert k+'.json.gz'==name and obj['job']==meta['job'] and k not in result
        if stage=='write':assert obj['result']['archive']==meta['archive'][k]
        result[k]=obj['result']
    assert set(result)==set(keys)
    return result


def packets(m,k,spec,cache):
    for name,z in spec['codes'].items():
        size=SIZES[m]//(2 if name=='half' else 1)
        assert z['bytes']==size
        if cache:
            raw=path(m,k,name).read_bytes()
            assert digest(raw)==z['file'] and len(raw)==size
            if name=='frame':
                assert int.from_bytes(raw[-2:],'little')==spec['frames']
            else:
                import progressive as pc
                width=SIZES[m]//8
                info=pc.describe(raw,width)
                assert info['mode']=='planes' and info['rank']==z['rank'] and info['frames']==spec['frames']
                if name=='adaptive':
                    assert digest(pc.original(raw,width))==spec['original']
                    assert raw[:size//2]==path(m,k,'half').read_bytes()


def guard(m,lock,cache):
    clips,swap=rows()
    write,features,wave=[access(m,s,lock,clips) for s in STEPS]
    streams=read(WAVES)['files']
    seen=set()
    for k,c in clips.items():
        a=write[k]['archive']
        assert a['wave']==c['wave']==streams[k]['wave']
        assert features[k]['other']==wave[k]['other']==swap[k]
        assert set(a['codes'])==set(features[k]['codes'])==set(CODES)
        assert set(wave[k]['codes'])=={'opus'}
        spec=streams[k]['codes'][m]
        w=wave[k]['codes']['opus']
        assert w['pcm']==spec['pcm'] and w['file']==spec['file']
        assert w['frames']>0 and a['frames']>0
        for name,z in a['codes'].items():
            assert z['file']==features[k]['codes'][name]['file'] and z['file'] not in seen
            seen.add(z['file'])
        packets(m,k,a,cache)
    return write,features,wave


def question(m,k,c,other,write,features,wave,threshold):
    # The target prompts always belong to k. Swap the source, keeping k's prompts.
    enc=write[k]['scores']
    truth=c['bits']
    scores=dict(matched=np.asarray(enc['matched']))
    assert scores['matched'].shape==(6,4,4,2,2)
    for name in ('native','text'):
        scores[name]=invariant(np.asarray(enc[name])[None])
    for prefix,src,which in (('',k,'own'),('swap_',other,'other')):
        assert features[src]['other']==wave[src]['other']==(other if which=='own' else k)
        values={}
        for name in CODES+('opus',):
            source=wave if name=='opus' else features
            z=np.asarray(source[src]['codes'][name]['answers'][which])
            assert z.shape==(6 if m=='qwen' else 1,4,2,2) and np.isfinite(z).all()
            values[name]=z
        values['selective'],rates=evaluate_pair(values['half'],values['adaptive'],truth,threshold)
        if not prefix:efficiency=rates
        for name,z in values.items():scores[prefix+name]=invariant(z)
    result={name:scoring(z,truth) for name,z in scores.items()}
    for name,z in result.items():
        if name!='matched':
            assert np.array_equal(z['match_pair'],z['redirect_pair'])
            assert np.allclose(z['match'],z['redirect'])
    return result,efficiency


def check(metrics,mode,limits):
    v=dict(saved=metrics['saved'][mode][0],drift=metrics['drift'][mode][1],
           over_random=metrics['over_random'][mode][0])
    passing=(v['saved']>=limits['saved'] and v['drift']<=limits['drift'] and
             v['over_random']>limits['over_random'])
    return dict(endpoints=v,passed=passing)


def summarize(keys,swap,results,plan):
    labels=[min(k,swap[k]) for k in keys]
    assert set(collections.Counter(labels).values())=={2}
    draw=Clusters(labels,plan['bootstrap'])
    a,b=results[keys[0]]
    metrics={k:draw.ci(np.stack([results[i][1][k] for i in keys])) for k in b}
    data={k:{f:np.stack([results[i][0][k][f] for i in keys]) for f in FIELDS} for k in a}
    summary={k:{f:draw.ci(x) for f,x in seq.items()} for k,seq in data.items()}
    contrasts={}
    for name in ALL:
        against=['matched','text','swap_'+name,'native']
        if name in ('selective','adaptive'):against+=['frame','opus','half']
        if name=='selective':against+=['adaptive']
        for ref in against:
            contrasts[name+'-'+ref]={f:draw.ci(data[name][f]-data[ref][f]) for f in FIELDS}
    decisions={}
    for mode in KINDS:
        tests={k:verdict(summary,contrasts,k,mode) for k in ALL}
        efficient=check(metrics,mode,plan['limits'])
        passed=tests['selective']['passed'] and efficient['passed']
        decisions[mode]=dict(tests=tests,efficiency=efficient,passed=passed)
    return dict(n=len(labels),clusters=len(set(labels)),summary=summary,contrasts=contrasts,
                transfer=metrics,decisions=decisions)


def report(m,lock,cache):
    plan=read(PLAN)
    clips,swap=rows()
    records=guard(m,lock,cache)
    keys=sorted(clips)
    results={k:question(m,k,clips[k],swap[k],*records,plan['threshold'][m]) for k in keys}
    return dict(model=m,plan=lock,policy=plan['policy'][m],threshold=plan['threshold'][m],
                inputs={s:sha(location(m,s)/'complete.json') for s in STEPS},
                **summarize(keys,swap,results,plan))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    lock=tag()
    cache='--cache' in sys.argv
    verify(cache)
    data={m:report(m,lock,cache) for m in MODELS}
    checks={mode:all(v['decisions'][mode]['passed'] for v in data.values()) for mode in KINDS}
    for m,v in data.items():
        save(A/m/'field_results.json',v)
        print(m,'pairs',{k:round(z['redirect_pair']['mean'],2) for k,z in v['summary'].items()})
        print(m,v['decisions']['groups']['tests']['selective'],v['decisions']['groups']['efficiency'])
    print('Joint decision',checks,flush=True)
    save(A/'field_decision.json',dict(plan=lock,inputs=sha(DATA),models={m:sha(A/m/'field_results.json')
         for m in MODELS},**checks))
