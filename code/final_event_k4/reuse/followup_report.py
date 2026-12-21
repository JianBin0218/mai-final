"""Replay an isolated recording transfer study and the independent cross-check."""
from collections import defaultdict
import gzip
import hashlib
import io
import json
import os
import random
import sys
import numpy as np
from worker import A,D
from sources import sha,read,save,digest
from design import SEEDS,MODELS
from followup_design import (DRAWS,PARTS,PILOT,STAGES,TIME,groups,location,packet,job,
                             selection,specs,stamp)
from reserve_streams import NAME
from adaptive_report import verify_packet
from metrics import independent,summarize
from integrity import yes,recount
from latency_report import describe
from controls_report import mainstudy as study

MEASURES=('match_pair','redirect_pair','match','redirect','both_correct','S','agree_rewrite')
KINDS=('groups','crossed')


def conditions(m,cfg):
    return ['matched','rewrite',*cfg['features'],'opus']+(['full'] if m=='dasheng' else [])+(
            ['initial'] if cfg['initial'] else [])


def group_scores(m,cfg,rows,clips):
    """Keep fits separate. Use independent source substitution and name calculations too."""
    names=conditions(m,cfg)
    assert len(rows)==4 and all(set(r)==set(names)-{'rewrite'} for r in rows)
    bits=np.array([c['bits'] for c in clips],dtype=bool)
    out={}
    for name in names:
        if name=='rewrite':
            a=np.arange(4)
            z=independent(out['matched'][:,:,a,a])
        else:
            z=np.stack([row[name] for row in rows]).swapaxes(0,1)
            if name not in ('matched','initial'):
                z=independent(z)
        count=6 if name in ('matched','initial','rewrite') or m=='qwen' else 1
        assert z.shape==(count,4,4,4,2,2) and np.isfinite(z).all()
        out[name]=z
    if cfg['initial']:
        for j in range(4):
            assert np.array_equal(out['initial'][:,:,j,j],out['adaptive'][:,:,j,j])
    computed={}
    targets=defaultdict(dict)
    for name,z in out.items():
        result=summarize(z,out['rewrite'])
        p=yes(z.swapaxes(0,1))
        verify=recount(p,bits)
        assert all(np.array_equal(result[k],v) for k,v in verify.items())
        if name not in ('matched','initial'):
            assert np.array_equal(result['match_pair'],result['redirect_pair']) and np.all(result['S']==0)
        computed[name]={f:result[f] for f in MEASURES}
        correct=p==bits[:,None,None,:,None]
        for t,text in enumerate(clips[0]['stems']):
            # Each positive--negative pair keeps the other source unchanged.
            pair=[(i,j) for i in range(4) if bits[i,t] for j in range(4)
                  if not bits[j,t] and np.count_nonzero(bits[i]!=bits[j])==2]
            assert len(pair)==2
            hits=np.stack([correct[i,:,:,t]&correct[j,:,:,t] for i,j in pair])
            alt=[w for w in range(4) if w//2!=t//2]
            targets[text][name]=dict(match_pair=float(hits[:,:,t].mean()),
                                     redirect_pair=float(hits[:,:,alt].mean()))
        for field in ('match_pair','redirect_pair'):
            assert np.isclose(np.mean([r[name][field] for r in targets.values()]),result[field].mean())
    return computed,targets


def estimate(cfg,groups,by_name,config=DRAWS):
    table={k:{f:np.stack([r[k][f] for r in groups]) for f in MEASURES} for k in groups[0]}
    draw=study.Draws(len(groups),config)
    summary={k:{f:draw.estimate(v) for f,v in t.items()} for k,t in table.items()}
    tests={}
    comparisons=set()
    choice=cfg['method']
    for k in table:
        if k!='matched':comparisons.add((k,'matched'))
        if k!=choice:comparisons.add((choice,k))
        if k in (*cfg['features'],'opus'):
            comparisons.add((k,'full' if 'full' in table else 'rewrite'))
    if 'adaptive' in table:comparisons.add(('uniform','frame'))
    comparisons.add(('frame','opus'))
    diffs={f'{a}-{b}':{f:draw.estimate(table[a][f]-table[b][f]) for f in MEASURES}
                  for a,b in sorted(comparisons)}
    for name in [*cfg['features'],'opus']:
        tests[name]={ci:study.decision(summary,diffs,name,ci) for ci in KINDS}
    checks={}
    for ci in KINDS:
        improvement=choice=='adaptive' and diffs['adaptive-frame']['redirect_pair'][ci][0]>0.
        split=choice=='adaptive' and diffs['adaptive-uniform']['redirect_pair'][ci][0]>0.
        old=tests['frame'][ci]['passed']
        passed=tests[choice][ci]['passed']
        near=diffs[choice+'-opus']['redirect_pair'][ci][0]>=-5.
        wins=diffs[choice+'-opus']['redirect_pair'][ci][0]>0.
        checks[ci]=dict(pass_policy=passed,advances_over_frame=improvement,above_uniform=split,
                 repair=passed and improvement,changes_failure=passed and improvement and not old,
                 pass_opus=tests['opus'][ci]['passed'],within_five_of_opus=near,beats_opus=wins)
    fields=('match_pair','redirect_pair')
    targets={t:dict(groups=len(rows),rates={k:{f:float(100*np.mean([r[k][f] for r in rows]))
            for f in fields} for k in table}) for t,rows in sorted(by_name.items())}
    assert sum(t['groups'] for t in targets.values())==4*len(groups)
    macro={k:{f:float(np.mean([t['rates'][k][f] for t in targets.values()])) for f in fields} for k in table}
    return dict(n=len(groups),policy=choice,summary=summary,contrasts=diffs,tests=tests,checks=checks,
                named=targets,macro=macro)


def files(m,cfg,key,index,stages,c,opus,cache,diag):
    w,r,v=[stages[k]['clips'][index] for k in STAGES]
    assert w['wave']==r['wave']==v['wave']==opus['wave']==c['wave']
    assert v['packet']==opus[m]['packet'] and v['pcm']==opus[m]['pcm']
    assert set(w['files'])==set(r['files'])==set(cfg['features'])
    for k,h in w['files'].items():
        assert len(h['sha'])==64 and h['bytes']==cfg['size']
        assert h['sha']==r['files'][k]['sha'] and h['energy']>0 and h['sq_error']>=0
        a=diag[k]
        a['error'].append(h['sq_error']/h['energy'])
        a['same'].append(h['restored']==r['files'][k]['restored'])
        shape=h['shape']
        if k=='frame':
            assert shape is None
        else:
            assert shape['frames']==cfg['frames'] and shape['bytes']==cfg['size']
            a['rank'].append(shape['rank'])
            assert len(shape['left'])==len(shape['right'])==shape['rank']
            t,b=shape['frames'],shape['axes']
            assert b==(1280 if m=='qwen' else 3584)
            assert 8*cfg['size']==48+24*shape['rank']+shape['unused_bits']+t*sum(shape['left'])+b*sum(shape['right'])
        if cache:
            raw=packet(m,k,key,index).read_bytes()
            assert digest(raw)==h['sha']
            verify_packet(raw,m,k)
            if shape is not None:
                from adaptive import layout
                assert shape==layout(raw,len(raw)//8)[0]
    vals={}
    for item in (w,r,v):
        assert set(vals).isdisjoint(item['answers'])
        vals.update(item['answers'])
    return vals


def analyze(m,tag,check):
    cfg=specs()[m]
    meta={}
    pins={}
    for stage in STAGES:
        p=location(m,stage)/'complete.json'
        log=read(p)
        assert log['job']==job(m,stage,tag) and len(log['files'])==sum(PARTS.values())
        meta[stage]=log
        pins[stage]=sha(p)
    streams=read(NAME)['data']
    data={k:[] for k in PARTS}
    names={k:defaultdict(list) for k in PARTS}
    checks={k:defaultdict(lambda:defaultdict(list)) for k in PARTS}
    packets=set()
    for key,clips in groups():
        cohort=clips[0]['tag']
        stages={}
        for stage in STAGES:
            path=location(m,stage)/(key+'.json.gz')
            assert sha(path)==meta[stage]['files'][path.name]
            f=json.loads(gzip.decompress(path.read_bytes()))
            assert f['key']==key and f['job']==meta[stage]['job'] and len(f['clips'])==4
            stages[stage]=f
        receipt=meta['write']['receipts'][key]
        assert len(receipt)==4
        for i,x in enumerate(receipt):
            assert x['wave']==clips[i]['wave']
            assert set(x['files'])==set(cfg['features'])
            for k,values in x['files'].items():
                ref=stages['write']['clips'][i]['files'][k]
                assert values=={f:ref[f] for f in ('sha','bytes')}
                packets.add(ref['sha'])
        rows=[files(m,cfg,key,i,stages,c,streams[key][i],check,checks[cohort])
              for i,c in enumerate(clips)]
        measures,totals=group_scores(m,cfg,rows,clips)
        data[cohort].append(measures)
        for t,v in totals.items():names[cohort][t].append(v)
    result={}
    for k,n in PARTS.items():
        assert len(data[k])==n
        result[k]=estimate(cfg,data[k],names[k])
        result[k]['encoding']={method:dict(n=len(z['error']),loss=float(np.mean(z['error'])),
             identical=int(sum(z['same'])),rank=float(np.mean(z['rank'])) if z['rank'] else None)
             for method,z in checks[k].items()}
        assert len(result[k]['named'])=={'repeat':21,'novel':35}[k]
        print(m,k,cfg['method'],{name:round(v['redirect_pair']['mean'],3) for name,v in result[k]['summary'].items()})
        print(result[k]['checks']['groups'])
    save(A/m/'followup_results.json',dict(plan=tag,model=m,config=cfg,pins=pins,conditions=result,
         distinct_features=len(packets),records=768*len(cfg['features'])))
    return result


def timing(m,tag):
    cfg=specs()[m]
    path=A/m/'followup_time.json'
    run=read(path)
    assert run['plan']==tag and run['model']==m and run['settings']==cfg
    steps=list(dict.fromkeys(['frame',cfg['method'],'opus']))
    expected=4*1281*4096 if m=='qwen' and cfg['method']=='adaptive' else 0
    assert run['derived_bytes']==expected
    assert run['study']==steps and run['writer']==17 and run['warmup']==4
    assert run['seed']==TIME and run['init_ms']>=0.
    rng=random.Random(TIME)
    dev=[c for g in read(D/'mixtures.json')['FSD'][:32] for c in g['clips'][::2]]
    rng.shuffle(dev)
    rows=run['rows']
    assert len(rows)==len(dev)==128
    for i,c in enumerate(dev[:4]+dev,-4):
        a,b=steps[:],steps[:]
        rng.shuffle(a)
        rng.shuffle(b)
        if i<0:continue
        x=rows[i]
        assert x['wave']==c['wave'] and x['order']==[a,b] and x['layout']==(i//4)%2
        assert x['stem']==c['stems'][(i%4)^2]
        for k in steps:
            assert len(x['packets'][k])==64
            assert len(x['answers'][k])==2 and np.isfinite(x['answers'][k]).all()
    def analyze(t):
        assert t.shape==(128,len(steps)) and t.min()>0.
        out={k:describe(t[:,j]) for j,k in enumerate(steps)}
        j=steps.index(cfg['method'])
        for i,k in enumerate(steps):
            if i==j:continue
            delta=t[:,j]-t[:,i]
            out[cfg['method']+'-'+k]=dict(**describe(delta),faster=int((delta<0.).sum()))
        return out
    def values(name):return np.array([[x[name][k] for k in steps] for x in rows])
    w,r=values('write'),values('read')
    return dict(model=m,hash=sha(path),hardware=run['hardware'],n=len(dev),derived_bytes=expected,
                init_ms=run['init_ms'],write=analyze(w),read=analyze(r),
                projected={str(k):analyze(w+k*r) for k in (1,4,16)})


def main():
    tag=stamp()
    if '--original' in sys.argv:
        assert selection()==read(PILOT)
    models={m:analyze(m,tag,'--cache' in sys.argv) for m in MODELS}
    joint={}
    for k in PARTS:
        joint[k]={}
        for ci in KINDS:
            def both(field):
                return all(d[k]['checks'][ci][field] for d in models.values())
            joint[k][ci]=dict(qwen_repair=models['qwen'][k]['checks'][ci]['repair'],
                changes_qwen_failure=models['qwen'][k]['checks'][ci]['changes_failure'],
                method=both('pass_policy'),opus=both('pass_opus'),
                within_five=both('within_five_of_opus'),better=both('beats_opus'))
    print('Locked comparison',joint)
    times={m:timing(m,tag) for m in MODELS}
    assert stamp()==tag
    save(A/'followup_checks.json',dict(plan=tag,joint=joint,timing=times))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()
