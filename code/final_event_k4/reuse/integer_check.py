"""Independent check of transfer and Clotho-AQA primary endpoints.

Use only recorded choices, integer success counts, integer bootstrap multiplicities
and linear interpolation of exact order statistics. No study imports or GPU.
"""
import gzip
import itertools
import json
import os
from pathlib import Path
import sys
import numpy as np

A=Path(__file__).resolve().parent
Q=np.arange(4)
FIELDS=('match_pair','redirect_pair','redirect')


def read(p):
    return json.loads(p.read_bytes())


def record(root,stage,key):
    p=root/stage/(key+'.json.gz')
    obj=json.loads(gzip.decompress(p.read_bytes()))
    assert obj['key']==key
    return obj


def decisions(logits):
    z=np.asarray(logits)
    assert z.shape[-2:]==(2,2) and np.isfinite(z).all()
    # Equal scores select the first token. Yes comes first in just one layout.
    y=np.stack((z[...,0,0]>=z[...,0,1],z[...,1,1]>z[...,1,0]),axis=-1)
    if y.ndim==2:y=y[None]
    if y.ndim==3:y=y[:,None,:,:]
    assert y.shape[0] in (1,6) and y.shape[2:]==(4,2)
    return np.broadcast_to(y,(6,4,4,2))


def check(label,groups,plan,report,fields=FIELDS):
    n=len(groups)
    assert n in (16,40,42,82,99,64,128) and plan['n']==20000
    def draw(key,size):
        rng=np.random.default_rng(plan[key])
        return rng.multinomial(size,[1/size]*size,20000)
    rows,cols=draw('groups',n),draw('seeds',6)
    table={k:np.stack([g[k] for g in groups]) for k in groups[0]}
    assert all(a.shape==(n,len(fields),6) and a.dtype==np.int64 for a in table.values())
    assert all(a.min()>=0 and a.max()<=64 for a in table.values())
    assert set(report['summary'])==set(table)
    scale=100/(n*6*64)
    def interval(v):
        assert v.shape==(20000,) and v.dtype==np.int64
        t=sorted(map(int,v))
        # Quantiles at 499.975 and 19499.025 on the zero-indexed scale.
        return [(t[499]+39*t[500])*scale/40,(39*t[19499]+t[19500])*scale/40]
    count=0
    for category in ('summary','contrasts'):
        for key,ref in report[category].items():
            if category=='summary':
                a=table[key]
            else:
                i,j=key.split('-')
                a=table[i]-table[j]
            for t,f in enumerate(fields):
                data=a[:,t]
                hits=rows@data
                stats={'mean':int(data.sum())*scale,'groups':interval(hits.sum(1)),
                       'crossed':interval((hits*cols).sum(1))}
                for name,value in stats.items():
                    assert np.allclose(value,ref[f][name],atol=2e-10,rtol=0),(label,key,f,name,value,ref[f])
                count+=1
    print(label,n,'sampling units,',count,'estimates and both pairs of endpoints verified')


def human(root,again):
    population=read(A/'crowd.json')
    swap=population['swaps']
    meta={c['key']:c for c in population['recordings'] if c['key'] in swap}
    assert len(meta)==198 and all(k!=v and swap[v]==k for k,v in swap.items())
    original=read(root/'crowd_results.json')['subsets']['primary']
    report=read(root/'natural_results.json') if again else original
    def one(k):
        x=record(root,'crowd_encode',k)['scores']
        d=record(root,'crowd_decode',k)['scores']
        mask=dict(matched=decisions(x['matched']),text=decisions(x['text']))
        frame=decisions(d['cross']) if root.name=='qwen' else decisions(d['direct'])
        if again:
            mask['earlier']=np.broadcast_to(frame[:,Q,Q][:,None],frame.shape)
            for name,key,slot in (('',k,'own'),('swap_',swap[k],'other')):
                for s in ('natural_read','natural_opus'):
                    c=record(root,s,key)['result']
                    assert c['other']==swap[key]
                    for code,z in c['codes'].items():
                        mask[name+code]=decisions(z['answers'][slot])
        else:
            mask.update(full=decisions(x['full']),q4_early=decisions(d['cross']))
            for name,source in [('rewrite','matched'),('rebind','q4_early')]:
                mask[name]=np.broadcast_to(mask[source][:,Q,Q][:,None],frame.shape)
            for name in ('direct','swap_direct','swap_rebind'):mask[name]=decisions(d[name])
        counts={}
        bits=meta[k]['bits']
        for name,z in mask.items():
            v=np.zeros((3,6),dtype=np.int64)
            for w,y,b in itertools.permutations(range(4),3):
                if bits[y] and not bits[b]:
                    v[0]+=2*(z[:,y,y]&~z[:,b,b]).sum(1)
                    v[1]+=2*(z[:,w,y]&~z[:,w,b]).sum(1)
                    v[2]+=z[:,w,y].sum(1)+(~z[:,w,b]).sum(1)
            counts[name]=v
        return counts
    data=[]
    for k in sorted(swap):
        if k<swap[k]:
            a,b=one(k),one(swap[k])
            data.append({name:z+b[name] for name,z in a.items()})
    check(root.name+(' human retest' if again else ' human'),data,read(A/'natural_plan.json')['bootstrap'],report)



def field(root):
    cfg=read(A/'field_plan.json')
    pop=read(A/'field.json')
    clips={r['key']:r for r in pop['recordings']}
    swap=pop['swaps']
    report=read(root/'field_results.json')
    t=cfg['threshold'][root.name]
    def one(k):
        bits=clips[k]['bits']
        z=record(root,'field_write',k)['result']['scores']
        out={name:decisions(a) for name,a in z.items()}
        extra={}
        for prefix,src,slot in (('',k,'own'),('swap_',swap[k],'other')):
            logits={}
            for s in ('field_read','field_opus'):
                block=record(root,s,src)['result']
                assert block['other']==swap[src]
                for code,r in block['codes'].items():
                    logits[code]=np.asarray(r['answers'][slot])
            half=logits['half']
            ask=np.ptp(half,axis=-1)<t
            # Reconstruct selected choices from each option order before counting pairs.
            selected=np.where(ask[...,None],logits['adaptive'],half)
            for code,r in dict(**logits,selective=selected).items():
                out[prefix+code]=decisions(r)
            if prefix:continue
            action=np.broadcast_to(ask,(6,4,2))
            moved=out['adaptive'][:,0]!=out['half'][:,0]
            error=out['adaptive'][:,0]!=out['selective'][:,0]
            n=sum(action[:,i] for i in range(4))
            h=sum(moved[:,i] for i in range(4))
            # One file contributes 32 scaled units per fit. The random count has
            # denominator four and is represented exactly in those units.
            extra['fetch']=4*n.sum(1)
            extra['saved']=16-extra['fetch']//2
            extra['half_drift']=4*h.sum(1)
            extra['drift']=4*error.sum((1,2))
            extra['oracle']=4*np.maximum(h-n,0).sum(1)
            extra['random']=(h*(4-n)).sum(1)
            extra['over_random']=extra['random']-extra['drift']
            extra['exposed']=2*sum((error[:,i]|error[:,j]).sum(1)
              for w,i,j in itertools.permutations(range(4),3) if bits[i] and not bits[j])
        counts={}
        for key,choices in out.items():
            v=np.zeros((3,6),dtype=np.int64)
            for w,y,b in itertools.permutations(range(4),3):
                if bits[y] and not bits[b]:
                    v[0]+=2*(choices[:,y,y]&~choices[:,b,b]).sum(1)
                    v[1]+=2*(choices[:,w,y]&~choices[:,w,b]).sum(1)
                    v[2]+=choices[:,w,y].sum(1)+(~choices[:,w,b]).sum(1)
            counts[key]=v
        return counts,extra
    units,stats=[],[]
    for k in sorted(swap):
        if k>=swap[k]:continue
        (a,x),(b,y)=one(k),one(swap[k])
        units.append({name:z+b[name] for name,z in a.items()})
        stats.append({name:z+y[name] for name,z in x.items()})
    label=root.name+' independent human'
    check(label,units,cfg['bootstrap'],report)
    # Eight nonnegative rates plus the signed random-minus-selective contrast.
    targets=[('fetch','saved','drift'),('half_drift','exposed','oracle'),('random','drift','exposed')]
    def block(z):
        result={str(j):np.stack([z[name] for name in seq]) for j,seq in enumerate(targets)}
        result['control']=np.stack([z['drift'],z['drift'],z['exposed']])
        return result
    def refs(seq):return {f:report['transfer'][k] for f,k in zip(FIELDS,seq)}
    ref={str(i):refs(v) for i,v in enumerate(targets)}
    ref['control']=refs(('drift','drift','exposed'))
    def zero():return dict(mean=0.,groups=[0.,0.],crossed=[0.,0.])
    contrast=dict(match_pair=report['transfer']['over_random'],redirect_pair=zero(),redirect=zero())
    check(label+' efficiency',[block(z) for z in stats],cfg['bootstrap'],
          dict(summary=ref,contrasts={'2-control':contrast}))


def replies(root,previous=False):
    """Read the raw strings afresh. One vote per query, exactly 32 units per recording."""
    import unicodedata
    names='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty'.split()
    def normalize(s):
        s=unicodedata.normalize('NFKC',s).casefold()
        words=''.join(ch if ch.isalnum() else ' ' for ch in s).split()
        if len(words)==1 and words[0] in names:return str(names.index(words[0]))
        return ' '.join(words)
    gold=read(A/'open_references.json')['answers']
    if previous:
        swap=read(A/'crowd.json')['swaps']
        reports={'original':read(root/'open_results.json')['subsets']['primary']}
        parts={'original':'c'}
        plan=read(A/'lock.json')['bootstrap']
    else:
        gold.update(read(A/'reply_annotations.json')['labels'])
        cfg=read(A/'reply_plan.json')
        swap=cfg['swap']
        parts=cfg['study']
        plan=cfg['bootstrap']
        report=read(root/'reply_results.json')
        reports=report['conditions']
    outcomes={}
    def words(k):
        if k[0]=='c':src=record(root,'open_baseline',k)['outputs']
        else:src=record(root,'reply_write',k)['result']['outputs']
        if previous:
            src.update(record(root,'open_read',k)['outputs'])
        else:
            src.pop('rewrite',None)
            for stage in ('reply_read','reply_opus'):
                src.update(record(root,stage,k)['result']['outputs'])
        out={}
        for code,items in src.items():
            ok=[]
            for j,v in enumerate(items):
                valid={normalize(q) for q in gold[k][j%2]}
                assert '' not in valid
                ok.append(normalize(v['text']) in valid)
            r=len(ok)
            assert r in (2,12,48)
            out[code]=np.broadcast_to(np.array(ok).reshape(1 if r==2 else 6,4 if r==48 else 1,2),(6,4,2))
        return out
    for k in swap:outcomes[k]=words(k)
    def grouped(ids,totals):
        out=[]
        for k in sorted(ids):
            other=swap[k]
            if other<k:continue
            assert other!=k and other in ids and swap[other]==k
            x=totals(k)
            y=totals(other)
            out.append({name:(v+y[name])[None] for name,v in x.items()})
        assert 2*len(out)==len(ids)
        return out
    def correct(k):return {a:4*hits.sum((1,2)) for a,hits in outcomes[k].items()}
    for key,prefix in parts.items():
        ids=[k for k in swap if k[0] in prefix]
        check(root.name+' generated '+key,grouped(ids,correct),plan,reports[key],('any',))
    if previous:return
    # Reconstruct the joint endpoint by enumerating the two layouts and both word targets.
    data={r['key']:r for r in read(A/'field.json')['recordings']}
    threshold=read(A/'field_plan.json')['threshold'][root.name]
    def joint(k):
        bits=data[k]['bits']
        val=record(root,'field_write',k)['result']['scores']
        scores={('full' if n=='native' else n):decisions(a) for n,a in val.items()}
        for before,source,which in (('',k,'own'),('swap_',swap[k],'other')):
            row=record(root,'field_read',source)['result']['codes']
            for code in ('frame','adaptive'):scores[before+code]=decisions(row[code]['answers'][which])
            half=np.asarray(row['half']['answers'][which])
            take=np.ptp(half,axis=-1)<threshold
            if len(take)==1:take=np.broadcast_to(take,(6,4,2))
            scores[before+'selective']=np.where(take[:,None],scores[before+'adaptive'],decisions(half))
        obs={}
        for method,ans in scores.items():
            w=outcomes[k][method.replace('selective','adaptive')]
            tot=np.zeros(6,dtype=np.int64)
            for i,j,l in itertools.permutations(range(4),3):
                if bits[j] and not bits[l]:
                    for layout in range(2):
                        for prompt in range(2):
                            tot+=ans[:,i,j,layout]&~ans[:,i,l,layout]&w[:,i,prompt]
            obs[method]=tot
        return obs
    info=report['combined']
    wrapped=dict(summary=info['summary'],contrasts={k:{'joint':v} for k,v in info['contrasts'].items()})
    check(root.name+' three replies',grouped(data,joint),plan,wrapped,('joint',))


def sounds(root,method):
    study=method.endswith('_development')
    if study:
        results={'unseen':read(root/(method+'.json'))}
        waves={'unseen':read(A/'rendered.json')['unseen'][:16]}
        stages=['adaptive_dev']
        plan=read(A/'lock.json')['bootstrap']
        if method=='prefix_development':
            stages.append('prefix_dev')
            plan=read(A/'prefix_plan.json')['boot']
    else:
        results=read(root/(method+'_results.json'))['conditions']
        waves=read(A/'reserve_waves.json')['parts']
        stages=['reserve_write','reserve_read']
        stages+=['short_prefix','short_wave'] if method=='prefix' else ['reserve_opus']
        plan=read(A/'followup_plan.json')['bootstrap']
    for part,items in waves.items():
        data=[]
        gate=method.startswith('prefix')
        if gate:
            plan2=read(A/'suffix_plan.json')
            t=plan2['models'][root.name]['threshold']
            f='suffix_development.json' if study else 'suffix_results.json'
            meta=read(root/f)['conditions']['development' if study else part]
        for i,group in enumerate(items):
            g=part+(f'-{i:02d}' if study else f'-{i:03d}')
            rows=[record(root,s,g)['clips'] for s in stages]
            clips=[v for v in group['clips'] if v['timing']=='seq']
            pairs=[set(c['slots']) for c in clips]
            assert len(pairs)==4 and all([int(q in p) for q in Q]==c['bits'] for p,c in zip(pairs,clips,strict=True))
            answers=[]
            for j,c in enumerate(clips):
                logits={}
                for r in rows:
                    assert r[j]['source' if study else 'wave']==c['wave']
                    logits.update(r[j]['answers'])
                diag=decisions(logits['matched'])[:,Q,Q]
                sample={'rewrite':np.broadcast_to(diag[:,None],(6,4,4,2))}
                for k in results[part]['summary']:
                    if k!='rewrite':sample[k]=decisions(logits[k])
                if gate:
                    short='planes2' if study else 'planes'
                    z=np.asarray(logits[short])
                    need=(np.ptp(z,axis=-1)<t)[:,None]
                    sample['selective']=np.where(need,sample['adaptive'],sample[short])
                answers.append(sample)
            values={k:np.zeros((3,6),dtype=np.int64) for k in answers[0]}
            for pos,neg in itertools.permutations(range(4),2):
                if len(pairs[pos]&pairs[neg])!=1:continue
                target,=pairs[pos]-pairs[neg]
                for k,v in values.items():
                    a,b=answers[pos][k],answers[neg][k]
                    v[0]+=4*(a[:,target,target]&~b[:,target,target]).sum(1)
                    for initial in set(Q)-(pairs[pos]^pairs[neg]):
                        v[1]+=2*(a[:,initial,target]&~b[:,initial,target]).sum(1)
                        v[2]+=a[:,initial,target].sum(1)+(~b[:,initial,target]).sum(1)
            data.append(values)
        if gate:
            extra=[{k:(row['planes2'] if study and k=='planes' else row[k]) for k in meta['task']['summary']}
                   for row in data]
            check(root.name+' suffix '+part,extra,plan2['bootstrap'],meta['task'])
            for row in data:del row['selective']
        check(root.name+' '+method+' '+part,data,plan,results[part])


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    for m in ('qwen','dasheng'):
        if '--open' in sys.argv or '--replies' in sys.argv or not sys.argv[1:]:
            replies(A/m,True)
            if '--open' in sys.argv:continue
            replies(A/m)
            if '--replies' in sys.argv:continue
        if '--field' in sys.argv:
            field(A/m)
            continue
        if not sys.argv[1:]:field(A/m)
        if '--transfer' not in sys.argv:human(A/m,False)
        if '--human' not in sys.argv:
            sounds(A/m,'adaptive_development')
            sounds(A/m,'prefix_development')
        if '--earlier' in sys.argv:continue
        if '--transfer' not in sys.argv:human(A/m,True)
        if '--human' in sys.argv:continue
        sounds(A/m,'followup')
        if (A/'prefix_confirm.json').is_file():sounds(A/m,'prefix')
