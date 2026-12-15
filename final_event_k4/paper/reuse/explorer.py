"""Build a local bilingual evidence viewer from decisions, with no embedded audio."""
from pathlib import Path
import gzip,sys,json,hashlib,os
import numpy as np
from first import S,K,D,A,MODELS,LABELS

# These modules use repository-relative paths. The build invokes this file from the project root.
sys.path.insert(0,str(A))
from worker import A as REUSE
from design import locked,SEEDS,read,sha
from measures import BITS,pred
from calibration import margins,adjust
from metrics import arms,independent
from bounds import replay
from retention_report import development
from retention import blocks,two


def trim(v):
    def short(x):return round(float(x),5)
    return [short(v['mean']),*(short(y) for y in v['groups'])]


def compressed(v):
    # One 16-bit integer per layout, recording and fit. Bit i*4+j is one for yes.
    x=pred(v)
    assert x.ndim==5 and x.shape[1:]==(4,4,4,2)
    bit=np.arange(16).reshape(4,4)
    mask=(x*(1<<bit[...,None])).sum((2,3))
    assert np.array_equal(x,((mask[:,:,None,None,:]>>bit[...,None])&1)!=0)
    return mask.tolist()


def source(row):
    return dict(q=row[0]['stems'],paths=['../../'+str(Path(r['path']).relative_to('final_event_k4')) for r in row],
                wav=[r['wave'][:12] for r in row])


def names(m):
    return dict(name=LABELS[MODELS.index(m)],method=read(A/'lock.json')['choices'][m]['method'],
        bytes=read(A/m/'frame_pca.json')['width']*8)


def pilot(m):
    # All decisions here are from an earlier pilot. Used only to check the interface during collection.
    from retention_report import original
    data=names(m)
    early=original(A/m/'development',32)
    fast=original(A/m/'pilot',32)
    data['mask']=[]
    for x,y in zip(early,fast):
        base=np.stack([r['full'] for r in x]).swapaxes(0,1)
        comp=np.stack([r['q4'] for r in x]).swapaxes(0,1)
        direct=independent(np.stack([r['q4']['direct'] for r in y])[None])
        data['mask'].append([compressed(z) for z in (base,comp,direct)])
    return data


def test_data(m,conf):
    data=names(m)
    methods=('matched','q4_early','rebind','direct')
    tag=locked()
    main=read(A/m/'results.json')
    assert main['lock']==tag
    records=[]
    for key,clips,enc,dec in replay().trials(m,conf,tag):
        if not key.startswith('familiar-'):continue
        z=arms(enc[::2],dec[::2])
        assert key==f'familiar-{len(records):02d}'
        records.append([compressed(z[k]) for k in ('matched','q4_early','direct')])
    assert len(records)==80
    data['mask']=records
    info=main['conditions']['familiar_seq']
    data['scores']={k:{t:trim(info['summary'][k][t]) for t in ('match_pair','redirect_pair','redirect')}
                    for k in methods}
    data['shift']={k:trim(info['contrasts'][data['method']+'-matched'][k])
                   for k in ('match_pair','redirect_pair')}
    data['pass']=info['tests']['policy']['groups']['passed']
    for k in methods:
        values=[]
        for record in records:
            old=record[{'matched':0,'direct':2}.get(k,1)]
            ok=[]
            for row in old:
                for j in range(4):
                    for i in ((0,1) if j>=2 else (2,3)):
                        for s,t in (((0,2),(1,3)) if j<2 else ((0,1),(2,3))):
                            for o in (0,1):
                                idx=(j if k=='rebind' else i)*4+j
                                ok.append(all((row[t0][o]>>idx)&1==BITS[t0,j] for t0 in (s,t)))
            values.append(np.mean(ok))
        assert abs(100*np.mean(values)-data['scores'][k]['redirect_pair'][0])<1.e-4
    attach_four(data,m)
    return data


def attach_four(data,m):
    scores=read(A/m/'robustness.json')['conditions']['familiar_seq']['all_four']
    data['four']={}
    for kind,key in [('matched','baseline'),(data['method'],'current')]:
        raw=np.asarray([r[{'matched':0,'rebind':1,'direct':2}[kind]] for r in data['mask']],dtype=np.int32)
        assert raw.shape==(80,1 if kind=='direct' else 6,4,2)
        hits=[]
        for first in range(4):
            hits.append(np.logical_and.reduce([
                ((raw >> (4*(j if kind=='rebind' else first)+j)) & 1)==BITS[None,None,:,j,None]
                for j in range(4)]))
        pairs=np.stack(hits)
        rates=[100*np.mean(pairs),100*np.mean(np.all(pairs,axis=-1))]
        assert np.allclose(rates,[scores[key+suffix]['mean'] for suffix in ('','_strict')],rtol=0,atol=1.e-9)
        data['four'][kind]=[round(float(x),6) for x in rates]


def choices(m,preview):
    plan=read(A/'budget_lock.json')[m]
    validation=read(A/m/'retention.json') if not preview else None
    costs=read(A/'storage.json')['models'][m]['profiles']
    b,rows=development(m)
    a=two(b)
    available={}
    for k,c in rows.items():
        raw=two(np.broadcast_to(c,b.shape))
        slots=np.stack([a,raw],1)
        val=plan['table'][k]
        assert (a-raw).max(1).sum()==val['counts']['worst']
        allocation=costs[k.split('_')[1]]['profiles']['full']
        q=dict(slots=slots.tolist(),shared=allocation['shared_bytes'],minimum=allocation['break_even'],u=round(val['U'],5),d=round(val['d'],5),loss=round(val['loss'],5))
        if validation:
            t=validation['table'][k]
            q.update(old=trim(t['delta_old']),new=trim(t['delta_new']),p=round(t['paired'],5),
                     passed=t['passes']['groups'],test_u=round(t['U'],5))
        available[k]=q
    return dict(selected=plan['choices']['worst'],rows=available)


def complete_cost(m,preview):
    from total_design import spec
    cfg=spec(m)
    info=read(A/'collection_files.json')['models'][m][cfg['codec']]
    assert info['total_bytes']==info['shared_bytes']+info['record_bytes']*320
    result=None
    if not preview:
        a=read(A/m/'total_results.json')
        assert a['archive']==info and a['method']==cfg['codec']
        result=dict(code=trim(a['summary']['code']['redirect_pair']),
            opus=trim(a['summary']['opus']['redirect_pair']),
            delta=trim(a['contrasts']['code-opus']['redirect_pair']))
    return dict(code=info,name=cfg['codec'],result=result)


def reduced_rate(m):
    data=read(A/m/'factor_results.json')
    t=read(A/m/'small_latency.json')
    measured=read(A/m/'small_time.json')['measurements']
    assert t['source']==sha(A/m/'small_time.json') and t['read']==data['rule']
    a,b=map(data['conditions'].__getitem__,('familiar','unseen'))
    assert a['small']==b['small']==t['selected']+'_8'
    out={}
    for k in ('frame','pool','factor','opus'):
        key=k+'_8'
        values=None
        if k!='pool':
            values=[[v['write_ms'][k],v['read_ms'][k]] for v in measured]
            times=np.array(values)
            for h,v in t['projected_ms'].items():
                assert np.isclose(np.median(times[:,0]+int(h)*times[:,1]),v['total'][k]['median'])
        out[k]=dict(p=trim(a['summary'][key]['redirect_pair']),
            change=trim(a['contrasts'][key+'-matched']['match_pair']),
            passed=a['tests'][key]['groups']['passed'],times=values,
            unknown=trim(b['summary'][key]['redirect_pair']) if key in b['summary'] else None)
    return dict(rows=out,selected=t['selected'],bytes=t['bytes'],device=t['hardware'])


def cost(m):
    # Keep the paired times per development recording. A total for h questions
    # is a projection from one synchronized request, not a new benchmark.
    d=read(A/m/'latency_summary.json')
    r=read(A/m/'latency.json')
    assert d['source']==sha(A/m/'latency.json') and d['n']==len(r['measurements'])==128
    timing={}
    for name in ('matched','q4_direct','q4_rebind','opus_direct','opus_rebind','raw_direct','raw_rebind'):
        ingest='ingest_'+name.split('_')[0]
        values=[(row['service_ms'].get(ingest,0.),row['service_ms']['read_'+name]) for row in r['measurements']]
        a=np.array(values)
        for h in (1,2,4,8):
            estimate=float(np.median(a[:,0]+h*a[:,1]))
            assert np.isclose(estimate,d['projected_total_ms'][name][str(h)]['median'])
        timing[name]=values
    compact=read(A/m/'compact_comparison.json')
    saved=read(A/m/'controls.json')
    short=read(A/m/'position_results.json')
    assert compact['policy']==saved['policy']==short['policy']==d['selected']
    table={}
    for k in ('direct','rebind'):
        table[k]=[]
        for div in (1,2,4,8):
            key=str(div)+'_'+k
            code='code'+key
            opus='opus'+key
            table[k].append(dict(div=div,feature=trim(compact['summary'][code]['redirect_pair']),
                opus=trim(compact['summary'][opus]['redirect_pair']),
                gain=trim(compact['contrasts'][code+'-'+opus]['redirect_pair'])))
    length=int(d['dimensions']['frames']['median'])
    positions=[]
    for name,record in short['tests'].items():
        size=length if name=='full' else int(name.split('_')[-1])
        positions.append(dict(length=size,name=name,selected=short['winner']==name,
             median=round(short['costs']['read_ms'][name]['median'],3),
             passed=record['groups']['passed'],p=trim(short['summary'][name]['redirect_pair']),
             change=trim(short['contrasts'][name+'-matched']['match_pair'])))
    return dict(hardware=d['hardware'],frames=length,service=timing,rates=table,small=reduced_rate(m),
                positions=sorted(positions,key=lambda v:v['length']),
                speed_device=short['costs']['hardware'])


def build(preview=False):
    assert Path.cwd()==S.parents[2] and REUSE.resolve()==A
    conf=read(A/'lock.json')
    if preview:
        groups=read(D/'mixtures.json')['FSD'][:32]
    else:
        groups=read(A/'rendered.json')['familiar']
    stimuli=[source(row['clips'][::2]) for row in groups]
    from envelopes import verify
    for group,series in zip(stimuli,verify(preview),strict=True):
        group['segments']=[[k[:10] for k in r] for r in series['segments']]
        group['bars']=series['bars']
    models={}
    for m in MODELS:
        models[m]=pilot(m) if preview else test_data(m,conf)
        if not preview:models[m]['cost']=cost(m)
        assert len(models[m]['mask'])==len(stimuli)
        if not preview or (A/'budget_lock.json').is_file():
            models[m]['budget']=choices(m,preview)
            if not preview or (A/'collection_files.json').is_file():
                models[m]['library']=complete_cost(m,preview)
            if (A/'audit_dev.json').is_file():
                from audit_view import example
                models[m]['audit']={phase:example(m,phase) for phase in (['dev'] if preview else ['dev','test'])}
    payload=dict(pilot=preview,models=models,groups=stimuli,seeds=list(SEEDS),tag=sha(A/'lock.json')[:12])
    if not preview:
        from human_examples import attach
        attach(payload)
        from aggregate_view import attach as attach_aggregate
        attach_aggregate(payload)
    if not preview or '--diagnostic' in sys.argv:
        from threshold_view import attach as attach_scores
        attach_scores(payload,preview)
        from recovery_view import attach as attach_recovery
        attach_recovery(payload,preview)
        from prefix_view import attach as attach_prefix
        attach_prefix(payload)
        from suffix_view import attach as attach_suffix
        attach_suffix(payload)
        if not preview:
            from mixed_view import attach as attach_mixed
            attach_mixed(payload)
            from answer_view import attach as attach_words
            attach_words(payload)
    raw=json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    html=(S/'viewer.html').read_text()
    assert html.count('@@EVIDENCE@@') == html.count('/*@@ANSWERS@@*/') == 1
    html=html.replace('/*@@ANSWERS@@*/',(S/'answer_panel.tpl').read_text())
    dest=(S/'build' if preview else S)/'explorer.html'
    dest.write_text(html.replace('@@EVIDENCE@@',raw))
    print('Viewer',dest.name,dest.stat().st_size,'bytes',len(groups),'groups, pilot',preview)


if __name__=='__main__':build('--dev' in sys.argv)
