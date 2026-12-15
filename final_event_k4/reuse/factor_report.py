"""Score secondary low-rate codes on the same draws and audit the blind choice."""
from collections import defaultdict
import gzip,hashlib,json,os,sys
import numpy as np
from worker import A,C,D
from design import MODELS,groups,read,save,sha
from sources import freeze
from metrics import arms,pred,independent,summarize
from factor_design import CHOICES,EXTRA,stamp,requests,profile
from factor import convert,frame_coefficients,inspect,unpack
from controls_report import mainstudy as analysis,read_group
from compact_report import signals
from retention import blocks,ceilings,two
from retention_report import development
from selector_evidence import strip
from choose_record import choose
from rates import shrink
from positions import SIZES

FIELDS=('match_pair','redirect_pair','redirect','both_correct')
MODES=('groups','crossed')


def digest(v):
    return hashlib.sha256(v.tobytes()).hexdigest()


def energy(z,x,rms):
    missing=np.zeros_like(z)
    missing[:,:x.shape[1]]=x
    def error(power):
        a=rms[:z.shape[1]].astype(float)**power
        return float(np.sum(((z-missing)/a)**2)/np.sum((z/a)**2))
    return [error(p) for p in (0,.5,1)]


def check_files(m,mode,job,row,folder,validation):
    """Re-encode and compare all bytes, using no model or test answers."""
    dev=mode=='dev'
    d=read(A/m/'frame_pca.json')['width']
    key=row['key']
    path=folder/(key+'.npz')
    assert sha(path)==row['archive']
    with np.load(A/m/'frame_pca.npz',allow_pickle=False) as bank:rms=bank['rms']
    with np.load(path,allow_pickle=False) as pack:records=dict(pack)
    if dev:
        base=records.pop('full')
    else:
        prior=C/'records'/m/path.name
        assert sha(prior)==read(A/m/'encode/complete.json')['records'][path.name]
        with np.load(prior,allow_pickle=False) as f:base=f['q4'][::2].copy()
    names=job['requests'][row['part']]
    assert set(names)==set(records)
    for i,(v,c) in enumerate(zip(base,row['clips'],strict=True)):
        assert digest(v)==c['original']
        z=frame_coefficients(v.tobytes(),rms,d)
        assert len(z)==SIZES[m]
        coded=convert(v.tobytes(),rms,d,[k for k in names if not k.startswith('frame')])
        for k,files in records.items():
            a=files[i]
            assert digest(a)==c['answers'][k]['packet']
            div=int(k.split('_')[-1])
            if k.startswith('frame'):
                assert np.array_equal(a,shrink(v,d,div))
            else:
                assert coded[k]==a.tobytes()
                info=inspect(coded[k],d)
                assert info['frames']==len(z) and info['divisor']==div
                x=unpack(coded[k],rms,d)
                validation[row['part']][k].append(energy(z,x,rms))
        # The smallest prior frame code discards axes without further quantization.
        low=d*2//len(z)
        val=z[:,:low].copy()
        omit=max(0,low*len(z)-2*(d-2))
        if omit:val[-1,-omit:]=0.
        validation[row['part']]['frame_8'].append(energy(z,val,rms))


def load(m,mode,check):
    dev=mode=='dev'
    root=A/m/('factor_'+mode)
    meta=read(root/'complete.json')
    job=meta['job']
    cfg=profile(m)
    src=read(A/m/'budget_dev/complete.json')['job']['features'] if dev else sha(A/m/'encode/complete.json')
    assert job==dict(model=m,stage=mode,stamp=stamp(),source=src,rule=cfg['rule'],
        requests={k:requests(m,k) for k in (['dev'] if dev else ['familiar','unseen'])},
        choice=None if dev else sha(A/'factor_lock.json'))
    cases={f'{i:02d}':g['clips'][::2] for i,g in enumerate(read(D/'mixtures.json')['FSD'][:32])} if dev else {
        k:g[::2] for k,g in groups() if g[0]['tag'] in ('familiar','unseen')}
    assert len(cases)==len(meta['files'])==len(meta['records'])==(32 if dev else 144)
    d=read(A/m/'frame_pca.json')['width']
    n=6 if cfg['rule']=='rebind' else 1
    result={}
    validation=defaultdict(lambda:defaultdict(list))
    for k,clips in cases.items():
        part='dev' if dev else clips[0]['tag']
        p=root/(k+'.json.gz')
        assert sha(p)==meta['files'][p.name]
        r=json.loads(gzip.decompress(p.read_bytes()))
        assert r['job']==job and r['key']==k and r['part']==part and r['archive']==meta['records'][k]
        requested=job['requests'][part]
        for v,c in zip(r['clips'],clips,strict=True):
            assert v['source']==c['wave'] and set(v['answers'])==set(requested)
            for key,a in v['answers'].items():
                assert len(a['packet'])==64 and a['bytes']==8*d//int(key.split('_')[-1])
        if check:check_files(m,mode,job,r,C/'factor'/m/mode,validation)
        result[k]={key:np.stack([s['answers'][key]['logits'] for s in r['clips']]).swapaxes(0,1)
                   for key in requested}
        assert all(z.shape==(n,4,4,2,2) and np.isfinite(z).all() for z in result[k].values())
    if check:
        out={part:{k:dict(files=len(x),mean_relative_mse=np.mean(x,0).tolist()) for k,x in q.items()}
             for part,q in validation.items()}
        save(root.parent/('factor_audit_'+mode+'.json'),dict(plan=job['stamp'],parts=out,
             errors='average per-file error fraction on projected, partially standardized and standardized coefficients'))
    return result


def report_rows(b,rows):
    denom=b.size//2
    orig=two(b)[:,0].sum()
    table={}
    for k,x in rows.items():
        t=ceilings(b,x)
        good=two(np.broadcast_to(x,b.shape))[:,0].sum()
        assert int(orig-good)<=t['worst']<=t['d'] and denom==t['total']
        table[k]=dict(U=100*t['worst']/denom,loss=float(100*(orig-good)/denom),
                      paired=float(100*good/denom),counts=t)
    return table


def select(m,check):
    cfg=profile(m)
    rule=cfg['rule']
    b,frame=development(m)
    study=load(m,'dev',check)
    rows={k:blocks(pred(np.stack([row[k] for row in study.values()]))) for k in EXTRA}
    rows.update({'frame_'+str(i):frame[rule+'_'+str(i)] for i in [1,2,4,8]})
    d=read(A/m/'frame_pca.json')['width']
    inputs=strip(b,{k:rows[k] for k in CHOICES},{k:8*d//int(k.split('_')[1]) for k in CHOICES})
    result=choose(inputs)
    save(A/m/'factor_counts.json',inputs)
    winner=result['selected']
    table=report_rows(b,rows)
    for k,o in result['methods'].items():
        assert o['high_pp']==table[k]['U'] and o['worst']==table[k]['counts']['worst']
    old=read(A/'budget_lock.json')[m]['table']
    assert all(old[rule+'_'+k[-1]]['U']==s['U'] for k,s in table.items() if k.startswith('frame_'))
    print(m,'choice',winner,'fixed eighth',cfg['small'])
    for k,t in table.items():print(k,'U',round(t['U'],3),'paired',round(t['paired'],3))
    return dict(**cfg,winner=winner,table=table,source=sha(A/m/'factor_dev/complete.json'),
                counts=sha(A/m/'factor_counts.json'))


def estimate(m,part,rows,stored,settings):
    conf=read(A/'lock.json')
    n=len(rows)
    assert n==(80 if part=='familiar' else 64) and set(stored)==set(rows[0])
    draws=analysis.Draws(n,conf['bootstrap'])
    table={k:{q:np.stack([r[k][q] for r in rows]) for q in FIELDS} for k in rows[0]}
    stats={k:{q:draws.estimate(v) for q,v in record.items()} for k,record in table.items()}
    contrasts={}
    for k in table:
        if k=='matched':continue
        div=k.split('_')[-1]
        for baseline in ('matched','frame_1','frame_'+div,'frame_8','opus_'+div,'pool_8'):
            if baseline==k or baseline not in table or k+'-'+baseline in contrasts:continue
            contrasts[k+'-'+baseline]={q:draws.estimate(table[k][q]-table[baseline][q]) for q in FIELDS}
    for k in ('matched','frame_1'):
        key=k if k=='matched' else settings['rule']
        ref=read(A/m/'results.json')['conditions'][part+'_seq']['summary'][key]
        assert all(ref[q]==stats[k][q] for q in FIELDS)
    if part=='familiar':
        compact=read(A/m/'compact_comparison.json')
        for k in ['frame_8','frame_4','frame_2','opus_8','opus_4','opus_2']:
            key=('opus' if k.startswith('opus') else 'code')+k[-1]+'_'+settings['rule']
            assert all(compact['summary'][key][q]==stats[k][q] for q in FIELDS)
    b=blocks(np.stack(stored.pop('matched')))
    vals={k:blocks(np.stack(v)) for k,v in stored.items()}
    audit=report_rows(b,vals)
    for k,v in audit.items():
        assert abs(v['paired']-stats[k]['redirect_pair']['mean'])<1.e-8
        assert abs(v['loss']+contrasts[k+'-matched']['match_pair']['mean'])<1.e-8
    tests={k:{mode:analysis.decision(stats,contrasts,k,mode) for mode in MODES} for k in vals}
    small=settings['small']
    winner=settings['winner']
    previous='frame_'+settings['previous'][-1]
    assert previous in vals and (not winner or winner in vals)
    print(m,part,'small',small,'winner',winner,'paired and M difference')
    for k in vals:
        print(k,round(stats[k]['redirect_pair']['mean'],2),round(contrasts[k+'-matched']['match_pair']['mean'],2),
              tests[k]['groups']['passed'])
    return dict(groups=n,small=small,winner=winner,previous=previous,summary=stats,contrasts=contrasts,
                audit=audit,tests=tests)


def report(m,check):
    material=load(m,'test',check)
    cfg=read(A/'factor_lock.json')[m]
    assert all(cfg[k]==v for k,v in profile(m).items())
    q=cfg['rule']
    conf=read(A/'lock.json')
    info={k:read(A/m/('control_'+k)/'complete.json') for k in ['rates','compact']}
    rows=defaultdict(list)
    answers=defaultdict(lambda:defaultdict(list))
    for key,clips,enc,dec in analysis.trials(m,conf,stamp_primary()):
        if key not in material:continue
        part=clips[0]['tag']
        bases=arms(enc[::2],dec[::2])
        ref=bases['rewrite'] if q=='rebind' else bases['full']
        values={'matched':bases['matched'],'frame_1':bases[q]}
        values.update({k:independent(v) for k,v in material[key].items()})
        if part=='familiar':
            controls={t:read_group(A/m/('control_'+t),v,key,clips[::2]) for t,v in info.items()}
            for d in ('2','4','8'):
                for code,task,prefix in [('frame','rates','div'),('opus','compact','')]:
                    values[code+'_'+d]=signals([r[prefix+d] for r in controls[task]],q)
        numbers={}
        for k,v in values.items():
            outcome=summarize(v,ref)
            numbers[k]={f:outcome[f] for f in FIELDS}
            j=np.arange(4)
            answers[part][k].append(pred(v[:,:,j,j]))
        rows[part].append(numbers)
    out={k:estimate(m,k,ls,answers[k],cfg) for k,ls in rows.items()}
    save(A/m/'factor_results.json',dict(model=m,stamp=stamp(),rule=q,choice=sha(A/'factor_lock.json'),conditions=out))
    return out


def stamp_primary():
    return read(A/'factor_plan.json')['lock']


def decision(results,part,mode):
    v={m:results[m][part] for m in MODELS}
    code={m:r['small'] for m,r in v.items()}
    winner={m:r['winner'] for m,r in v.items()}
    delta=v['qwen']['contrasts']['factor_8-frame_8']['redirect_pair']
    out=dict(qwen_above_frame=delta[mode][0]>0,
        small_pass=all(t['tests'][code[k]][mode]['passed'] for k,t in v.items()),
        selected_pass=all(winner[k] and t['tests'][winner[k]][mode]['passed'] for k,t in v.items()))
    if part=='familiar':
        out['above_opus']=all(t['contrasts'][code[k]+'-opus_8']['redirect_pair'][mode][0]>0 for k,t in v.items())
    return out


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    check='--packets' in sys.argv
    if '--dev' in sys.argv:
        freeze(A/'factor_lock.json',dict(stamp=stamp(),**{m:select(m,check) for m in MODELS}))
    if '--test' in sys.argv:
        assert read(A/'factor_lock.json')['stamp']==stamp()
        result={m:report(m,check) for m in MODELS}
        joint={p:{v:decision(result,p,v) for v in MODES} for p in ('familiar','unseen')}
        print('Joint criteria',joint)
        save(A/'factor_checks.json',dict(stamp=stamp(),choices=sha(A/'factor_lock.json'),joint=joint))
