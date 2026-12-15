"""Choose the number of positions on old decisions and test only fixed settings."""
from collections import defaultdict
import gzip,hashlib,json,os,sys
import numpy as np
from worker import A,C,D
from design import groups,read,MODELS,save,sha,locked
from sources import freeze
from position_design import stamp,tests
from positions import SIZES,STRESS,candidates,selection,uniform
from retention import blind,blocks,ceilings,two
from retention_report import development
from metrics import pred,independent,arms,summarize
from controls_report import read_group,mainstudy as analysis
from latency_report import describe

FIELDS=('match_pair','redirect','redirect_pair','both_correct')
BOTH=('groups','crossed')


def batch(m,phase,verify=False):
    dev=phase=='dev'
    folder=A/m/('positions_'+phase)
    meta=read(folder/'complete.json')
    job=meta['job']
    assert job['plan']==stamp() and job['stage']==phase and job['model']==m
    assert job['choice']==(None if dev else sha(A/'position_lock.json'))
    requests=candidates(SIZES[m])[:-1] if dev else tests(m)
    assert job['requests']==requests
    names={f'{i:02d}':g['clips'][::2] for i,g in
            enumerate(read(D/'mixtures.json')['FSD'][:32])} if dev else {
            k:g[::2] for k,g in groups() if k.startswith('familiar-')}
    assert len(names)==len(meta['files'])==(32 if dev else 80)
    rows=defaultdict(list)
    packets=[]
    for k,clips in names.items():
        path=folder/(k+'.json.gz')
        assert sha(path)==meta['files'][path.name]
        r=json.loads(gzip.decompress(path.read_bytes()))
        assert r['job']==job and r['key']==k
        for c,v in zip(clips,r['items'],strict=True):
            assert set(v['arms'])==set(requests) and c['wave']==v['source']
            packets.append(v['packet'])
            for name,one in v['arms'].items():
                mode,size=name.rsplit('_',1)
                edges=one['edges']
                assert len(edges)==int(size)+1 and edges[0]==0 and edges[-1]==SIZES[m] and min(np.diff(edges))>0
                if mode.startswith('uniform'):assert edges==uniform(SIZES[m],int(size))
                if mode.endswith('_time') and name.replace('_time','') in requests:
                    assert edges==v['arms'][name.replace('_time','')]['edges']
        if not dev and verify:
            with np.load(C/'records'/m/(k+'.npz'),allow_pickle=False) as p:
                assert packets[-4:]==[hashlib.sha256(x.tobytes()).hexdigest() for x in p['q4'][::2]]
        for key in requests:
            q=np.stack([v['arms'][key]['logits'] for v in r['items']]).swapaxes(0,1)
            assert np.isfinite(q).all() and q.shape==(1 if job['policy']=='direct' else 6,4,4,2,2)
            rows[key].append(q)
    return job,{k:np.stack(v) for k,v in rows.items()},packets


def validate(b,rows,counts):
    # Reveal labels only here, after selection.
    ref=int(two(b)[:,0].sum())
    table={}
    for k,x in rows.items():
        z=counts[k]
        correct=int(two(np.broadcast_to(x,b.shape))[:,0].sum())
        assert ref-correct<=z['worst']<=z['d']
        n=z['total']
        table[k]=dict(paired=100*correct/n,loss=100*(ref-correct)/n,U=100*z['worst']/n,
                d=100*z['d']/n,changed=50*z['changed']/n,counts=z)
    return table


def prepare(m):
    job,v,_=batch(m,'dev')
    width=SIZES[m]
    b,full=development(m)
    rows={k:blocks(pred(q)) for k,q in v.items()}
    rows['full']=full[job['policy']+'_1']
    flips=np.random.default_rng(2026121460).integers(0,2,size=len(b),dtype=bool)
    selected,res=selection(blind(b,flips),{k:blind(y,flips) for k,y in rows.items()},width)
    assert (selected,res)==selection(b,rows,width)
    table=validate(b,rows,res)
    print(m,job['policy'],'choice',selected,flush=True)
    for k,v in table.items():
        print(k,round(v['U'],2),round(v['loss'],2),round(v['paired'],2))
    return dict(policy=job['policy'],full=width,table=table,winner=selected,
            source=sha(A/m/'positions_dev'/'complete.json'),budget=sha(A/'budget_lock.json'))


def choose():
    freeze(A/'position_lock.json',dict(stamp=stamp(),**{m:prepare(m) for m in MODELS}))


def cost(m,sig):
    meta=read(A/m/'position_timing.json')
    current=read(A/'position_lock.json')[m]
    assert meta['model']==m and meta['plan']==sig and meta['method']==current['policy']
    assert meta['choice']==sha(A/'position_lock.json') and meta['names']==['full',*tests(m)]
    assert meta['warmup']==4 and meta['seed']==17
    _,_,packets=batch(m,'dev')
    old=read(D/'mixtures.json')['FSD']
    mats=meta['measurements']
    assert len(mats)==len(packets)==128
    for i,r in enumerate(mats):
        c=old[i//4]['clips'][2*(i%4)]
        assert r['index']==i and r['wave']==c['wave'] and r['packet']==packets[i]
        assert c['stems'][(i%4)^2]==r['question'] and r['layout']==i//4%2
        assert set(r['order'])==set(r['ms'])==set(r['scores'])==set(meta['names'])
        assert min(r['ms'].values())>0 and np.isfinite(list(r['scores'].values())).all()
    return dict(method=meta['method'],n=len(mats),hardware=meta['hardware'],
        read_ms={k:describe([r['ms'][k] for r in mats]) for k in meta['names']},
        delta_ms={k:describe([r['ms'][k]-r['ms']['full'] for r in mats]) for k in tests(m)})


def calculate(m,sig,verify):
    job,values,_=batch(m,'test',verify)
    root=A/m
    cfg=read(A/'lock.json')
    selected=read(A/'position_lock.json')[m]
    assert job['policy']==selected['policy']==cfg['choices'][m]['method']
    assert job['packets']==sha(root/'encode/complete.json')
    pilot=selected['winner']
    rate=read(root/'control_rates'/'complete.json')
    assert rate['job']['source']==sha(root/'rates.json') and rate['job']['lock']==locked()
    vals=[]
    diag=[]
    trial_iter=analysis.trials(m,cfg,rate['job']['lock'])
    for k,clips,enc,dec in trial_iter:
        if not k.startswith('familiar-'):continue
        assert k==f'familiar-{len(vals):02d}'
        base=arms(enc[::2],dec[::2])
        pool=read_group(root/'control_rates',rate,k,clips[::2])
        ph=np.stack([v['pool4'][job['policy']] for v in pool])
        pooled=independent(ph.swapaxes(0,1) if job['policy']=='rebind' else ph[None])
        armscores=dict(matched=base['matched'],full=base[job['policy']],pool=pooled)
        j=np.arange(4)
        diag.append(pred(base['matched'][:,:,j,j]))
        for name,z in values.items():armscores[name]=independent(z[len(vals)])
        score={}
        for name,z in armscores.items():
            data=summarize(z,armscores['full'])
            score[name]={q:data[q] for q in FIELDS}
        vals.append(score)
    assert len(vals)==80
    b=blocks(np.stack(diag))
    pairs={k:blocks(pred(q)) for k,q in values.items()}
    ct={k:ceilings(b,x) for k,x in pairs.items()}
    table=validate(b,pairs,ct)
    draws=analysis.Draws(80,cfg['bootstrap'])
    arrays={k:{q:np.stack([z[k][q] for z in vals]) for q in FIELDS} for k in vals[0]}
    est={k:{q:draws.estimate(v) for q,v in r.items()} for k,r in arrays.items()}
    for k in values:assert np.isclose(table[k]['paired'],est[k]['redirect_pair']['mean'])
    deltas={}
    decisions={}
    for k in ['full',*values]:
        for alt in ('matched','full','pool'):
            if k==alt:continue
            deltas[k+'-'+alt]={q:draws.estimate(arrays[k][q]-arrays[alt][q]) for q in FIELDS}
        decisions[k]={ci:analysis.decision(est,deltas,k,ci) for ci in BOTH}
    out=dict(model=m,stamp=sig,lock=rate['job']['lock'],policy=job['policy'],winner=pilot,
        costs=cost(m,sig),summary=est,contrasts=deltas,tests=decisions,bound=table,
        n=80,inputs=sha(root/'positions_test/complete.json'))
    save(root/'position_results.json',out)
    print(m,job['policy'],pilot,{k:round(v['redirect_pair']['mean'],2) for k,v in est.items()})
    return out


def test(verify):
    sig=stamp()
    data={m:calculate(m,sig,verify) for m in MODELS}
    checks={}
    for tech in ['winner',*STRESS]:
        checks[tech]={}
        for ci in BOTH:
            def passes(v):
                k=v['winner'] if tech=='winner' else tech
                return k is not None and v['tests'][k][ci]['passed']
            checks[tech][ci]=all(passes(v) for v in data.values())
    print(checks)
    save(A/'position_checks.json',dict(stamp=sig,intersection=checks))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    assert '--dev' in sys.argv or '--test' in sys.argv
    if '--dev' in sys.argv:choose()
    if '--test' in sys.argv:test('--packets' in sys.argv)
