"""Compute the budget recommendation from old pilot decisions. Audit separately."""
import sys,os,json,gzip,collections
import numpy as np
from worker import A
from design import sha,save,read,MODELS,locked
from sources import freeze
from measures import pred
from metrics import arms
from retention import blocks,blind,two,select,choose,DIVISORS,CANDIDATES
from bounds import replay


def signed():
    return dict(lock=locked(),pins={p:sha(A/p) for p in (
        'RETENTION.md','budget_dev.py','retention.py','retention_report.py','test_retention.py',
        'rates.py','controls.py','controls_report.py')},
        records={m:{suffix:sha(A/m/suffix/'complete.json') for suffix in ('development','budget_dev')}
                 for m in MODELS})


def original(path,n):
    index=read(path/'complete.json')
    assert len(index['files'])==n
    rows=[]
    for i in range(n):
        f=path/f'{i:02d}.json.gz'
        assert sha(f)==index['files'][f.name]
        obj=json.loads(gzip.decompress(f.read_bytes()))
        assert obj['group']==i
        if 'job' in index:
            assert obj['job']==index['job']
        rows.append(obj['clips'])
    return rows


def development(m):
    root=A/m
    base=original(root/'development',32)
    candidates=original(root/'budget_dev',32)
    job=read(root/'budget_dev'/'complete.json')['job']
    assert job['lock']==locked() and job['study']==sha(A/'RETENTION.md')
    assert job['model']==m and all(sha(A/p)==v for p,v in job['code'].items())
    j=np.arange(4)
    raw=pred(np.array([[r['full'] for r in row] for row in base]).swapaxes(1,2))
    b=blocks(raw[:,:,:,j,j,:])
    rows={}
    for k in CANDIDATES:
        y=pred(np.array([[r[k] for r in row] for row in candidates]))
        rows[k]=blocks(y[:,None] if k.startswith('direct') else y.swapaxes(1,2))
    return b,rows


def held_out(m):
    from controls_report import read_group
    cfg=read(A/'lock.json')
    study=replay()
    root=A/m
    cfile=root/'control_rates'
    index=read(cfile/'complete.json')
    tag=locked()
    assert index['job']['lock']==tag and index['job']['source']==sha(root/'rates.json')
    assert index['job']['code']==sha(A/'controls.py')
    b=[]
    rows=collections.defaultdict(list)
    j=np.arange(4)
    for _,clips,enc,dec in study.trials(m,cfg,tag):
        if clips[0]['tag']!='familiar':continue
        key='familiar-'+str(clips[0]['group']).zfill(2)
        grid=arms(enc[::2],dec[::2])
        b.append(pred(grid['matched'][:,:,j,j]))
        extra=read_group(cfile,index,key,clips[::2])
        for method in ('direct','rebind'):
            rows[method+'_1'].append(pred(grid[method][:,:,0]))
            for d in DIVISORS[1:]:
                mat=pred(np.array([v['div'+str(d)][method] for v in extra]))
                rows[method+'_'+str(d)].append(mat[None] if method=='direct' else mat.swapaxes(0,1))
    assert len(b)==80 and set(rows)==set(CANDIDATES)
    return blocks(np.stack(b)),{k:blocks(np.stack(v)) for k,v in rows.items()}


def measure(b,rows,fixed=None):
    rng=np.random.default_rng(2026121416)
    flips=rng.integers(0,2,len(b),dtype=bool)
    mask=blind(b,flips)
    candidates={k:blind(v,flips) for k,v in rows.items()}
    if fixed is None:
        # This is the sole invocation that determines a recommendation.
        decision=select(mask,candidates)
        assert decision==select(b,rows)
        choices=decision['choices']
        counts=decision['counts']
    else:
        from retention import ceilings
        counts={k:ceilings(mask,candidates[k]) for k in CANDIDATES}
        assert counts=={k:ceilings(b,rows[k]) for k in CANDIDATES}
        choices=dict(fixed)
    # Reveal the original orientation after the label-free estimates and choice.
    truth=int(two(b)[:,0].sum())
    out={}
    for k in CANDIDATES:
        z=counts[k]
        n=z['total']
        correct=int(two(np.broadcast_to(rows[k],b.shape))[:,0].sum())
        z['actual']=truth-correct
        assert z['actual']<=z['worst']<=z['d']<=z['different']
        out[k]=dict(counts=z,paired=100*correct/n,loss=100*z['actual']/n,
                  U=100*z['worst']/n,d=100*z['d']/n,changed=50*z['changed']/n)
    if fixed is None:choices['labels']=choose(counts,'actual')
    return dict(n=len(b)//2,old=100*truth/n,choices=choices,table=out)


def freeze_dev():
    results=signed()
    for m in MODELS:
        out=measure(*development(m))
        results[m]=out
        print('dev',m,out['choices'],round(out['old'],3))
        for k,v in out['table'].items():print(k,*[round(v[j],3) for j in ('U','d','loss','paired')])
    freeze(A/'budget_lock.json',results)


def audit(m,frozen):
    root=A/m
    main=read(root/'results.json')['conditions']['familiar_seq']
    control=read(root/'controls.json')
    out=measure(*held_out(m),fixed=frozen[m]['choices'])
    assert np.isclose(out['old'],main['summary']['matched']['match_pair']['mean'])
    bounds=read(root/'bounds.json')['conditions']['familiar_seq']['matched']
    cap=bounds['row_ceiling']['mean']
    out['ceiling']=cap
    for k,r in out['table'].items():
        method,d=k.split('_')
        name=('q4' if d=='1' else 'div'+d)+'_'+method
        stats=control['summary'][name]
        delta=main['contrasts'][method+'-matched'] if d=='1' else control['contrasts'][name+'-matched']
        assert np.isclose(r['paired'],stats['redirect_pair']['mean'])
        assert np.isclose(-r['loss'],delta['match_pair']['mean'])
        r['gain_bound']=out['old']-r['U']-cap
        assert r['gain_bound']<=delta['redirect_pair']['mean']+1e-9
        r['bytes']=control['sizes']['q4']//int(d)
        r['delta_new']=delta['redirect_pair']
        r['delta_old']=delta['match_pair']
        r['new_single']=stats['redirect']
        r['passes']={mode:delta['redirect_pair'][mode][0]>0 and delta['match_pair'][mode][0]>=-5
                     and stats['redirect'][mode][0]>50 for mode in ('groups','crossed')}
    winner=out['choices']['worst']
    print('frozen',m,winner,'on fresh data',out['table'].get(winner))
    save(root/'retention.json',dict(design=sha(A/'budget_lock.json'),model=m,**out))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if sys.argv[1:] in (['--dev'],['--both']):freeze_dev()
    if sys.argv[1:] in (['--test'],['--both']):
        frozen=read(A/'budget_lock.json')
        assert all(frozen[k]==v for k,v in signed().items())
        for m in MODELS:audit(m,frozen)
