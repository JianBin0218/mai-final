"""Recompute exact empirical stop decisions. No model calls or answer changes."""
from pathlib import Path
import os,sys
import numpy as np
from worker import A
from design import MODELS,locked,sha,read,save
from sources import freeze
from audit_choice import ask,inspect_table,verdict
from retention import CANDIDATES,blocks,two
from retention_report import development,held_out
from position_report import batch
from position_design import tests
from measures import pred

PINS=('audit_choice.py','choose_record.py','audit_report.py','test_audit_choice.py','AUDIT.md',
      'retention.py','retention_report.py','position_report.py','position_design.py','budget_lock.json',
      'position_lock.json')
FOCUS={'qwen':'rebind_2','dasheng':'optimal_time_4'}
RANDOM=20000
SEED=2026121489


def layout(m):
    width=read(A/m/'frame_pca.json')['width']
    storage={k:8*width//int(k.split('_')[-1]) for k in CANDIDATES}
    length={k:int(k.split('_')[-1]) for k in tests(m)}
    assert len(storage)==8 and len(length)==3
    return {'storage':storage,'length':length}


def settings():
    return dict(lock=locked(),programs={k:sha(A/k) for k in PINS},seed=SEED,random=RANDOM,focus=FOCUS,
                methods={m:layout(m) for m in MODELS},uncertainty=[0,1])


def export(m,phase,rng):
    dev=phase=='dev'
    b,methods=development(m) if dev else held_out(m)
    _,positions,_=batch(m,phase)
    costs=layout(m)
    methods.update({k:blocks(pred(positions[k])) for k in costs['length']})
    assert len(b)==(64 if dev else 160)
    scores=two(b)
    zero=np.zeros(len(b),dtype=int)
    flipped=rng.integers(2,size=len(b))
    order=rng.permutation(len(b))
    truth=flipped[order].tolist()
    output={}
    for family,names in costs.items():
        mats=np.stack([scores,*[two(np.broadcast_to(methods[k],b.shape)) for k in names]],axis=1)
        mats[flipped==1]=mats[flipped==1,:,::-1]
        data=dict(pairs_per_slot=48,candidates=[dict(name=k,cost=v) for k,v in names.items()],
                  slots=mats[order].tolist())
        assert np.array_equal(mats[order,0,truth],scores[order,zero])
        output[family]=data
    return output,truth


def follow(rows,total,reveal,policy,errors):
    seen={}
    history=[]
    while True:
        one=ask(rows,total,seen,errors,policy)
        i=one['next_slot']
        if i is None:
            return dict(status=one['decision'],count=one['observed'],low=one['low'],high=one['high'],
                        low_pp=one['low_pp'],high_pp=one['high_pp'],history=history)
        assert i not in seen
        seen[i]=reveal(i)
        history.append([i,seen[i]])


def counts(rows,truth):
    losses=np.array([u[0] for u in rows],dtype=np.int32)
    d=losses[np.arange(len(rows)),truth]
    lower,upper=losses.min(1),losses.max(1)
    return lower,upper,d


def offline(rows,total,truth,errors):
    lo,hi,d=counts(rows,truth)
    passes=d.sum()*20<=total
    benefit=(hi-d) if passes else (d-lo)
    gain=np.sort(benefit)[::-1]
    required=hi.sum()-total//20 if passes else total//20+1-lo.sum()
    for k in range(len(rows)+1):
        if gain[errors:k].sum()>=required:return k
    return None


def random_reference(rows,total,truth,rng):
    # A random order gets the exact stopping rule, and skips known zero-width slots.
    lo,hi,d=counts(rows,truth)
    u0=int(hi.sum())
    l0=int(lo.sum())
    if verdict(l0,u0,total)!='unresolved':
        return dict(n=RANDOM,mean=0.,quantiles=[0.,0.,0.])
    active=(hi!=lo)
    benefit=(hi-d)[active] if d.sum()*20<=total else (d-lo)[active]
    required=u0-total//20 if d.sum()*20<=total else total//20+1-l0
    assert 0<required<=benefit.sum()
    stops=[]
    for j in range(0,RANDOM,1000):
        seq=rng.permuted(np.broadcast_to(benefit,(min(1000,RANDOM-j),len(benefit))),axis=1)
        hitting=(np.cumsum(seq,axis=1)>=required)
        assert hitting[:,-1].all()
        stops.extend((1+np.argmax(hitting,axis=1)).tolist())
    assert len(stops)==RANDOM
    return dict(n=RANDOM,mean=float(np.mean(stops)),quantiles=np.quantile(stops,[.025,.50,.975]).tolist())


def check(data,name,truth,rng):
    rows,total=inspect_table(data,name)
    initial=ask(rows,total,{})
    lo,hi,d=counts(rows,truth)
    actual=int(d.sum())
    status=verdict(actual,actual,total)
    item=dict(n=len(rows),total=total,initial=initial,actual=actual,loss_pp=100*actual/total,status=status,
              nonzero=int(np.sum(hi!=lo)))
    assert initial['high']==hi.sum() and initial['low']==lo.sum()
    for errors,tag in ((0,'exact'),(1,'robust')):
        ans={}
        optimum=offline(rows,total,truth,errors)
        for policy in ('guided','width'):
            v=follow(rows,total,truth.__getitem__,policy,errors)
            assert v['low']<=actual<=v['high']
            if optimum is None:assert v['status']=='unresolved'
            else:assert optimum<=v['count']<=item['nonzero'] and v['status']==status
            ans[policy]=v
        item[tag]=dict(**ans,oracle=optimum)
    item['random']=random_reference(rows,total,truth,rng)
    assert item['random']['mean']>=item['exact']['oracle']
    base=np.array(data['slots'])[:,0,:]
    chosen=np.argmax(base,axis=1)
    reliable=(base[:,0]!=base[:,1]) & (chosen==truth)
    if np.all(reliable|(lo==hi)):
        for k in ('exact','robust'):
            if item[k]['oracle'] is not None:
                assert item[k]['guided']['count']==item[k]['oracle']
    return item


def summarize(table):
    items=[v for domain in table.values() for v in domain.values()]
    undecided=[v for v in items if v['initial']['decision']=='unresolved']
    return dict(methods=len(items),ambiguous=len(undecided),
            oracle=sum(v['exact']['oracle'] for v in undecided),
            guided=sum(v['exact']['guided']['count'] for v in undecided),
            width=sum(v['exact']['width']['count'] for v in undecided),
            random=sum(v['random']['mean'] for v in undecided),
            optimal=sum(v['exact']['guided']['count']==v['exact']['oracle'] for v in undecided),
            robust_abstentions=sum(v['robust']['oracle'] is None for v in items))


def verify(m,phase,table):
    # All labels may be read for these independent checks, after all stops.
    base=read(A/('budget_lock.json'))[m] if phase=='dev' else read(A/m/'retention.json')
    short=read(A/'position_lock.json')[m]['table'] if phase=='dev' else read(A/m/'position_results.json')['bound']
    reference={'storage':base['table'],'length':short}
    for domain,settings in table.items():
        for method,v in settings.items():
            rec=reference[domain][method]
            assert np.isclose(rec['U'],v['initial']['high_pp'])
            assert np.isclose(rec['loss'],v['loss_pp'])
            assert rec['counts']['worst']==v['initial']['high']


def run(m,phase):
    rng=np.random.default_rng(SEED+int(m=='dasheng')+2*int(phase=='test'))
    data,truth=export(m,phase,rng)
    table={fam:{k:check(data[fam],k,truth,rng) for k in keys} for fam,keys in layout(m).items()}
    verify(m,phase,table)
    name=FOCUS[m]
    v=next(r[name] for r in table.values() if name in r)
    print(m,phase,name,'status',v['status'],'guided, width, random, optimum, one mistake',
         v['exact']['guided']['count'],v['exact']['width']['count'],v['random']['mean'],
         v['exact']['oracle'],v['robust']['guided']['count'])
    print('Each method separately',summarize(table),flush=True)
    # The orientations are provided as an answer sheet for checking the simulations.
    # The query routine sees one integer only on request.
    path=A/m/('audit_count_'+phase+'.json')
    save(path,data)
    return dict(input=sha(path),key=truth,table=table,summary=summarize(table))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    plan=A/'audit_plan.json'
    dev=A/'audit_dev.json'
    assert sys.argv[1:] in (['--dev'],['--test'])
    if '--dev' in sys.argv:
        freeze(plan,settings())
        v={m:run(m,'dev') for m in MODELS}
        freeze(dev,dict(plan=sha(plan),models=v))
    else:
        assert settings()==read(plan) and sha(plan)==read(dev)['plan']
        v={m:run(m,'test') for m in MODELS}
        save(A/'audit_test.json',dict(plan=sha(plan),models=v))
