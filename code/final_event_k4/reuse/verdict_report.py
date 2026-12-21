"""Simulated disclosures for the exact predetermined bootstrap decision."""
import gzip
import itertools
import json
import os
import sys
import numpy as np
from worker import A
from design import MODELS,locked,sha,read,save
from sources import freeze
from analyze import trials
from metrics import arms,BITS
from measures import pred,behavioral
from crowd_design import stamp
from crowd_report import arms as human_arms,scoring
from verdict import Verdict,UNIT,REPS,BOUNDARY

PINS=('verdict_report.py','verdict.py','test_verdict.py','VERDICT.md')
N_RANDOM=128
KEY=2026121491
ASSIGN=[list(b) for b in itertools.product((0,1),repeat=4) if sum(b)==2]


def settings():
    return dict(lock=locked(),crowd=stamp(),random=N_RANDOM,key=KEY,
                programs={k:sha(A/k) for k in PINS})


def units(x):
    u=np.array(x)*UNIT
    assert np.isfinite(u).all() and np.max(np.abs(u-np.rint(u)))<1.e-8
    return np.rint(u).astype(int)


def swaps(v):
    """Slot by possible orientation by (new pairs, old pairs, new single)."""
    p=pred(v)
    assert p.shape[1:]==(4,4,4,2)
    out=[]
    for s in (0,1):
        # Fix the other source and change just the targeted source.
        f,g=([0,1],[2,3]) if s==0 else ([0,2],[1,3])
        j,k=2*s,2*(1-s)
        ok=p==BITS[None,:,None,:,None]
        two=[]
        for cond in (ok,~ok):
            left=cond[:,f,k:k+2,j:j+2,:]
            right=cond[:,g,k:k+2,j:j+2,:]
            own=np.stack([cond[:,:,t,t] for t in (j,j+1)],2)
            both=own[:,f]&own[:,g]
            two.append([(left&right).mean(),both.mean(),(left.mean()+right.mean())/2])
        out.append(two)
    result=units(out)
    actual=behavioral(v)
    truth=[
        actual[k].mean() for k in ('redirect_pair','match_pair','redirect')]
    assert np.allclose(result[:,0].mean(0)/UNIT,truth,atol=1.e-12,rtol=0)
    return result


def from_fsd(m,cfg,tag):
    policy=cfg['choices'][m]['method']
    names=[]
    data=[]
    hint=[]
    for name,clips,enc,dec in trials(m,cfg,tag):
        if not name.startswith('familiar-'):continue
        names.append(name)
        assert all(r['timing']=='seq' for r in clips[::2])
        logits=arms(enc[::2],dec[::2])
        b=swaps(logits['matched'])
        y=swaps(logits[policy])
        y[:,:,:2]-=b[:,:,:2]
        data.extend(y)
        hint.extend(b[:,:,1])
    results=read(A/m/'results.json')
    assert len(names)==80 and names==results['groups']['familiar_seq']
    base=results['conditions']['familiar_seq']['tests']['policy']['groups']
    assert base['rule']==policy and results['lock']==tag
    ref=[base['lower'][k] for k in ('new_pair','original_pair','new_single')]
    return data,hint,np.repeat(np.arange(len(names)),2),np.zeros(len(data),int),ref,base['passed']


def human_counts(logits,policy):
    out=[]
    hints=[]
    for b in ASSIGN:
        def get(a):
            r=scoring(logits[a],b)
            return units([r[k].mean() for k in ('redirect_pair','match_pair','redirect')])
        y=get(policy)
        old=get('matched')
        hints.append(old[1])
        out.append([y[0]-old[0],y[1]-old[1],y[2],y[0]-get('text')[0],y[0]-get('swap_'+policy)[0]])
    return np.stack(out),np.stack(hints)


def from_human(m,cfg,tag):
    policy=cfg['choices'][m]['method']
    meta=read(A/'crowd.json')
    partner=meta['swaps']
    rows=[r for r in meta['recordings'] if r['key'] in partner]
    stages=['encode','decode']
    root={k:A/m/('crowd_'+k) for k in stages}
    audit={k:read(root[k]/'complete.json') for k in stages}
    data=[]
    hints=[]
    truth=[]
    labels=[]
    for r in rows:
        name=r['key']
        def fetch(k):
            p=root[k]/(name+'.json.gz')
            assert sha(p)==audit[k]['files'][p.name]
            z=json.loads(gzip.decompress(p.read_bytes()))
            assert z['stamp']==tag and z['key']==name and z['model']==m
            if k=='decode':assert z['other']==partner[name]
            return z['scores']
        logits=human_arms(*(fetch(k) for k in stages))
        a,b=human_counts(logits,policy)
        data.append(a)
        hints.append(b)
        labels.append(min(name,partner[name]))
        truth.append(ASSIGN.index(r['bits']))
    ids=np.unique(labels,return_inverse=True)[1]
    results=read(A/m/'crowd_results.json')
    assert results['stamp']==tag and results['policy']==policy and len(rows)==198
    base=results['subsets']['primary']['tests'][policy]['groups']
    return data,hints,ids,np.array(truth),[base['lower'][k] for k in BOUNDARY],base['passed']


def hide(scores,teacher,ids,key,seed,boot):
    """Hide a single common key for both models and all margins."""
    n,h=scores.shape[:2]
    rng=np.random.default_rng(seed)
    order=rng.permutation(n)
    alt=np.stack([rng.permutation(h) for _ in range(n)])
    answer=np.argmax(alt==key[order,None],axis=1)
    i=order[:,None]
    assert np.array_equal(scores[i,alt][np.arange(n),answer],scores[order,key[order]])
    assert boot['n']==REPS
    fields=list(BOUNDARY)[:scores.shape[-1]]
    masked=dict(models=list(MODELS),fields=fields,cluster=ids[order].tolist(),
                scores=scores[i,alt].tolist(),teacher=teacher[i,alt].tolist(),group_seed=boot['groups'])
    return masked,answer


def take(gate,policy,reveal):
    """Sequential replay. The only way to read a label is to request it."""
    history=[]
    while True:
        record=gate.request(history,policy)
        i=record.pop('next_slot')
        if i is None:return dict(**record,history=history)
        history.append([i,int(reveal(i))])


def randomized(gate,key,rng,n=N_RANDOM):
    """Batched prefix search for the random-order mean. Verification only."""
    if gate.status(gate.before)!='unresolved':return np.zeros(n,dtype=int)
    active=gate.widest
    seq=np.stack([rng.permutation(active) for _ in range(n)])
    rank=np.full((n,gate.n),gate.n+1,dtype=int)
    rank[np.arange(n)[:,None],seq]=np.arange(1,len(active)+1)
    truth=gate.v[np.arange(gate.n),key]
    assert gate.status(gate.endpoints(truth,truth))!='unresolved'
    ends=np.stack([gate.mn,gate.mx],axis=1)
    def fixed(prefix):
        seen=rank<=prefix[:,None]
        # All queries for an order are nested. Only revealed rows enter a bound.
        response=np.where(seen.T[:,:,None,None],truth[:,None,None,:],ends[:,None,:,:])
        enough=[]
        for start in range(0,n,16):
            p=gate.lower(response[:,start:start+16])*20>=gate.bar()
            enough.extend(p[:,0].all(-1)|~p[:,1].all(-1))
        return np.array(enough)
    lo=np.zeros(n,dtype=int)
    hi=np.full(n,len(active),dtype=int)
    while (hi-lo).max()>1:
        mid=(lo+hi)//2
        done=fixed(mid)
        lo=np.where(done,lo,mid)
        hi=np.where(done,mid,hi)
    assert fixed(hi).all() and not fixed(hi-1).any()
    return hi


def evaluate(masked,key,refs,passed,model,seed):
    gate=Verdict(masked,model)
    initial=gate.request([])
    guided=take(gate,'guided',key.__getitem__)
    widest=take(gate,'widest',key.__getitem__)
    complete=gate.request([[i,int(j)] for i,j in enumerate(key)])
    which=MODELS if model=='joint' else [model]
    final='pass' if all(passed[m] for m in which) else 'fail'
    assert guided['decision']==widest['decision']==complete['decision']==final
    full=np.array([refs[m] for m in which]).ravel()
    assert np.allclose(np.array(list(complete['limits'].values())),full[:,None],atol=1.e-10,rtol=0)
    for r in (initial,guided,widest):
        lo,hi=np.array(r['count_limits'])
        actual=np.array(complete['count_limits'])[0]
        assert np.all(lo<=actual) and np.all(actual<=hi)
    rand=randomized(gate,key,np.random.default_rng(seed))
    return dict(initial=initial,guided=guided,widest=widest,full=complete,informative=len(gate.widest),
        random=dict(n=len(rand),mean=float(rand.mean()),median=float(np.median(rand)),counts=rand.tolist()))


def report(name,plan,cfg):
    k=0 if name=='fsd' else 1
    fetch=from_fsd if k==0 else from_human
    mats,hints=[],[]
    refs,passed={},{}
    for i,m in enumerate(MODELS):
        a,b,ids,key,refs[m],passed[m]=fetch(m,cfg,plan['lock' if k==0 else 'crowd'])
        mats.append(a)
        hints.append(b)
        if i:
            assert np.array_equal(ids,first) and np.array_equal(key,second)
        else:first,second=ids,key
    masked,key=hide(np.stack(mats,axis=2),np.stack(hints,axis=2),ids,key,KEY+10*k,cfg['bootstrap'])
    path=A/('verdict_'+name+'.json')
    save(path,masked)
    assert read(path)==masked
    audits={}
    for i,model in enumerate([*MODELS,'joint']):
        r=evaluate(masked,key,refs,passed,model,KEY+10*k+1+i)
        print(name,model,r['guided']['decision'],r['guided']['observed'],r['widest']['observed'],
              r['random']['median'],'/',len(key),flush=True)
        audits[model]=r
    save(A/('verdict_'+name+'_report.json'),dict(plan=sha(A/'verdict_plan.json'),table=sha(path),
         key=key.tolist(),n=len(key),results=audits))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    plan=settings()
    p=A/'verdict_plan.json'
    if '--freeze' in sys.argv:freeze(p,plan)
    assert read(p)==plan
    print('Verdict plan',sha(p))
    for name in sys.argv[1:]:
        if name in ('fsd','human'):report(name,plan,read(A/'lock.json'))
