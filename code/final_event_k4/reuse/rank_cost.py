"""Cost of exact threshold decisions and success averaged over all sub-banks."""
import math
import os
import sys
import numpy as np
from worker import A
from sources import read,save,sha
from calibration import margins
from ordering import COLS,old,pairs,hard
from background import ROOT,N,samples

STEPS=(3,7,15,31)


def chance(n,m,k):
    """Probability of a strict yes at each possible lower-score count, 0 through n."""
    assert 1<=k<=m<=n
    total=math.comb(n,m)
    values=[sum(math.comb(h,j)*math.comb(n-h,m-j) for j in range(k,min(h,m)+1))/total
            for h in range(n+1)]
    a=np.asarray(values,float)
    assert a[0]==0 and a[-1]==1 and np.all(np.diff(a)>=0)
    return a


def time_of_decision(lower,k):
    """lower[i,...] is True exactly when reference i scores below the target."""
    assert lower.dtype==np.bool_
    n=len(lower)
    assert 1<=k<=n
    h=lower.sum(0)
    yes=h>=k
    alpha=n-k+1
    mean=np.where(yes,k*(n+1)/(h+1),alpha*(n+1)/(n-h+1))
    low=lower.cumsum(0)
    high=(~lower).cumsum(0)
    first=(low>=k)|(high>=alpha)
    assert np.all(first[-1])
    time=first.argmax(0)+1
    mask=np.take_along_axis(low,(time-1)[None],axis=0)[0]>=k
    assert np.array_equal(mask,yes)
    return time,mean


def profile(lower):
    assert lower.shape[0]==N and lower.shape[1]==2
    low=lower.sum(0)
    result={}
    for m in STEPS:
        k=3*(m+1)//4
        probabilities=chance(N,m,k)[low]
        pos,neg=probabilities
        successes=np.maximum(pos-neg,0.)
        p,n=lower[:m].sum(0)>=k
        result[str(m)]=dict(sets=math.comb(N,m),order=k,expected=float(100*successes.mean()),
            miss=float(100*(1-pos).mean()),false_alarm=float(100*neg.mean()),
            prefix=float(100*(p&~n).mean()))
    assert result['31']['prefix']==result['31']['expected']
    fixed,expect=time_of_decision(lower,24)
    extra=dict(mean_order=float(expect.mean()),stored_order=float(fixed.mean()),
               percent_saved=float(100*(1-expect.mean()/N)),minimum=int(fixed.min()),
               largest=int(fixed.max()),per_answer={})
    for k,truth in [('no',False),('yes',True)]:
        take=(low>=24)==truth
        extra['per_answer'][k]=dict(count=int(take.sum()),mean=float(expect[take].mean()) if take.any() else None)
    return result,extra


def evaluate(x,names,labels,bank):
    """x [group,fit,file,prompt,layout], bank [reference,fit,dictionary,layout]."""
    assert x.ndim==5 and x.shape[2:]==(4,4,2) and bank.shape==(N,x.shape[1],len(labels),2)
    assert np.isfinite(x).all() and np.isfinite(bank).all() and len(set(labels))==len(labels)
    assert names.shape==(len(x),4)
    p,n=pairs(x)
    ix=np.array([[labels.index(q) for q in row] for row in names])
    refs=bank[:,:,ix[:,COLS],:].transpose(0,2,3,1,4)
    assert refs.shape==(N,*p.shape)
    lower=np.stack((refs<p[None],refs<n[None]),axis=1)
    steps,cost=profile(lower)
    cut=np.sort(refs,axis=0)[23]
    paired=float(100*((p>cut)&(n<=cut)).mean())
    assert steps['31']['prefix']==paired
    return dict(groups=len(x),raw=float(100*(hard(p)&~hard(n)).mean()),paired=paired,
                subsets=steps,cost=cost)


def show(name,item):
    print(name,'paired',round(item['paired'],3),'all sets',
          np.round([v['expected'] for v in item['subsets'].values()],3),
          'mean reads',round(item['cost']['mean_order'],2))


def anchored():
    from anchors import unpack,READS
    source=A/'anchor_results.json'
    committed=read(source)
    out={}
    for m in ('qwen','dasheng'):
        cfg,rows=unpack(m,False)
        earlier=committed['models'][m]
        assert earlier['source']==sha(A/m/'anchored/complete.json')
        names=np.array([r['stems'] for r in cfg['roster'][32:]]).reshape(12,4,4)
        assert (names[:,0:1]==names).all()
        bank=margins(np.array([r['logits'] for r in rows[:N]]))
        x=margins(np.array([r['logits'] for r in rows[32:]])).swapaxes(0,1).reshape(2,12,4,4,2)
        results={}
        for j,reader in enumerate(READS):
            item=evaluate(x[j,:,None],names[:,0],cfg['bank'],bank[:,j:j+1])
            show(m+' '+reader,item)
            results[reader]=item
        # Recompute exact unrounded seed-17 baseline count from the reported decimal.
        numerator=round(192*earlier['reference']/100)
        target=100*numerator/192
        assert abs(target-earlier['reference'])<.00051
        out[m]=dict(source=earlier['source'],reference=target,results=results,
          advance=results['direct']['paired']>=target-5.)
    save(A/'rank_slots.json',dict(source=sha(source),models=out,expand=all(x['advance'] for x in out.values())))


def frame(test):
    f=ROOT/'background_development.json'
    source=read(f)
    q,bank=samples('dev',False)
    _,t,z=old()
    first=evaluate(z['rebind'],t,q,bank['frame'])
    show('earlier',first)
    tables={'earlier':first}
    checked={'earlier':source['all64']}
    h=dict(development=sha(f))
    if test:
        from background_report import read_trials
        more=ROOT/'background_results.json'
        report=read(more)
        blocks,labels,_,key=read_trials()
        assert key==report['source']
        h['test']=sha(more)
        for cohort,stage in [('repeat','dev'),('novel','novel')]:
            q,bank=samples(stage,False)
            values=np.stack([row['frame'] for row in blocks[cohort]])
            item=evaluate(values,np.array(labels[cohort]),q,bank['frame'])
            checked[cohort]=report['conditions'][cohort]
            show(cohort,item)
            tables[cohort]=item
    for key,table in tables.items():
        baseline=checked[key]['summary']
        assert np.isclose(baseline['frame']['match_pair']['mean'],table['raw'])
        for n,y in table['subsets'].items():
            col='frame_rank'+('' if n=='31' else n)
            assert np.isclose(y['prefix'],baseline[col]['match_pair']['mean'],rtol=0.,atol=1.e-9)
    save(ROOT/('rank_cost_test.json' if test else 'rank_cost.json'),dict(sources=h,cohorts=tables))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if 'slots' in sys.argv:anchored()
    if 'frame' in sys.argv:frame(False)
    if 'test' in sys.argv:frame(True)
