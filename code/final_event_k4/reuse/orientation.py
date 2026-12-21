"""How informative are the old decisions when the orientation labels are absent?

An audit of existing choices, with no new selections or inference. Count the
identification interval directly from the number and sign of answer changes.
"""
import os,sys
import numpy as np
from worker import A
from design import MODELS,sha,save,locked,read
from retention_report import development,held_out


def logits_free(x):
    # [slot, fit, nuisance, source, target, option order]
    assert x.ndim==6 and x.shape[2:]==(2,2,2,2) and x.dtype==np.bool_
    changes=x[:,:,:,0].astype(int)-x[:,:,:,1].astype(int)
    oriented=changes*np.array([1,-1])[:,None]
    return np.stack([(oriented==d).sum((1,2,3,4)) for d in [1,-1]],axis=-1)


def detail(b,c):
    # The first column indexes the true alignment for the original ordered files.
    # Compute this after the choices and do not feed any information back.
    u=logits_free(b)
    v=logits_free(np.broadcast_to(c,b.shape))
    first=u[:,0]>u[:,1]
    ties=u[:,0]==u[:,1]
    last=u[:,0]<u[:,1]
    n=b.size//2
    assert n==len(u)*48 and np.all(u.sum(1)<=48) and np.all(v.sum(1)<=48)
    delta=u-v
    changes=int(delta.sum())
    ambiguity=int(np.abs(delta[:,0]-delta[:,1]).sum())
    low2=changes-ambiguity
    high2=changes+ambiguity
    assert low2==2*delta.min(1).sum() and high2==2*delta.max(1).sum()
    pseudo2=int(2*delta[first,0].sum()+2*delta[last,1].sum()+delta[ties].sum())
    assert low2<=pseudo2<=high2
    actual=int(delta[:,0].sum())
    assert low2<=2*actual<=high2
    recovered=dict(slots=len(u),true_favored=int(first.sum()),tie=int(ties.sum()),false_favored=int(last.sum()),
             baseline_percent=100*int(u[:,0].sum())/n,alignment=100*(int(first.sum())+.5*int(ties.sum()))/len(u))
    scores=dict(pairs=n,lower=50*low2/n,upper=50*high2/n,loss=100*actual/n,
         pseudo=50*pseudo2/n,spread=100*ambiguity/n,center=50*changes/n)
    return recovered,scores


def report(b,rows,ref=None):
    ans={}
    fixed=None
    for k,x in rows.items():
        counts,summary=detail(b,x)
        assert fixed is None or counts==fixed
        fixed=counts
        if ref:
            assert np.isclose(summary['upper'],ref['table'][k]['U'])
            assert np.isclose(summary['loss'],ref['table'][k]['loss'])
        ans[k]=summary
    return dict(**fixed,candidates=ans)


def baseline(m):
    # Student-free check. Use only Matched on the earlier development recordings.
    from calibration import dev_rows
    from retention import blocks
    from measures import pred
    b=blocks(pred(dev_rows(m)['matched']))
    counts,identity=detail(b,b)
    assert identity['upper']==identity['lower']==identity['pseudo']==identity['loss']==0.
    print('Original answers',m,counts)
    return counts


def main():
    summary={}
    for m in MODELS:
        earlier=baseline(m)
        if '--baseline' in sys.argv:continue
        choice=read(A/'budget_lock.json')[m]
        v=report(*development(m),choice)
        assert all(v[k]==x for k,x in earlier.items())
        summary[m]=dict(dev=v)
        if '--dev' not in sys.argv:
            t=report(*held_out(m),read(A/m/'retention.json'))
            print('Test answers',m,t['true_favored'],t['tie'],t['false_favored'])
            summary[m]['test']=t
    if '--baseline' in sys.argv or '--dev' in sys.argv:return
    save(A/'orientation.json',dict(lock=locked(),budget=sha(A/'budget_lock.json'),models=summary,
        note='Diagnostic only. Favor the orientation giving the larger Matched original pair score. Ties split equally.'))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()
