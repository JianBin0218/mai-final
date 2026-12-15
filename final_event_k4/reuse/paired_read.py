"""Compare convex losses on the earlier four-input scores only."""
import os
import sys
import numpy as np
from anchors import unpack, A, READS
from design import MODELS, sha, read, save
from calibration import margins, dev_rows
from ordering import COLS, ROWS, NEG
from measures import BITS, pred

WEIGHT=.01
MAIN='joint_both'
RULES=[(name,arms,kind) for arms in ('direct','rebind','both')
      for name,kind in ((f'separate_{arms}',False),(f'joint_{arms}',True))]
RULES.append(('joint_target','target',True))


def criterion(theta,x,joint):
    """The two rows of x per pair already have error signs (-,+)."""
    assert x.shape[1:]==(2,theta.size) and theta.ndim==1
    a=x@theta
    n=len(a)
    v=x.reshape(-1,len(theta))
    if joint:
        b=np.logaddexp(np.logaddexp(a[:,0],a[:,1]),0.)
        p=np.exp(a-b[:,None])
        total=(p[:,:,None]*x).sum(1)
        grad=total.mean(0)
        h=(v.T*p.ravel())@v-total.T@total
    else:
        b=np.logaddexp(a,0.)
        p=np.exp(a-b).ravel()
        grad=p@v/n
        h=(v.T*(p*(1-p)))@v
    loss=b.sum()/n+WEIGHT*(theta@theta)
    return loss,grad+2*WEIGHT*theta,h/n+2*WEIGHT*np.eye(len(theta))


def train(x,joint):
    z=np.zeros(x.shape[-1],float)
    for j in range(1,61):
        loss,g,h=criterion(z,x,joint)
        norm=float(np.linalg.norm(g,np.inf))
        if norm<=1.e-9:
            return z,dict(steps=j,residual=norm,objective=float(loss))
        direction=np.linalg.solve(h,g)
        step=1.
        slope=g@direction
        assert slope>0
        for _ in range(40):
            u=z-step*direction
            if criterion(u,x,joint)[0]<=loss-.1*step*slope+1.e-14:
                z=u
                break
            step*=.5
        else:raise ArithmeticError('backtracking failed')
    raise ArithmeticError('fit did not converge')


def features(m):
    cfg,records=unpack(m,False)
    bank=np.asarray([r['logits'] for r in records[:32]],float)
    assert bank.shape==(32,2,49,2,2)
    lookup={q:i for i,q in enumerate(cfg['bank'])}
    ref=np.stack([*np.quantile(margins(bank),[.5,.25,.75],axis=0),bank.mean((0,4))],-1)
    assert ref.shape==(2,49,2,4)
    rows=[]
    for row,member in zip(records[32:],cfg['roster'][32:],strict=True):
        assert member['key']=='sample' and member['path']==row['path']
        y=np.asarray(row['logits'],float)
        offset=np.broadcast_to(np.asarray(row['offset'])[:,None,:],(2,4,2))
        base=np.stack((margins(y),y.mean(-1),offset),axis=-1)
        bankref=ref[:,[lookup[s] for s in member['stems']]]
        rows.append(np.concatenate((base,bankref),axis=-1))
    # quartet, recording, question, option layout, pathway, feature
    out=np.stack(rows).reshape(12,4,2,4,2,7).transpose(0,1,3,4,2,5)
    assert np.isfinite(out).all()
    return out


def select(x,kind):
    if kind in READS:return x[...,READS.index(kind),:]
    assert kind in ('both','target')
    if kind=='target':x=x[...,:2]
    return x.reshape(*x.shape[:4],-1)


def standardize(x,train_groups):
    v=x[train_groups]
    m=v.mean((0,1,2))
    s=v.std((0,1,2))
    s[s==0]=1.
    y=(x-m)/s
    bias=np.broadcast_to(np.array([[1.,1.],[1.,-1.]]),(*y.shape[:-1],2))
    return np.concatenate((y,bias),axis=-1),dict(center=m.tolist(),scale=s.tolist())


def pairs(y):
    a,b=-y[:,ROWS,COLS],y[:,NEG,COLS]
    return np.stack((a,b),axis=-2).reshape(-1,2,y.shape[-1])


def hits(yes):
    assert yes.shape[1:]==(4,4,2) and yes.dtype==np.bool_
    ok=yes==BITS[None,:,:,None]
    return (ok[:,ROWS,COLS]&ok[:,NEG,COLS]).sum((1,2)),ok.sum((1,2,3))


def fit(x,joint):
    folds=[]
    for i in [*range(len(x)),None]:
        keep=np.arange(len(x))!=(-1 if i is None else i)
        y,cfg=standardize(x,keep)
        theta,detail=train(pairs(y[keep]),joint)
        if i is None:
            final=dict(**cfg,coefficients=theta.tolist(),**detail)
            break
        s=y[i:i+1]@theta
        a,b=hits(np.where(np.arange(2)==0,s>=0,s>0))
        folds.append(dict(held=i,pair=int(a[0]),single=int(b[0]),**detail))
    return dict(groups=folds,fit=final,paired=100*sum(r['pair'] for r in folds)/(16*len(x)),
                single=100*sum(r['single'] for r in folds)/(32*len(x)))


def report(m):
    x=features(m)
    src=A/m/'anchored/complete.json'
    old=dev_rows(m)['matched'][:len(x),0]
    assert old.shape==(12,4,4,2,2)
    paired,_=hits(pred(old))
    ref=float(100*paired.sum()/192)
    prior=read(A/'anchor_results.json')['models'][m]
    assert prior['source']==sha(src) and abs(prior['reference']-ref)<.00051
    rules={key:fit(select(x,k),joint) for key,k,joint in RULES}
    passed=rules[MAIN]['paired']>=ref-5
    print(m,ref,'pass',passed,{k:round(v['paired'],3) for k,v in rules.items()})
    return dict(source=sha(src),reference=ref,rules=rules,advance=passed)


def run():
    models={m:report(m) for m in MODELS}
    obj=dict(models=models,expand=all(r['advance'] for r in models.values()),
       code={k:sha(A/k) for k in ['PAIRED_READ.md','paired_read.py','test_paired_read.py']})
    save(A/'paired_read.json',obj)
    print('Advance?', obj['expand'])


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    run()
