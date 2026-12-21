"""Read labels only after a rank decision. Account for shared references and repeats."""
from collections import defaultdict
import numpy as np
from metrics import BITS
from integrity import yes,recount
from calibration import margins
from ordering import pairs,hard
from analyze import Draws,decision
from background import N,ORDER,fetch,cutoff
from thresholds import sweep

METRICS=('match_pair','redirect_pair','match','redirect','both_correct','ordered','miss','false_alarm')
KINDS=('groups','crossed')


def block(rows):
    """Logits for one quartet. First-question axis is retained only for Matched."""
    out={}
    jj=np.arange(4)
    for k in rows[0]:
        if k not in ('matched','frame','adaptive','opus'):continue
        logits=np.stack([r[k] for r in rows]).swapaxes(0,1)
        z=margins(logits.astype(float))
        if k=='matched':
            assert z.shape==(6,4,4,4,2)
            out['rewrite']=z[:,:,jj,jj]
        else:
            assert z.shape==(6,4,4,2)
        out[k]=z
    return out


def predictions(x,threshold=None):
    if threshold is None:return hard(x)
    assert threshold.shape==(6,4,2)
    # [fit,recording,(initial),target,layout]. No cross-file score here.
    return x>threshold.reshape(6,*([1]*(x.ndim-3)),4,2)


def measures(x,threshold=None):
    p=predictions(x,threshold)
    if p.ndim==4:
        p=np.broadcast_to(p[:,:,None],(6,4,4,4,2))
    assert p.shape==(6,4,4,4,2)
    actual=recount(p.swapaxes(0,1),BITS)
    j=np.arange(4)
    a,b=pairs(p[:,:,j,j][None])
    f,t=pairs((x if x.ndim==4 else x[:,:,j,j])[None])
    # False alarms, misses and order refer to original questions only.
    actual.update(ordered=(f>t).mean((0,1,3)),miss=(~a).mean((0,1,3)),false_alarm=b.mean((0,1,3)))
    assert np.array_equal((a&~b).mean((0,1,3)),actual['match_pair'])
    if x.ndim==4:
        assert np.array_equal(actual['match_pair'],actual['redirect_pair'])
        assert np.array_equal(actual['match'],actual['redirect'])
    assert set(actual)==set(METRICS)
    return actual


def trial(group,stems,bank,extra=False):
    out={}
    for k,z in group.items():
        code='rewrite' if k=='matched' else k
        out[k]=measures(z)
        out[k+'_rank']=measures(z,fetch(stems,bank,code,N))
        if extra and k=='frame':
            for n in (3,7,15):
                out[k+f'_rank{n}']=measures(z,fetch(stems,bank,code,n))
    for suffix in ('','_rank'):
        assert np.array_equal(out['matched'+suffix]['match_pair'],out['rewrite'+suffix]['match_pair'])
    return out


def per_group_matrix(negative,positive):
    """Success counts for all possible threshold intervals at once, by group."""
    g,n=negative.shape
    assert positive.shape==(g,n)
    values,indices=np.unique(np.stack((negative,positive)),return_inverse=True)
    a,b=indices.reshape(2,g,n)
    good=a<b
    h=np.zeros((g,len(values)),dtype=np.int16)
    i=np.where(good)[0]
    np.add.at(h,(i,a[good]),1)
    np.add.at(h,(i,b[good]),-1)
    active=np.cumsum(h,axis=1)
    assert active.min()>=0 and active.max()<=n and not active[:,-1].any()
    return active


def resampled_oracle(data,model,draw):
    """Best offset per fit and layout after *each* group resample. Ties use A."""
    p,n=pairs(data)
    g,t,s,l=p.shape
    assert (g,s)==model.shape and l==2
    step=512
    maximum=np.zeros((draw.n,s))
    best=np.zeros(s)
    for j in range(s):
        for side in range(2):
            x=n[:,:,j,side]
            y=p[:,:,j,side]
            matrix=per_group_matrix(x,y)
            mx=sweep(x.ravel(),y.ravel(),side==0)['count']
            assert matrix.sum(0).max()==mx
            best[j]+=mx
            # One set of cuts can serve all repetitions within a resample.
            z=matrix.astype(float)
            for i in range(0,draw.n,step):
                maximum[i:i+step,j]+=(draw.rows[i:i+step]@z).max(axis=1)
    best/=g*t*l
    maximum/=t*l
    def summarize(y,byfit):
        return dict(mean=float(100*byfit.mean()),groups=np.quantile(100*y.mean(1),[.025,.975]).tolist(),
                    crossed=np.quantile(100*np.einsum('ij,ij->i',y,draw.columns[s]),[.025,.975]).tolist(),
                    per_seed=(100*byfit).tolist())
    return dict(oracle=summarize(maximum,best),rank_minus_oracle=summarize(draw.rows@model-maximum,model.mean(0)-best))


def summarize(blocks,stems,bank,cfg,extra=True):
    assert len(blocks)==len(stems)
    draw=Draws(len(blocks),cfg)
    rows=[trial(z,q,bank,extra) for z,q in zip(blocks,stems)]
    table={k:{f:np.stack([r[k][f] for r in rows]) for f in METRICS} for k in rows[0]}
    summary={k:{f:draw.estimate(y) for f,y in x.items()} for k,x in table.items()}
    spec=set()
    for k in table:
        for comp in ('matched','matched_rank'):
            if k!=comp:spec.add((k,comp))
        if k!='frame_rank':spec.add(('frame_rank',k))
        if '_rank' in k:spec.add((k,k.split('_rank')[0]))
    if 'adaptive' in table:
        for k in ('frame_rank','opus_rank','rewrite_rank','frame','opus'):
            spec.add(('adaptive_rank',k))
    diff={a+'-'+b:{f:draw.estimate(table[a][f]-table[b][f]) for f in METRICS} for a,b in sorted(spec)}
    checks={}
    for name in table:
        if name.startswith('matched'):continue
        strong={name+'-matched':diff[name+'-matched_rank']}
        checks[name]={}
        for mode in KINDS:
            lower=diff.get(name+'-frame',{}).get('match_pair',{}).get(mode,[None])[0]
            test=decision(summary,diff,name,mode)
            equal=decision(summary,strong,name,mode)
            checks[name][mode]=dict(original=test,rank_matched=equal,
                                      repair=test['passed'] and lower is not None and lower>0.)
    result=dict(n=len(blocks),summary=summary,contrasts=diff,tests=checks)
    if extra:
        result['global']=resampled_oracle(np.stack([v['frame'] for v in blocks]),
                        table['frame_rank']['match_pair'],draw)
    return result
