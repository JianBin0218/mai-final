"""Sensitivity to changing the reference bank in addition to quartets and fits."""
import numpy as np
from background import N,ORDER
from background_score import measures
from ordering import pairs,COLS
from analyze import Draws


def counts(n,seed):
    return np.random.default_rng(seed).multinomial(N,np.full(N,1/N),n)


def indicators(x,stems,bank):
    labels,scores=bank
    refs=scores['frame']
    ids=np.array([[labels.index(t) for t in row] for row in stems])
    # [bank,group,pair,fit,layout]. Paired files have the same question and threshold.
    aligned=refs[:,:,ids,:].transpose(0,2,1,3,4)[:,:,:,COLS,:].swapaxes(2,3)
    p,n=pairs(x)
    assert aligned.shape==(N,*p.shape)
    design=np.stack((p[None]>aligned,n[None]>aligned),1)
    return np.ascontiguousarray(design.reshape(N,-1),np.float32)


def replications(blocks,stems,bank,cfg,seed,batch=192):
    g=len(blocks)
    assert g==len(stems)
    draw=Draws(g,cfg)
    c=counts(draw.n,seed)
    assert c.shape==(draw.n,N) and np.all(c.sum(1)==N)
    z=indicators(np.stack([d['frame'] for d in blocks]),stems,bank)
    specs={'old':('matched','match_pair'),'new':('matched','redirect_pair'),'frame':('frame','match_pair')}
    base={k:np.stack([measures(q[a])[f] for q in blocks]) for k,(a,f) in specs.items()}
    result={k:np.empty((draw.n,6),float) for k in ('pair','single',*base)}
    for start in range(0,draw.n,batch):
        region=slice(start,start+batch)
        w=draw.rows[region]
        # Recount how many reference scores are strictly smaller. Counts up to
        # 31 are exactly representable in float32 and the order is an integer.
        rank=c[region].astype(np.float32)@z
        yes=rank.reshape(len(w),2,g,8,6,2)>=ORDER
        p,n=yes[:,0],~yes[:,1]
        good=(p&n).mean((2,4))
        single=(p.mean((2,4))+n.mean((2,4)))/2
        pair=np.einsum('bg,bgs->bs',w,good)
        result['pair'][region]=pair
        result['single'][region]=np.einsum('bg,bgs->bs',w,single)
        for k,v in base.items():
            result[k][region]=pair-w@v
    return result,draw.columns[6]


def intervals(blocks,stems,bank,cfg,seed):
    tables,weights=replications(blocks,stems,bank,cfg,seed)
    def limits(v):return np.quantile(100*v,[.025,.975]).tolist()
    return {k:dict(groups_bank=limits(x.mean(1)),
              crossed_bank=limits(np.einsum('bs,bs->b',x,weights))) for k,x in tables.items()}
