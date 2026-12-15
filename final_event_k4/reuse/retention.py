"""Matching the old diagonal with the correct permutation withheld.

No audio, event names, labels, confidence scores, or off-diagonal responses
are accepted by select(). The selector uses integer counts throughout.
"""
import numpy as np

DIVISORS=(1,2,4,8)
CANDIDATES=tuple(m+'_'+str(d) for d in reversed(DIVISORS) for m in ('direct','rebind'))


def blocks(y):
    """[group,seed,clip,target,layout] to [slot,seed,nuisance,file,prompt,layout]."""
    assert y.dtype==np.bool_ and y.ndim==5 and y.shape[2:]==(4,4,2)
    out=np.stack([y[:,:,((0,2),(1,3)),:2,:],y[:,:,((0,1),(2,3)),2:,:]],1)
    return out.reshape((-1,y.shape[1],2,2,2,2))


def blind(y,flips):
    # Reverse file order independently of prompt order, without telling
    # the selector which rows have been changed. Flips has one bit per slot.
    assert flips.shape==(len(y),) and flips.dtype==np.bool_
    out=y.copy()
    out[flips]=out[flips,:,:,::-1,:,:]
    return out


def two(y):
    """Paired successes per slot, under each of the possible bijections."""
    assert y.dtype==np.bool_ and y.ndim==6 and y.shape[2:]==(2,2,2,2)
    success=y==np.eye(2,dtype=bool)[...,None]
    return np.stack([z.all(3).sum((1,2,3,4)) for z in (success,~success)],axis=-1)


def ceilings(b,c):
    c=np.broadcast_to(c,b.shape)
    loss=two(b)-two(c)
    changed=b!=c
    pair_change=changed.any(3)
    distinct=b[:,:,:,0]!=b[:,:,:,1]
    risk=(pair_change&distinct).sum((1,2,3,4))
    u=loss.max(-1)
    assert np.all(u<=risk)
    denom=b.size//2
    return dict(total=denom,worst=int(u.sum()),d=int(risk.sum()),
                changed=int(changed.sum()),different=int(pair_change.sum()))


def choose(rows,stat):
    """Smallest byte count then single pass. Five pp is exactly one in twenty."""
    divisor=2 if stat=='changed' else 1
    for key in CANDIDATES:
        entry=rows[key]
        if entry[stat]*20<=entry['total']*divisor:return key
    return None


def select(before,candidates):
    assert set(candidates)==set(CANDIDATES) and before.shape[1]==6
    rows={k:ceilings(before,candidates[k]) for k in CANDIDATES}
    # No tie is resolved by observed accuracy.
    rules={stat:choose(rows,stat) for stat in ('worst','d','changed')}
    return dict(counts=rows,choices=rules)
