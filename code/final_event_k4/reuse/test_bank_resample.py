"""Compare background resampling with literal repeated file lists."""
import os
import numpy as np
from bank_resample import replications,counts
from background import N,ORDER
from background_score import measures
from analyze import Draws


def check(groups):
    rng=np.random.default_rng(groups+77)
    q=list('abcdefgh')
    names=[rng.choice(q,4,replace=False).tolist() for _ in range(groups)]
    bank=q,{'frame':rng.integers(-2,3,(N,6,len(q),2))}
    rows=[dict(frame=rng.integers(-3,4,(6,4,4,2)),matched=rng.integers(-3,4,(6,4,4,4,2)))
          for _ in names]
    cfg=dict(n=24,groups=7,seeds=13)
    seed=51
    out,weights=replications(rows,names,bank,cfg,seed,5)
    draw=Draws(groups,cfg)
    assert np.allclose(weights,draw.columns[6])
    raw=[(measures(row['matched']),measures(row['frame'])) for row in rows]
    for i,ct in enumerate(counts(draw.n,seed)):
        selected=np.repeat(np.arange(groups),np.rint(draw.rows[i]*groups).astype(int))
        expanded=np.repeat(bank[1]['frame'],ct,axis=0)
        reference=np.sort(expanded,axis=0)[ORDER-1]
        values={k:[] for k in out}
        for j in selected:
            cut=reference[:,[q.index(s) for s in names[j]]]
            z=measures(rows[j]['frame'],cut)
            p=z['match_pair']
            old,frame=raw[j]
            for k,v in dict(pair=p,single=z['match'],old=p-old['match_pair'],
                 new=p-old['redirect_pair'],frame=p-frame['match_pair']).items():
                values[k].append(v)
        for k,arr in values.items():assert np.allclose(np.mean(arr,axis=0),out[k][i],rtol=0,atol=1.e-12)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    for groups in (1,3,7):check(groups)
    print('Shared bank, paired quartets, option layouts and writer counts validated with explicit draws.')
