"""Verify the recovery partition and the two option-order tie conventions."""
from itertools import product
import numpy as np
import os
from pair_recovery import CANDIDATES,CELLS,decompose,directions
from ordering import ROWS,COLS,NEG


def transitions():
    rows=np.array([v for v in product([False,True],repeat=4) if not v[1] or v[3]],bool)
    out=decompose(*rows.T)
    for i,(b,f,c,o) in enumerate(rows.astype(int)):
        assert sum(int(out[k][i]) for k in CELLS)==abs(c-f)
        assert out['old_effect'][i]==b*(c-f)
        assert out['other_effect'][i]==(1-b)*(c-f)
        assert out['restored_unordered'][i]==(b and not f and c and not o)
        assert out['net'][i]==c-f


def decisions():
    rng=np.random.default_rng(559)
    n=4
    prompts=[list('abcd')]*n
    threshold={s:rng.integers(-2,3,(6,2)) for s in prompts[0]}
    for model in ('qwen','dasheng'):
        trial=[]
        for ix in range(n):
            rows=[]
            for rec in range(4):
                data={k:rng.integers(-2,3,(6 if model=='qwen' else 1,4,2,2)) for k in ('frame',*CANDIDATES)}
                data['matched']=rng.integers(-2,3,(6,4,4,2,2))
                rows.append(data)
            trial.append(rows)
        hit,order=directions(trial,prompts,threshold if model=='qwen' else None)
        for arm,results in hit.items():
            for u,i,j,l in np.ndindex(*results.shape):
                def reply(row):
                    v=trial[u][row]
                    s=COLS[i]
                    if arm=='matched':
                        ab=v[arm][j,s,s,l]
                    else:
                        which='frame' if arm=='frame_rank' else arm
                        ab=v[which][j if model=='qwen' else 0,s,l]
                    f=ab[l]-ab[1-l]
                    if arm=='frame_rank':answer=f>threshold[prompts[u][s]][j,l]
                    else:answer=np.argmax(ab)==l
                    return answer,f
                p,a=reply(ROWS[i])
                m,b=reply(NEG[i])
                assert results[u,i,j,l]==(p and not m)
                if arm=='frame':assert order[u,i,j,l]==(a>b)
        if model=='qwen':
            assert not (hit['frame_rank']&~order).any()


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    transitions()
    decisions()
    print('Recovery attribution, all transitions, margin ordering, ties and layout decisions passed.')
