"""Check rank decisions and offset optimization with exhaustive small populations."""
import itertools
import json
import os
import numpy as np
from background import cutoff,roster,old_questions,N,ORDER,BYTES
from background_score import predictions,block,summarize,resampled_oracle,measures
from ordering import pairs,hard,grid_summary
from metrics import BITS
from thresholds import sweep
from analyze import Draws


def exchange():
    rng=np.random.default_rng(17)
    for n in (3,7,15,31):
        for x in (np.arange(n+1),rng.integers(-3,4,n+1),np.zeros(n+1)):
            hits=0
            for j,v in enumerate(x):
                refs=np.delete(x,j)
                p=(1+(refs>=v).sum())/(n+1)
                outcome=v>cutoff(refs,n)
                assert outcome==(p<=.25)
                hits+=outcome
            assert hits<=(n+1)//4
            if len(np.unique(x))==len(x):assert hits==(n+1)//4
    assert cutoff(np.arange(1,32))==ORDER==24


def study():
    rng=np.random.default_rng(411)
    bank=(list('abcd'),{k:rng.integers(-2,3,(31,6,4,2)) for k in ('frame','adaptive','rewrite','opus')})
    groups=[]
    for g in range(5):
        rows=[]
        for _ in range(4):
            rows.append({k:rng.integers(-2,3,shape) for k,shape in
                [('matched',(6,4,4,2,2)),*((k,(6,4,2,2)) for k in ('frame','adaptive','opus'))]})
        groups.append(block(rows))
    opts=dict(n=100,groups=9,seeds=7)
    data=summarize(groups,[bank[0]]*len(groups),bank,opts)
    assert json.loads(json.dumps(data,allow_nan=False))==data
    for g in groups:
        for k,v in g.items():
            refs=bank[1]['rewrite' if k=='matched' else k]
            cmp=predictions(v,cutoff(refs))
            want=(refs.reshape(N,6,*([1]*(v.ndim-3)),4,2)>=v).sum(0)<=7
            assert np.array_equal(cmp,want)
    z=np.stack([g['frame'] for g in groups])
    rate=np.stack([measures(m)['match_pair'] for m in z])
    draw=Draws(len(groups),opts)
    s=resampled_oracle(z,rate,draw)
    assert np.isclose(s['oracle']['mean'],data['global']['oracle']['mean'])
    # Repeat groups explicitly and enumerate every possible threshold, including ties.
    p,n=pairs(z)
    cuts=np.arange(-4.5,5.,.5)
    scores=[]
    for c in cuts:
        ok=hard(p-c)&~hard(n-c)
        scores.append(ok.mean(1))
    grid=np.stack(scores)
    truth=[]
    for w in draw.rows:
        x=np.repeat(grid,np.rint(len(groups)*w).astype(int),axis=1)
        truth.append(x.mean(1).max(0).mean(-1))
    truth=np.array(truth)
    want=draw.rows@rate-truth
    assert np.allclose(s['rank_minus_oracle']['groups'],np.quantile(100*want.mean(1),[.025,.975]))
    assert np.allclose(s['rank_minus_oracle']['crossed'],np.quantile(100*(want*draw.columns[6]).sum(1),[.025,.975]))
    assert np.allclose(s['oracle']['groups'],np.quantile(100*truth.mean(1),[.025,.975]))
    # All scores tie at the cutoff. The rank rule always answers no.
    ties=np.zeros((6,4,4,2))
    result=measures(ties,np.zeros((6,4,2)))
    assert all(result['miss']==1) and not result['false_alarm'].any()
    assert not result['match_pair'].any()
    v=np.broadcast_to((2*BITS.astype(float)-1)[None,:,:,None],ties.shape)
    top=measures(v,np.zeros((6,4,2)))
    assert all(top['match_pair']==1) and all(top['redirect_pair']==1)


def main():
    bank,vocab=roster()
    assert len(bank)==31 and len(set(c['index']//4 for c in bank))==N
    assert not set(old_questions())&vocab and BYTES*N//1024==992
    exchange()
    study()
    print('Qwen reference rank. Exact tails, ties, marginal count, crossings and resampled global oracle passed.')


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()
