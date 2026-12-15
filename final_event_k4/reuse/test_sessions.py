"""Independent sequential replay of all binary outcomes and possible trigger orders."""
import itertools
import numpy as np
from sessions import session


def check():
    rows=np.array(list(itertools.product([False,True],repeat=12)),dtype=bool)
    h,f,t=np.split(rows,3,axis=1)
    theory=session(h,f,t)
    totals={k:np.zeros(len(rows)) for k in ('saved','drift','repeat','affected','cached','vs_full')}
    plans=[]
    hits=[]
    for order in itertools.permutations(range(4)):
        paid=np.zeros(len(rows),bool)
        answer=np.zeros_like(h)
        calls=np.zeros(len(rows),int)
        fixed=np.zeros_like(h)
        warm=np.zeros(len(rows),bool)
        fixed_calls=np.zeros(len(rows),int)
        for j in order:
            fixed_calls+=1
            fixed[:,j]=h[:,j]
            warm|=t[:,j]
            fixed[t[:,j],j]=f[t[:,j],j]
            fixed_calls+=t[:,j]
            calls+=1
            calls+=(~paid&t[:,j])
            paid|=t[:,j]
            answer[:,j]=np.where(paid,f[:,j],h[:,j])
        plans.append(answer)
        hits.append(answer.all(1))
        assert np.array_equal(paid,warm)
        assert np.array_equal(fixed,np.where(t,f,h))
        assert np.array_equal(fixed.all(1),theory['fixed'])
        assert np.array_equal(fixed_calls-calls,4*theory['extra'])
        assert np.array_equal(paid,calls==5) and (calls>=4).all()
        assert np.all((answer!=f)<=(np.where(t,f,h)!=f))
        totals['saved']+=.5*(~paid)
        totals['repeat']+=calls-4
        totals['drift']+=(answer!=f).mean(1)
        totals['affected']+=(answer!=f).any(1)
        totals['cached']+=answer.all(1)
        totals['vs_full']+=answer.all(1).astype(int)-f.all(1).astype(int)
    assert np.array_equal((np.asarray(plans)!=plans[0]).any((0,2)),theory['order'])
    assert np.array_equal((np.asarray(hits)!=hits[0]).any(0),theory['order_success'])
    for k,v in totals.items():np.testing.assert_allclose(v/24,theory[k],rtol=0,atol=1.e-14)
    print(f'{len(rows)*24:,} ordered sessions agree under both cache policies.')


if __name__=='__main__':check()
