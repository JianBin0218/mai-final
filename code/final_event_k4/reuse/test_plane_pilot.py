"""Exercise the shared-size gate and the independent paired recount on synthetic trials."""
import numpy as np
from plane_pilot import gate, count_rows, CODES, MODELS, SMALL, SEEDS, values, estimate


def test():
    q=dict(matched=72.,planes8=67.,planes4=78.,planes2=79.)
    d=dict(matched=60.,planes8=55.,planes4=62.,planes2=63.)
    assert gate(dict(qwen=q,dasheng=d))['divisor']==8
    d['planes8']-=1.e-7
    assert gate(dict(qwen=q,dasheng=d))['divisor']==4
    q['planes4']=66.
    assert gate(dict(qwen=q,dasheng=d))['eligible']==[2]
    d['planes2']=0.
    assert gate(dict(qwen=q,dasheng=d))['divisor'] is None
    assert len(CODES)==1+2*len(SMALL)==len(set(CODES))
    rng=np.random.default_rng(1706)
    for m in MODELS:
        def sample(n):return rng.integers(-2,3,size=(n,4,2,2)).tolist()
        table=[]
        for _ in range(3):
            rows=[]
            for _ in range(4):
                row={k:sample(len(SEEDS) if m=='qwen' else 1) for k in CODES}
                row['matched']=rng.integers(-2,3,size=(len(SEEDS),4,4,2,2)).tolist()
                if m=='dasheng':row['full']=sample(1)
                rows.append(row)
            data=values(m,rows,CODES)
            for arm in CODES:assert np.array_equal(count_rows(rows,arm),data[arm]['match_pair'])
            table.append(data)
        out=estimate(table,dict(n=54,groups=184,seeds=372),CODES)
        assert set(out['tests'])==set(CODES)
    print('Verified fixed common divisor, abstention, ties and paired prefix counts.')


if __name__=='__main__':test()
