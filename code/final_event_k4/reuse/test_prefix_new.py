"""Check both eligibility and failure with deterministic and six-fit outcomes."""
import numpy as np
import prefix_results as r
from prefix_new import code
from measures import BITS
from adaptive_report import values
import adaptive as ad
import progressive as pc


def synthetic(m,ok):
    n=6 if m=='qwen' else 1
    cases=[]
    for i,b in enumerate(BITS):
        # Matched copies the initial truth. A-on-tie is already covered in
        # test_plane_pilot. Construct strict wins and losses here.
        a=(b[:,None]==np.arange(2)[None,:]).astype(float)
        y=np.stack((1-a,a),axis=-1)
        assert y.shape==(4,2,2)
        s=np.broadcast_to(y[None,:,None],(6,4,4,2,2))
        z=np.broadcast_to(y[None],(n,4,2,2))
        row=dict(matched=s,adaptive=z,planes=z if ok else z[...,::-1],
                 whole=z[...,::-1],opus=z)
        if m=='dasheng':row['full']=z
        cases.append(row)
    return values(m,cases,r.METHODS)


def test():
    r.DRAWS=dict(n=110,groups=71,seeds=54)
    for m in ('qwen','dasheng'):
        for good in (True,False):
            page=synthetic(m,good)
            out=r.comparisons([(page,[.1,0.,0.,0.])]*4)
            for k in r.TYPES:
                result=out['claims'][k]
                assert result['success']==good and result['above_whole']==good
                assert not result['above_opus'] and result['pass_opus'] and not result['pass_whole']
            assert out['certificates']['equal']==12
        t=27
        d=4096 if m=='qwen' else 3584
        rng=np.random.default_rng(18)
        space=(np.eye(d,1280,dtype=np.float32),np.zeros(d,np.float32)) if m=='qwen' else None
        raw=ad.encode(rng.normal(size=(t,d)).astype(np.float32),space)
        for j in (8,4,2):
            for k,(small,info) in code(raw,j).items():
                assert info['divisor']==j and info['mode']==k and len(small)==8*d//j
                assert pc.decode(small,space).shape==(t,d)
    print('Verified prefix comparisons, successes, failures and both input widths.')


if __name__=='__main__':test()
