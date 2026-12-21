import numpy as np
import torch
from slot_codec import fit_rows,encode,decode,flatten,to_bank,rank


def test():
    # Exact toy shape, including a residual that vanishes in one channel.
    rng=np.random.default_rng(0)
    train=rng.standard_normal((48,4,4,128),dtype=np.float32)
    train[...,0]=1.
    d=64
    r=rank(d,2,4)
    assert r==64
    rows=[fit_rows(train[:,j],r)[0] for j in range(4)]
    bank=to_bank(rows,'cpu')
    x=torch.tensor(train[0]).reshape(2,2,1,4,128)
    for bits in (4,8):
        raw=encode(x,51,d,bank,bits)
        assert len(raw)==8*d
        bound=raw.clone()
        restored,t=decode(raw,d,bank,bits)
        assert torch.equal(bound,raw) and t==51
        assert restored.shape==x.shape and torch.isfinite(restored).all()
        assert torch.allclose(x[...,0],restored[...,0])
        print(bits,tuple(restored.shape),float((restored-x).square().mean()))
    for w,h in ((4096,32),(3584,28)):
        assert rank(w,h,4)==256 and rank(w,h,8)==128

if __name__=='__main__':test()
