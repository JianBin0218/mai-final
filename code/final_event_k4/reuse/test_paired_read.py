"""Independent finite differences, signs, ties, held-group exclusion and scaling."""
import numpy as np
from paired_read import standardize, criterion, train, hits, select, pairs, WEIGHT, BITS


def test():
    rng=np.random.default_rng(124007)
    x=rng.normal(size=(5,4,4,2,2,7))
    x[:,:,:,:,0,2]=1.
    mask=np.array([False,True,True,True,True])
    a=select(x,'both')
    y,cfg=standardize(a,mask)
    b=a.copy()
    b[0]+=123.
    alt,other=standardize(b,mask)
    assert np.array_equal(y[1:],alt[1:]) and cfg==other
    assert np.all(y[...,2]==0) and np.all(y[...,-2]==1)
    assert y.shape==(5,4,4,2,16) and np.all(y[...,-1]==[1.,-1.])
    assert select(x,'target').shape[-1]==4 and select(x,'direct').shape[-1]==7
    data=pairs(y[mask])
    assert data.shape==(64,2,16)
    assert np.array_equal(pairs((2*BITS.astype(int)-1)[None,:,:,None,None]),-np.ones((8,2,1)))
    for expected,options in [(16,BITS),(0,~BITS),(0,np.ones_like(BITS))]:
        assert hits(np.broadcast_to(options[None,:,:,None],(1,4,4,2)))[0][0]==expected
    for joint in (True,False):
        w=rng.normal(0,.15,16)
        def val(t):
            p=np.exp(data@t)
            if joint:cell=np.log(1+p[:,0]+p[:,1])
            else:cell=np.log((1+p[:,0])*(1+p[:,1]))
            return cell.mean()+WEIGHT*(t@t)
        cost,g,h=criterion(w,data,joint)
        assert abs(cost-val(w))<1.e-11
        step=1.e-5
        unit=np.eye(16)*step
        diff=np.array([(val(w+r)-val(w-r))/(2.*step) for r in unit])
        curve=np.array([(criterion(w+r,data,joint)[1]-criterion(w-r,data,joint)[1])/(2.*step) for r in unit])
        assert np.max(np.abs(diff-g))<1.e-8 and np.max(np.abs(h-curve))<1.e-8
        assert np.linalg.eigvalsh(h)[0]>=2*WEIGHT-1.e-12
        assert np.isfinite(criterion(1.e5*w,data,joint)[0])
        u,note=train(data,joint)
        assert val(u)<val(w) and note['residual']<1.e-8
        v,_=train(-data[:,::-1],joint)
        assert np.allclose(v,-u,atol=1.e-8)
    print('Checked joint and separate losses, paired trials and held-group isolation.')


if __name__=='__main__':test()
