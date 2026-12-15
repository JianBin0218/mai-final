"""Transcode a complete four-bit frame file. No model or question is needed."""
from functools import lru_cache
import hashlib
import numpy as np
from integrity import record

FACTOR=b'\xf3\xff'
POOL=b'\xf4\xff'
SMALL=(8,4,2)


def dimensions(d,t,div,method):
    """Frame files use their native rank even where the final footer overlaps it."""
    if d not in (4096,3584) or not 0<t<=({4096:750,3584:160}[d]) or div not in SMALL:
        raise ValueError('Unsupported duration, capacity or width.')
    n=8*d//div
    k=min(1056,16*d//t)
    if method=='factor':
        unit=3*(t+k)+16
        rank=min(t,k,8*(n-4)//unit)
        used=4+2*rank+((t+k)*rank*3+7)//8
        assert rank and used<=n
        return dict(method=method,frames=t,rank=rank,axes=k,divisor=div,bytes=n,unused=n-used)
    if method=='pool' and div==8:
        m=(t+3)//4
        r=min(k,2*(n-4)//m)
        return dict(method=method,frames=t,rank=r,axes=k,divisor=div,bytes=n,
                    segments=m,unused=n-4-(m*r+1)//2)
    raise ValueError('Unrecognized transform.')


def frame_coefficients(raw,rms,d):
    info,v=record(np.frombuffer(raw,dtype=np.uint8),d)
    t,k=info['frames'],info['rank']
    u=np.zeros(t*k,dtype=np.float64)
    u[:len(v)]=v.astype(np.float64)-7
    u=u.reshape(t,k)
    return np.sign(u)*np.square(u/3.4)*rms[:k].astype(np.float64)


@lru_cache(maxsize=16)
def rotation(n,side):
    """A fixed signed orthonormal DCT-II. No matrix needs to be shipped."""
    signs=hashlib.shake_256(('factor-3-v1-'+side).encode('ascii')).digest(n)
    s=np.where(np.frombuffer(signs,dtype=np.uint8)&1,-1.,1.)
    mat=np.cos((np.pi/n)*np.outer(np.arange(n,dtype=np.float64),np.arange(n)+.5))
    mat[0]/=np.sqrt(2.)
    mat*=s*np.sqrt(2./n)
    mat.flags.writeable=False
    return mat


def threebits(code):
    x=np.asarray(code,dtype=np.uint8).reshape(-1)
    assert len(x)>0 and x.max()<8
    return np.packbits((x[:,None]>>np.arange(3,dtype=np.uint8))&1,bitorder='little').tobytes()


def levels(data,n):
    bits=np.unpackbits(np.frombuffer(data,dtype=np.uint8),bitorder='little')
    if 3*n>len(bits) or bits[3*n:].any():raise ValueError('Invalid factor padding.')
    x=bits[:3*n].reshape(n,3)
    return x[:,0]+2*x[:,1]+4*x[:,2]


def directions(v):
    a=v.astype(np.float64)-3.5
    return a/np.linalg.norm(a,axis=0)


def round_vectors(a):
    y=a*np.sqrt(len(a))/.59
    return np.clip(np.floor(y)+4,0,7).astype(np.uint8)


def make_factor(z,rms,d,divisors):
    t,k=z.shape
    scale=np.sqrt(rms[:k].astype(np.float64))
    assert np.all(scale>0)
    weighted=z/scale
    u,_,v=np.linalg.svd(weighted,full_matrices=False)
    layouts=[dimensions(d,t,div,'factor') for div in divisors]
    count=max(q['rank'] for q in layouts)
    lu=round_vectors(rotation(t,'time')@u[:,:count])
    rv=round_vectors(rotation(k,'axis')@v[:count,:].T)
    left=rotation(t,'time').T@directions(lu)
    right=rotation(k,'axis').T@directions(rv)
    # Each rank-one atom is a column in a virtual least-squares design.
    # Its Gram product factorizes. Refit amplitudes after rounding directions.
    gram=(left.T@left)*(right.T@right)
    rhs=np.sum(left*(weighted@right),axis=0)
    out={}
    for layout in layouts:
        r=layout['rank']
        coef=np.linalg.lstsq(gram[:r,:r],rhs[:r],rcond=1.e-10)[0].astype('<f2')
        assert np.isfinite(coef).all()
        raw=FACTOR+t.to_bytes(2,'little')+coef.tobytes()+threebits(np.concatenate([lu[:,:r],rv[:,:r]]))
        raw+=bytes(layout['unused'])
        assert len(raw)==layout['bytes']
        out['factor_'+str(layout['divisor'])]=raw
    return out


def edges(t,m):
    return np.arange(m+1)*t//m


def make_pool(z,rms,d):
    t=len(z)
    p=dimensions(d,t,8,'pool')
    m,r=p['segments'],p['rank']
    a=edges(t,m)
    pooled=np.add.reduceat(z[:,:r],a[:-1],axis=0)/np.diff(a)[:,None]
    u=pooled/rms[:r]
    q=(np.sign(u)*np.minimum(7,np.round(3.4*np.sqrt(np.abs(u))))+7).astype(np.uint8).ravel()
    v=np.zeros(2*(p['bytes']-4),np.uint8)
    v[:len(q)]=q
    return POOL+t.to_bytes(2,'little')+(v[::2]+16*v[1::2]).tobytes()


def convert(raw,rms,d,keys):
    assert keys and set(keys)<=({'factor_'+str(div) for div in SMALL}|{'pool_8'})
    z=frame_coefficients(raw,rms,d)
    assert z.shape[1]<=len(rms)
    divs=[div for div in SMALL if 'factor_'+str(div) in keys]
    out=make_factor(z,rms,d,divs) if divs else {}
    if 'pool_8' in keys:out['pool_8']=make_pool(z,rms,d)
    assert set(out)==set(keys)
    return out


def inspect(raw,d):
    tag=raw[:2]
    if tag not in (FACTOR,POOL) or not len(raw) or 8*d%len(raw):
        raise ValueError('Unknown record or incorrect packet size.')
    t=int.from_bytes(raw[2:4],'little')
    p=dimensions(d,t,8*d//len(raw),'factor' if tag==FACTOR else 'pool')
    r=p['rank']
    if tag==FACTOR:
        if not np.isfinite(np.frombuffer(raw[4:4+2*r],dtype='<f2')).all():
            raise ValueError('Invalid amplitudes.')
        levels(raw[4+2*r:],r*(t+p['axes']))
    else:
        v=np.frombuffer(raw[4:],dtype=np.uint8)
        digits=np.stack((v&15,v>>4),axis=1).ravel()
        if digits.max()>14 or digits[r*p['segments']:].any():raise ValueError('Invalid temporal code.')
    return p


def unpack(raw,rms,d):
    info=inspect(raw,d)
    t,k,r=info['frames'],info['axes'],info['rank']
    if info['method']=='factor':
        coef=np.frombuffer(raw[4:4+2*r],dtype='<f2').astype(np.float64)
        packed=levels(raw[4+2*r:],r*(t+k)).reshape(t+k,r)
        left=rotation(t,'time').T@directions(packed[:t])
        right=rotation(k,'axis').T@directions(packed[t:])
        z=((left*coef)@right.T)*np.sqrt(rms[:k].astype(np.float64))
    else:
        m=info['segments']
        v=np.frombuffer(raw[4:],dtype=np.uint8)
        q=np.stack((v&15,v>>4),1).flatten()[:m*r].reshape(m,r).astype(np.float64)-7
        means=np.sign(q)*np.square(q/3.4)*rms[:r]
        z=np.repeat(means,np.diff(edges(t,m)),axis=0)
    assert z.shape[0]==t and np.isfinite(z).all()
    return z.astype(np.float32)


def decoder_inputs(raw,rms,bank):
    import torch
    v=unpack(raw,rms,len(bank['center']))
    coeff=torch.from_numpy(v).to(bank['basis'].device)
    return (coeff@bank['basis'][:,:v.shape[1]].T+bank['center']).contiguous().bfloat16()
