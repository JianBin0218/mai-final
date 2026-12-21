"""Exhaustive allocation, independent bit order, partial input and centroid identities."""
import itertools
import numpy as np
import adaptive as ad
import progressive as p


def test_tables():
    for b in range(1,12):
        x,prob=p.normal(b)
        assert abs(sum(prob)-1.)<1.e-12 and np.allclose(prob,prob[::-1])
        assert len(x)==len(prob)==1<<b
        for d in range(1,b+1):
            c,q=p.levels(b,d)
            assert int(q*p.UNITS+.5)==p.SHARE[b][d]
            assert np.allclose(c,-c[::-1])
            err=(x-np.repeat(c,1<<(b-d)))**2
            assert abs((1-q)-(err@prob)/(prob@(x*x)))<1.e-11
            assert p.SHARE[b][d]>=p.SHARE[b][d-1]
            assert np.array_equal(p.levels(b,b)[0],x)


def test_best():
    rng=np.random.default_rng(11132)
    for _ in range(120):
        n=int(rng.integers(1,6))
        widths=rng.integers(1,6,n).tolist()
        h=int(rng.integers(0,4))
        v=p.Header('planes',4096,4,7,h,tuple(widths),tuple(rng.integers(-5,6,n)))
        gain=p.objective(v)
        choices=[]
        for r in range(1,n+1):
            for parts in itertools.product(*(range(1,w+1) for w in widths[:r])):
                seq=parts+(0,)*(n-r)
                val=sum(int(gain[i,b]) for i,b in enumerate(seq))
                choices.append(((-val,r,sum(seq),*reversed(seq)),v.cost(seq),seq))
        first=(0,)*n
        for fraction in (.27,.53,.85,1.):
            room=max(v.t*(1+h)+v.k,round(fraction*v.cost(v.bits)))
            target=min(q for q in choices if q[1]<=room and all(u<=w for u,w in zip(first,q[2])))
            a,b=p.best(v,room,gain,first)
            assert a==target[2] and b==-target[0][0]
            first=a


def slow_order(raw,width,mode):
    # Per-digit arithmetic from unpermuted little-endian bytes. No reshape,
    # packbits, unpackbits or stream packet reader participates.
    tag,t,r=ad.HEAD.unpack_from(raw)
    assert tag==ad.TAG
    temp=p.TAGS[mode]+raw[2:]
    v=p.header(temp,width)
    q=8*(6+3*r)
    at={}
    for side,n in enumerate((t,v.k)):
        for i,b in enumerate(v.bits):
            z=b+(0 if side else v.h)
            at[i,side]=q
            q+=n*z
    src=raw
    saved=bytearray(temp[:v.offset])
    byte=shift=0
    for _,before,after in p.stages(v):
        for i,(u,w) in enumerate(zip(before,after)):
            for side,n in enumerate((t,v.k)):
                extra=0 if side else v.h
                lo=u+extra if u else 0
                hi=w+extra if w else 0
                z=v.bits[i]+extra
                for bit in range(z-1-lo,z-1-hi,-1):
                    for j in range(n):
                        k=at[i,side]+j*z+bit
                        byte|=((src[k//8]>>(k%8))&1)<<shift
                        shift+=1
                        if shift==8:
                            saved.append(byte)
                            byte=shift=0
    if shift:saved.append(byte)
    return bytes(saved).ljust(len(raw),b'\0')


def record(t,d,h,bits,rng):
    k=1280 if d==4096 else d
    heads=ad.HEAD.pack(ad.TAG,t,len(bits))
    w=bytes(16*(n+h)+n for n in bits)
    amp=rng.normal(size=len(bits)).astype('<f2').tobytes()
    n=sum(bits)*(k+t)+t*h*len(bits)
    body=np.packbits(rng.integers(0,2,n,dtype=np.uint8),bitorder='little').tobytes()
    blob=heads+w+amp+body
    assert len(blob)<=8*d
    return blob.ljust(8*d,b'\0')


def invalid(fn):
    try:fn()
    except (ValueError,ArithmeticError):return
    raise AssertionError('invalid input accepted')


def test_stream():
    rng=np.random.default_rng(1785)
    Q=np.zeros((4096,1280),np.float32)
    np.fill_diagonal(Q,1.)
    pair=(Q,np.full(4096,.125,dtype=np.float32))
    for d,t,h,widths in [(3584,7,3,[8,6,4,2,1]),(3584,50,0,[3]*18),
                (4096,39,1,[8,7,6,5,2,1]*4),(4096,1,1,[4])]:
        ref=record(t,d,h,widths,rng)
        space=pair if d==4096 else None
        for mode in p.TAGS:
            stream=p.permute(ref,d,mode)
            assert p.original(stream,d)==ref
            assert stream==slow_order(ref,d,mode)
            assert p.decode(stream,space).tobytes()==ad.decode(ref,space).tobytes()
            for div in p.DIVISORS[:-1]:
                f=stream[:len(stream)//div]
                info=p.describe(f,d)
                assert info['divisor']==div
                result=p.decode(f,space)
                assert result.shape==(t,d) and np.isfinite(result).all()
                assert info['rank']>0 or mode=='whole' and np.all(result==0.)
                # Destroy the rest of the file, including incomplete planes in this tier.
                q=len(f)*8-info['unused_bits']
                alt=np.unpackbits(np.frombuffer(stream,np.uint8),bitorder='little')
                alt[q:]^=1
                b=np.packbits(alt,bitorder='little').tobytes()[:len(f)]
                assert p.decode(b,space).tobytes()==result.tobytes()
                invalid(lambda:p.original(f,d))
            bad=bytearray(stream)
            bad[-1]|=128
            invalid(lambda:p.original(bytes(bad),d))
            invalid(lambda:p.describe(stream[:-1],d))
            invalid(lambda:p.describe(stream[:6]+b'\0'+stream[7:],d))
            invalid(lambda:p.describe(b'\0\0'+stream[2:],d))
            invalid(lambda:p.describe(ref,d))
    print('Verified prefix allocation against exhaustive search, centroids, bit order and truncated inputs.')


if __name__=='__main__':
    test_tables()
    test_best()
    test_stream()
