"""A self-contained bit permutation of an adaptive file with four usable prefixes."""
from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
import adaptive as ad

TAGS={'planes':b'\xf6\xff','whole':b'\xf7\xff'}
DIVISORS=(8,4,2,1)
UNITS=65536
# File format constants. Re-derived from normal centroids in test_progressive.py.
SHARE=((0,),
    (0, 65536),
    (0, 49506, 65536),
    (0, 44385, 59982, 65536),
    (0, 42614, 57146, 63715, 65536),
    (0, 42010, 55095, 62735, 64960, 65536),
    (0, 41812, 53239, 61999, 64660, 65359, 65536),
    (0, 41748, 51413, 61297, 64436, 65271, 65483, 65536),
    (0, 41729, 49650, 60571, 64224, 65207, 65457, 65520, 65536),
    (0, 41724, 47955, 59779, 63996, 65145, 65439, 65513, 65531, 65536),
    (0, 41722, 46570, 59012, 63773, 65087, 65423, 65508, 65529, 65535, 65536),
    (0, 41722, 45389, 58214, 63537, 65025, 65408, 65504, 65528, 65534, 65536, 65536))


@lru_cache(maxsize=11)
def normal(bits):
    n=1<<bits
    x=np.arange(n,dtype=float)+.5-n/2
    step=float(ad.STEP[bits])/math.sqrt(2.)
    cdf=[0.]+[.5*math.erfc(-j*step) for j in range(1-n//2,n//2)]+[1.]
    p=np.diff(cdf)
    assert len(p)==n and p.min()>0.
    return x,p


@lru_cache(maxsize=80)
def levels(bits,high):
    """Conditional midpoint and explained fraction for the original scalar code."""
    if not 0<high<=bits<=11:raise ValueError('invalid bit count')
    x,p=normal(bits)
    if high==bits:return x.astype(np.float32),1.
    size=1<<high
    mass=p.reshape(size,-1).sum(1)
    means=(x*p).reshape(size,-1).sum(1)/mass
    frac=(mass@(means*means))/(p@(x*x))
    return means.astype(np.float32),float(frac)


@dataclass(frozen=True)
class Header:
    mode: str
    width: int
    t: int
    k: int
    h: int
    bits: tuple
    coeff: tuple

    @property
    def offset(self):
        return ad.HEAD.size+3*len(self.bits)

    def cost(self,d):
        return self.h*self.t*sum(b>0 for b in d)+(self.t+self.k)*sum(d)

    def room(self,divisor):
        return 8*(8*self.width//divisor-self.offset)


def header(raw,width):
    if width not in ad.LIMIT or len(raw) not in [8*width//d for d in DIVISORS]:
        raise ValueError('invalid model width or file length')
    tag,t,r=ad.HEAD.unpack_from(raw)
    mode=next((k for k,v in TAGS.items() if tag==v),None)
    k=1280 if width==4096 else width
    if mode is None or not 1<=t<=ad.LIMIT[width] or not 1<=r<=min(t,k):
        raise ValueError('invalid stream header')
    p=ad.HEAD.size
    if p+3*r>=len(raw):raise ValueError('truncated width table')
    widths=raw[p:p+r]
    lo=tuple(v&15 for v in widths)
    h=(widths[0]>>4)-lo[0]
    if not (h==(1 if width==4096 else 3) or h==0 and set(lo)=={3}):
        raise ValueError('invalid bit split')
    if any(not 1<=b<=8 or v>>4!=b+h for b,v in zip(lo,widths)):
        raise ValueError('invalid plane table')
    coef=np.frombuffer(raw,dtype='<f2',offset=p+r,count=r)
    if not np.isfinite(coef).all():raise ValueError('invalid amplitudes')
    obj=Header(mode,width,t,k,h,lo,tuple(map(float,coef)))
    if obj.cost(lo)>obj.room(1) or obj.room(8)<(1+h)*t+k:
        raise ValueError('impossible allocation')
    return obj


def objective(v):
    # Every finite binary16 is an integer multiple of 2**-24. Use Python
    # integers before division. The subsequent sums fit in signed int64.
    power=[int(x*(1<<24))**2 for x in v.coeff]
    top=max(1,max(power))
    w=[max(1,(x*UNITS+top//2)//top) for x in power]
    gains=np.zeros((len(w),9),dtype=np.int64)
    for i,b in enumerate(v.bits):
        for j in range(1,b+1):
            gains[i,j]=w[i]*SHARE[b][j]*SHARE[b+v.h][j+v.h]
    return gains


def best(v,room,gains,start):
    """Exact tier optimum given the directions and planes required by start."""
    stride=v.t+v.k
    limit=min(sum(v.bits),room//stride)
    need=sum(x>0 for x in start)
    if v.cost(start)>room:raise ValueError('initial choice too large')
    # -1 marks an infeasible state. A feasible, nonempty prefix scores >0.
    prev=np.full(limit+1,-1,dtype=np.int64)
    prev[0]=0
    path=np.zeros((len(start),limit+1),np.int8)
    best_value=-1
    winner=0
    for i,b in enumerate(v.bits):
        low=max(start[i],1)
        top=min(limit,(room-(i+1)*v.h*v.t)//stride)
        if top<i+1 or low>top:break
        choices=np.arange(low,min(top,b)+1)[:,None]
        src=np.arange(top+1)[None,:]-choices
        back=prev[np.maximum(src,0)]
        vals=np.where((src<0)|(back<0),-1,back+gains[i,choices])
        idx=vals.argmax(0)
        prev=vals[idx,np.arange(top+1)]
        path[i,:top+1]=idx+low
        if i+1<need:continue
        p=int(prev.argmax())
        if prev[p]>best_value:
            winner,total,best_value=i+1,p,int(prev[p])
    if not winner:raise ValueError('no complete component fits')
    d=[0]*len(start)
    for j in reversed(range(winner)):
        d[j]=int(path[j,total])
        total-=d[j]
    assert total==0 and v.cost(d)<=room and all(a<=z<=b for a,z,b in zip(start,d,v.bits))
    assert sum(int(gains[i,x]) for i,x in enumerate(d))==best_value
    return tuple(d),best_value


def stages(v,stop=1):
    if stop not in DIVISORS:raise ValueError('unsupported divisor')
    start=(0,)*len(v.bits)
    gains=objective(v) if v.mode=='planes' else None
    for divisor in DIVISORS:
        if divisor==1:
            end=v.bits
        elif v.mode=='planes':
            end,_=best(v,v.room(divisor),gains,start)
        else:
            end=list(start)
            for j,b in enumerate(v.bits):
                end[j]=b
                if v.cost(end)>v.room(divisor):
                    end[j]=0
                    break
            end=tuple(end)
        if not end[0] and v.mode!='whole':raise ValueError('no complete direction within prefix')
        assert v.cost(end)<=v.room(divisor) and all(a<=b for a,b in zip(start,end))
        yield divisor,start,end
        if stop==divisor:return
        start=end


def moved(v,start,end):
    for j,(a,b) in enumerate(zip(start,end)):
        if a==b:continue
        yield j,0,(a+v.h if a else 0),b+v.h,v.t
        yield j,1,a,b,v.k


def planes(v):
    return [(j,side,b+(0 if side else v.h),v.k if side else v.t)
            for side in (0,1) for j,b in enumerate(v.bits)]


def permute(raw,width,mode='planes'):
    if len(raw)!=8*width or mode not in TAGS:raise ValueError('need a full adaptive file and a valid mode')
    bits=ad.layout(raw,width)[-1]
    value=TAGS[mode]+raw[2:]
    v=header(value,width)
    cells={}
    p=0
    for j,side,b,n in planes(v):
        cells[j,side]=bits[p:p+b*n].reshape(n,b)[:,::-1].T
        p+=b*n
    order=[]
    for _,start,end in stages(v):
        order.extend(cells[j,side][a:b] for j,side,a,b,n in moved(v,start,end))
    data=np.concatenate([c.ravel() for c in order])
    assert p==len(bits)==len(data)
    out=value[:v.offset]+np.packbits(data,bitorder='little').tobytes()
    assert len(out)<=len(raw)
    return out.ljust(len(raw),b'\0')


def unpack(raw,width):
    v=header(raw,width)
    factor=8*width//len(raw)
    bits=np.unpackbits(np.frombuffer(raw,dtype=np.uint8,offset=v.offset),bitorder='little')
    cells={}
    p=0
    for _,start,end in stages(v,factor):
        for j,side,a,b,n in moved(v,start,end):
            q=p+(b-a)*n
            x=bits[p:q].reshape(b-a,n)
            cells.setdefault((j,side),[]).append(x)
            p=q
    assert p==v.cost(end) and p<=len(bits)
    if factor==1 and bits[p:].any():raise ValueError('nonzero trailing padding')
    return v,end,{k:np.concatenate(y,axis=0) for k,y in cells.items()}


def original(raw,width):
    if len(raw)!=8*width:raise ValueError('cannot invert a partial file')
    v,end,cells=unpack(raw,width)
    assert end==v.bits
    data=np.concatenate([cells[j,side][::-1].T.ravel() for j,side,b,n in planes(v)])
    body=ad.TAG+raw[2:v.offset]+np.packbits(data,bitorder='little').tobytes()
    return body.ljust(len(raw),b'\0')


def describe(raw,width):
    v,end,_=unpack(raw,width)
    return dict(mode=v.mode,frames=v.t,axes=v.k,shift=v.h,bits=list(v.bits),
                rank=sum(x>0 for x in end),widths=list(end),divisor=8*width//len(raw),
                bytes=len(raw),header=v.offset,unused_bits=8*(len(raw)-v.offset)-v.cost(end))


def direction(x,final):
    b=len(x)
    digit=(1<<np.arange(b-1,-1,-1,dtype=np.int32))@x.astype(np.int32)
    ctr,ratio=levels(final,b)
    return ctr[digit],ratio


def decode(raw,space):
    width=4096 if space is not None else 3584
    if len(raw)==8*width:return ad.decode(original(raw,width),space)
    v,active,cells=unpack(raw,width)
    left,right,gains=[],[],[]
    for j,b in enumerate(active):
        if not b:break
        l,u=direction(cells[j,0],v.bits[j]+v.h)
        r,w=direction(cells[j,1],v.bits[j])
        left.append(l)
        right.append(r)
        gains.append(v.coeff[j]*math.sqrt(u*w))
    if not left:
        assert v.mode=='whole'
        blank=np.zeros((v.t,width),dtype=np.float32)
        return blank if space is None else blank+space[1]
    a=ad.unmix(ad.norm(np.stack(left)),'time')
    b=ad.unmix(ad.norm(np.stack(right)),'channel')
    z=(a.T*np.array(gains,np.float32))@b
    if space is not None:z=z@space[0].T+space[1]
    if not np.isfinite(z).all():raise ArithmeticError('nonfinite features')
    return np.ascontiguousarray(z,np.float32)
