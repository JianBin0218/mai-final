"""Certify the scheduling objective from amplitudes alone, without direction bits."""
import numpy as np
from pathlib import Path
import os
import sys
from worker import A,C
from design import MODELS,read,sha,save
from sources import freeze,digest
from progress_dev import FILE,SMALL,WIDTHS
import progressive as pc
import adaptive as ad


def capture(m):
    from adaptive_error import qwen
    import torch
    path=Path(os.environ.get('REUSE_QWEN_DIR',os.environ.get('MAI_MODEL_DIR','/tmp2/b12902071/m_final/model')))
    space=qwen(path) if m=='qwen' else None
    rows=read(A/m/'progress_errors.json')['rows']
    headers=[]
    for i,row in enumerate(rows):
        p=C/'features'/m/'dev'/(str(i)+'.pt')
        assert sha(p)==row['feature']
        y=torch.load(p,map_location='cpu',weights_only=True)
        data=ad.encode(y.float().numpy(),space)
        assert digest(data)==row['full']
        meta=ad.layout(data,WIDTHS[m])[0]
        header=data[:ad.HEAD.size+3*meta['rank']]
        headers.append(dict(packet=digest(data),header=header.hex()))
    freeze(A/m/'plane_headers.json',dict(inputs=sha(A/m/'progress_errors.json'),headers=headers))


def costs(raw):
    # Parse exactly 6+3r bytes. Express squared FP16 values as exact Python integers.
    assert raw[:2]==ad.TAG
    t=int.from_bytes(raw[2:4],'little')
    n=int.from_bytes(raw[4:6],'little')
    assert len(raw)==6+3*n
    hi,lo=zip(*(divmod(v,16) for v in raw[6:6+n]))
    shift=hi[0]-lo[0]
    assert all(a==b+shift for a,b in zip(hi,lo))
    amp=[]
    for j in range(n):
        offset=6+n+2*j
        word=int.from_bytes(raw[offset:offset+2],'little')&0x7fff
        exponent,mantissa=divmod(word,1024)
        assert exponent<31
        v=(1024+mantissa)<<(exponent-1) if exponent else mantissa
        amp.append(v*v)
    M=max(1,max(amp))
    rows=[]
    for left,right,y in zip(hi,lo,amp):
        mult,rem=divmod(y*65536,M)
        weight=max(1,mult+int(2*rem>=M))
        rows.append([0]+[weight*pc.SHARE[left][b+shift]*pc.SHARE[right][b] for b in range(1,right+1)])
    return t,shift,lo,rows


def maxima(d,header,start=None):
    """All unrestricted tier bounds at once. Loop over transitions, not index arrays."""
    t,h,lo,g=costs(header)
    k=1280 if d==4096 else d
    limits=[8*(8*d//i-len(header)) for i in SMALL]
    n=min(sum(lo),max(limits)//(k+t))
    y=np.full(n+1,-1,dtype=np.int64)
    y[0]=0
    optimum=[-1]*len(limits)
    previous=start or [0]*len(lo)
    required=sum(z>0 for z in previous)
    for rank,levels in enumerate(g,1):
        if rank*(h*t+t+k)>max(limits):break
        v=np.full_like(y,-1)
        for delta in range(max(1,previous[rank-1]),min(len(levels),n+1)):
            parent=y[:-delta]
            trial=np.where(parent>=0,parent+levels[delta],-1)
            np.maximum(v[delta:],trial,out=v[delta:])
        y=v
        if rank>=required:
            for i,x in enumerate(limits):
                max_planes=(x-rank*h*t)//(t+k)
                if max_planes>=rank:
                    optimum[i]=max(optimum[i],int(y[:max_planes+1].max()))
    return optimum


def verify(m):
    d=WIDTHS[m]
    src=A/m/'plane_headers.json'
    data=read(src)
    assert data['inputs']==sha(A/m/'progress_errors.json')
    rows=read(A/m/'progress_errors.json')['rows']
    originals=read(A/m/'adaptive_error_rows.json')['rows']
    assert len(data['headers'])==len(rows)==len(originals)==128
    exact={str(i):0 for i in SMALL}
    gaps=[]
    for x,row,before in zip(data['headers'],rows,originals,strict=True):
        assert x['packet']==row['full']==before['adaptive']['sha']
        header=bytes.fromhex(x['header'])
        t,h,lo,g=costs(header)
        assert list(lo)==before['adaptive']['right'] and [b+h for b in lo]==before['adaptive']['left']
        assert t==before['frames'] and d==before['width']
        k=1280 if d==4096 else d
        independent=maxima(d,header)
        prior=[0]*len(lo)
        for j,divisor in enumerate(SMALL):
            r=row['schedule'][str(divisor)]
            bits=r['bits']
            n=sum(b>0 for b in bits)
            assert len(bits)==len(lo) and all(bits[:n]) and not any(bits[n:])
            assert all(a<=w<=b for a,w,b in zip(prior,bits,lo))
            assert 8*len(header)+h*t*n+(k+t)*sum(bits)<=64*d//divisor
            score=sum(g[i][b] for i,b in enumerate(bits))
            assert score==r['units'] and independent[j]==r['ceiling'] and score<=independent[j]
            if score==independent[j]:
                exact[str(divisor)]+=1
            else:
                assert score==maxima(d,header,prior)[j]
            gaps.append(1-score/independent[j])
            prior=bits
    expected=read(FILE)['models'][m]['means']
    assert exact=={k:q['optimal'] for k,q in expected.items()}
    print(m,'certified',exact,'/128 by independent optimizer. Maximum relative surrogate gap',max(gaps))
    return dict(headers=sha(src),checks=len(gaps),equal=sum(exact.values()),counts=exact,
                max_gap=max(gaps),mean_gap=float(np.mean(gaps)))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    result={}
    for m in MODELS:
        if '--capture' in sys.argv:capture(m)
        result[m]=verify(m)
    save(A/'plane_certificate.json',dict(source=sha(FILE),models=result))
