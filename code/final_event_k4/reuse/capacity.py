"""Portable validation and reduction of one record. No model, audio or prompts."""
import json
import numpy as np
from worker import A
from integrity import record
from design import sha

DIVISORS=(1,2,4,8)


def size(m):
    return json.loads((A/m/'frame_pca.json').read_text())['width']


def selected(m):
    config=A/'budget_lock.json'
    if not config.is_file():raise ValueError('No frozen recommendation. Use an explicit budget.')
    d=json.loads(config.read_text())
    assert sha(A/'lock.json')==d['lock']
    choice=d[m]['choices']['worst']
    if choice is None:raise ValueError('No recommended budget for this model. Choose an explicit budget.')
    method,div=choice.split('_')
    assert method in ('direct','rebind') and int(div) in DIVISORS
    return method,int(div)


def check(m,raw):
    width=size(m)
    options={8*width//i:i for i in DIVISORS}
    if len(raw) not in options:raise ValueError(f'Expected one of {list(options)} bytes for {m}, found {len(raw)}')
    div=options[len(raw)]
    from factor import FACTOR,POOL,inspect
    if raw[:2] in (FACTOR,POOL):
        header=inspect(raw,width)
        header['codec']=header.pop('method')
        header['padding_bytes']=header.pop('unused')
        header.pop('bytes')
        return header
    try:
        h,_=record(np.frombuffer(raw,dtype=np.uint8),width,div=div)
    except (ValueError,AssertionError) as exc:
        raise ValueError('Invalid frame count, coefficient or padding') from exc
    # The public CLI accepts at most 30 seconds of audio. Reject a bogus
    # length that could make an out-of-format record exhaust decoder memory.
    if h['frames']>{'qwen':750,'dasheng':160}[m]:raise ValueError('Frame count exceeds the supported duration.')
    return dict(codec="frame",divisor=div,**h)


def reduce_record(m,raw,div):
    """Drop channels per frame while keeping already quantized values bit-exact."""
    width=size(m)
    info=check(m,raw)
    if info['codec']!='frame':raise ValueError('Reduction expects a frame record.')
    old=info['divisor']
    if div not in DIVISORS or div<old:raise ValueError('A previously discarded channel cannot be restored.')
    if div==old:return raw
    n=width*8//div
    t=info['frames']
    rank=min(1056,2*n//t)
    if rank<1:raise ValueError('Too few bytes for one component per frame.')
    a=np.frombuffer(raw,dtype=np.uint8)
    _,v=record(a,width,div=old)
    # Except for the last four coefficients overwritten by the length field.
    digits=np.full(t*info['rank'],7,dtype=np.uint8)
    digits[:len(v)]=v
    packed=np.zeros(2*n,dtype=np.uint8)
    packed[:t*rank]=digits.reshape(t,-1)[:,:rank].reshape(-1)
    out=packed[::2]+16*packed[1::2]
    out[-2:]=a[-2:]
    blob=out.tobytes()
    assert check(m,blob)['rank']==rank
    return blob

def transcode(m,raw,div):
    """The actual directions and amplitudes must all fit in the smaller bytes."""
    from factor import convert,SMALL
    base=check(m,raw)
    if base['divisor']!=1 or base['codec']!='frame' or div not in SMALL:
        raise ValueError('Use a full-size frame record and a divisor of 2, 4 or 8.')
    f=A/m/'frame_pca.npz'
    assert sha(f)==json.loads(f.with_suffix('.json').read_text())['sha']
    with np.load(f,allow_pickle=False) as z:rms=z['rms']
    key='factor_'+str(div)
    blob=convert(raw,rms,size(m),[key])[key]
    header=check(m,blob)
    assert header['frames']==base['frames'] and header['divisor']==div
    return blob


def position_rule(m,key,header):
    from positions import SIZES
    if key=='full':return key
    if header['divisor']!=1:raise ValueError('Shortened reads require the full-size frame format.')
    if key=='selected':
        if header['frames']!=SIZES[m]:raise ValueError('The selected length is defined for the measured input length only.')
        from position_design import stamp
        plan=json.loads((A/'position_lock.json').read_text())
        assert plan['stamp']==stamp()
        name=plan[m]['winner']
        if not name:raise ValueError('No selected length available.')
        return name
    if key not in ('4','16') or int(key)>header['frames']:raise ValueError('Invalid acoustic length.')
    return 'optimal_time_'+key
