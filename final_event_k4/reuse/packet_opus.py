"""A compact, deterministic mono Opus stream. Six bytes overhead per recording.

All inputs are 16 kHz float mono. At a fixed byte cap we allocate a uniform
number of bytes per 60 ms with integer remainders spread across time. This
avoids the container or per-packet size overhead penalizing the waveform.
"""
import ctypes as ct
from functools import lru_cache
import io,hashlib,math,os,struct
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from worker import K,A,C

RATE=16_000
STEP=960
HEADER=struct.Struct('<IH')
VERSION='libopus 1.6.1'
LIB=A/'build/opus/opus-1.6.1/.libs/libopus.so'
OPUS_APPLICATION_AUDIO=2049
SET_BITRATE=4002
SET_VBR=4006
SET_COMPLEXITY=4010
GET_LOOKAHEAD=4027


@lru_cache(None)
def lib():
    obj=ct.CDLL(str(LIB.resolve()))
    p=ct.c_void_p
    n=ct.c_int
    err=ct.POINTER(n)
    def define(name,y,*x):
        f=getattr(obj,'opus_'+name)
        f.argtypes=x
        f.restype=y
    define('get_version_string',ct.c_char_p)
    define('encoder_create',p,n,n,n,err)
    define('encoder_destroy',None,p)
    define('encoder_ctl',n,p,n)
    define('decoder_create',p,n,n,err)
    define('decoder_destroy',None,p)
    define('encode_float',n,p,p,n,p,n)
    define('decode_float',n,p,p,n,p,n,n)
    assert obj.opus_get_version_string().decode()==VERSION
    return obj


def mono(p):
    x,sr=sf.read(p,dtype='float32',always_2d=True)
    x=x.mean(axis=1)
    g=math.gcd(sr,RATE)
    return resample_poly(x,RATE//g,sr//g).astype('float32')


def blocks(total,samples,delay):
    assert 0<samples<=30*RATE and 0<=delay<STEP
    size=total-HEADER.size
    parts=(samples+delay+STEP-1)//STEP
    assert 2*parts<=size<=1275*parts
    for i in range(parts):
        yield (size*(i+1))//parts-(size*i)//parts


def pack(x,limit):
    assert x.ndim==1 and x.dtype==np.float32 and np.isfinite(x).all()
    api=lib()
    error=ct.c_int()
    encoder=api.opus_encoder_create(RATE,1,OPUS_APPLICATION_AUDIO,ct.byref(error))
    assert encoder and error.value==0
    try:
        ctl=api.opus_encoder_ctl
        assert ctl(encoder,SET_COMPLEXITY,10)==0 and ctl(encoder,SET_VBR,0)==0
        skip=ct.c_int()
        assert ctl(encoder,GET_LOOKAHEAD,ct.byref(skip))==0
        delay=skip.value
        out=bytearray(HEADER.pack(len(x),delay))
        schedule=list(blocks(limit,len(x),delay))
        padded=np.zeros(STEP*len(schedule),dtype='float32')
        padded[:len(x)]=x
        scratch=ct.create_string_buffer(4000)
        for i,sz in enumerate(schedule):
            target=round(sz*8*RATE/STEP)
            assert ctl(encoder,SET_BITRATE,target)==0
            actual=api.opus_encode_float(encoder,padded[i*STEP:].ctypes.data,STEP,scratch,len(scratch))
            assert actual==sz,(actual,sz,target)
            out.extend(scratch.raw[:actual])
        assert len(out)==limit
        return bytes(out)
    finally:
        api.opus_encoder_destroy(encoder)


def unpack(payload):
    api=lib()
    n,skip=HEADER.unpack_from(payload)
    schedule=list(blocks(len(payload),n,skip))
    samples=np.empty(len(schedule)*STEP,dtype='float32')
    error=ct.c_int()
    decoder=api.opus_decoder_create(RATE,1,ct.byref(error))
    assert decoder and error.value==0
    try:
        start=HEADER.size
        for i,sz in enumerate(schedule):
            packet=payload[start:start+sz]
            count=api.opus_decode_float(decoder,packet,sz,samples[i*STEP:].ctypes.data,STEP,0)
            assert count==STEP,(i,count)
            start+=sz
        assert start==len(payload) and n+skip<=len(samples)
        assert np.isfinite(samples).all()
        return samples[skip:skip+n].copy()
    finally:
        api.opus_decoder_destroy(decoder)


def decoded(payload):
    x=unpack(payload)
    p=io.BytesIO()
    sf.write(p,x,RATE,format='WAV',subtype='FLOAT')
    p.seek(0)
    return p,hashlib.sha256(x.tobytes()).hexdigest()


def path(m,key,j,div):
    return C/'packet_opus'/m/f'{key}-{j}-{div}.bin'
