"""Fixed-stride memory file with a single, length-aware shared transform.

Only packing accesses the full PCA file. The format is 64 header bytes, then
little-endian FP32 center, scales, row-major basis, followed by uniform records.
"""
import hashlib
import os
import struct
import tempfile
from pathlib import Path
import numpy as np
from worker import A
from design import read,sha
from capacity import check,DIVISORS

MAGIC=b'AMSET1\r\n'
HEAD=struct.Struct('<8sHHIQ8s')
assert HEAD.size==32


def identity(m):
    meta=read(A/m/'frame_pca.json')
    return meta['width'],bytes.fromhex(meta['sha'])[:8]


def axes(h):
    # The rank of the recording-specific SVD is not the projection width.
    return h['axes'] if h['codec']=='factor' else h['rank']


def overhead(d,k):
    return 64+4*(d+k+d*k)


def accounting(d,k,b,n):
    if b not in {8*d//f for f in DIVISORS} or n<1 or not 1<=k<=1056:
        raise ValueError('Invalid dimensions')
    common=overhead(d,k)
    saved=8*d-b
    cutoff=(common+saved-1)//saved if saved else None
    if cutoff:assert (cutoff-1)*saved<common<=cutoff*saved
    return dict(records=n,width=d,axes=k,record_bytes=b,shared_bytes=common,
                total_bytes=common+n*b,baseline_bytes=8*d*n,
                change_bytes=common-n*saved,break_even=cutoff)


def full_bank(m):
    p=A/m/'frame_pca.npz'
    if sha(p)!=read(p.with_suffix('.json'))['sha']:raise ValueError('Wrong transform file.')
    with np.load(p,allow_pickle=False) as z:return {k:z[k] for k in ('center','rms','basis')}


def prefix(arrays,k):
    return dict(center=arrays['center'],rms=arrays['rms'][:k],basis=arrays['basis'][:,:k])


def serialize(arrays,k):
    sub=prefix(arrays,k)
    return b''.join(np.ascontiguousarray(v,dtype='<f4').tobytes() for v in sub.values())


def pack(m,inputs,out):
    """Two passes allow large collections without materializing a list of raw files.

    inputs() must be a restartable iterator factory yielding individual byte strings.
    """
    n=b=k=0
    source=hashlib.sha256()
    for row in inputs():
        if not n:b=len(row)
        if len(row)!=b:raise ValueError('Use the same byte budget for all rows of one collection.')
        k=max(k,axes(check(m,row)))
        source.update(row)
        n+=1
    if not n:raise ValueError('Empty collection.')
    d,ident=identity(m)
    info=accounting(d,k,b,n)
    header=HEAD.pack(MAGIC,d,k,b,n,ident)
    data=serialize(full_bank(m),k)
    assert len(data)+64==info['shared_bytes']
    digest=hashlib.sha256(header+data).digest()
    out.write(header+digest+data)
    second=hashlib.sha256()
    for i,row in enumerate(inputs(),1):
        if len(row)!=b or i>n:raise ValueError('Row sizes changed during pack.')
        out.write(row)
        second.update(row)
    if second.digest()!=source.digest() or out.tell()!=info['total_bytes']:
        raise ValueError('Inputs changed during pack.')
    return info


def read_header(m,f):
    h=f.read(HEAD.size)
    if len(h)!=HEAD.size:raise ValueError('Truncated collection.')
    tag,d,k,b,n,ident=HEAD.unpack(h)
    if tag!=MAGIC or identity(m)!=(d,ident):raise ValueError('Unexpected file format or model.')
    info=accounting(d,k,b,n)
    checksum=f.read(32)
    raw=f.read(info['shared_bytes']-64)
    if len(raw)!=info['shared_bytes']-64 or hashlib.sha256(h+raw).digest()!=checksum:
        raise ValueError('Invalid transform checksum.')
    if f.seek(0,os.SEEK_END)!=info['total_bytes']:raise ValueError('Collection length mismatch.')
    f.seek(info['shared_bytes'])
    vector=np.frombuffer(raw,dtype='<f4')
    if not np.isfinite(vector).all() or (vector[d:d+k]<=0).any():
        raise ValueError('Invalid transformation.')
    arrays=dict(center=vector[:d],rms=vector[d:d+k],basis=vector[d+k:].reshape(d,k))
    return info,arrays


def read_row(m,f,info,i):
    if type(i)!=int or not 0<=i<info['records']:raise ValueError('Row index outside collection.')
    b=info['record_bytes']
    f.seek(info['shared_bytes']+b*i)
    raw=f.read(b)
    if len(raw)!=b:raise ValueError('Truncated row.')
    details=check(m,raw)
    if axes(details)>info['axes']:raise ValueError('Not enough basis columns for this row.')
    return raw,details


def restored(arrays):
    """Restore the stride of the full table in working memory, with zero unused columns."""
    d,k=arrays['basis'].shape
    bank=dict(center=arrays['center'].astype(np.float32,copy=True),rms=np.zeros(1056,np.float32),
              basis=np.zeros((d,1056),np.float32))
    bank['rms'][:k]=arrays['rms']
    bank['basis'][:,:k]=arrays['basis']
    return bank


def audit(m,f,compare=None):
    info,arrays=read_header(m,f)
    high=0
    seen={}
    total=hashlib.sha256()
    for i in range(info['records']):
        raw,h=read_row(m,f,info,i)
        if compare is not None and raw!=compare(i):
            raise ValueError('Changed row during packing.')
        total.update(raw)
        high=max(high,axes(h))
        k=h['codec']
        seen[k]=seen.get(k,0)+1
    if info['axes']!=high:raise ValueError('Unused trailing columns in collection.')
    return dict(**info,rows_sha256=total.hexdigest(),codecs=seen)


def extract(m,path,i):
    with Path(path).open('rb') as f:
        info,arrays=read_header(m,f)
        buf,h=read_row(m,f,info,i)
    return buf,arrays,info,h


def save_collection(m,paths,target):
    def inputs():
        for path in paths:
            if path.stat().st_size>8*identity(m)[0]:raise ValueError('Record too long.')
            yield path.read_bytes()
    target=Path(target)
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,prefix='.building-') as out:
        expected=pack(m,inputs,out)
        out.seek(0)
        report=audit(m,out)
        assert all(report[k]==v for k,v in expected.items())
        os.link(out.name,target)   # create atomically without replacing an existing name
    return dict(path=str(target),sha256=digest_file(target),model=m,**report)


def digest_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''):
            h.update(data)
    return h.hexdigest()


def digest_input(buf,arrays):
    return hashlib.sha256(serialize(arrays,len(arrays['rms']))+buf).hexdigest()
