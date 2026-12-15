"""Quantize a recording in its own singular directions at fixed total bytes.

Only a frozen projection and the record are required. No vocabulary, calibration
corpus, waveform, cached features, question or fitted writer enters the codec.
"""
from functools import lru_cache
import hashlib
import struct
import numpy as np

TAG = b'\xf5\xff'
HEAD = struct.Struct('<2sHH')
# Uniform midrise steps in standard deviations, indexed by number of bits.
STEP = np.array([0.,1.,.996,.586,.335,.188,.104,.057,.031,.0168,.009,.0048], np.float32)
LIMIT = {4096:750, 3584:160}


def projector(weight, bias):
    w = np.asarray(weight)
    b = np.asarray(bias)
    if w.shape != (4096,1280) or b.shape != (4096,):
        raise ValueError('Expected the 1280 to 4096 frozen affine map.')
    # Positive diagonal removes sign ambiguity. Only derived scratch space.
    y = np.asarray(w, np.float64)
    g = np.linalg.cholesky(y.T @ y)
    q = np.linalg.solve(g, y.T).T
    if np.max(np.abs(q.T @ q - np.eye(len(g)))) > 2.e-7:
        raise ValueError('Degenerate projection.')
    return np.ascontiguousarray(q, np.float32), b.astype(np.float32)


def coordinates(x):
    """Call once per process after loading the unchanged model."""
    if x.m.embed.embedding_dim == 3584:
        return None
    m = x.m.base.multi_modal_projector.linear
    return projector(m.weight.detach().cpu().float().numpy(), m.bias.detach().cpu().float().numpy())


@lru_cache(maxsize=48)
def phase(n, side):
    h = hashlib.shake_256(('acoustic-v1-' + side).encode('ascii')).digest(n)
    signs = np.where(np.frombuffer(h,dtype=np.uint8)&1, -1., 1.).astype(np.float32)
    freq = np.exp(-.5j*np.pi*np.arange(n)/n) * np.sqrt(.5/n)
    freq[0] /= np.sqrt(2.)
    return signs, freq.astype(np.complex64)


def mix(x, side):
    """Apply a fixed sign flip and orthonormal type-II DCT to each row."""
    s, f = phase(x.shape[-1], side)
    z = x*s
    a = np.fft.rfft(np.concatenate((z,z[:,::-1]),axis=1), axis=1)
    return np.ascontiguousarray((a[:,:-1]*f).real, np.float32)


def unmix(y, side):
    s, f = phase(y.shape[-1], side)
    a = np.zeros((len(y), len(s)+1), np.complex64)
    a[:,:-1] = y/f
    return np.ascontiguousarray(np.fft.irfft(a,axis=1)[:,:len(s)]*s,np.float32)


def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1.e-20)


def discretize(x, bits):
    """One code width per direction. No real-valued scale is transmitted."""
    p = np.asarray(bits, np.int32).reshape(-1,1)
    half = (1 << (p-1)).astype(np.float32)
    raw = np.floor(x * np.float32(np.sqrt(x.shape[1]))/STEP[p]) + half
    return np.maximum(0, np.minimum(raw,2*half-1)).astype(np.uint16)


def directions(digits, bits):
    p = np.asarray(bits,np.int32).reshape(-1,1)
    return norm(digits.astype(np.float32) + .5 - (1 << (p-1)).astype(np.float32))


def cos2(x, bits):
    return np.sum(x*directions(discretize(x,bits),bits),axis=1)**2


def capacity(t, k, nbytes, shift):
    fixed = 24 + shift*t
    room = 8*(nbytes-HEAD.size)
    return min(t,k,room//(t+k+fixed)), room, fixed


def allocate(scores, t, k, nbytes, shift):
    """Exact prefix optimum for the separable captured-energy surrogate.

    Row i, column b-1 is the value of retaining component i at b bits per
    right coordinate and b+shift per left coordinate. One byte per component
    carries both widths and two bytes its amplitude. Ties use first maximum.
    """
    count, room, fixed = capacity(t,k,nbytes,shift)
    count = min(count,len(scores))
    stride = t+k
    width = room//stride + 1
    if count < 1:
        raise ValueError('Insufficient capacity')
    widths = np.arange(1,scores.shape[1]+1,dtype=np.int64)
    prev = np.arange(width)[None,:] - widths[:,None]
    prev[prev < 0] = width
    best = np.full(width+1,-np.inf)
    best[0] = 0.
    path = np.zeros((count,width),np.uint8)
    record = -np.inf
    for i in range(count):
        vals = best[prev] + scores[i,:,None]
        path[i] = 1 + vals.argmax(axis=0)
        best[:-1] = vals.max(axis=0)
        last = (room-(i+1)*fixed)//stride
        pos = best[:last+1].argmax()
        if best[pos]>record:
            record = best[pos]
            rank, total = i+1, pos
    bits = np.empty(rank,np.int32)
    for j in range(rank-1,-1,-1):
        bits[j] = path[j,total]
        total -= bits[j]
    assert total == 0 and rank*fixed+stride*bits.sum()<=room
    return bits


def components(z, count):
    # The short dimension is time. The finite-precision spectrum may have
    # small negative eigenvalues at the tail.
    eig, u = np.linalg.eigh((z@z.T).astype(np.float64))
    rank = min(count,max(1,int(np.count_nonzero(eig > eig[-1]*1.e-10))))
    left = np.ascontiguousarray(u[:,::-1][:,:rank].T, np.float32)
    v = left@z
    energy = np.einsum('ij,ij->i',v,v,dtype=np.float64)
    right = norm(v)
    return mix(left,'time'), mix(right,'channel'), energy


def encode_block(z, l, r, bits, shift, nbytes):
    rank = len(bits)
    hi = bits + shift
    ql = discretize(l[:rank],hi)
    qr = discretize(r[:rank],bits)
    left = unmix(directions(ql,hi),'time')
    right = unmix(directions(qr,bits),'channel')
    # Refit using the Gram matrix of the actual quantized rank-one atoms.
    gram = (left@left.T)*(right@right.T)
    b = np.sum((left@z)*right,axis=1)
    coef = np.linalg.lstsq(gram.astype(np.float64), b, rcond=1.e-8)[0].astype('<f2')
    if not np.isfinite(coef).all():
        raise ValueError('Unrepresentable singular amplitude.')
    # One continuous bitstream in two runs. No padding between the sides.
    body = HEAD.pack(TAG, len(z), rank) + (16*hi+bits).astype(np.uint8).tobytes() + coef.tobytes()
    n = np.r_[np.full(rank,len(z)),np.full(rank,z.shape[1])]
    widths = np.r_[hi,bits]
    vals = np.r_[ql.ravel(), qr.ravel()]
    lens = np.repeat(widths,n)
    x = np.repeat(vals,lens)
    idx = np.arange(len(x)) - np.repeat(np.cumsum(lens)-lens,lens)
    body += np.packbits((x>>idx)&1,bitorder='little').tobytes()
    if len(body)>nbytes:
        raise ValueError('Record overflow.')
    return body.ljust(nbytes,b'\0')


def encode(a, space, fixed=False, divisor=1):
    a = np.ascontiguousarray(a, np.float32)
    t,d = a.shape
    if not (0<t<=LIMIT.get(d,0)) or (space is None)!=(d==3584):
        raise ValueError('Unsupported audio prefix or projection.')
    if not np.isfinite(a).all() or divisor not in (1,2,4,8):
        raise ValueError('Invalid feature matrix or byte count.')
    z = a if space is None else (a-space[1]) @ space[0]
    k = z.shape[1]
    nbytes = 8*d//divisor
    shift = 0 if fixed else (1 if d==4096 else 3)
    count, room, header = capacity(t,k,nbytes,shift)
    left,right,e = components(z,count)
    if fixed:
        r = min(len(e),room//(3*(t+k)+header))
        if r < 1:
            raise ValueError('Record too small for uniform precision.')
        bits = np.full(r,3,dtype=np.int32)
    else:
        scores = np.array([e*cos2(left,b+shift)*cos2(right,b) for b in range(1,9)]).T
        bits = allocate(scores,t,k,nbytes,shift)
    return encode_block(z,left,right,bits,shift,nbytes)


def layout(raw,d):
    if d not in LIMIT or len(raw) not in {8*d//i for i in (1,2,4,8)}:
        raise ValueError('Wrong file size or model.')
    tag,t,r = HEAD.unpack_from(raw)
    k = 1280 if d==4096 else d
    if tag!=TAG or not 0<t<=LIMIT[d] or not 0<r<=min(t,k) or HEAD.size+3*r>=len(raw):
        raise ValueError('Invalid matrix header.')
    h = np.frombuffer(raw,offset=HEAD.size,count=r,dtype=np.uint8).astype(np.int64)
    hi,lo = h>>4,h&15
    p = HEAD.size+r
    coef = np.frombuffer(raw,offset=p,count=r,dtype='<f2').astype(np.float32)
    p += 2*r
    shift = 1 if d==4096 else 3
    if not (np.isfinite(coef).all() and (lo>0).all() and (lo<=8).all()
            and (np.all(hi-lo==shift) or np.all((lo==3)&(hi==3)))):
        raise ValueError('Invalid rank coefficients.')
    n = int(t*hi.sum() + k*lo.sum())
    if 8*p+n > 8*len(raw):
        raise ValueError('Truncated acoustic data.')
    bits = np.unpackbits(np.frombuffer(raw,offset=p,dtype=np.uint8),bitorder='little')
    if bits[n:].any():
        raise ValueError('Nonzero padding.')
    meta = dict(frames=t, axes=k, rank=r, left=hi.tolist(), right=lo.tolist(),
                bytes=len(raw), unused_bits=int(8*(len(raw)-p)-n))
    return meta,hi,lo,coef,bits[:n]


def decode(raw, space):
    d = 3584 if space is None else 4096
    meta,hi,lo,coef,bits = layout(raw,d)
    t,r,k = meta['frames'],meta['rank'],meta['axes']
    lens = np.repeat(np.r_[hi,lo],np.r_[np.full(r,t),np.full(r,k)])
    offset = np.cumsum(lens)-lens
    expo = np.arange(len(bits)) - np.repeat(offset,lens)
    vals = np.add.reduceat(bits.astype(np.int64)<<expo,offset)
    left = unmix(directions(vals[:r*t].reshape(r,t),hi),'time')
    right = unmix(directions(vals[r*t:].reshape(r,k),lo),'channel')
    z = (left.T*coef)@right
    if space is not None:
        z = z@space[0].T + space[1]
    if not np.isfinite(z).all():
        raise ValueError('Nonfinite reconstruction.')
    return np.ascontiguousarray(z,np.float32)
