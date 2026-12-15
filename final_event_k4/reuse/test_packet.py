"""Round trip a held-out historical file and a synthetic time marker."""
import io,os,hashlib
import numpy as np
import soundfile as sf
from worker import D
from design import read
from packet_opus import pack,unpack,mono,decoded,blocks,HEADER,RATE,lib


def main():
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    print(lib().opus_get_version_string(),flush=True)
    path=read(D/'mixtures.json')['FSD'][0]['clips'][0]['path']
    signal=mono(path)
    assert len(signal)==RATE*41//4
    for cap in (3584,4096,7168,8192,14336,16384,28672,32768):
        z=pack(signal,cap)
        assert len(z)==cap and pack(signal,cap)==z
        n,delay=HEADER.unpack_from(z)
        sizes=list(blocks(len(z),n,delay))
        assert sum(sizes)+HEADER.size==len(z) and max(sizes)-min(sizes)<=1
        x=unpack(z)
        assert len(x)==len(signal) and x.dtype==np.float32
        stream,h=decoded(z)
        v,r=sf.read(stream,dtype='float32')
        assert r==RATE and np.array_equal(x,v) and h==hashlib.sha256(x.tobytes()).hexdigest()
        print('bytes',cap,'n',n,'delay',delay,'schedule',min(sizes),max(sizes),
              'rms',np.round(np.sqrt(np.mean(x*x)),5),'corr',np.round(np.corrcoef(signal,x)[0,1],5))
    y=np.zeros(160001,np.float32)
    y[35992:36008]=.85
    y[120000:120030]=-.87
    x=unpack(pack(y,28672))
    assert len(x)==len(y)
    assert abs(np.argmax(np.abs(x[:80000]))-36000)<80
    assert abs(np.argmax(np.abs(x[80000:]))-40000)<80
    print('two bursts preserved within 5 ms')

if __name__=='__main__':main()
