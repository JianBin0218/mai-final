"""Reproducible waveform-replay control. No current/earlier prompts are used here."""
from worker import K,A,D,C
import sys,os,io,time,hashlib
import numpy as np
import soundfile as sf
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from design import groups,sha,read,locked,MODELS
from sources import freeze

def cache_root(m):
    return C/'streams'/m

def stream_path(m,key,j):
    return cache_root(m)/f'{key}-{j}.ogg'

def items():
    for key,clips in groups():
        if key.startswith('familiar-'):
            for j,c in enumerate(clips[::2]):
                assert c['timing']=='seq'
                yield key,j,c
    for i,g in enumerate(read(D/'mixtures.json')['FSD'][:32]):
        for j,c in enumerate(g['clips'][::2]):
            yield f'old-{i:02d}',j,c

def decoded(data):
    return sf.read(io.BytesIO(data),dtype='float32')

def verify(blob,pin):
    assert 0<len(blob)==pin['size']<=pin['limit']
    x,r=decoded(blob)
    assert x.ndim==1 and x.size==pin['length'] and r==pin['decoder_rate']
    assert hashlib.sha256(x.tobytes()).hexdigest()==pin['pcm']

def main():
    # Import heavyweight preprocessing dependencies only in the preparation process.
    import pandas
    sys.path.insert(0,str((K/'wave_cache').resolve()))
    from prepare_codec import fit_stream
    sys.path.insert(0,str(Path.cwd()))
    from baseline import waveform
    t=time.monotonic()
    lock=locked()
    limits={m:8*read(A/m/'frame_pca.json')['width'] for m in MODELS}
    for m in MODELS:cache_root(m).mkdir(parents=True,exist_ok=True)
    dest=A/'streams.json'
    prior=read(dest) if dest.exists() else None
    def create(item):
        key,j,c=item
        assert sha(Path(c['path']))==c['wave']
        x=waveform(c['path'])
        assert x.ndim==1 and x.dtype==np.float32
        out={}
        for m,cap in limits.items():
            p=stream_path(m,key,j)
            if p.is_file() and prior is not None:
                pin=prior['manifest'][key][str(j)][m]
                assert pin['source']==c['wave'] and pin['limit']==cap
                verify(p.read_bytes(),pin)
            else:
                data,r,level=fit_stream(x,cap)
                y,sr=decoded(data)
                assert np.isfinite(y).all() and abs(len(y)/sr-len(x)/16000)<=1/8000 and y.ndim==1
                pin=dict(source=c['wave'],limit=cap,size=len(data),rate=r,level=level,length=len(y),
                         decoder_rate=sr,pcm=hashlib.sha256(y.tobytes()).hexdigest())
                verify(data,pin)
                if prior is not None:
                    assert pin==prior['manifest'][key][str(j)][m]
                tmp=p.with_suffix('.part')
                tmp.write_bytes(data)
                tmp.replace(p)
            out[m]=pin
        return key,str(j),out
    records={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for i,(g,j,row) in enumerate(pool.map(create,items())):
            records.setdefault(g,{})[j]=row
            if (i+1)%32==0:print(i+1,'streams per model',round(time.monotonic()-t,1),flush=True)
    assert len(records)==112 and all(len(row)==4 for row in records.values())
    freeze(dest,dict(lock=lock,constructor=sha(A/'streams.py'),soundfile=sf.__version__,
                libsndfile=sf.__libsndfile_version__,manifest=records))
    for m in MODELS:
        a=np.array([r[m]['size'] for g,row in records.items() if g.startswith('familiar') for r in row.values()])
        print(m,len(a),'min/avg/max',a.min(),a.mean(),a.max(),'limit',limits[m],flush=True)
if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()
