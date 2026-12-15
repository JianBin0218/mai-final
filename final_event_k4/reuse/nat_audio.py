"""Equal-size natural-recording Opus files. No model or question input to the codec."""
from worker import A,C
from design import read,sha,MODELS
from sources import digest,freeze
from pathlib import Path
import os,sys

NAME=A/'natural_streams.json'
SIZES={'qwen':32768,'dasheng':28672}


def rows():
    data=read(A/'crowd.json')
    swap=data['swaps']
    chosen={c['key']:c for c in data['recordings'] if c['key'] in swap}
    assert len(chosen)==198 and len({v['author'] for v in chosen.values()})==198
    assert len({c['pcm'] for c in chosen.values()})==198
    assert all(v!=k and swap[v]==k and sum(chosen[v]['bits'])==2 for k,v in swap.items())
    return chosen,swap


def path(m,k,method):
    return C/'natural'/m/method/(k+'.bin')


def put(p,raw):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.is_file():
        assert p.read_bytes()==raw
        return
    temp=p.with_suffix('.part')
    temp.write_bytes(raw)
    temp.replace(p)


def generate():
    import packet_opus as codec
    clips,_=rows()
    out={}
    for key,c in clips.items():
        p=Path(c['path'])
        assert sha(p)==c['wave']
        x=codec.mono(p)
        single={}
        for m,n in SIZES.items():
            raw=codec.pack(x,n)
            assert len(raw)==n
            put(path(m,key,'opus'),raw)
            y=codec.unpack(raw)
            assert len(y)==len(x) and 0<len(y)<=30*codec.RATE
            single[m]=dict(file=digest(raw),pcm=digest(y.tobytes()),samples=len(y),size=n)
        out[key]=dict(wave=c['wave'],codes=single)
    freeze(NAME,dict(files=out,version=codec.VERSION,program=sha(A/'packet_opus.py')))


def verify(cache=False):
    clips,_=rows()
    obj=read(NAME)
    assert obj['version']=='libopus 1.6.1' and obj['program']==sha(A/'packet_opus.py')
    assert set(obj['files'])==set(clips)
    for key,clip in clips.items():
        z=obj['files'][key]
        assert z['wave']==clip['wave']
        for m in MODELS:
            info=z['codes'][m]
            assert info['size']==SIZES[m] and abs(info['samples']-16000*clip['duration'])<=1.01
            if cache:
                f=path(m,key,'opus')
                assert f.stat().st_size==info['size'] and sha(f)==info['file']
    return sha(NAME)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--make' in sys.argv:generate()
    print('198 paired recordings, 396 exact-size Opus files',verify('--cache' in sys.argv or '--make' in sys.argv))
