"""Physical allocation and exact equal-sized waveform collections."""
import os
import hashlib
import struct
import sys
from pathlib import Path
from worker import A
from design import MODELS,locked,read,groups,save,sha
from sources import freeze,digest
from collection_report import ROOT,N,store,count
from collection import digest_file

HEADER=struct.Struct('<8sQQQ32s')
MAGIC=b'AMOPU1\r\n'
RNG=2026121498
NAMES=('collection.py','collection_report.py','packet_opus.py','capacity.py','COLLECTION.md',
       'total_design.py','total_run.py','total_report.py','test_collection.py','small_time.py',
       'latency.py','memory.py','acoustic.py','factor.py','rates.py','reader.py','factor_lock.json')


def spec(m):
    p=read(A/'factor_lock.json')
    assert p['stamp']==sha(A/'factor_plan.json')
    name=p[m]['winner']
    assert name=={'qwen':'factor_4','dasheng':'frame_8'}[m]
    info=read(A/'collection_files.json')['models'][m][name]
    assert all(info[k]==v for k,v in count(m,name).items())
    return dict(codec=name,rule=p[m]['rule'],feature=info['file'],sha256=info['sha256'],
         bytes=info['total_bytes'],record=info['record_bytes'],opus=m+'-equal-total.opusbin')


def span(size,i):
    assert 0<=i<N and size>HEADER.size
    body=size-HEADER.size
    return HEADER.size+(body*i)//N,HEADER.size+(body*(i+1))//N


def packet(data,i):
    a,b=span(len(data),i)
    return data[a:b]


def header(body):
    return HEADER.pack(MAGIC,N,HEADER.size+len(body),16000,digest_bytes(body))


def digest_bytes(x):
    return hashlib.sha256(x).digest()


def inspect(raw,expected):
    tag,n,size,rate,check=HEADER.unpack_from(raw)
    assert (tag,n,size,rate)==(MAGIC,N,len(raw),16000) and len(raw)==expected
    assert check==digest_bytes(raw[HEADER.size:])


def cases():
    return [c for key,clips in groups() if key.startswith('familiar-') for c in clips[::2]]


def build(audit):
    from packet_opus import mono,unpack,pack,VERSION,LIB
    clips=cases()
    assert len(clips)==N and all(c['timing']=='seq' for c in clips)
    source=sha(LIB.parents[2]/'opus-1.6.1.tar.gz')
    assert source==read(A/'compact.json')['job']['lib_source']
    out={}
    for m in MODELS:
        s=spec(m)
        assert digest_file(ROOT/s['feature'])==s['sha256']
        f=ROOT/s['opus']
        total=s['bytes']
        if audit:
            raw=f.read_bytes()
            inspect(raw,total)
        payload=bytearray()
        rows=[]
        for i,c in enumerate(clips):
            first,last=span(total,i)
            assert first==HEADER.size+len(payload) and c['wave']==sha(Path(c['path']))
            x=mono(c['path'])
            assert len(x)==164000
            data=packet(raw,i) if audit else pack(x,last-first)
            assert len(data)==last-first
            recovered=unpack(data)
            assert len(recovered)==len(x)
            rows.append(dict(wave=c['wave'],packet=digest(data),pcm=digest(recovered.tobytes()),
                        size=last-first))
            payload.extend(data)
        archive=header(payload)+payload
        inspect(archive,total)
        if not audit:store(f,archive)
        assert f.read_bytes()==archive and f.stat().st_size==(ROOT/s['feature']).stat().st_size
        out[m]=dict(config=s,rows=rows,opus_sha256=digest(archive))
        print(m,s['codec'],total,'bytes on both sides',sorted({r['size'] for r in rows}),flush=True)
    freeze(A/'total_files.json',dict(lock=locked(),source=source,opus=VERSION,n=N,models=out))


def plan():
    files=read(A/'total_files.json')
    tag=locked()
    assert files['lock']==tag and files['n']==N
    rows=cases()
    for m in MODELS:
        data=files['models'][m]
        assert data['config']==spec(m)
        sizes=[]
        for i,(c,r) in enumerate(zip(rows,data['rows'],strict=True)):
            a,b=span(data['config']['bytes'],i)
            assert c['wave']==r['wave'] and r['size']==b-a
            sizes.append(r['size'])
        assert max(sizes)-min(sizes)<=1 and HEADER.size+sum(sizes)==data['config']['bytes']
    return dict(lock=tag,features=sha(A/'collection_files.json'),opus=sha(A/'total_files.json'),
            rng=RNG,programs={q:sha(A/q) for q in NAMES})


def stamp():
    f=A/'total_plan.json'
    assert read(f)==plan()
    return sha(f)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--make' in sys.argv:build(False)
    if '--audit' in sys.argv:build(True)
    if '--freeze' in sys.argv:freeze(A/'total_plan.json',plan())
    if '--make' not in sys.argv or '--freeze' in sys.argv:print('Aggregate budget plan',stamp())
