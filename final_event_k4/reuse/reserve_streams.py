"""Prepare equal-sized Opus controls for the new cohorts before any model read."""
import sys
import os
from pathlib import Path
from worker import A,C
from design import locked,read,sha
from sources import digest,freeze
from reserve_audio import verify,PARTS,PIN
from metrics import check_inputs

SIZES={'qwen':32768,'dasheng':28672}
NAME=A/'reserve_streams.json'


def groups():
    data=read(A/'reserve_waves.json')
    assert data['pin']==PIN and data['history']['removed']==[]
    assert data['history']['distinct']==768
    src=verify()
    for cohort,n in PARTS.items():
        rows=data['parts'][cohort]
        assert len(rows)==len(src[cohort])==n
        for i,g in enumerate(rows):
            assert g['index']==i
            sources=src[cohort][i]
            clips=g['clips']
            check_inputs(clips,'seq')
            assert clips[0]['stems']==[v['stem'] for v in sources]
            assert [v['sha256'] for v in sources]==[v['sha256'] for v in g['sources']]
            assert all(c['group']==i and c['tag']==cohort for c in clips)
            yield f'{cohort}-{i:03d}',clips


def path(m,key,i):
    return C/'reserve/streams'/m/f'{key}-{i}.bin'


def inputs():
    return dict(primary=locked(),waves=sha(A/'reserve_waves.json'),
        source=read(A/'compact.json')['job']['lib_source'],limits=SIZES,
        scripts={k:sha(A/k) for k in ('reserve_streams.py','reserve_audio.py','reserve.py',
                                      'packet_opus.py','test_packet.py')})


def prepare(audit):
    from packet_opus import LIB,mono,pack,unpack,VERSION
    plan=inputs()
    assert sha(LIB.parents[2]/'opus-1.6.1.tar.gz')==plan['source']
    data={}
    for m in SIZES:
        path(m,'temp',0).parent.mkdir(exist_ok=True,parents=True)
    for key,clips in groups():
        rows=[]
        for i,c in enumerate(clips):
            src=Path(c['path'])
            assert sha(src)==c['wave']
            signal=mono(src)
            assert len(signal)==164000
            item=dict(wave=c['wave'],mono=digest(signal.tobytes()))
            for m,n in SIZES.items():
                dest=path(m,key,i)
                if audit:
                    raw=dest.read_bytes()
                else:
                    raw=pack(signal,n)
                    if dest.exists():assert dest.read_bytes()==raw
                    else:
                        part=dest.with_suffix('.part')
                        part.write_bytes(raw)
                        part.replace(dest)
                assert len(raw)==n
                y=unpack(raw)
                assert len(y)==len(signal)
                item[m]=dict(packet=digest(raw),pcm=digest(y.tobytes()),size=n)
            rows.append(item)
        data[key]=rows
        if len(data)%32==0:
            print(len(data),'groups',flush=True)
    result=dict(plan=plan,version=VERSION,data=data)
    if audit:
        assert read(NAME)==result
    else:
        freeze(NAME,result)


def validate():
    data=read(NAME)
    assert data['plan']==inputs()
    assert len(data['data'])==sum(PARTS.values())
    digests=set()
    for key,clips in groups():
        for row,c in zip(data['data'][key],clips,strict=True):
            assert row['wave']==c['wave']
            for m,n in SIZES.items():
                v=row[m]
                assert v['size']==n and len(v['packet'])==len(v['pcm'])==64
                digests.add(v['packet'])
    assert len(digests)==2*768
    print('Validated',len(digests),'different waveform packets')
    return sha(NAME)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--make' in sys.argv:
        prepare(False)
    if '--audit' in sys.argv:
        prepare(True)
    validate()
