"""Gate and build equal-sized comparisons from the locked additional sources."""
import gzip
import json
import os
import sys
from pathlib import Path

from worker import A,C
from design import read,sha,SEEDS,MODELS
from sources import freeze,digest
from plane_pilot import CHOICE,SMALL,WIDTHS,gate,selection,store_raw,stamp
from followup_design import STAGES as ORIGINAL_STAGES,DRAWS,groups,PARTS,packet,location,job,stamp as original
import progressive as pc

TARGET=A/'prefix_confirm.json'
STAGES={'prefix':('planes','whole'),'wave':('opus',)}
CODE=('prefix_new.py','prefix_score.py','prefix_results.py','test_prefix_new.py','plane_cert.py',
      'adaptive_report.py','packet_opus.py','reader.py','integrity.py','followup_report.py')


def decision():
    c=read(CHOICE)
    assert c['pilot']==stamp() and c==dict(pilot=c['pilot'],**gate(c['rates']))
    assert set(c['rates'])==set(MODELS)
    return c['divisor']


def design():
    d=decision()
    if d is None:raise RuntimeError('The earlier screen stopped. No additional comparisons.')
    assert d in SMALL
    return dict(choice=sha(CHOICE),earlier=stamp(),source=original(),bootstrap=DRAWS,divisor=d,
         lengths={m:8*w//d for m,w in WIDTHS.items()},writers=list(SEEDS),code={n:sha(A/n) for n in CODE})


def pin():
    assert design()==read(TARGET)
    return sha(TARGET)


def source_info(m):
    p=location(m,'write')/'complete.json'
    s=read(p)
    assert s['job']==job(m,'write',original()) and len(s['receipts'])==sum(PARTS.values())
    return p,s


def manifest(m):
    return A/m/'prefix_streams.json'


def path(m,k,key,i):
    return C/'prefix/test'/m/k/f'{key}-{i}.bin'


def code(data,d):
    assert d in SMALL and len(data)//8 in WIDTHS.values()
    width=len(data)//8
    out={}
    for name in pc.TAGS:
        f=pc.permute(data,width,name)
        assert pc.original(f,width)==data
        prefix=f[:len(data)//d]
        details=pc.describe(prefix,width)
        assert details['mode']==name and details['divisor']==d
        out[name]=(prefix,details)
    return out


def prepare(m,write):
    import packet_opus
    from plane_cert import costs,maxima
    tag=pin()
    config=read(TARGET)
    divisor=config['divisor']
    limit=config['lengths'][m]
    src,full=source_info(m)
    output={}
    for key,clips in groups():
        cases=[]
        for i,ref in enumerate(clips):
            origin=full['receipts'][key][i]
            r=origin['files']['adaptive']
            blob=packet(m,'adaptive',key,i).read_bytes()
            assert digest(blob)==r['sha'] and len(blob)==r['bytes']==limit*divisor
            item=dict(wave=ref['wave'],base=r['sha'],items={})
            assert item['wave']==origin['wave']
            for name,(raw,x) in code(blob,divisor).items():
                dst=path(m,name,key,i)
                if write:store_raw(dst,raw)
                assert len(raw)==limit and dst.read_bytes()==raw
                h=dict(sha=digest(raw),bytes=limit,rank=x['rank'],spare=x['unused_bits'])
                if name=='planes':
                    header=blob[:x['header']]
                    gains=costs(header)[3]
                    h['score']=sum(gains[j][b] for j,b in enumerate(x['widths']))
                    h['bound']=maxima(WIDTHS[m],header)[SMALL.index(divisor)]
                    assert 0<h['score']<=h['bound']
                item['items'][name]=h
            wav=Path(ref['path'])
            assert sha(wav)==ref['wave']
            dst=path(m,'opus',key,i)
            if write and not dst.exists():
                store_raw(dst,packet_opus.pack(packet_opus.mono(wav),limit))
            audio=dst.read_bytes()
            if not write:assert audio==packet_opus.pack(packet_opus.mono(wav),limit)
            assert len(audio)==limit and int.from_bytes(audio[:4],'little')==164000
            signal,checksum=packet_opus.decoded(audio)
            signal.close()
            item['items']['opus']=dict(sha=digest(audio),bytes=len(audio),pcm=checksum)
            cases.append(item)
        output[key]=cases
        if len(output)%48==0:print(m,len(output),'prefix groups verified',flush=True)
    assert len(output)==sum(PARTS.values()) and pin()==tag
    doc=dict(model=m,plan=tag,write=sha(src),groups=output)
    if write:freeze(manifest(m),doc)
    assert doc==read(manifest(m))


def root(m,stage):
    assert stage in STAGES
    return A/m/f'short_{stage}'


def run_spec(m,stage):
    assert stage in STAGES
    tag=pin()
    data=read(manifest(m))
    assert data['plan']==tag and data['model']==m and data['write']==sha(location(m,'write')/'complete.json')
    return dict(model=m,plan=tag,stage=stage,input=sha(manifest(m)),size=read(TARGET)['lengths'][m])


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--original' in sys.argv:assert selection()==read(CHOICE)
    div=decision()
    if div is None:
        assert not TARGET.exists() and not {'--write','--cache'}.intersection(sys.argv)
        print('Stopped before additional prefix reads.')
    else:
        if '--freeze' in sys.argv:freeze(TARGET,design())
        print('Read fraction',div,'plan',pin())
        if '--write' in sys.argv or '--cache' in sys.argv:
            for m in MODELS:prepare(m,'--write' in sys.argv)
