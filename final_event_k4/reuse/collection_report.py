"""Count complete finite archives including all headers and the shared transform.

Use --make once on a host with the source packets to construct the optional
local demonstration files. Use --cache to compare every row with the model
input caches. Ordinary CPU replay checks sizes and frozen receipts only.
"""
from io import BytesIO
import hashlib
import tempfile
import os
from pathlib import Path
import sys
import numpy as np
from worker import A,C
from design import read,sha,save,locked,MODELS
from sources import freeze
from positions import SIZES
from capacity import size,reduce_record
from factor import convert
from collection import accounting,audit,pack,read_header,full_bank,restored,digest_file

ROOT=C/'collections'
RECEIPT=A/'collection_files.json'
N=320


def profiles(m):
    choice=read(A/'factor_lock.json')
    assert choice['stamp']==sha(A/'factor_plan.json')
    focus=choice[m]
    return list(dict.fromkeys(('frame_1',focus['winner'],focus['small'])))


def count(m,key):
    d=size(m)
    t=SIZES[m]
    codec,div=key.split('_')
    b=8*d//int(div)
    assert codec in ('factor','frame')
    k=min(1056,2*(8*d if codec=='factor' else b)//t)
    return accounting(d,k,b,N)


def originals(m):
    meta=read(A/m/'encode'/'complete.json')
    assert meta['lock']==sha(A/'lock.json')
    for i in range(80):
        path=C/'records'/m/f'familiar-{i:02d}.npz'
        assert digest_file(path)==meta['records'][path.name]
        with np.load(path,allow_pickle=False) as z:codes=z['q4'][::2]
        assert codes.shape==(4,8*size(m))
        for code in codes:
            assert int.from_bytes(code[-2:].tobytes(),'little')==SIZES[m]
            yield code.tobytes()


def prepare(m):
    # Recreate the frozen alternatives from bytes only. No predictions needed.
    table={name:[] for name in profiles(m)}
    d=size(m)
    rms=full_bank(m)['rms']
    factors=[k for k in table if k.startswith('factor_')]
    for raw in originals(m):
        converted=convert(raw,rms,d,factors) if factors else {}
        for name,data in table.items():
            if name in converted:row=converted[name]
            else:row=reduce_record(m,raw,int(name.split('_')[1]))
            data.append(row)
    return table


def captured(m,name):
    # These are the exact record caches whose hashes were checked at scoring.
    if name=='frame_1':yield from originals(m);return
    factor=(name.startswith('factor_'))
    info=read(A/m/('factor_test/complete.json' if factor else 'rates.json'))
    if factor:assert info['job']['model']==m and info['job']['stage']=='test'
    else:assert sha(A/m/'rates.json')==read(A/m/'control_rates'/'complete.json')['job']['source']
    for i in range(80):
        key=f'familiar-{i:02d}'
        path=(C/'factor'/m/'test' if factor else C/'rates'/m)/(key+'.npz')
        assert sha(path)==(info['records'][key] if factor else info['files'][key])
        with np.load(path,allow_pickle=False) as z:
            data=z[name if factor else 'div'+name.split('_')[1]]
        assert len(data)==4
        for row in data:yield row.tobytes()


def store(path,b):
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        assert digest_file(path)==hashlib.sha256(b).hexdigest(),path
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix='.building-') as f:
        f.write(b)
        f.flush()
        os.link(f.name,path)


def replay(m,name,rows,make):
    expect=count(m,name)
    out=BytesIO()
    assert len(rows)==N and pack(m,lambda:iter(rows),out)==expect
    raw=out.getvalue()
    assert len(raw)==expect['total_bytes']
    out.seek(0)
    receipt=audit(m,out,rows.__getitem__)
    out.seek(0)
    info,matrix=read_header(m,out)
    assert info==expect
    full=full_bank(m)
    cached=restored(matrix)
    k=info['axes']
    assert np.array_equal(full['center'],cached['center'])
    for key in ('basis','rms'):
        assert full[key].strides==cached[key].strides
        assert np.array_equal(full[key][...,:k],cached[key][...,:k])
    path=ROOT/(m+'-'+name+'.amset')
    if make:store(path,raw)
    h=hashlib.sha256(raw).hexdigest()
    if path.exists():assert digest_file(path)==h
    return dict(**receipt,sha256=h,file=path.name)


def main():
    stamp=locked()
    plan=sha(A/'factor_lock.json')
    make='--make' in sys.argv
    check='--cache' in sys.argv
    stages={m:sha(A/m/'encode/complete.json') for m in MODELS}
    if make:
        cases={}
        for m in MODELS:
            packets=prepare(m)
            cases[m]={k:replay(m,k,packets[k],True) for k in profiles(m)}
        freeze(RECEIPT,dict(lock=stamp,selection=plan,input=stages,models=cases))
    old=read(RECEIPT)
    assert (old['lock'],old['selection'],old['input'])==(stamp,plan,stages)
    stats={}
    for m in MODELS:
        stats[m]={}
        assert set(profiles(m))==set(old['models'][m])
        for key in profiles(m):
            ref=old['models'][m][key]
            expected=count(m,key)
            assert all(ref[k]==v for k,v in expected.items())
            assert ref['codecs']=={key.split('_')[0]:N}
            if check:assert replay(m,key,list(captured(m,key)),False)==ref
            stats[m][key]=dict(**expected,percent=100*expected['total_bytes']/expected['baseline_bytes'])
            print(m,key,expected['total_bytes'],'of',expected['baseline_bytes'],'bytes, break-even',
                  expected['break_even'],'records',flush=True)
    save(A/'collections.json',dict(receipt=sha(RECEIPT),models=stats))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()
