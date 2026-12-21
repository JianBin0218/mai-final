"""Verify the committed selection. Mix exactly the same two waveforms at two timings."""
from collections import Counter
from pathlib import Path
import os
import sys

import numpy as np
import soundfile as sf
from sources import K,D,C,NUM,digest,sha,read,freeze
from fetch import verify

RATE=44100
SLOT=5*RATE
GAP=RATE//4
LENGTH=SLOT*2+GAP
OFFSETS={'seq':(0,SLOT+GAP),'overlap':((SLOT+GAP)//2,)*2}

def validate(meta, exclusion):
    esc=set(exclusion['prior_esc']+exclusion['urban']+exclusion['clotho']+exclusion['prior_fsd'])
    fsd=esc|set(exclusion['all_esc'])
    blocked=set(exclusion['blocked_user_hashes'])
    bad={tuple(p) for p in exclusion['blocked_pair_list']}
    all_ids,users=set(),set()
    assert meta.keys()==NUM.keys()
    for tag,groups in meta.items():
        assert len(groups)==NUM[tag]
        for group in groups:
            assert len(set(x['target'] for x in group))==len(group)==4
            assert all(tuple(sorted((a['target'],b['target']))) not in bad
                       for a in group[:2] for b in group[2:])
            for r in group:
                assert r['id'] not in all_ids
                all_ids.add(r['id'])
                if tag=='FSD':
                    assert r['id'] not in fsd
                    u=r['uploader_hash']
                    assert u not in blocked and u not in users
                    users.add(u)
                else:
                    assert r['id'] not in esc
    assert len(all_ids)==320 and len(users)==256

def fingerprint(file):
    # Exact decoded mono PCM at native sampling rate, independent of container headers.
    arr,rate=sf.read(file,dtype='int32',always_2d=True)
    return digest(f'{rate}|{arr.shape[1]}|'.encode()+arr.astype('<i4').tobytes())

def source(r):
    p=C/'audio'/r['name']
    verify(r,p.read_bytes())
    x,sr=sf.read(p,dtype='float64')
    assert sr==RATE and x.ndim==1 and 1.5<=len(x)/sr<=5.0 and np.isfinite(x).all(),p
    a=np.zeros(SLOT,np.float64)
    i=(SLOT-len(x))//2
    a[i:i+len(x)]=x
    power=np.sqrt(np.mean(a*a))
    assert power>0
    return a/power,dict(frames=len(x),start=i,pcm=fingerprint(p),sha256=sha(p),rms=power)

def render_group(tag,g,group,write):
    waves,stats=zip(*(source(r) for r in group))
    # One common gain bounds even coincident peaks, for all eight renders.
    gain=0.94/(max(abs(v).max() for v in waves[:2])+max(abs(v).max() for v in waves[2:]))
    entries=[]
    for a in (0,1):
        for b in (2,3):
            for timing,starts in OFFSETS.items():
                samples=np.zeros(LENGTH,np.float64)
                for i,start in zip([a,b],starts):
                    samples[start:start+SLOT]+=gain*waves[i]
                assert np.abs(samples).max()<=0.94000001
                pcm=np.rint(samples*32767).astype('<i2')
                p=C/'mixtures'/f'{tag}-{g:02d}-{a}{b}-{timing}.wav'
                if write and not p.exists():
                    part=p.with_suffix('.part')
                    sf.write(part,pcm,RATE,format='WAV',subtype='PCM_16')
                    part.replace(p)
                y,sr=sf.read(p,dtype='int16')
                assert sr==RATE and np.array_equal(y,pcm)
                entries.append(dict(path=str(p),wave=sha(p),tag=tag,group=g,timing=timing,
                    bits=[int(i in (a,b)) for i in range(4)],slots=[a,b],
                    stems=[r['stem'] for r in group]))
    return dict(sources=stats,gain=gain,clips=entries)

def compare_prior(fresh):
    files=set()
    for folder in (K/'sources',K/'cache/dev',K/'cache/confirm/audio',K/'cache/opus_confirm/audio',
                   K/'query_transfer/urban/sources',K/'query_transfer/replication/sources',
                   Path('/tmp2/b12902071/m_final/data')):
        files.update(folder.rglob('*.wav'))
    previous=set()
    for f in sorted(files):
        if sf.info(f).samplerate==RATE:
            previous.add(fingerprint(f))
    assert len(previous)>1500 and previous.isdisjoint(fresh)
    info=dict(raw_files=len(files),native_44100_distinct_pcm=len(previous),common=0,
              id=digest('\n'.join(sorted(previous)).encode()))
    freeze(D/'prior_pcm.json',info)
    print(info)

def main():
    assert len(os.sched_getaffinity(0))<=4
    meta=read(D/'sources.json')
    validate(meta,read(D/'exclusions.json'))
    (C/'mixtures').mkdir(parents=True,exist_ok=True)
    groups={tag:[render_group(tag,i,grp,'--verify' not in sys.argv) for i,grp in enumerate(gs)]
            for tag,gs in meta.items()}
    pcm=[s['pcm'] for gs in groups.values() for g in gs for s in g['sources']]
    hashes=[c['wave'] for gs in groups.values() for g in gs for c in g['clips']]
    assert len(set(pcm))==len(pcm)==320 and len(set(hashes))==len(hashes)==640
    if '--prior' in sys.argv:
        compare_prior(pcm)
    freeze(D/'mixtures.json',groups)
    print('Verified',len(pcm),'parents and',len(hashes),'waveforms',sha(D/'mixtures.json'))

if __name__=='__main__':
    main()
