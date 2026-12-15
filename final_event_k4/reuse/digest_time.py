"""Isolate the decoded PCM audit inside the Opus clock. Do not change the measured service trials."""
import argparse
import hashlib
import io
import os
import random
import time
from pathlib import Path
import numpy as np
from worker import A,D
from sources import read,sha,save,digest

RAW=A/'digest_readings.json'
OUT=A/'digest_cost.json'
SIZES={'qwen':32768,'dasheng':28672}
SEED=2026121441
ROUNDS=4


def paths():
    result=[c for group in read(D/'mixtures.json')['FSD'][:32] for c in group['clips'][::2]]
    assert len(result)==128 and len({c['wave'] for c in result})==128
    rnd=random.Random(SEED)
    rnd.shuffle(result)
    return result


def versions():
    return {p:sha(A/p) for p in ('digest_time.py','packet_opus.py','small_time.py','followup_time.py')}


def measure():
    import packet_opus as opus
    import soundfile as sf
    assert not RAW.exists() and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    # The only difference from packet_opus.decoded is omission of the final hash.
    def plain(buf):
        y=opus.unpack(buf)
        stream=io.BytesIO()
        sf.write(stream,y,opus.RATE,format='WAV',subtype='FLOAT')
        stream.seek(0)
        return stream,None
    data=paths()
    rnd=random.Random(SEED+1)
    rows=[]
    for idx,clip in enumerate(data[:4]+data,-4):
        wave=Path(clip['path']).read_bytes()
        assert digest(wave)==clip['wave']
        x=opus.mono(io.BytesIO(wave))
        for model,size in SIZES.items():
            raw=opus.pack(x,size)
            assert len(raw)==size
            y=opus.unpack(raw)
            test=hashlib.sha256(y.tobytes()).hexdigest()
            records=[]
            for _ in range(ROUNDS):
                order=['audit','plain']
                rnd.shuffle(order)
                stats={}
                for key in order:
                    f=opus.decoded if key=='audit' else plain
                    t0=time.perf_counter_ns()
                    blob,h=f(raw)
                    t1=time.perf_counter_ns()
                    stats[key]=t1-t0
                    assert h==(test if key=='audit' else None)
                    audio,rate=sf.read(blob,dtype='float32')
                    blob.close()
                    assert rate==opus.RATE and np.array_equal(audio,y)
                records.append([order[0],stats['audit'],stats['plain']])
            if idx>=0:
                rows.append(dict(wave=clip['wave'],model=model,packet=digest(raw),pcm=test,
                    samples=len(y),ns=records))
    save(RAW,dict(programs=versions(),seed=SEED,rounds=ROUNDS,files=len(data),warmup=4,
                  cpu=sorted(os.sched_getaffinity(0)),opus=opus.VERSION,rows=rows))


def check(reference):
    run=read(RAW)
    assert run['programs']==versions() and run['seed']==SEED and run['rounds']==ROUNDS
    assert run['files']==128 and run['warmup']==4 and run['opus']=='libopus 1.6.1'
    rows=run['rows']
    n=0
    rnd=random.Random(SEED+1)
    agg={k:[] for k in SIZES}
    files={}
    if reference:
        for m in SIZES:
            record=read(A/m/'followup_time.json')
            rowsref=record['rows']
            files[m]={c['wave']:c['packets']['opus'] for c in rowsref}
            assert len(files[m])==128
    data=paths()
    for i,c in enumerate(data[:4]+data,-4):
        for m in SIZES:
            first=[]
            for _ in range(ROUNDS):
                order=['audit','plain']
                rnd.shuffle(order)
                first.append(order[0])
            if i<0:continue
            row=rows[n]
            n+=1
            assert row['wave']==c['wave'] and row['model']==m and row['samples']==164000
            assert len(row['packet'])==len(row['pcm'])==64 and len(row['ns'])==ROUNDS
            assert min(min(a,b) for _,a,b in row['ns'])>0
            if reference:assert row['packet']==files[m][c['wave']]
            assert first==[k for k,a,b in row['ns']]
            # Median of paired differences inside each clip, then across clips.
            agg[m].append(np.median([a-b for _,a,b in row['ns']])/1e6)
    assert len(rows)==n==256
    summary={m:{'p10':float(np.percentile(v,10)),'median':float(np.median(v)),
                'p90':float(np.percentile(v,90))} for m,v in agg.items()}
    print('Audit overhead per read, ms',summary)
    save(OUT,dict(log=sha(RAW),files=128,unit='ms',paired=summary))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    parser=argparse.ArgumentParser()
    parser.add_argument('--measure',action='store_true')
    parser.add_argument('--reference',action='store_true')
    args=parser.parse_args()
    if args.measure:measure()
    check(args.reference)
