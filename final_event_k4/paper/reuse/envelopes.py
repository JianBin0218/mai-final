"""Preserve low-resolution temporal envelopes, never playable audio."""
import hashlib,json,math,os,sys,wave
from pathlib import Path
import numpy as np
from first import S,D,A

def sha(x):return hashlib.sha256(x).hexdigest()


def make(rows):
    groups=[]
    for i,g in enumerate(rows):
        clips=g['clips'][::2]
        assert len(clips)==4 and all(c['timing']=='seq' and c['group']==i for c in clips)
        traces=[]
        segments=[]
        for c in clips:
            p=Path(c['path'])
            assert sha(p.read_bytes())==c['wave']
            with wave.open(str(p)) as f:
                assert (f.getsampwidth(),f.getframerate(),f.getnchannels())==(2,44100,1)
                v=np.frombuffer(f.readframes(f.getnframes()),dtype='<i2')
            assert len(v)==452025
            slots=v[:220500].tobytes(),v[-220500:].tobytes()
            assert not v[220500:-220500].any()
            segments.append([sha(x) for x in slots])
            energy=(v.reshape(205,2205).astype(np.int64)**2).sum(1)
            traces.append(energy)
        # In all four possible swaps, the held-fixed half is bit-identical.
        for j in range(4):
            assert segments[j][0]==segments[j^1][0]!=segments[j^2][0]
            assert segments[j][1]==segments[j^2][1]!=segments[j^1][1]
        scale=int(np.max(traces))
        assert scale>0
        # A common amplitude reference for the four files. The fourth root
        # of energy is proportional to the square root of RMS.
        peaks=[[round(100*(int(q)/scale)**.25) for q in r] for r in traces]
        groups.append(dict(signals=[r['wave'] for r in clips],segments=segments,bars=peaks))
    return dict(sample_rate=44100,step_ms=50,scaling='100 sqrt(RMS/max RMS in quartet)',groups=groups)


def load(preview):
    path=(S/'build' if preview else S)/'envelopes.json'
    return json.loads(path.read_text())['groups']


def verify(preview):
    data=load(preview)
    src=json.loads(((D/'mixtures.json') if preview else (A/'rendered.json')).read_text())
    rows=src['FSD'][:32] if preview else src['familiar']
    assert len(rows)==len(data)==(32 if preview else 80)
    for g,w in zip(rows,data):
        assert [c['wave'] for c in g['clips'][::2]]==w['signals']
        a=np.asarray(w['bars'])
        assert a.shape==(4,205) and a.max()==100 and a.min()==0 and not a[:,100:105].any()
        for i,s in enumerate(w['segments']):
            assert s[0]==w['segments'][i^1][0] and s[1]==w['segments'][i^2][1]
            assert np.array_equal(a[i,:100],a[i^1,:100]) and np.array_equal(a[i,105:],a[i^2,105:])
    if not preview:
        poster=json.loads((S/'waveform.json').read_text())
        for clip,original in zip(poster,data[0]['bars']):
            assert clip['id'] in data[0]['signals']
            assert np.array_equal(np.asarray(original)>0,np.asarray(clip['rms'])>0)
    return data


def main(preview,raw):
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if raw:
        src=json.loads(((D/'mixtures.json') if preview else (A/'rendered.json')).read_text())
        out=make(src['FSD'][:32] if preview else src['familiar'])
        path=(S/'build' if preview else S)/'envelopes.json'
        if path.exists():assert json.loads(path.read_text())==out
        else:path.write_text(json.dumps(out,separators=(',',':'))+'\n')
    data=verify(preview)
    print('Envelope checks',len(data)*4,'files',len(data)*4,'exactly matched fixed segments')


if __name__=='__main__':
    main('--dev' in sys.argv,'--audio' in sys.argv)
