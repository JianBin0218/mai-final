"""Build a private offline listening demonstration with six original recordings.

Run on CPU from a source-enabled worktree. Only the presentation copy under
build/ holds audio. The release contains the source of the player and the
recorded model decisions without audio.
"""
import base64
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import wave

import numpy as np

S=Path(__file__).resolve().parent
ROOT=S.parents[2]
A=S.parents[1]/'reuse'
DEST=S/'build/listening.html'
# Source conditions, zero-based quartet indices, reader, target and clip order.
# These three didactic examples were chosen after observing the results.
CASES=(('familiar',0,'qwen',2,(0,1)),('novel',4,'qwen',2,(1,0)),('repeat',21,'dasheng',3,(0,1)))
SEEDS=(17,23,41,53,67,79)


def digest(data):return hashlib.sha256(data).hexdigest()


def read(p):return json.loads(p.read_bytes())


def audio(c):
    path=(ROOT/c['path']).resolve()
    assert path.suffix=='.wav' and path.is_relative_to((A.parent/'cache/reuse').resolve())
    data=path.read_bytes()
    assert digest(data)==c['wave']
    with wave.open(io.BytesIO(data)) as w:
        assert (w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getnframes())==(44100,1,2,452025)
        x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').astype(float).reshape(205,2205)
    return dict(audio=base64.b64encode(data).decode('ascii'),wave=c['wave']),x


def result(folder,stage,key,pin):
    base=folder/stage
    index=base/'complete.json'
    assert digest(index.read_bytes())==pin
    p=base/(key+'.json.gz')
    src=p.read_bytes()
    assert digest(src)==read(index)['files'][p.name]
    r=json.loads(gzip.decompress(src))
    assert r['key']==key
    return r


def example(cohort,i,m,target,order):
    first=cohort=='familiar'
    folder=A/m
    if first:
        clips=read(A/'rendered.json')[cohort][i]['clips'][::2]
        key='familiar-%02d'%i
        rep=read(folder/'results.json')
        stats=rep['conditions']['familiar_seq']
        left,right=[result(folder,s,key,rep['input'][s]) for s in ('encode','decode')]
        assert left['packets']==right['packets']
        old=left['clips'][::2]
        new=right['clips'][::2]
    else:
        clips=read(A/'reserve_waves.json')['parts'][cohort][i]['clips']
        key='%s-%03d'%(cohort,i)
        rep=read(folder/'followup_results.json')
        stats=rep['conditions'][cohort]
        old,new=[result(folder,'reserve_'+s,key,rep['pins'][s])['clips'] for s in ('write','read')]
    assert len(old)==len(new)==len(clips)==4
    assert [c['wave'] for c in clips]==[r['wave'] for r in old]
    stems=clips[0]['stems']
    assert all(c['stems']==stems and c['timing']=='seq' for c in clips)
    assert {tuple(c['bits']) for c in clips[:2]}=={(1,0,1,0),(1,0,0,1)}
    yes=order.index(0 if target==2 else 1)
    format_rows=[('matched','matched','redirect_pair'),('diagonal','matched','match_pair')]
    if first:format_rows.extend([('early','q4_early','redirect_pair'),('frame','rebind','redirect_pair')])
    else:format_rows.extend([('frame','frame','redirect_pair'),('adaptive','adaptive','redirect_pair')])
    scores={name:stats['summary'][k][field]['mean'] for name,k,field in format_rows}
    def answers(j,h):
        b=old[j] if first else old[j]['answers']
        z=new[j] if first else new[j]['answers']
        def logits(u):
            seq=np.asarray(u)
            assert seq.shape==(2,2) and np.isfinite(seq).all()
            return seq.tolist()
        d=dict(matched=[logits(b['matched'][h][w][target]) for w in (0,1)],
               diagonal=logits(b['matched'][h][target][target]))
        if first:
            d.update(early=[logits(z['cross'][h][w][target]) for w in (0,1)],
                     frame=logits(z['cross'][h][target][target]))
        else:
            for k in ('frame','adaptive'):
                assert old[j]['files'][k]['sha']==new[j]['files'][k]['sha']
                assert old[j]['files'][k]['bytes']==(32768 if m=='qwen' else 28672)
                d[k]=logits(z[k][h if m=='qwen' else 0][target])
        return d
    files=[];tracks=[]
    for j in order:
        record,x=audio(clips[j])
        tracks.append(x)
        record['labels']=[w for w,v in zip(stems,clips[j]['bits']) if v]
        record['records']=[answers(j,h) for h in range(len(SEEDS))]
        files.append(record)
    # The two clips share more than a target name. Their complete first 5.25 s
    # are byte-identical, including the brief gap before the substituted sound.
    assert np.array_equal(tracks[0][:105],tracks[1][:105])
    assert not np.array_equal(tracks[0][105:],tracks[1][105:])
    levels=np.sqrt(np.mean(np.square(tracks),axis=2))
    bars=np.rint(100*np.sqrt(levels/max(1,levels.max()))).astype(int)
    assert np.array_equal(bars[0,:105],bars[1,:105])
    for f,values in zip(files,bars,strict=True):f['samples']=values.tolist()
    return dict(key=key,reader='Qwen2-Audio' if m=='qwen' else 'MiDashengLM',
                method='Rebind' if m=='qwen' else 'Direct',kib=32 if m=='qwen' else 28,yes=yes,
                evidence=files,first=stems[:2],target=stems[target],scores=scores,
                n={'familiar':80,'novel':64,'repeat':128}[cohort])


def verify(examples):
    def pair(i,k,initial=0):
        def answer(clip):
            f=clip['records'][0][k]
            if k in ('early','matched'):f=f[initial]
            a,b=f[0]
            return a>=b
        return [answer(c) for c in examples[i]['evidence']]
    def both(i,k):return pair(i,k)==[j==examples[i]['yes'] for j in range(2)]
    assert pair(0,'matched')==[True,True] and pair(0,'matched',1)==[False,False]
    assert not both(0,'early') and both(0,'frame')
    assert both(1,'diagonal') and not both(1,'frame') and both(1,'adaptive')
    assert both(2,'diagonal') and not both(2,'adaptive')
    assert len({r['wave'] for e in examples for r in e['evidence']})==6


def build():
    examples=[example(*x) for x in CASES]
    verify(examples)
    raw=json.dumps(dict(seeds=SEEDS,cases=examples),ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')
    template=(S/'listening.tpl').read_text()
    assert template.count('@@DATA@@')==1
    data=template.replace('@@DATA@@',raw)
    DEST.parent.mkdir(parents=True,exist_ok=True)
    tmp=DEST.with_suffix('.part')
    tmp.write_text(data)
    tmp.replace(DEST)
    print('Offline listening demo, local use only.',DEST.name,DEST.stat().st_size,'bytes',digest(data.encode()))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    os.umask(0o077)
    build()
