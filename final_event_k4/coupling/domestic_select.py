"""Select real speech-by-event quartets using only official labels and video IDs."""
import csv
import random
import re
from collections import Counter,defaultdict
from pathlib import Path

from domestic_audio import ARCH,LABEL_SHA,audio_paths
from sources import C,D,K,OLD,read,freeze,sha

N=32
SEED=2026121204
PROMPT='Can you hear someone speaking?'

def vid(p):
    m=re.fullmatch(r'Y?([0-9A-Za-z_-]{11})_\d+(?:\.\d+)?_\d+(?:\.\d+)?',Path(p).stem)
    return m[1] if m else None

def select():
    prior=set(read(K/'query_transfer/excluded_videos.json'))
    for root in (OLD,K):
        for p in root.rglob('*.wav'):
            if C not in p.parents and vid(p):
                prior.add(vid(p))
    prior.update(r['video'] for r in read(K/'polarity_transfer/manifest.json'))
    prior.update(vid(r['path']) for r in read(K/'query_transfer/manifest.json')['DESED'])
    assert None not in prior
    stems=read(K/'polarity_transfer/stems.json')
    tsv=K/'cache/repair_fresh/public.tsv'
    assert sha(tsv)==LABEL_SHA
    labels=defaultdict(set)
    with tsv.open() as f:
        for r in csv.DictReader(f,delimiter='\t'):
            labels[r['filename']].add(r['event_label'])
    assert len(labels)==692 and all(vid(p) for p in labels)
    groups=defaultdict(list)
    history={}
    for name,lab in sorted(labels.items()):
        if vid(name) in prior or len(lab-{'Speech'})!=1: continue
        key=next(iter(lab-{'Speech'}))
        assert key in stems
        groups[key,int('Speech' in lab)].append(name)
    for event,b in list(groups):
        if (event,1-b) in groups:
            history[event]=[len(groups[event,s]) for s in (0,1)]
    assert len(history)==7
    rng=random.Random(SEED)
    cells=[]
    used=set()
    for name in sorted(history):
        for pos in (1,0):
            rng.shuffle(groups[name,pos])
    # One cell is two videos for the same non-speech event, one with speech and one without.
    # Keep one recording per video. Consume rare speech-positive cases first.
    for name in sorted(history,key=lambda k:(min(history[k]),k)):
        for positive in groups[name,1]:
            if vid(positive) in used: continue
            negative=next((p for p in groups[name,0] if vid(p) not in used|{vid(positive)}),None)
            if negative is None: break
            cells.append((name,[positive,negative]))
            used.update((vid(positive),vid(negative)))
    counts=Counter()
    sel=defaultdict(list)
    for i in range(N*2):
        event=min([name for name in sorted(history) if any(q==name for q,_ in cells)],
                  key=lambda name:(counts[name],rng.random()))
        k=next(j for j,v in enumerate(cells) if v[0]==event)
        _,pair=cells.pop(k)
        sel[event].append(pair)
        counts[event]+=1
    result=[]
    for g in range(N):
        x,y=sorted([q for q in sel if sel[q]],key=lambda q:(-len(sel[q]),rng.random()))[:2]
        if rng.randrange(2):
            x,y=y,x
        group=[]
        for i,event in enumerate([x,y]):
            for p in sel[event].pop():
                group.append(dict(group=g,path=str(ARCH.parent/p),video=vid(p),
                    labels=sorted(labels[p]),stems=[stems[x],stems[y],PROMPT],
                    bits=[int(i==0),int(i==1),int('Speech' in labels[p])]))
        result.append(group)
    assert len(set(c['video'] for g in result for c in g))==4*N
    manifest=dict(source=LABEL_SHA,seed=SEED,disjoint_prior=sorted(prior),
                  distribution=history,selection=counts,groups=result)
    freeze(D/'domestic_sources.json',manifest)
    print('eligible and selected',history,counts,flush=True)
    return result

def materialize():
    from render import fingerprint
    import soundfile as sf
    m=read(D/'domestic_sources.json')
    names=[Path(c['path']).name for g in m['groups'] for c in g]
    audio_paths(names)
    old=set(read(D/'domestic_sources.json')['disjoint_prior'])
    checks={}
    for g in m['groups']:
        assert [r['bits'] for r in g]==[[1,0,1],[1,0,0],[0,1,1],[0,1,0]]
        for r in g:
            p=Path(r['path'])
            assert vid(p)==r['video'] and vid(p) not in old
            info=sf.info(p)
            assert 1.0<info.duration<15.
            checks[p.name]=dict(pcm=fingerprint(p),wave=sha(p),sr=info.samplerate,
                                frames=info.frames,channels=info.channels)
    assert len(set(r['pcm'] for r in checks.values()))==len(checks)==4*N
    prior={fingerprint(f) for root in (OLD,K) for f in root.rglob('*.wav')
           if C not in f.parents and vid(f)}
    assert prior and not prior&{r['pcm'] for r in checks.values()}
    freeze(D/'domestic_audio.json',dict(items=checks,old_pcm=len(prior)))
    print('Verified',len(checks),'unmixed domestic clips and',len(prior),'distinct prior PCM hashes')

if __name__=='__main__':
    import sys
    if '--restore' not in sys.argv:
        select()
    if '--select-only' not in sys.argv:
        materialize()
