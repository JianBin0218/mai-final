"""Select matched windows using only STARSS23 frame annotations, then validate and cut audio."""
import csv, hashlib, io, itertools, json, random, re, sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import requests
import soundfile as sf

D=Path('final_event_k4/context_transfer')
C=D.parent/'cache/context_transfer'
REV='0efc9e66b2b338b70b768352bb47a3f8328aa562'
ROOT='https://huggingface.co/datasets/labhamlet/STARSS23'
API='https://huggingface.co/api/datasets/labhamlet/STARSS23'
NOUN={0:'a woman speaking',1:'a man speaking',2:'clapping',3:'a telephone ringing',4:'laughter',6:'footsteps',7:'a door or cupboard opening or closing',8:'music playing in the background',9:'a musical instrument',10:'water from a faucet',11:'a bell',12:'knocking'}
def sha(data):return hashlib.sha256(data).hexdigest()
def seal(path,data):
    if path.exists():assert json.loads(path.read_text())==data,path
    else:
        temp=path.with_suffix('.part');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)
def fetch(path, dest, expected=None, git=False):
    if not dest.exists():
        tmp=dest.with_suffix('.part')
        for retry in range(3):
            try:
                with requests.get(f'{ROOT}/resolve/{REV}/{path}',stream=True,timeout=(12,90)) as r:
                    r.raise_for_status()
                    with tmp.open('wb') as f:
                        for chunk in r.iter_content(2**19):f.write(chunk)
                dat=tmp.read_bytes()
                actual=hashlib.sha1(b'blob '+str(len(dat)).encode()+b'\0'+dat).hexdigest() if git else sha(dat)
                assert actual==expected,(actual,expected)
                tmp.replace(dest);break
            except (requests.RequestException,AssertionError):
                if retry==2:raise
    dat=dest.read_bytes()
    actual=hashlib.sha1(b'blob '+str(len(dat)).encode()+b'\0'+dat).hexdigest() if git else sha(dat)
    assert actual==expected
    return dest
def tree(folder):
    url=f'{API}/tree/{REV}/{folder}';r=requests.get(url,timeout=30);r.raise_for_status();return r.json()
def prepare():
    for sub in ['labels','parents','audio']:(C/sub).mkdir(parents=True,exist_ok=True)
    audio={Path(v['path']).stem:v for v in tree('original_audios')}
    labs=sorted((r for folder in ['train','valid','test'] for r in tree('labels/'+folder)),key=lambda r:r['path'])
    def annot(r):
        p=Path(r['path'])
        return fetch(r['path'],C/'labels'/p.name,r['oid'],git=True)
    with ThreadPoolExecutor(3) as pool:list(pool.map(annot,labs))
    label_meta={Path(r['path']).stem:r for r in labs}
    rng=random.Random(809423)
    rooms=defaultdict(list)
    counters=[Counter(),Counter(),Counter()]
    for parent in sorted(label_meta):
        rows=np.loadtxt(C/'labels'/(parent+'.csv'),delimiter=',',dtype=float,ndmin=2)[:,:2].astype(int)
        matrix=np.zeros((rows[:,0].max()+1,13),dtype=bool);matrix[rows[:,0],rows[:,1]]=True
        # Work on nonoverlapping six-second windows; do not assume audio beyond the last annotated frame.
        windows=np.array([matrix[i:i+60].sum(0) for i in range(0,len(matrix)-59,60)])
        if len(windows)<4:continue
        room=int(parent.split('_room')[1].split('_')[0])
        rooms[room].append((parent,windows))
    clips=[]; chosen=[]; used_triples=set()
    for room in sorted(rooms):
        pool=rooms[room].copy();rng.shuffle(pool)
        for parent,w in pool:
            triples=list(itertools.permutations(sorted(NOUN),3));rng.shuffle(triples)
            triples.sort(key=lambda t:(t in used_triples,counters[1][t[1]],counters[0][t[0]]+counters[2][t[2]]))
            for t in triples:
                if {8,9}<=set(t) or {0,1}<=set(t):continue
                cells=defaultdict(list)
                for n,row in enumerate(w[:,t]):
                    if np.any((row>0)&(row<3)):continue
                    cells[tuple(int(v>0) for v in row)].append(n)
                choices=[v for v in ((0,1),(1,0),(0,0),(1,1)) if all(cells[a,b,v[a]] for a,b in itertools.product((0,1),repeat=2))]
                if choices:break
            else:continue
            v=choices[0]; group=len(chosen); used_triples.add(t)
            for i,k in enumerate(t):counters[i][k]+=1
            for a,b in itertools.product((0,1),repeat=2):
                n=rng.choice(cells[a,b,v[a]]);cid=f'star-{parent}-{6*n:03d}'
                clips.append(dict(id=cid,parent=parent,group=group,room=room,start=6*n,classes=list(t),
                                  bits=[a,b,v[a]],path=str(C/'audio'/(cid+'.wav'))))
            z=audio[parent];lab=label_meta[parent]
            chosen.append(dict(parent=parent,audio=z['path'],sha256=z['lfs']['oid'],annotation=lab['path'],annotation_git=lab['oid']))
            if sum(p['parent'].split('_room')[1].split('_')[0]==str(room) for p in chosen)>=2:break
    assert len(set(x['parent'] for x in chosen))==len(chosen)
    seal(D/'sources.json',dict(revision=REV,repository=ROOT,parents=chosen))
    def cut(p):
        path=fetch(p['audio'],C/'parents'/(p['parent']+'.wav'),p['sha256'])
        with sf.SoundFile(path) as f:
            assert f.channels==4
            for c in clips:
                if c['parent']!=p['parent']:continue
                f.seek(c['start']*f.samplerate)
                data=f.read(6*f.samplerate, dtype='float32')[:,0]
                assert len(data)==6*f.samplerate
                sf.write(c['path'],data,f.samplerate,subtype='PCM_16')
                c['sha256']=sha(Path(c['path']).read_bytes())
    print('Selected parents',len(chosen),'windows',len(clips),'rooms',len(set(x['room'] for x in clips)),flush=True)
    with ThreadPoolExecutor(3) as pool:list(pool.map(cut,chosen))
    seal(D/'clips.json',clips)
    print('Verified audio',len(clips),flush=True)
if __name__=='__main__':prepare()
