"""Acquire only pinned source recordings and verify prior exclusions and waveforms."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
import io,json,os,sys,tarfile
from pathlib import Path
import soundfile as sf
from worker import A,C,K,D
import fetch
import render
from sources import sha,read,freeze,digest,save
import domestic_audio as desed

def verify_selection():
    for line in (A/'selection.sha256').read_text().splitlines():
        expected,name=line.split()
        assert sha(Path(name))==expected,name
    fsd=read(A/'sources.json')
    home=read(A/'triads.json')
    ex=read(A/'exclusions.json')
    users=set(ex['uploader_hashes'])
    ids=set(ex['parent_ids'])
    bad=set(map(tuple,ex['training_pairs']))
    for name,groups in fsd.items():
        assert len(groups)=={'familiar':80,'unseen':64}[name]
        for group in groups:
            assert len(set(r['target'] for r in group))==len(group)==4
            assert all(tuple(sorted([a['target'],b['target']])) not in bad for a in group[:2] for b in group[2:])
            for r in group:
                assert r['uploader_hash'] not in users and r['id'] not in ids
                users.add(r['uploader_hash']);ids.add(r['id'])
    assert len(home)==48 and len({r['video'] for g in home for r in g})==144
    return fsd,home

def download():
    fsd,_=verify_selection()
    (C/'audio').mkdir(parents=True,exist_ok=True)
    fetch.C=C
    rows=[r for groups in fsd.values() for group in groups for r in group]
    assert len(rows)==576
    failures=[]
    with ThreadPoolExecutor(max_workers=3) as ex:
        for i,result in enumerate(ex.map(fetch.fetch,rows)):
            if result is not None:failures.append(result)
            if (i+1)%48==0: print('checked',i+1,'failed',len(failures),flush=True)
    if failures:
        raise RuntimeError(f'Incomplete, retry pinned URLs. {failures[:10]}')
    print('Pinned FSD50K parents',len(rows),flush=True)

def domestic():
    _,triads=verify_selection()
    base=C/'domestic'
    base.mkdir(exist_ok=True,parents=True)
    need={r['name'] for g in triads for r in g}
    arch=desed.ARCH
    if not arch.is_file():
        desed.ARCH=base/'DESED_public_eval.tar.gz'
        desed.acquire()
        arch=desed.ARCH
    assert desed.checksum(arch)==desed.MD5
    label=False
    with tarfile.open(arch,mode='r|gz') as f:
        for item in f:
            if not item.isfile():continue
            name=Path(item.name).name
            if name=='public.tsv':
                label=digest(f.extractfile(item).read())==desed.LABEL_SHA
            if name in need:
                raw=f.extractfile(item).read()
                target=base/name
                if target.exists():
                    assert sha(target)==digest(raw)
                else:
                    tmp=target.with_suffix('.part')
                    tmp.write_bytes(raw)
                    tmp.replace(target)
                need.remove(name)
    assert not need and label
    print('Unaltered DESED sources',len(triads)*3,flush=True)

def check():
    fsd,home=verify_selection()
    base=K/'cache'
    files=set()
    for d in (K/'sources',base/'dev',base/'confirm/audio',base/'opus_confirm/audio',
              K/'query_transfer/urban/sources',K/'query_transfer/replication/sources',
              base/'coupling/audio',base/'coupling/domestic',base/'repair_fresh',K/'query_transfer/audio',
              Path('/tmp2/b12902071/m_final/data')):
        files.update(d.rglob('*.wav'))
    previous={render.fingerprint(p) for p in files if sf.info(p).samplerate==44100}
    assert len(previous)>1800
    unique=defaultdict(list)
    for name,groups in {**fsd,'home':home}.items():
        for i,group in enumerate(groups):
            for r in group:
                p=C/('domestic' if name=='home' else 'audio')/r['name']
                if name!='home':
                    assert sha(p)==r['sha256']
                    assert p.stat().st_size==r['bytes']
                unique[render.fingerprint(p)].append((name,i,r['name']))
    excluded={h:paths for h,paths in unique.items() if h in previous or len(paths)>1}
    report=dict(historical_files=len(files),historic_44100=len(previous),prior_digest=digest('\n'.join(sorted(previous)).encode()),
             distinct=len(unique),exclusions=excluded,checked=sum(len(x) for x in unique.values()))
    print('prior audit',report,flush=True)
    freeze(A/'pcm.json',report)

def create(verify=False):
    fsd,home=verify_selection()
    (C/'mixtures').mkdir(parents=True,exist_ok=True)
    render.C=C
    # The shorter sources in this follow-up are within a 0.30- to 5-second window.
    def audio(row):
        import numpy as np
        p=C/'audio'/row['name']
        fetch.verify(row,p.read_bytes())
        x,sr=sf.read(p,dtype='float64')
        assert sr==render.RATE and x.ndim==1 and .299<=len(x)/sr<=5.0 and np.isfinite(x).all()
        a=np.zeros(render.SLOT,np.float64)
        i=(render.SLOT-len(x))//2
        a[i:i+len(x)]=x
        power=np.sqrt(np.mean(a*a))
        assert power>0
        return a/power,dict(frames=len(x),start=i,pcm=render.fingerprint(p),sha256=sha(p),rms=power)
    render.source=audio
    removed={(s[0],s[1]) for d in read(A/'pcm.json')['exclusions'].values() for s in d}
    groups={}
    for name,items in fsd.items():
        groups[name]=[]
        for i,g in enumerate(items):
            if (name,i) not in removed:
                groups[name].append(dict(index=i,**render.render_group(name,i,g,not verify)))
    groups['home']=[]
    for i,g in enumerate(home):
        if ('home',i) in removed:continue
        clips=[]
        for j,r in enumerate(g):
            p=C/'domestic'/r['name']
            info=sf.info(p)
            assert info.samplerate==44100 and 5.<=info.frames/info.samplerate<=10.
            clips.append(dict(path=str(p),wave=sha(p),pcm=render.fingerprint(p),seconds=info.frames/info.samplerate,tag='home',group=i,
                 timing='raw',bits=[int(h==j) for h in range(3)],stems=[s['stem'] for s in g]))
        groups['home'].append(dict(index=i,clips=clips))
    hashes=[r['wave'] for seq in groups.values() for g in seq for r in g['clips']]
    assert len(hashes)==len(set(hashes))
    print('groups',[(n,len(g)) for n,g in groups.items()],'unique waveforms',len(hashes))
    freeze(A/'rendered.json',groups)

if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    actions=dict(download=download,domestic=domestic,check=check,create=create,verify=lambda:create(True))
    for action in sys.argv[1:]:actions[action]()
