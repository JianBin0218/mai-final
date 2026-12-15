"""Freeze and verify a prefix of completed ancillary outputs after an interrupted job."""
from datetime import datetime,timezone
import gzip
import json
import os
from pathlib import Path
import sys
from worker import A
from sources import freeze,read,sha


def check(files):
    for fname,h in files.items():
        p=Path(fname)
        assert A in p.parents and '..' not in p.parts
        assert sha(p)==h
        if p.suffix=='.gz':json.loads(gzip.decompress(p.read_bytes()))
        if p.suffix=='.json':read(p)


def seal(token,model,relative):
    assert token.isidentifier() and model in ('qwen','dasheng','meralion','voxtral')
    events=[json.loads(row) for row in (A/'events.jsonl').read_text().splitlines()]
    active=[e for e in events if e['model']==model and e['name']==token][-1]
    assert active['action']=='exit' and active['rc']!=0
    assert sha(A/(active['task']+'.py'))==active['script']
    assert not Path('/proc',str(active['pid'])).exists()
    dest=A/f'interrupt_{token}_{model}.json'
    paths={}
    for folder in relative:
        d=A/model/folder
        assert '..' not in d.parts and A/model in d.parents
        assert d.exists()
        for f in sorted(d.rglob('*')) if d.is_dir() else [d]:
            if not f.is_file():continue
            assert f.suffix in ('.gz','.json','.npz')
            paths[str(f)]=sha(f)
    check(paths)
    stamp=read(dest)['utc'] if dest.exists() else datetime.now(timezone.utc).isoformat()
    freeze(dest,dict(event=active,completed=paths,utc=stamp,lock=sha(A/'lock.json')))
    print('Snapshot',dest,len(paths),'retained files',sha(dest))


def verify(events,complete):
    out=[]
    for dest in sorted(A.glob('interrupt_*.json')):
        info=read(dest)
        e=info['event']
        assert e in events and e['action']=='exit' and e['rc']!=0 and info['lock']==sha(A/'lock.json')
        check(info['completed'])
        assert datetime.fromisoformat(info['utc'])>=datetime.fromisoformat(e['utc'])
        if complete:
            attempts=[v for v in events[events.index(e)+1:] if v['action']=='start' and
                      all(v[k]==e[k] for k in ('task','model','args'))]
            assert attempts and attempts[0]['script']==e['script']
            assert datetime.fromisoformat(attempts[0]['utc'])>=datetime.fromisoformat(info['utc'])
        out.append(dict(snapshot=dest.name,files=len(info['completed']),sha256=sha(dest)))
    return out


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    seal(sys.argv[1],sys.argv[2],sys.argv[3:])
