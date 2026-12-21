"""Unit tests and one optional, guarded end-to-end run on earlier files."""
import os
import sys
import json
import copy
import shutil
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import rank_cli as cli
from rank_stop import decide,verify
from worker import A,C,D
from background import N,ORDER,old_questions,folder,packet
from sources import save,sha,read,digest


def rejected(fn):
    try:
        fn()
    except (ValueError,KeyError):
        return
    raise AssertionError('Accepted invalid or inconsistent profile')


def test_stop():
    # Every possible binary prefix count and every compatible way to finish it.
    for size in range(N+1):
        for less in range(size+1):
            observed=[-1]*less+[0]*(size-less)
            answer=decide(0.,observed)
            bounds=[]
            for i in range(N-size+1):
                bank=observed+[-1]*i+[1]*(N-size-i)
                bounds.append((0>sorted(bank)[ORDER-1],(1+sum(v>=0 for v in bank))/(N+1)))
            assert (answer is None)==(len(set(y for y,_ in bounds))>1)
            if answer:
                assert all((answer['answer']=='yes')==y for y,_ in bounds)
                assert answer['tail_fraction_bounds']==[min(f for _,f in bounds),max(f for _,f in bounds)]
    rejected(lambda:decide(float('nan'),[]))
    rejected(lambda:decide(0.,[float('inf')]))
    rejected(lambda:decide(0.,[1.]*(N+1)))
    for size in (1,8,10,32):rejected(lambda:verify([{'yes_margin':0.}]*size))
    assert verify([{'yes_margin':0.}]*9)['answer']=='no'


def cpu():
    test_stop()
    for method in ('frame','adaptive'):
        for layout in ('A','B'):
            settings=cli.spec('Can you hear an engine running?',17,layout,method)
            bank=[digest(str(i).encode()) for i in range(N)]
            data=cli.profile(settings,bank,1.25)
            assert cli.check_profile(json.loads(cli.canonical(data)))==(settings,1.25)
            assert cli.profile(settings,bank[::-1],1.25)==data
            rejected(lambda:cli.profile(settings,bank[:5],0))
            rejected(lambda:cli.profile(settings,bank[:30]+[bank[8]],0))
            for k,v in [('cutoff',3.),('question','another question'),('references',18),('seed',41)]:
                changed={**data,k:v}
                rejected(lambda:cli.check_profile(changed))
    # Simulate readers at the boundary and make sure the second command has
    # access to just its target and threshold, even after bank removal.
    root=Path(os.environ.get("TMPDIR",str(A/"build")))
    root.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=root) as directory:
        temp=Path(directory)
        paths=[]
        for i in range(N):
            path=temp/f'{i:03}.bin'
            path.write_bytes(bytes([i+i//15])+b'\x77'*32765+b'\0\1')
            paths.append(path)
        def answers(cfg,entries):
            values=np.arange(len(entries),dtype=float)-23.
            if len(entries)==3:values=np.array([0.,-.125,.125])
            return dict(rows=[dict(yes_margin=v,sha256=r['sha256']) for v,r in zip(values,entries)],
                        elapsed_ms=3.)
        out=temp/'profile.json'
        def call(*args):
            with patch.object(cli,'request',answers),patch.object(sys,'argv',['rank_cli',*map(str,args)]):
                return cli.main()
        z=call('rank-fit','qwen',out,'Is a sound present?',*paths,'--yes-last')
        assert z['cutoff']==0 and z['yes_option']=='B'
        b=temp/'query.bin'
        b.write_bytes(b'\x77'*32766+b'\0\1')
        def partial(cfg,entries,once=False):
            assert once and len(entries)==32
            # All eight tied backgrounds count against the target.
            return dict(rows=[dict(yes_margin=1.,sha256=r['sha256']) for r in entries[:9]],elapsed_ms=2.)
        args=['rank_cli','rank-once','qwen',str(b),'Is a sound present?',*map(str,paths)]
        with patch.object(cli,'request',partial),patch.object(sys,'argv',args):
            v=cli.main()
            assert v['answer']=='no' and v['skipped']==23 and v['reference_reads']==8
            assert v['reference_digest']==z['reference_digest']
            args[3]=str(paths[0])
            rejected(cli.main)
        for path in paths:path.unlink()
        y=call('rank-ask','qwen',out,b,b,b)
        assert [a['answer'] for a in y['answers']]==['no','no','yes']
    print('Reference profiles, codec and bank checks, every early stopping count and ties passed.')


def invoke(*args):
    return json.loads(subprocess.check_output(['bash',str(A/'memory.sh'),*map(str,args)]))


def live():
    # Use two old held-name recordings. No additional target is scored.
    from design import groups
    _,clips=next((k,c) for k,c in groups() if k=='unseen-00')
    prompt=clips[0]['stems'][0]
    assert prompt in old_questions()
    with tempfile.TemporaryDirectory(dir=C,prefix='query-reference-') as directory:
        work=Path(directory)
        cutoff=work/'calibration.json'
        refs=[]
        for i in range(31):
            dest=work/f'background-{i}.bin'
            shutil.copyfile(packet('frame',i),dest)
            refs.append(dest)
        z=invoke('rank-fit','qwen',cutoff,prompt,*refs)
        assert z['reference_bytes']==31*32768 and z['profile_bytes']==cutoff.stat().st_size
        paths=[]
        with np.load(C/'records/qwen/unseen-00.npz',allow_pickle=False) as rows:
            for j in (0,4):
                p=work/f'example-{j}.bin'
                p.write_bytes(rows['q4'][j].tobytes())
                paths.append(p)
        simple=invoke('rank-once','qwen',paths[0],prompt,*refs)
        assert simple['sha256']==sha(paths[0]) and simple['reference_digest']==z['reference_digest']
        assert simple['reference_reads']+simple['skipped']==N
        assert (simple['answer']=='yes')==(simple['yes_margin']>z['cutoff'])
        for f in refs:f.unlink()
        y=invoke('rank-ask','qwen',cutoff,*paths)
        assert simple['answer']==y['answers'][0]['answer']
        assert y['question']==prompt and y['reference_reads']==0 and y['cutoff']==z['cutoff']
        for path,r in zip(paths,y['answers'],strict=True):
            assert r['sha256']==sha(path)
            assert r['yes_margin']==r['raw_AB_logits'][0]-r['raw_AB_logits'][1]
            assert (r['answer']=='yes')==(r['yes_margin']>z['cutoff'])
            r.pop('record')
        meta=read(cutoff)
        cli.check_profile(meta)
        save(A/'qwen/rank_example.json',dict(reference=sha(folder('dev')/'complete.json'),
            once=simple,profile=meta,threshold_ms=z['reader_ms'],answers=y,case='unseen-00',indices=[0,4]))
        print('First request used',simple['reference_reads'],'of 31 reference reads')
        print('Profile',meta['question'],'size',z['profile_bytes'],'answer after background deletion',
              [r['answer'] for r in y['answers']])


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    cpu()
    if '--live' in sys.argv:live()
