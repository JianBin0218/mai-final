"""Check the public writer and remove the source copy before launching the reader."""
import os
import shutil
import sys
import tempfile
from pathlib import Path
import numpy as np
from worker import A,D,C
from sources import sha,read,save,digest
from demo_check import invoke


def test(m,cpu):
    folder=A/'build'
    folder.mkdir(exist_ok=True)
    c=read(D/'mixtures.json')['FSD'][0]['clips'][0]
    d=4096 if m=='qwen' else 3584
    with tempfile.TemporaryDirectory(dir=folder,prefix='archive-') as tmp:
        root=Path(tmp)
        target=root/'record.bin'
        if cpu:
            import adaptive
            t=8
            x=np.random.default_rng(730).normal(size=(t,d)).astype(np.float32)
            space=(np.eye(d,1280,dtype=np.float32),np.zeros(d,np.float32)) if m=='qwen' else None
            target.write_bytes(adaptive.encode(x,space))
            meta=invoke('inspect',m,target)
            assert meta['codec']=='adaptive' and meta['frames']==t and meta['bytes']==8*d
            assert meta['sha256']==sha(target)
            print(m,'CPU format OK')
            return
        source=Path(c['path'])
        assert sha(source)==c['wave']
        audio=root/'recording.wav'
        shutil.copyfile(source,audio)
        written=invoke('write',m,target,audio,'--codec','adaptive')
        audio.unlink()
        assert list(root.iterdir())==[target]
        inspected=invoke('inspect',m,target)
        answer=invoke('ask',m,target,*c['stems'])
        assert sha(target)==inspected['sha256']
        assert inspected['codec']=='adaptive' and inspected['bytes']==8*d
        assert written['derived_bytes']==answer['derived_bytes']==(0 if m=='dasheng' else 4*d*1281)
        assert answer['method']==read(A/'lock.json')['choices'][m]['method']
        assert answer['acoustic_inputs']==inspected['frames']
        for item in (written,answer):
            assert all(v==item[k] for k,v in inspected.items())
        assert [r['question'] for r in answer['answers']]==c['stems']
        assert all(r['answer'] in ('yes','no') for r in answer['answers'])
        for obj in (inspected,written,answer):
            assert obj.pop('record')==str(target)
        print(m,answer['method'],int(written['bytes']),int(written['rank']),
              [r['answer'] for r in answer['answers']],flush=True)
        save(A/m/'adaptive_example.json',dict(source=c['wave'],truth=c['bits'],study='earlier FSD development',
                 write=written,inspect=inspected,ask=answer))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    for m in ('qwen','dasheng'):
        test(m,'--cpu' in sys.argv)
