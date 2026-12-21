"""Real CLI test. Delete the four component files, ask only about the third."""
import gzip
import json
import os
import sys
import tempfile
from pathlib import Path
import numpy as np
from worker import A,C,D
from sources import read,save,sha,digest
from capacity import reduce_record
from demo_check import invoke


def example(m,offline=False):
    src = C/'factor'/m/'dev'/'00.npz'
    dev = A/m/'factor_dev'
    index = read(dev/'complete.json')
    assert sha(src)==index['records']['00']
    labels = read(D/'mixtures.json')['FSD'][0]['clips'][::2]
    i = 2
    selection = read(A/'factor_lock.json')[m]
    key = selection['winner']
    with np.load(src,allow_pickle=False) as f:
        rows = ([a.tobytes() for a in f[key]] if key.startswith('factor') else
                [reduce_record(m,a.tobytes(),int(key.split('_')[1])) for a in f['full']])
    assert len(rows)==4
    log = dev/'00.json.gz'
    assert sha(log)==index['files'][log.name]
    previous = json.loads(gzip.decompress(log.read_bytes()))['clips'][i]
    assert previous['source']==labels[i]['wave']
    with tempfile.TemporaryDirectory(dir=C,prefix='test-collection-') as folder:
        root = Path(folder)
        dest = root/'set.amset'
        paths = [root/(str(j)+'.bin') for j in range(len(rows))]
        for path,raw in zip(paths,rows,strict=True):
            path.write_bytes(raw)
        created = invoke('collect',m,dest,*paths)
        for path in paths:path.unlink()
        assert list(root.iterdir())==[dest]
        verified = invoke('catalog',m,dest)
        assert created==verified and sha(dest)==created['sha256']
        assert verified.pop('path')==str(dest) and verified['records']==4
        assert verified['rows_sha256']==digest(b''.join(rows))
        if offline:
            print(m,'CPU verified',key,verified['record_bytes'],verified['total_bytes'])
            return
        c = labels[i]
        answer = invoke('query',m,dest,i,*c['stems'])
        assert sha(dest)==created['sha256']
        assert answer['method']==selection['rule'] and answer['index']==i
        assert answer['row_sha256']==digest(rows[i])
        assert answer['collection_bytes']==verified['total_bytes']
        assert answer['bytes']==verified['record_bytes']
        assert [r['question'] for r in answer['answers']]==c['stems']
        assert all(r['answer'] in ('yes','no') for r in answer['answers'])
        save(A/m/'collection_example.json',dict(source=c['wave'],truth=c['bits'],profile=key,
             catalog=verified,query=answer,group=0,index=i,study='earlier FSD development'))
        print(m,key,[r['answer'] for r in answer['answers']],flush=True)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    for model in ('qwen','dasheng'):
        example(model,'--cpu' in sys.argv)
