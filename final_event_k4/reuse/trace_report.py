"""Analyze trial logs from the development screen, leaving the test unopened."""
from worker import A
from design import read,sha,save
from measures import pred
from calibration import margins,adjust,dev_rows
from slot_report import eval_mode
import gzip,json,sys
import numpy as np


def report(m,mode):
    folder=A/m/'trace'/mode
    meta=read(folder/'complete.json')
    assert meta['job']['model']==m and meta['job']['settings']['start']==mode
    n=meta['job']['n']
    prev=dev_rows(m)
    rows=[]
    for i in range(n):
        f=folder/f'{i:02}.json.gz'
        assert sha(f)==meta['files'][f.name]
        row=json.loads(gzip.decompress(f.read_bytes()))
        assert row['job']==meta['job'] and row['group']==i
        rows.append(row['clips'])
    results={}
    for step in meta['job']['settings']['keep']:
        step=str(step)
        res={}
        for method in ('direct','rebind'):
            a=np.array([[r['read'][step][method] for r in group] for group in rows])
            z=a[:,None] if method=='direct' else a.swapaxes(1,2)
            ref=prev['matched'][:n,:1]
            assert z.shape==ref.shape==(n,1,4,4,2,2)
            mg=margins(z)
            loo=np.stack([adjust(h,np.median(mg[np.arange(n)!=i].reshape(-1,2),axis=0))
                          for i,h in enumerate(z)])
            res[method]=dict(raw=eval_mode(z),offset=eval_mode(loo),same=float(np.mean(pred(z)==pred(ref))))
        results[step]=res
        print(m,mode,step,'direct, adjusted, rebind, adjusted',
            *[res[u][v]['match_pair'] for u in ('direct','rebind') for v in ('raw','offset')])
    curve=np.array([r['curve'] for group in rows for r in group])
    elapsed=np.array([r['seconds'] for group in rows for r in group])
    out=dict(pilot=sha(folder/'complete.json'),timing=float(np.median(elapsed)),loss=curve.mean(0).tolist(),
             paired_reference=eval_mode(prev['matched'][:n,:1]),results=results)
    print('reference',out['paired_reference'],'s/rec',out['timing'],'objective',out['loss'][0],out['loss'][-1])
    save(folder/'results.json',out)


if __name__=='__main__':
    for m in sys.argv[1].split(','):report(m,sys.argv[2])
