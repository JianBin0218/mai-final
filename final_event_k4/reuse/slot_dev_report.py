"""Compare four physical decoder positions against contemporaneous Matched on old data."""
import numpy as np
import sys,gzip,json
from worker import A
from design import read,sha,save
from calibration import margins,adjust,dev_rows
from metrics import independent
from measures import behavioral,pred
from bounds import replay


def pairs(x):
    return np.stack([behavioral(independent(z))['match_pair'] for z in x])


def report(m,method):
    path=A/m/'short'/method
    info=read(path/'complete.json')
    rows=[]
    for i in range(32):
        f=path/f'{i:02d}.json.gz'
        assert sha(f)==info['files'][f.name]
        rows.append(json.loads(gzip.decompress(f.read_bytes()))['clips'])
    dev=dev_rows(m)
    initial=pairs(dev['matched'])
    orig=dev['matched']
    study=replay()
    conf=read(A/'lock.json')
    draw=study.Draws(32,conf['bootstrap'])
    rest=study.Draws(20,conf['bootstrap'])
    out={}
    for mode in ('4','8'):
        for head in ('direct','rebind'):
            z=np.array([[u[mode][head] for u in row] for row in rows])
            z=z[:,None] if head=='direct' else z.swapaxes(1,2)
            for post in ('raw','offset'):
                key=f'b{mode}_{head}_{post}'
                values=margins(z)
                thresholds=np.median(values.reshape(-1,2),axis=0).tolist() if post=='offset' else [0.,0.]
                if post=='raw':p=z
                else:
                    p=np.stack([adjust(v,np.median(values[np.arange(32)!=i].reshape(-1,2),axis=0))
                          for i,v in enumerate(z)])
                results=pairs(p)
                out[key]=dict(thresholds=thresholds,pair=draw.estimate(results),
                          difference=draw.estimate(results-initial),groups12to31=rest.estimate(results[12:]),
                          rest_delta=rest.estimate((results-initial)[12:]),
                          agreement=float(np.mean(pred(p)==pred(orig))))
                b=out[key]
                print(m,method,key,'paired, delta, remaining paired, delta',
                      *[round(b[k]['mean'],2) for k in ('pair','difference','groups12to31','rest_delta')])
    save(path/'dev_summary.json',out)
if __name__=='__main__':report(*sys.argv[1:])
