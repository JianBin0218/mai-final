"""Development screen from old sources only. No new test scores."""
from worker import A,D
from design import MODELS,sha,read,save
from metrics import independent
from measures import pred,behavioral
from calibration import margins,adjust
import gzip,json,sys
import numpy as np


def eval_mode(x):
    out=[behavioral(independent(u)) for u in x]
    return {k:round(float(np.mean([v[k] for v in out]))*100,3)
            for k in ('match_pair','match','rank','yes','both_correct')}


def summarize(model):
    root=A/model/'slot_pilot'
    inputs=read(root/'complete.json')
    n=len(inputs['files'])
    data=[]
    original=[]
    for i in range(n):
        path=root/f'{i:02d}.json.gz'
        assert sha(path)==inputs['files'][path.name]
        data.append(json.loads(gzip.decompress(path.read_bytes()))['clips'])
        alt=A/model/'pilot'/path.name
        original.append(json.loads(gzip.decompress(alt.read_bytes()))['clips'])
    results={}
    for mode in data[0][0]:
        y={}
        for readout in ('direct','rebind'):
            z=np.array([[u[mode][readout] for u in row] for row in data])
            if readout=='direct':z=z[:,None]
            else:z=z.swapaxes(1,2)
            reference='late' if readout=='rebind' else readout
            full=np.array([[u['full'][reference] for u in row] for row in original])[:,None]
            assert z.shape==full.shape==(n,1,4,4,2,2)
            m=margins(z)
            loo=np.stack([adjust(v,np.median(m[np.arange(n)!=j].reshape(-1,2),axis=0))
                          for j,v in enumerate(z)])
            y[readout]=dict(raw=eval_mode(z),loo=eval_mode(loo),agreement=float(np.mean(pred(z)==pred(full))),
                           logit_error=float(np.max(np.abs(z-full))))
        y['unpacked_bytes']=data[0][0][mode].get('bytes')
        results[mode]=y
        print(model,mode,y['unpacked_bytes'],*[round(y[r][t]['match_pair'],2) for r in ('direct','rebind')
              for t in ('raw','loo')],'agree',*[round(y[r]['agreement']*100,1) for r in ('direct','rebind')])
    save(A/model/'slot_screen.json',results)
if __name__=='__main__':
    for m in sys.argv[1:] or MODELS:summarize(m)
