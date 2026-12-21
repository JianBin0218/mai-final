from pathlib import Path
import numpy as np
import json,sys,gzip
from potential import behavioral,as_independent,W,read,sha,save
from pairing import SEEDS
from measures import pred
A=Path('final_event_k4/reuse')

def paired(x):
    rng=np.random.default_rng(2026121407)
    g=len(x)
    boot=np.bincount
    rows=rng.multinomial(g,np.ones(g)/g,20000)/g
    seed=rng.multinomial(x.shape[1],np.ones(x.shape[1])/x.shape[1],20000)/x.shape[1]
    d=rows@x
    return np.array([x.mean(),*np.quantile(d.mean(1),[.025,.975]),*np.quantile((d*seed).sum(1),[.025,.975])])*100

def main(model):
    p=A/model/'development'
    meta=read(p/'complete.json')
    rows=[]
    for i in range(32):
        f=p/f'{i:02d}.json.gz'
        assert sha(f)==meta['files'][f.name]
        data=json.loads(gzip.decompress(f.read_bytes()))
        assert data['seeds']==list(SEEDS) and data['group']==i
        states={a:np.array([v[a] for v in data['clips']]).swapaxes(0,1) for a in ('full','bf','q8','q4')}
        scores={}
        for m,v in states.items():
            if v.ndim==6:
                scores[m+'_early']=behavioral(v)
                z=v[:,:,W,W]
            else:z=v
            scores[m]=behavioral(as_independent(z))
            scores[m]['agreement']=(pred(z)==pred(states['full'][:,:,W,W])).reshape(len(SEEDS),-1).mean(1)
        rows.append(scores)
    table={n:{k:np.stack([r[n][k] for r in rows]) for k in rows[0][n]} for n in rows[0]}
    out={}
    for n,metrics in table.items():
        metrics['pair_delta']=metrics['match_pair']-table['full_early']['match_pair']
        metrics['redirect_delta']=metrics['redirect_pair']-table['full_early']['redirect_pair']
        keys=['match','match_pair','redirect_pair','both_correct','S','pair_delta','redirect_delta']
        if 'agreement' in metrics:keys.append('agreement')
        summary={k:paired(metrics[k]) for k in keys}
        out[n]=dict(summary={k:v.tolist() for k,v in summary.items()},per_seed_delta=(metrics['pair_delta'].mean(0)*100).tolist())
        print(n,'single/pair/new/two/S',*[round(summary[k][0],2) for k in keys[:5]],'delta/CI',summary['pair_delta'].round(2),'by seed',np.round(out[n]['per_seed_delta'],2))
    save(A/model/'development.json',out)
if __name__=='__main__':main(sys.argv[1])
