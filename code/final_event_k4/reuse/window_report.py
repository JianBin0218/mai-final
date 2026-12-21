"""Development-only checks of the real four-position optimization."""
from worker import A,D
from design import MODELS,read,save,sha
from trace_report import report
from calibration import margins
from slot_report import eval_mode
from measures import BITS
import gzip
import json
import os
import sys
import numpy as np


def logs(m,mode):
    folder=A/m/'trace'/mode
    meta=read(folder/'complete.json')
    job=meta['job']
    assert job['model']==m and job['n']==12 and job['seed']==17
    assert job['settings']['start']==mode
    assert all(sha(A/p)==h for p,h in job['programs'].items())
    rows=[]
    for i in range(12):
        f=folder/f'{i:02d}.json.gz'
        assert sha(f)==meta['files'][f.name]
        obj=json.loads(gzip.decompress(f.read_bytes()))
        assert obj['job']==job and obj['group']==i and len(obj['clips'])==4
        rows.append(obj['clips'])
    return rows


def diagnosis(m,mode):
    data=logs(m,'pool')
    x=np.array([[v['read']['40'][mode] for v in row] for row in data])
    if mode=='rebind':x=x[:,:,0]
    queries=[g['clips'][0]['stems'] for g in read(D/'mixtures.json')['FSD'][:12]]
    a=margins(x)
    assert a.shape==(12,4,4,2)
    other=np.empty_like(a)
    global_offset=np.empty_like(a)
    internal=np.empty_like(a)
    for i,stems in enumerate(queries):
        global_offset[i]=np.median(a[np.arange(12)!=i].reshape(-1,2),axis=0)
        internal[i]=np.median(a[i],axis=0)
        for j,q in enumerate(stems):
            rows=[a[y,:,z] for y,g in enumerate(queries) if y!=i for z,s in enumerate(g) if s==q]
            assert rows
            other[i,:,j]=np.median(np.concatenate(rows),axis=0)
    def value(t):
        y=x.copy()
        y[...,0,0]-=t[...,0]
        y[...,1,1]-=t[...,1]
        assert np.allclose(margins(y),a-t)
        return eval_mode(y[:,None])['match_pair']
    # Each alternate file changes just the source relevant to the target.
    f,j=np.where(BITS)
    alt=f^np.where(j<2,2,1)
    assert not BITS[alt,j].any()
    correct=a[:,f,j]>a[:,alt,j]
    result=dict(order=100*float(correct.mean()),global_loo=value(global_offset),
                same_stem_loo=value(other),same_stem_group=value(internal))
    ref=read(A/m/'trace/pool/results.json')['results']['40'][mode]['offset']['match_pair']
    assert result['global_loo']==ref
    return result


def verify(m,mode):
    folder=A/m/'trace'/mode
    data=logs(m,mode)
    results=read(folder/'results.json')
    assert results['pilot']==sha(folder/'complete.json')
    flat=[r for g in data for r in g]
    h=np.stack([r['parts'] for r in flat])
    assert h.shape==(48,73,3) and np.isfinite(h).all() and h.min()>=0
    assert np.allclose(h.sum(2).mean(0),results['loss'],atol=1.e-7)
    assert (h[:,:9,1:]==0).all() and (h[:,8::2,1]==0).all()
    assert all(r['seconds']>0 for r in flat)
    assert np.isclose(np.median([v['seconds'] for v in flat]),results['timing'])
    generated=mode=='window_generated'
    question_pairs=0
    for v in flat:
        assert sorted(map(int,v['ids']))==[0,8,36,72] and all(len(x)==64 for x in v['ids'].values())
        assert len(v['probes'])==2*int(generated)
        if generated:
            phrases=[p['text'].strip().casefold() for p in v['probes']]
            assert all(1<=len(p['ids'])<=8 for p in v['probes'])
            question_pairs+=len(set(phrases))==2 and all(phrases)
    if not generated:assert (h[:,:,2]==0).all()
    after=[(results['results'][s][r][v]['match_pair'],r,v,s)
           for r in ('direct','rebind') for v in ('raw','offset') for s in ('36','72')]
    score,policy,adjustment,steps=max(after,key=lambda r:r[0])
    ref=results['paired_reference']['match_pair']
    return dict(best=score,rule=policy,adjustment=adjustment,steps=int(steps),baseline=ref,
            close=bool(score>=ref-5),common_decreased=int((h[:,-1,0]<h[:,0,0]).sum()),
            two_descriptions=question_pairs,parts=h.mean(0).tolist(),file=sha(folder/'results.json'))


def main():
    out={}
    for model in MODELS:
        prior={k:diagnosis(model,k) for k in ('direct','rebind')}
        print('Old',model,prior)
        out[model]=dict(earlier=prior)
        if '--diagnose' in sys.argv:continue
        for which in ('generated','generic'):
            mode='window_'+which
            if which=='generic' and not (A/model/'trace'/mode/'complete.json').is_file():continue
            report(model,mode)
            r=verify(model,mode)
            print(model,mode,r['best'],r['baseline'],r['close'])
            out[model][which]=r
    if '--diagnose' not in sys.argv:
        passed=all(v['generated']['close'] for v in out.values())
        save(A/'window_checks.json',dict(models=out,expand=passed))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()
