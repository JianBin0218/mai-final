"""Audit the four-position checks. All inputs are from old development groups."""
import gzip,json,os,sys
import numpy as np
from worker import A
from design import read,sha,save,MODELS
from calibration import adjust,margins
from position_report import batch
from slot_report import eval_mode


def centering(m):
    job,rows,_=batch(m,'dev')
    k='optimal_time_4'
    v=rows[k]
    assert len(v)==32
    score=margins(v)
    offsets=np.stack([np.median(score[np.arange(len(v))!=i].reshape(-1,2),axis=0) for i in range(len(v))])
    loo=np.stack([adjust(r,t) for r,t in zip(v,offsets,strict=True)])
    raw=eval_mode(v)
    assert abs(raw['match_pair']-read(A/'position_lock.json')[m]['table'][k]['paired'])<=.00051
    return dict(name=k,policy=job['policy'],raw=raw,offsets=offsets.tolist(),centered=eval_mode(loo),groups=len(v))


def trace(m,mode):
    folder=A/m/'trace'/mode
    ref=read(folder/'results.json')
    source=folder/'complete.json'
    assert ref['pilot']==sha(source)
    meta=read(source)
    job=meta['job']
    assert job['n']==12 and job['seed']==17
    assert job['settings']['start']==mode and job['settings']['steps']==40
    for p,h in job['programs'].items():assert sha(A/p)==h,p
    keep=job['settings']['keep']
    assert keep==[0,8,20,40] and len(meta['files'])==12
    clips=[]
    for i in range(12):
        p=folder/f'{i:02d}.json.gz'
        assert sha(p)==meta['files'][p.name]
        raw=json.loads(gzip.decompress(p.read_bytes()))
        assert raw['job']==job and len(raw['clips'])==4 and raw['group']==i
        clips.extend(raw['clips'])
    assert len(clips)==48 and all(z['seconds']>0 for z in clips)
    assert np.isclose(np.median([r['seconds'] for r in clips]),ref['timing'])
    errors=np.stack([v['curve'] for v in clips])
    assert errors.shape==(48,41) and np.isfinite(errors).all() and np.allclose(errors.mean(0),ref['loss'])
    summary=dict(source=sha(source),loss_decreased=int(np.sum(errors[:,-1]<errors[:,0])))
    if mode=='caption':
        parts=np.stack([v['parts'] for v in clips])
        assert parts.shape==(48,41,2)
        assert np.allclose(parts[:,:,0]+2*parts[:,:,1],errors,rtol=1.e-6,atol=1.e-6)
        for z in clips:
            assert sorted(map(int,z['ids']))==keep and all(len(d)==64 for d in z['ids'].values())
            assert len(z['probes'])==3 and all(1<=len(p['ids'])<=8 for p in z['probes'])
        summary.update(probes=3*len(clips),terminals=sum(
            p['ended'] for v in clips for p in v['probes']),loss_parts=parts.mean(0).tolist())
    return summary


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    out={}
    for m in MODELS:
        z=centering(m)
        print(m,'four raw and adjusted',z['raw']['match_pair'],z['centered']['match_pair'])
        out[m]=dict(four=z)
        if '--center' not in sys.argv:
            for arm in ('pool','caption'):
                out[m][arm]=trace(m,arm)
                print(m,arm,out[m][arm]['loss_decreased'],'of 48 decreased')
    if '--center' not in sys.argv:save(A/'screen_checks.json',out)
