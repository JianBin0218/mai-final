"""Local full-state verification. No GPU or backbone. Uses the saved float32 writes."""
import gzip
import json
import os
from pathlib import Path

import numpy as np
import torch

from pairing import ARMS,D,C,ORIGINAL,SEEDS,MODELS,archive_paths,sha,save,read,digest
from read_plan import score_lock

def maximum(a):
    return float(np.abs(a).max())

def array_hash(a):
    assert a.dtype==np.float32
    return digest(a.tobytes(order='C'))

def get(model,seed):
    ck,axis,decoder=archive_paths(model,seed)
    raw=torch.load(axis,map_location='cpu',weights_only=True)
    d,u,t=[raw[k].numpy() for k in ('axis','sham','threshold')]
    assert max(abs(d@u),abs(d@d-1.),abs(u@u-1.))<1e-5
    with np.load(decoder,allow_pickle=False) as f:
        assert str(f['checkpoint'])==sha(ck) and int(f['seed'])==seed
        bank={label:(w,b) for label,w,b in zip(f['labels'],f['ridge'],f['ridge_bias'])}
    return d,u,t,bank

def unit(z):
    return z/np.linalg.norm(z)

def verify(model):
    old=[get(model,s) for s in ORIGINAL]
    d=unit(np.mean([x[0] for x in old],axis=0,dtype=np.float64))
    u=np.mean([x[1] for x in old],axis=0,dtype=np.float64)
    u=unit(u-(u@d)*d)
    summary=read(D/model/'test/complete.json')
    assert summary['design']==score_lock()
    num=linear=changes=near=diff=raw_states=0
    errors={'common':0.,'old':0.,'ridge':0.,'ridge_update':0.}
    axis_mismatches=0
    for tag,items in read(D/'mixtures.json').items():
        for g,group in enumerate(items):
            key=f'{tag}-{g:02d}'
            fc=C/'states'/model/(key+'.npz')
            f=D/model/'test'/(key+'.json.gz')
            assert sha(fc)==summary['states'][fc.name] and sha(f)==summary['files'][f.name]
            trial=json.loads(gzip.decompress(f.read_bytes()))
            assert trial['cache_sha256']==summary['states'][fc.name]
            with np.load(fc,allow_pickle=False) as fi:
                assert set(fi.files)==set(ARMS)|{'ref'}
                arrays={k:fi[k] for k in fi.files}
            for j,c in enumerate(group['clips']):
                observed=trial['clips'][j]
                assert observed['path']==c['path'] and sha(Path(c['path']))==c['wave']
                num+=1
                for arm in ARMS:
                    mat=arrays[arm][j]
                    assert mat.shape==(len(SEEDS),1 if arm=='blind' else 4,len(d))
                    raw_states+=mat.shape[0]*mat.shape[1]
                    for z,p in zip(mat,observed['policy'][arm]):
                        if arm=='blind':
                            z=np.repeat(z,4,axis=0)
                        assert [array_hash(r) for r in z]==p['hashes']
                        errors['common']=max(errors['common'],maximum(z@d-p['coordinate']))
                        delta=z[[1,0,3,2]]-z
                        errors['common']=max(errors['common'],maximum(delta@d-p['shift']))
                        product=delta@u
                        check=(np.signbit(product)!=np.signbit(p['control']))&(np.abs(p['control'])>0)
                        near+=int(check.sum())
                        assert (abs(product[check])<1e-4).all()
                for allz,p,(a,b,t,bank) in zip(arrays['ref'][j],observed['ref'],old):
                    assert allz.shape==(3,4,len(d))
                    raw_states+=12
                    coord=np.asarray(p['coord'],np.float32)
                    fresh=allz@a.astype(float)-t
                    errors['old']=max(errors['old'],maximum(fresh-coord))
                    axis_mismatches+=int(((fresh>0)!=(coord>0)).sum())
                    z=allz[0]
                    delta=z[[1,0,3,2]]-z
                    step=np.asarray(p['shift'],np.float32)
                    ctrl=np.asarray(p['control'],np.float32)
                    errors['old']=max(errors['old'],maximum(delta@a.astype(float)-step))
                    prod=delta@b.astype(float)
                    check=(np.signbit(prod)!=np.signbit(ctrl))&(np.abs(ctrl)>0)
                    assert (abs(prod[check])<1e-4).all()
                    near+=int(check.sum())
                    states=[z,z+step[:,None]*a,z+ctrl[:,None]*b,z-coord[0,:,None]*a]
                    hashes=[[array_hash(v) for v in mat] for mat in states]
                    assert hashes==p['hashes']
                    y=np.asarray(p['ridge'])
                    for j0 in range(4):
                        for col,j1 in enumerate((2,3) if j0<2 else (0,1)):
                            w,offset=bank[c['stems'][j1]]
                            w=w.astype(float)
                            vals=np.stack([mat[j0] for mat in states]).astype(float)@w+offset
                            values=y[j0,:,col]
                            slopes=np.array([step[j0]*(w@a),ctrl[j0]*(w@b),-coord[0,j0]*(w@a)])
                            estimate=values[0]+slopes
                            errors['ridge']=max(errors['ridge'],maximum(vals-values))
                            errors['ridge_update']=max(errors['ridge_update'],maximum(estimate-values[1:]))
                            diff+=int(np.sum((vals>0)!=(values>0)))
                            changes+=int(np.sum((estimate>0)!=(values[1:]>0)))
                            linear+=4
    assert num==640 and linear==640*3*4*2*4 and raw_states==num*(6*17+3*12)
    assert errors['common']<5e-4 and errors['old']<5e-4 and max(errors['ridge'],errors['ridge_update'])<1e-4
    result=dict(model=model,clips=num,writes=raw_states,linear=linear,linear_sign_mismatch=diff,
                predicted_updates=linear*3//4,update_sign_mismatch=changes,
                axis_sign_mismatch=axis_mismatches,near_tie_control=near,errors=errors)
    save(D/model/'state_audit.json',result)
    print(result,flush=True)

if __name__=='__main__':
    assert __debug__ and len(os.sched_getaffinity(0))<=4
    torch.set_num_threads(1)
    for model in MODELS:
        verify(model)
