"""Sharp bounds on paired answers under initial-question dependence.

Independent counts directly from the 2 x 2 x 2 cubes of decisions. This module
does not use labels to choose a memory, read rule, threshold, or evaluation subset.
"""
from pathlib import Path
import argparse
import sys
import os
import numpy as np
from worker import A,D
from design import MODELS,SEEDS,sha,read,save,locked
from potential import old
from measures import behavioral
import importlib.util

def replay():
    spec=importlib.util.spec_from_file_location('registered',A/'analyze.py')
    r=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    return r


def bound(p,w):
    """p has trailing axes [two files, two initial stems, two targets].

    The two files agree on both initial labels w and swap their two target
    labels. The first target is true on the first file, with no loss of generality.
    """
    assert p.dtype==np.bool_ and p.shape[-3:]==(2,2,2)
    assert len(w)==2 and set(w)=={False,True}
    w=np.array(w,dtype=bool)
    yes=np.eye(2,dtype=bool)[:,None,:]
    f=(p==w[:,None]).all(axis=(-1,-2))
    r=(p!=w[:,None]).all(axis=(-1,-2))
    d=f.astype(int)-r.astype(int)
    opposite=(d[...,0]*d[...,1])<0
    h=(f|r).mean(-1)
    cap=1-h+.5*opposite
    ok=p==yes
    new=ok.all(-3).mean((-2,-1))
    wrong=(~ok).all(-3).mean((-2,-1))
    follow=(p==w[:,None]).all(-3).mean((-2,-1))
    reverse=(p!=w[:,None]).all(-3).mean((-2,-1))
    both=ok.all(-1).mean((-2,-1))
    same=(p[...,0]==p[...,1])
    row_change=same.all(-2)&(p[...,0,:,0]!=p[...,1,:,0])
    row_cap=1-same.mean((-2,-1))+.5*row_change.mean(-1)
    assert np.allclose(new+wrong+follow+reverse,1.)
    assert np.allclose(new+.5*(follow+reverse),ok.mean((-3,-2,-1)))
    assert np.all(new<=row_cap) and np.all(row_cap<=cap)
    assert np.all(cap<=1-np.maximum(f.mean(-1),r.mean(-1)))
    assert np.all(both<=1-h)
    return dict(F=f.mean(-1),R=r.mean(-1),S=d.mean(-1),H=h,opposite=opposite.astype(float),
                ceiling=cap,row_ceiling=row_cap,redirect_pair=new,reversed_pair=wrong,
                both_follow=follow,both_reverse=reverse,both_correct=both,
                redirect=ok.mean((-3,-2,-1)))


def exhaustive():
    cases=np.arange(256,dtype=int)
    grid=(((cases[:,None]>>np.arange(8))&1)>0).reshape(256,2,2,2)
    example={}
    for w in ([True,False],[False,True]):
        scores=bound(grid,w)
        tab={}
        for f in (0,.5,1.):
            for r in (0,.5,1.):
                mask=(scores['F']==f)&(scores['R']==r)
                if not mask.any():continue
                best=scores['redirect_pair'][mask].max()
                assert best==1-max(f,r)
                assert scores['both_correct'][mask].max()==1-f-r
                assert best==scores['ceiling'][mask][0]
                tab[f'{f:.1f},{r:.1f}']=dict(count=int(mask.sum()),scores=sorted(set(scores['redirect_pair'][mask])),
                                            upper=float(best),within=float(1-f-r))
        assert sum(v['count'] for v in tab.values())==256
        if example:assert example==tab
        example=tab
        for s in np.arange(-1.,1.5,.5):
            assert scores['redirect_pair'][scores['S']==s].max()==1-abs(s)
        assert set(scores['redirect_pair'][scores['S']==0.])>={0.,1.}
    return dict(binary_cubes=256,initial_orientations=2,total=512,table=example)


def labels(v):
    # A wins ties. Layout 0 is A=yes and layout 1 is B=yes.
    return np.stack((v[...,0,0]>=v[...,0,1],v[...,1,1]>v[...,1,0]),-1)


def pieces():
    # Files are 02, 03, 12, 13. Each pair of files holds the initial source fixed.
    for slot,twins in enumerate((((0,1),(2,3)),((0,2),(1,3)))):
        for index,files in enumerate(twins):
            initial=(2*slot,2*slot+1)
            target=(2-2*slot,3-2*slot)
            yield files,initial,target,[index==0,index==1]


def count(v):
    assert v.shape[1:]==(4,4,4,2,2)
    p=labels(v)
    rows=[]
    diag=[]
    for files,w,target,y in pieces():
        block=p[:,files][:,:,w][:,:,:,target]
        # Move layout to position 1 so each block has shape [seed, layout, file, writer, target].
        rows.append(bound(block.transpose(0,4,1,2,3),y))
        t=np.stack([p[:,files,j,j] for j in target],2)
        diag.append(t==np.eye(2,dtype=bool)[None,:,:,None])
    out={k:np.stack([r[k] for r in rows]).mean(axis=(0,2)) for k in rows[0]}
    out['match']=np.stack(diag).mean(axis=(0,2,3,4))
    out['match_pair']=np.stack(diag).all(axis=2).mean(axis=(0,2,3))
    standard=behavioral(v)
    for k in ('F','R','S','match','match_pair','redirect','redirect_pair','both_correct'):
        assert np.array_equal(out[k],standard[k]),(k,out[k],standard[k])
    out['earliest_gap']=out['match_pair']-out['ceiling']
    return out


def disagreements(a,b):
    """Label-free upper bound on loss of original paired accuracy.

    A pair can only be lost when the original predicted two different answers
    and at least one decision changed. No positive/negative order is used.
    """
    a,b=labels(a),labels(b)
    risk=[]
    changed=[]
    for files,_,target,_ in pieces():
        for j in target:
            u=a[:,files,j,j]
            v=b[:,files,j,j]
            nonconstant=u[:,0]!=u[:,1]
            flip=(u!=v).any(1)
            risk.append(flip&nonconstant)
            changed.append(flip)
    return [np.stack(x).mean((0,2)) for x in (risk,changed)]


def application(base,late):
    before=count(base)
    after=count(late)
    assert np.array_equal(after['match_pair'],after['redirect_pair'])
    risk,changed=disagreements(base,late)
    loss=before['match_pair']-after['match_pair']
    gain=after['redirect_pair']-before['redirect_pair']
    lb=after['match_pair']-before['ceiling']
    label_free=before['match_pair']-risk-before['ceiling']
    assert np.all(loss<=risk) and np.all(risk<=changed)
    assert np.all(label_free<=lb) and np.all(lb<=gain)
    row_new=after['match_pair']-before['row_ceiling']
    row_weak=before['match_pair']-risk-before['row_ceiling']
    assert np.all(row_new<=gain) and np.all(row_weak<=row_new)
    return dict(loss=loss,gain=gain,lower=lb,loss_cap=risk,any_change=changed,
                lower_row=row_new,lower_row_without_new_labels=row_weak,
                lower_without_new_labels=label_free,match_pair=after['match_pair'])


def aggregate(rows,draws):
    d={k:draws.estimate(np.stack([r[k] for r in rows])) for k in rows[0]}
    if 'S' in d:
        s=d['S']['mean']
        d['signed_bound']=100-abs(s)
        d['fr_bound']=100-max(d['F']['mean'],d['R']['mean'])
        assert d['redirect_pair']['mean']<=d['row_ceiling']['mean']+1e-9
        assert d['ceiling']['mean']<=d['fr_bound']+1e-9<=d['signed_bound']+2e-9
    return d


def historical(model,draws):
    rows=[old(model,j) for j in range(64)]
    out={m:aggregate([count(r[m]) for r in rows],draws) for m in ('matched','blind','balanced')}
    for m in ('agree','oppose'):
        # The historical compressed files carry a hash in complete.json, verified by old().
        import gzip,json
        values=[]
        for j in range(64):
            f=D/model/'test'/f'FSD-{j:02}.json.gz'
            test=json.loads(gzip.decompress(f.read_bytes()))['clips'][::2]
            v=np.stack([[s['core'] for s in c['policy'][m]] for c in test]).swapaxes(0,1)
            values.append(count(v))
        out[m]=aggregate(values,draws)
    return out


def new_cases(model,r,config,tag):
    from metrics import arms
    arm=config['choices'][model]['method']
    by={}
    for key,clips,enc,dec in r.trials(model,config,tag):
        if clips[0]['tag']=='home':continue
        for start,tag_t in enumerate(('seq','overlap')):
            name=clips[0]['tag']+'_'+tag_t
            z=arms(enc[start::2],dec[start::2])
            obs={k:count(v) for k,v in z.items()}
            obs['switch']=application(z['q4_early'],z['rebind'])
            obs['rebind_loss']=application(z['matched'],z['rebind'])
            obs['policy_loss']=application(z['matched'],z[arm])
            by.setdefault(name,[]).append(obs)
    out={}
    for k,rows in by.items():
        d=r.Draws(len(rows),config['bootstrap'])
        out[k]={a:aggregate([row[a] for row in rows],d) for a in rows[0]}
    return out


def show(model,data):
    for arm,s in data.items():
        if 'S' not in s:continue
        print(model,arm,'signed, FR, local, row, actual',
            *(round(x,2) for x in (s['signed_bound'],s['fr_bound'],s['ceiling']['mean'],
                                  s['row_ceiling']['mean'],s['redirect_pair']['mean'])))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    print('Exhaustive test',exhaustive())
    r=replay()
    stamp=locked()
    conf=read(A/'lock.json')
    if '--old' in sys.argv:
        d=r.Draws(64,conf['bootstrap'])
        prior={m:historical(m,d) for m in MODELS}
        for m,v in prior.items():show(m,v)
        save(A/'bounds_old.json',dict(enumeration=exhaustive(),prior=prior))
    if '--fresh' in sys.argv:
        for m in MODELS:
            fresh=new_cases(m,r,conf,stamp)
            show(m,fresh['familiar_seq'])
            save(A/m/'bounds.json',dict(lock=stamp,conditions=fresh))
