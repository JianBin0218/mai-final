"""Sensitivity of observed rates to the relative frequency of the stored questions."""
from fractions import Fraction as F
from collections import Counter
import json
import os
import gzip
from pathlib import Path
import numpy as np
from followup_design import A, PARTS, STAGES, groups, location, stamp, job
from design import read, sha, save, MODELS

CODES=('adaptive','uniform','opus')
UNIT=48  # two pairs x six fits x two option orders x two initial questions
TESTS=('retention','gain','single')
HERE=Path(__file__).resolve()


def boundary(counts,slacks,strict):
    """Infimal total variation distance to a mixture violating the point constraint."""
    keys=sorted(counts,key=lambda k:(slacks[k],k))
    assert keys and set(counts)==set(slacks)
    total=sum(counts.values())
    p={k:F(counts[k],total) for k in keys}
    assert min(p.values())>0
    worst=keys[0]
    def passes(x):return x>0 if strict else x>=0
    def score(q):return sum(q[k]*slacks[k] for k in keys)
    g=score(p)
    if passes(slacks[worst]):return None
    # A non-strict constraint can start exactly on its boundary.
    if g<=0:return F(0)
    q=p.copy()
    moved=F(0)
    for k in keys[::-1]:
        gap=slacks[k]-slacks[worst]
        assert gap>0 and k!=worst
        t=min(q[k],g/gap)
        q[k]-=t
        q[worst]+=t
        moved+=t
        g-=t*gap
        if g==0:break
    assert sum(q.values())==1 and score(q)==0 and min(q.values())>=0
    assert 0<moved<=1 and moved*2==sum(abs(q[k]-p[k]) for k in keys)
    return moved


def sensitivity(counts,method):
    weights={name:d['n'] for name,d in counts.items()}
    def rates(n):
        v=counts[n]
        new=v[method]
        return dict(retention=new-v['old'], gain=new-v['prior'],
                    single=v[method+'_single'], vs_frame=new-v['frame'])
    values={k:rates(k) for k in weights}
    limits={'retention':-5,'gain':0,'single':50,'vs_frame':0}
    out={}
    for z,limit in limits.items():
        scores={k:F(100*v[z],UNIT*weights[k]) for k,v in values.items()}
        worst=min(scores,key=lambda k:(scores[k],k))
        slacks={k:s-limit for k,s in scores.items()}
        strict=z!='retention'
        if z=='vs_frame':
            # Report heterogeneity only. This contrast is not a backbone task gate.
            radius=None
        else:radius=boundary(weights,slacks,strict)
        out[z]=dict(macro=float(sum(scores.values())/len(scores)),
                    original=float(F(100*sum(v[z] for v in values.values()),UNIT*sum(weights.values()))),
                    worst=worst,minimum=float(scores[worst]),best=float(max(scores.values())),
                    qualifying=sum((s>0 if strict else s>=0) for s in slacks.values()),
                    radius=None if radius is None else str(radius))
    edges={k:F(out[k]['radius']) for k in TESTS if out[k]['radius'] is not None}
    fixed=min(edges,key=edges.get) if edges else None
    return dict(tests=out,binding=fixed,infimum=str(edges[fixed]) if fixed else None)


def recount(clips,records):
    """Integers per target, replicating the deterministic reader only for pairing."""
    y=np.asarray([c['bits'] for c in clips],bool)
    text=clips[0]['stems']
    assert len(set(text))==4 and all(c['stems']==text for c in clips)
    def answers(k):
        z=np.asarray([r[k] for r in records])
        assert np.isfinite(z).all()
        return np.argmax(z,axis=-1)==np.arange(2)
    a=answers('matched')
    assert a.shape==(4,6,4,4,2)
    arms={k:np.broadcast_to(answers(k),(4,6,4,2)) for k in (*CODES,'frame')}
    for j,t in enumerate(text):
        pairs=[(i,h) for i in range(4) if y[i,j] for h in range(4)
               if not y[h,j] and (y[i]!=y[h]).sum()==2]
        assert len(pairs)==2 and len(set(sum(pairs,())))==4
        old=prior=0
        for i,h in pairs:
            w=np.flatnonzero(y[i]==y[h])
            same=a[i,:,:,j]&~a[h,:,:,j]
            old+=2*int(same[:,j].sum())
            prior+=int(same[:,w].sum())
        row=Counter(n=1,old=old,prior=prior)
        for k,b in arms.items():
            correct=(b[:,:,j]==y[:,None,j,None])
            row[k]=2*sum(int((correct[i]&correct[h]).sum()) for i,h in pairs)
            row[k+'_single']=int(correct.sum())
            assert row[k]<=row[k+'_single']<=UNIT
        yield t,row


def summarize(rows,ref):
    sums={}
    for items in rows:
        for key,val in items.items():sums.setdefault(key,Counter()).update(val)
    assert sums.keys()==ref['named'].keys()
    assert sum(v['n'] for v in sums.values())==4*len(rows)
    for t,r in sums.items():
        rec=ref['named'][t]
        assert r['n']==rec['groups']
        for key in ('old','prior','frame',*CODES):
            name='matched' if key in ('old','prior') else key
            metric='match_pair' if key=='old' else 'redirect_pair'
            assert abs(100*r[key]/(r['n']*UNIT)-rec['rates'][name][metric])<1e-9
    methods={k:sensitivity(sums,k) for k in CODES}
    for k,doc in methods.items():
        spec=doc['tests']
        for field,contrast in [('retention','match_pair'),('gain','redirect_pair')]:
            ordinary=ref['contrasts'][k+'-matched'][contrast]['mean']
            macro=ref['macro'][k][contrast]-ref['macro']['matched'][contrast]
            assert abs(spec[field]['original']-ordinary)<1e-9
            assert abs(spec[field]['macro']-macro)<1e-9
        assert abs(spec['single']['original']-ref['summary'][k]['redirect']['mean'])<1e-9
    return dict(groups=len(rows),counts=sums,methods=methods)


def analyze(m):
    tag=stamp()
    path=A/m/'followup_results.json'
    ref=read(path)
    assert ref['plan']==tag
    meta={}
    for stage in STAGES:
        q=location(m,stage)/'complete.json'
        assert sha(q)==ref['pins'][stage]
        meta[stage]=read(q)
        assert meta[stage]['job']==job(m,stage,tag)
    rows={k:[] for k in PARTS}
    for key,clips in groups():
        data=[{} for _ in clips]
        for stage in STAGES:
            p=location(m,stage)/(key+'.json.gz')
            assert sha(p)==meta[stage]['files'][p.name]
            f=json.loads(gzip.decompress(p.read_bytes()))
            assert f['key']==key and f['job']==meta[stage]['job']
            for d,c,entry in zip(data,clips,f['clips'],strict=True):
                assert c['wave']==entry['wave'] and not d.keys()&entry['answers'].keys()
                d.update(entry['answers'])
        rows[clips[0]['tag']].append(dict(recount(clips,data)))
    result={}
    for cohort,n in PARTS.items():
        assert len(rows[cohort])==n
        block=result[cohort]=summarize(rows[cohort],ref['conditions'][cohort])
        a=block['methods']['adaptive']
        print(m,cohort,len(block['counts']),[round(a['tests'][k]['minimum'],2)
              for k in TESTS],a['binding'],a['infimum'])
    return dict(report=sha(path),cohorts=result)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    save(A/'name_shift.json',dict(program=sha(HERE),unit=UNIT,
        models={m:analyze(m) for m in MODELS}))
