"""Compare selective continuation to exact-count random and best possible task accuracy."""
from itertools import combinations
import os
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
NAMES=('half','full','selective','random','oracle')
POLICIES=('single','pair')
COMPARATORS=('half','full','random','oracle')


def best_pairs(h,f,edges,k):
    """Return maximum number of jointly correct pairs under an exact count."""
    n=len(h)
    if n==len(edges)*2:
        # The disjoint edges permit an exact enumeration by total cost.
        assert sorted(vertex for pair in edges for vertex in pair)==list(range(n))
        best=[0]
        for i,j in edges:
            choices=(h[i]*h[j],max(h[i]*f[j],f[i]*h[j]),f[i]*f[j])
            after=[-1]*(len(best)+2)
            for cost,score in enumerate(best):
                for add,x in enumerate(choices):
                    after[cost+add]=max(after[cost+add],score+x)
            best=after
        return best[k]
    assert n==4 and len(edges)==4
    def count(subset):
        a=[f[i] if i in subset else h[i] for i in range(n)]
        return sum(a[i]*a[j] for i,j in edges)
    return max(map(count,combinations(range(n),k)))


def one(h,f,chosen,edges):
    """One stratum of decisions, using only binary correctness and fetch flags."""
    n,k=len(h),sum(chosen)
    assert n==len(f)==len(chosen) and n>1 and set(h+f+chosen)<={0,1}
    assert len(set(edges))==len(edges) and all(i!=j for i,j in edges)
    degree=[0]*n
    for i,j in edges:
        degree[i]+=1
        degree[j]+=1
    assert len(set(degree))==1 and len(edges)>0
    g=[y if selected else x for x,y,selected in zip(h,f,chosen,strict=True)]
    def sc(a):
        return sum(a)/n,sum(a[i]*a[j] for i,j in edges)/len(edges)
    r=(n-k)*sum(h)+k*sum(f)
    u=sum((n-k)*(n-k-1)*h[i]*h[j]+k*(n-k)*(h[i]*f[j]+f[i]*h[j])+k*(k-1)*f[i]*f[j]
          for i,j in edges)
    best=sum(h)+sum(sorted((y-x for x,y in zip(h,f,strict=True)),reverse=True)[:k])
    outcomes=dict(half=sc(h),full=sc(f),selective=sc(g),
                  random=(r/(n*n),u/(n*(n-1)*len(edges))),
                  oracle=(best/n,best_pairs(h,f,edges,k)/len(edges)))
    out={}
    for idx,kind in enumerate(POLICIES):
        for m in NAMES:out[kind+'_'+m]=outcomes[m][idx]
        ceiling=outcomes['oracle'][idx]
        assert ceiling>=outcomes['random'][idx] and ceiling>=outcomes['selective'][idx]
        for m in COMPARATORS:out[kind+'_change_'+m]=outcomes['selective'][idx]-outcomes[m][idx]
    plus=sum(a<b for a,b in zip(h,f,strict=True))
    minus=sum(a>b for a,b in zip(h,f,strict=True))
    fixes=sum(a<b for a,b in zip(h,g,strict=True))
    harms=sum(a>b for a,b in zip(h,g,strict=True))
    assert fixes+harms==sum(a!=b for a,b in zip(h,g,strict=True))
    assert fixes-harms==sum(g)-sum(h)
    out.update(fetch=k/n,fixed=fixes/n,harmed=harms/n,
               random_fixed=k*plus/(n*n),random_harmed=k*minus/(n*n),
               all_fixed=plus/n,all_harmed=minus/n)
    return out


def graph(truth):
    if truth.ndim==1:
        assert truth.shape==(4,) and truth.sum()==2
        return [(int(i),int(j)) for i in np.flatnonzero(truth) for j in np.flatnonzero(~truth)]
    assert truth.shape==(4,4)
    # Edge endpoints differ by one source. Use both questions about the changed slot.
    pairs=[]
    for i,j in combinations(range(4),2):
        diff=np.flatnonzero(truth[i]!=truth[j])
        if len(diff)==2:
            pairs.extend((4*i+int(t),4*j+int(t)) for t in diff)
    assert len(pairs)==8
    return pairs


def observe(half,full,bits,threshold):
    """Rows are fit x request x layout x two logits, flattened in clip/question order."""
    from suffix_report import request
    from measures import pred
    y=np.asarray(bits,dtype=bool)
    edges=graph(y)
    assert half.shape==full.shape and half.shape[1:]==(y.size,2,2)
    assert np.isfinite(half).all() and np.isfinite(full).all()
    selected=request(half,threshold)
    h=pred(half)==y.reshape(1,-1,1)
    f=pred(full)==y.reshape(1,-1,1)
    assert h.shape==f.shape==selected.shape
    fits=[]
    for fit in range(len(half)):
        by=[]
        for layout in range(2):
            vectors=[a[fit,:,layout].astype(int).tolist() for a in (h,f,selected)]
            by.append(one(*vectors,edges))
        fits.append({k:(by[0][k]+by[1][k])*.5 for k in by[0]})
    return {k:np.asarray([r[k] for r in fits]) for k in fits[0]}


def summarize(records,interval,reference,human):
    info={k:interval(np.stack([v[k] for v in records])) for k in records[0]}
    # Independently recover original policies, including order of the bootstrap sample.
    def same(a,b):
        for k in ('mean','groups','crossed','per_seed'):
            assert np.allclose(a[k],b[k],atol=1e-9,rtol=0),(k,a[k],b[k])
    table=(reference if human else reference['task'])['summary']
    for tag,arm in [('half','half' if human else 'planes'),('full','adaptive'),('selective','selective')]:
        for kind,field in [('single','redirect'),('pair','redirect_pair')]:
            same(info[kind+'_'+tag],table[arm][field])
    same(info['fetch'],reference['transfer']['fetch'])
    for mode in ('mean','per_seed'):
        take=lambda name:np.asarray(info[name][mode])
        assert np.allclose(take('fixed')-take('harmed'),take('single_change_half'))
        assert np.allclose(take('fixed')-take('harmed')-take('random_fixed')+take('random_harmed'),
                           take('single_change_random'))
        costs=reference['transfer']
        assert np.allclose(take('fixed')+take('harmed')-take('random_fixed')-take('random_harmed'),
                           costs['over_random'][mode])
    return dict(n=len(records),advantage=all(info['pair_change_random'][mode][0]>0 for mode in ('groups','crossed')),
                estimates=info)


def controlled(m):
    import suffix_report as sr
    from design import read,sha
    root=ROOT/m
    ref=root/'suffix_results.json'
    source=read(ref)
    assert source['model']==m and source['plan']==sha(sr.PLAN)
    threshold=sr.verify(False)['models'][m]['threshold']
    docs=read(root/'prefix_results.json')
    assert sha(root/'prefix_results.json')==source['source']
    stages=['short_prefix','reserve_read']
    idx={p:read(root/p/'complete.json') for p in stages}
    for p in stages:assert sha(root/p/'complete.json')==docs['logs'][p.split('_')[-1]]
    data={'repeat':[],'novel':[]}
    for key,g in sr.groups():
        def raw(stage,arm):
            clips=sr.logits(root/stage,idx[stage],key)
            assert all(v['wave']==c['wave'] for v,c in zip(clips,g,strict=True))
            return np.concatenate([v['answers'][arm] for v in clips],axis=1)
        data[g[0]['tag']].append(observe(raw('short_prefix','planes'),raw('reserve_read','adaptive'),
                                         [c['bits'] for c in g],threshold))
    assert [len(v) for v in data.values()]==[128,64]
    output={key:summarize(items,sr.mainstudy.Draws(len(items),sr.DRAWS).estimate,
                            source['conditions'][key],False) for key,items in data.items()}
    return sha(ref),output


def human(m):
    import field_report as field
    from design import read,sha
    ref=ROOT/m/'field_results.json'
    source=read(ref)
    lock=field.tag()
    assert source['model']==m and source['plan']==lock
    clips,swap=field.rows()
    keys=sorted(clips)
    features=field.access(m,'read',lock,clips)
    assert sha(field.location(m,'read')/'complete.json')==source['inputs']['read']
    config=read(field.PLAN)
    threshold=config['threshold'][m]
    results=[]
    for key in keys:
        def raw(arm):return np.asarray(features[key]['codes'][arm]['answers']['own'])
        results.append(observe(raw('half'),raw('adaptive'),clips[key]['bits'],threshold))
    assert len(results)==80 and source['clusters']==40
    labels=[min(key,swap[key]) for key in keys]
    draw=field.Clusters(labels,config['bootstrap'])
    return sha(ref),summarize(results,draw.ci,source,True)


def report(m,part):
    from design import sha,save
    docs={}
    if part!='human':
        docs['controlled'],data=controlled(m)
    else:data={}
    if part!='controlled':
        docs['human'],data['human']=human(m)
    for key,info in data.items():
        vals=info['estimates']
        q=vals['pair_change_random']
        fmt=lambda iterable:[round(y,3) for y in iterable]
        print(m,key,'pairs',fmt(vals['pair_'+arm]['mean'] for arm in NAMES),
              'vs random',round(q['mean'],3),fmt(q['groups']),fmt(q['crossed']),
              'fix harm',fmt(vals[t]['mean'] for t in ('fixed','harmed')),'passes',info['advantage'],flush=True)
    if part=='all':
        save(ROOT/m/'correctness.json',dict(model=m,protocol=sha(ROOT/'CORRECTNESS.md'),
             sources=docs,results=data,all_passed=all(v['advantage'] for v in data.values())))


if __name__=='__main__':
    import argparse
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--part',choices=('controlled','human','all'),default='all')
    opts=p.parse_args()
    from worker import A
    from design import MODELS
    assert ROOT==A.resolve()
    for m in MODELS:report(m,opts.part)
