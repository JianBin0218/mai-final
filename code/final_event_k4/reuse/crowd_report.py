"""Recount actual human-written questions with uploader-level inference."""
import sys,os,gzip,json,collections
import numpy as np
from pathlib import Path
from worker import A
from design import read,sha,save,SEEDS,MODELS
from crowd_design import stamp,packet
from measures import pred,avg

FIELDS=('match','redirect','match_pair','redirect_pair')
IDX=np.arange(4)


def invariant(v):
    assert v.ndim==4 and v.shape[1:]==(4,2,2)
    return np.broadcast_to(v[:,None],(len(v),4,4,2,2))


def arms(enc,dec):
    full=np.array(enc['matched'])
    cross=np.array(dec['cross'])
    assert full.shape==cross.shape==(6,4,4,2,2)
    out=dict(matched=full,q4_early=cross,rebind=invariant(cross[:,IDX,IDX]),
             rewrite=invariant(full[:,IDX,IDX]),direct=invariant(np.array(dec['direct'])[None]))
    for k in ('text','full'):out[k]=invariant(np.array(enc[k])[None])
    if 'swap_rebind' in dec:
        out['swap_rebind']=invariant(np.array(dec['swap_rebind']))
        out['swap_direct']=invariant(np.array(dec['swap_direct'])[None])
    return out


def scoring(v,bits):
    # [seed, initial question, current question, layout, logit]
    assert v.shape[1:]==(4,4,2,2) and np.isfinite(v).all()
    truth=np.array(bits,dtype=bool)
    p=pred(v)
    ok=p==truth[None,None,:,None]
    own=ok[:,IDX,IDX]
    i,j=np.where(~np.eye(4,dtype=bool))
    result=dict(match=avg(own),redirect=avg(ok[:,i,j]))
    if sum(bits)!=2:return result
    triples=[(w,y,n) for w in IDX for y in IDX for n in IDX
             if y!=w and n!=w and truth[y] and not truth[n]]
    w,y,n=np.array(triples).T
    assert len(w)==8 and np.array_equal(np.bincount(w),[2]*4)
    # For a given w, score one other positive and one other negative. The same
    # target with initial truth either way has equal marginal weight.
    for t in IDX:
        prior=truth[w[(y==t)|(n==t)]]
        assert len(prior)==4 and prior.sum()==2
    result.update(match_pair=avg(own[:,y]&own[:,n]),
                  redirect_pair=avg(ok[:,w,y]&ok[:,w,n]),
                  redirect=avg(np.stack((ok[:,w,y],ok[:,w,n]),-1)))
    return result


def stats(a,b,clip):
    outcomes={k:scoring(v,clip['bits']) for k,v in arms(a,b).items()}
    for k,q in outcomes.items():
        if k in ('matched','q4_early'):continue
        assert np.allclose(q['redirect'],q['match'])
        if 'match_pair' in q:assert np.allclose(q['match_pair'],q['redirect_pair'])
    for old,new in (('matched','rewrite'),('q4_early','rebind')):
        for field in ('match','match_pair'):
            if field in outcomes[old]:assert np.array_equal(outcomes[old][field],outcomes[new][field])
    return outcomes


def observations(model,tag,meta,check):
    folders={s:A/model/('crowd_'+s) for s in ('encode','decode')}
    full={s:read(f/'complete.json') for s,f in folders.items()}
    assert full['encode']['archive']==full['decode']['archive']
    for s,v in full.items():
        assert v['stamp']==tag and v['model']==model and v['stage']==s
        assert len(v['files'])==len(v['archive'])==len(meta['recordings'])
    out={}
    counts=[]
    for c in meta['recordings']:
        key=c['key']
        data={}
        for s,root in folders.items():
            f=root/(key+'.json.gz')
            entry=full[s]
            assert sha(f)==entry['files'][f.name]
            r=json.loads(gzip.decompress(f.read_bytes()))
            assert (r['key'],r['stage'],r['model'],r['stamp'])==(key,s,model,tag)
            assert r['packet']==entry['archive'][key]
            data[s]=r
        enc,dec=data['encode'],data['decode']
        assert enc['frames']==dec['frames'] and enc['wave']==c['wave']
        assert dec['other']==meta['swaps'].get(key)
        counts.append(enc['frames'])
        if check:
            path=packet(model,key)
            assert sha(path)==enc['packet']
            buf=path.read_bytes()
            assert len(buf)==8*read(A/model/'frame_pca.json')['width']
            assert int.from_bytes(buf[-2:],'little')==enc['frames']
        out[key]=stats(enc['scores'],dec['scores'],c)
        assert ('swap_rebind' in out[key])==(key in meta['swaps'])
    return out,[min(counts),max(counts)]


class Clusters:
    """Resample complete clusters, maintaining one vote per recording within the draw."""
    def __init__(self,labels,config):
        self.labels=labels
        self.K=len(labels)
        unique,self.ids=np.unique(labels,return_inverse=True)
        g=len(unique)
        n=config['n']
        rng=np.random.default_rng(config['groups'])
        counts=rng.multinomial(g,np.ones(g)/g,n).astype(float)
        mult=counts@np.bincount(self.ids).astype(float)
        self.weights=counts/mult[:,None]
        r=np.random.default_rng(config['seeds'])
        s=len(SEEDS)
        self.rpt=r.multinomial(s,np.ones(s)/s,n).astype(float)/s

    def ci(self,a):
        assert a.ndim==2 and len(a)==self.K and np.isfinite(a).all()
        v=a*100.
        s=v.shape[1]
        assert s in (1,len(SEEDS))
        by=np.zeros((self.weights.shape[1],s))
        np.add.at(by,self.ids,v)
        r=self.weights@by
        confidence=lambda q:np.quantile(q,[.025,.975]).tolist()
        ci=confidence(r.mean(1))
        return dict(mean=float(v.mean()),groups=ci,per_seed=v.mean(axis=0).tolist(),
             crossed=confidence((r*self.rpt).sum(1)) if s>1 else ci)


def subset(rows,out,policy,config,swap=None,paired=True):
    labels=[min(r['key'],swap[r['key']]) if swap else r['author'] for r in rows]
    d=Clusters(labels,config)
    if swap:assert set(collections.Counter(labels).values())=={2}
    options=['matched','rewrite','q4_early','rebind','direct','text','full']
    if swap:options+=['swap_rebind','swap_direct']
    fields=FIELDS if paired else FIELDS[:2]
    data={a:{k:np.stack([out[r['key']][a][k] for r in rows]) for k in fields} for a in options}
    summary={a:{k:d.ci(v) for k,v in x.items()} for a,x in data.items()}
    deltas={}
    for name in ('direct','rebind'):
        for alternative in ['matched','text','full','rewrite','q4_early']+(['swap_'+name] if swap else []):
            deltas[name+'-'+alternative]={k:d.ci(data[name][k]-data[alternative][k]) for k in fields}
    result=dict(n=len(rows),clusters=len(set(labels)),previous=sum(r['earlier'] for r in rows),
                yes=float(np.mean([r['bits'] for r in rows]))*100.,summary=summary,contrasts=deltas)
    if swap:
        tests={}
        for name in ('direct','rebind'):
            checks={}
            for ci in ('groups','crossed'):
                def lower(relative,field='redirect_pair'):
                    return deltas[name+'-'+relative][field][ci][0]
                low=dict(new=lower('matched'),old=lower('matched','match_pair'),
                    single=summary[name]['redirect'][ci][0],text=lower('text'),exchanged=lower('swap_'+name))
                checks[ci]=dict(lower=low,passed=(low['new']>0 and low['old']>=-5 and low['single']>50
                                                   and low['text']>0 and low['exchanged']>0))
            tests[name]=checks
        result['tests']=tests
        result['policy']=policy
    return result


def evaluate(model,config,tag,meta,check):
    policy=config['choices'][model]['method']
    out,counts=observations(model,tag,meta,check)
    allrows=meta['recordings']
    complete=[r for r in allrows if r['balanced']]
    unique=[r for r in allrows if r['key'] in meta['swaps']]
    cases=dict(primary=unique,balanced=complete,
               remaining=[r for r in complete if not r['earlier']],
               unanimous=[r for r in complete if r['unanimous']],
               unique_remaining=[r for r in unique if not r['earlier']],all=allrows)
    assert [len(x) for x in cases.values()]==[198,248,83,48,67,473]
    reports={}
    for name,rows in cases.items():
        reports[name]=subset(rows,out,policy,config['bootstrap'],meta['swaps'] if name=='primary' else None,name!='all')
        main=reports[name]
        k='redirect_pair' if name!='all' else 'redirect'
        print(model,name,policy,main['n'],k,{a:round(x[k]['mean'],1) for a,x in main['summary'].items()},flush=True)
    summary=reports['primary']['tests'][policy]
    print('Test',model,summary,flush=True)
    save(A/model/'crowd_results.json',dict(model=model,policy=policy,stamp=tag,frames=counts,subsets=reports,
           units='percent / percentage points'))
    return summary


if __name__=='__main__':
    assert os.sched_getaffinity(0)<=set(range(4)) and __debug__
    sig=stamp()
    config=read(A/'lock.json')
    meta=read(A/'crowd.json')
    answers={m:evaluate(m,config,sig,meta,'--packets' in sys.argv) for m in MODELS}
    assert sig==stamp()
    save(A/'crowd_decision.json',dict(stamp=sig,models=answers,
        groups=all(v['groups']['passed'] for v in answers.values()),
        crossed=all(v['crossed']['passed'] for v in answers.values())))
