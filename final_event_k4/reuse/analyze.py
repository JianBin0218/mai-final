"""CPU replay of the locked study from archived per-trial logits."""
import sys, json, gzip, os, collections
from pathlib import Path
import numpy as np
from worker import A,C
from design import MODELS,SEEDS,ORIGINAL,STAGES,groups,locked,read,sha,save
from metrics import scores,check_inputs,spotcheck,FIELDS,PREVIOUS

# Each result has one observation per source group and training seed, or one
# deterministic output per group. The paired contrasts preserve both indices.
class Draws:
    def __init__(self,g,config):
        self.g=g
        self.n=config['n']
        rng=np.random.default_rng(config['groups'])
        self.rows=rng.multinomial(g,np.full(g,1/g),self.n).astype(float)/g
        self.columns={}
        for s in (1,len(ORIGINAL),len(SEEDS)):
            r=np.random.default_rng(config['seeds'])
            self.columns[s]=r.multinomial(s,np.full(s,1/s),self.n).astype(float)/s

    def estimate(self,values):
        assert values.ndim==2 and len(values)==self.g and np.isfinite(values).all()
        s=values.shape[1]
        v=values.astype(np.float64)*100.
        a=self.rows@v
        ci=np.quantile(a.mean(axis=1),[.025,.975])
        crossed=np.quantile(np.einsum('ij,ij->i',a,self.columns[s]),[.025,.975])
        return dict(mean=float(v.mean()),groups=ci.tolist(),crossed=crossed.tolist(),
                    per_seed=v.mean(axis=0).tolist())


def contrasts(policy):
    arms=('rebind','direct','q4_early','full','pool4','balanced','blind','rewrite','bf_'+policy,'q8_'+policy)
    return [
        *((k,'matched') for k in arms),
        ('rebind','q4_early'),('rebind','direct'),('rebind','rewrite'),
        ('direct','full'),('direct','pool4'),('direct','legacy_acoustic'),
        ('split','original'),('rebind','bf_rebind'),('rebind','q8_rebind'),
        ('direct','bf_direct'),('direct','q8_direct')]


def decision(abs_stats,diffs,method,kind='groups'):
    d=diffs[method+'-matched']
    lo=dict(new_pair=d['redirect_pair'][kind][0],original_pair=d['match_pair'][kind][0],
            new_single=abs_stats[method]['redirect'][kind][0])
    p=dict(new_pair=lo['new_pair']>0.,original_pair=lo['original_pair']>=-5.,new_single=lo['new_single']>50.)
    return dict(rule=method,interval=kind,lower=lo,criteria=p,passed=all(p.values()))


def report(row,policy,draws):
    data={k:{m:np.stack([v[k][m] for v in row]) for m in row[0][k]} for k in row[0]}
    summary={k:{m:draws.estimate(v) for m,v in x.items()} for k,x in data.items()}
    diffs={}
    for a,b in contrasts(policy):
        # Do not pool the three historical writers with the six fresh refits.
        assert (a in PREVIOUS)==(b in PREVIOUS)
        keys=list(FIELDS)
        if 'S' in data[a]:keys.append('S')
        diffs[a+'-'+b]={k:draws.estimate(data[a][k]-data[b][k]) for k in keys}
    tests={k:{mode:decision(summary,diffs,v,mode) for mode in ('groups','crossed')}
           for k,v in (('policy',policy),('rebind','rebind'),('direct','direct'))}
    return dict(n=len(row),policy=policy,tests=tests,summary=summary,contrasts=diffs),data


def trials(model,conf,tag,check_packets=False):
    records={}
    root=A/model
    files=[k+'.json.gz' for k in conf['groups']]
    for s in STAGES:
        meta=read(root/s/'complete.json')
        assert meta['lock']==tag and meta['model']==model and meta['stage']==s
        assert set(meta['files'])==set(files)
        records[s]=meta
    assert records['encode']['records']==records['decode']['records']
    for key,clips in groups():
        rows=[]
        for stage in STAGES:
            f=root/stage/(key+'.json.gz')
            assert sha(f)==records[stage]['files'][f.name]
            raw=json.loads(gzip.decompress(f.read_bytes()))
            assert raw['key']==key and raw['model']==model and raw['lock']==tag and raw['stage']==stage
            assert raw['packets']==records[stage]['records'][key+'.npz']
            assert len(raw['clips'])==len(clips)
            rows.append(raw['clips'])
        if check_packets:
            assert sha(C/'records'/model/(key+'.npz'))==raw['packets']
        enc,dec=rows
        assert [r['wave'] for r in enc]==[c['wave'] for c in clips]
        yield key,clips,enc,dec


def analyze(model,conf,tag,check_packets=False):
    root=A/model
    policy=conf['choices'][model]['method']
    batches=collections.defaultdict(list)
    names=collections.defaultdict(list)
    counts=collections.defaultdict(collections.Counter)
    audit={}
    frames=collections.defaultdict(collections.Counter)
    for key,clips,enc,dec in trials(model,conf,tag,check_packets):
        cohort=clips[0]['tag']
        assert key.startswith(cohort+'-')
        for what,r in spotcheck(dec[0]).items():
            entry=audit.setdefault(what,dict(mismatch=0,total=0,max_logit_difference=0.))
            for k in ('mismatch','total'):entry[k]+=int(r[k])
            entry['max_logit_difference']=max(entry['max_logit_difference'],r['max_logit_difference'])
        times=['raw'] if cohort=='home' else ['seq','overlap']
        for t,timing in enumerate(times):
            gid=cohort+'_'+timing
            step=slice(t,None,len(times))
            check_inputs(clips[step],timing)
            batches[gid].append(scores(enc[step],dec[step]))
            names[gid].append(key)
            counts[gid].update(clips[0]['stems'])
            frames[gid].update(v['frames'] for v in enc[step])
    idx={n:Draws(n,conf['bootstrap']) for n in sorted(set(map(len,batches.values())))}
    result={}
    values={}
    for gid,row in batches.items():
        ans,data=report(row,policy,idx[len(row)])
        result[gid]=ans
        for k,x in data.items():
            for m,v in x.items():values[gid+'/'+k+'/'+m]=v
        sel=ans['tests']['policy']['groups']
        print(model,gid,policy,sel['passed'],{k:round(v,2) for k,v in sel['lower'].items()},flush=True)
    # Compact per-seed tables for offline contrasts. The authoritative data are the gzip logs.
    out=root/'observations.npz'
    with out.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**values)
    out.with_suffix('.part').replace(out)
    save(root/'results.json',dict(lock=tag,model=model,policy=policy,groups=names,
             frames=frames,questions=counts,spotcheck=audit,conditions=result,
             input={s:sha(root/s/'complete.json') for s in STAGES},
             observations=sha(out),units='percent / percentage points'))
    return result


def main():
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    conf=read(A/'lock.json')
    tag=locked()
    assert conf['seeds']==list(SEEDS) and conf['previous_seeds']==list(ORIGINAL)
    both={m:analyze(m,conf,tag,'--packets' in sys.argv) for m in MODELS}
    assert locked()==tag
    tests={g:{k:{ci:all(t[g]['tests'][k][ci]['passed'] for t in both.values())
                for ci in ('groups','crossed')} for k in ('policy','direct','rebind')}
           for g in both[MODELS[0]]}
    print(json.dumps(tests,indent=2))
    save(A/'decisions.json',dict(lock=tag,primary='familiar_seq',intersection=tests,
           results={m:sha(A/m/'results.json') for m in MODELS}))


if __name__=='__main__':main()
