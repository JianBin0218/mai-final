"""Two scalar offsets per model. All scoring uses the original A-on-tie convention."""
import sys,os,json,gzip,collections
import numpy as np
from pathlib import Path
from worker import A,K,D
from design import read,sha,locked,MODELS,SEEDS
from sources import freeze,save
from metrics import arms,independent,summarize,check_inputs,FIELDS
from measures import behavioral,pred
from bounds import replay

PILOT={'direct':'q4_direct','full':'full_direct','legacy_acoustic':'legacy_direct',
       'bf_direct':'bf_direct','pool4':'pool4_direct'}
WRITERS={'matched':'full','q4_early':'q4'}
MAP={k:k for k in (*PILOT,*WRITERS)}
MAP.update(rebind='q4_early',rewrite='matched')


def margins(x):
    assert x.shape[-2:]==(2,2) and np.isfinite(x).all()
    return (x[...,0]-x[...,1])*np.array([1.,-1.])


def adjust(x,threshold):
    # Subtract the fixed offset from the logit of the option corresponding to yes.
    y=np.array(x,dtype=float,copy=True)
    y[...,0,0]-=threshold[0]
    y[...,1,1]-=threshold[1]
    assert np.allclose(margins(y),margins(x)-threshold)
    return y


def dev_rows(model):
    d=np.arange(4)
    out=collections.defaultdict(list)
    for stage in ('pilot','development'):
        root=A/model/stage
        meta=read(root/'complete.json')
        assert len(meta['files'])==32
        for i in range(32):
            f=root/f'{i:02d}.json.gz'
            assert sha(f)==meta['files'][f.name]
            c=json.loads(gzip.decompress(f.read_bytes()))
            assert c['model']==model and c['group']==i
            if stage=='pilot':
                for name,arm in PILOT.items():
                    z=arm.removesuffix('_direct')
                    out[name].append(np.stack([r[z]['direct'] for r in c['clips']])[None])
            else:
                assert c['seeds']==list(SEEDS)
                for name,arm in WRITERS.items():
                    v=np.stack([r[arm] for r in c['clips']]).swapaxes(0,1)
                    out[name].append(v[:,:,d,d])
    return {k:np.stack(v) for k,v in out.items()}


def development(model):
    out={}
    for name,x in dev_rows(model).items():
        m=margins(x)
        assert x.shape==(32,6 if name in WRITERS else 1,4,4,2,2)
        center=np.median(m.reshape(-1,2),axis=0)
        y=np.stack([adjust(v,np.median(m[np.arange(32)!=i].reshape(-1,2),axis=0))
                    for i,v in enumerate(x)])
        def summary(array):
            observations=[behavioral(independent(a)) for a in array]
            return {k:float(100*np.mean([s[k] for s in observations])) for k in ('redirect','redirect_pair','yes')}
        before,after=summary(x),summary(y)
        out[name]=dict(offset=center.tolist(),raw=before,held_out=after)
        print(model,name,'median',center,'paired',round(before['redirect_pair'],2),round(after['redirect_pair'],2))
    return out


def prepare():
    info=dict(primary=locked(),doc=sha(A/'CALIBRATION.md'),script=sha(A/'calibration.py'),
              models={m:development(m) for m in MODELS})
    freeze(A/'offsets.json',info)
    return info


def offsets():
    info=read(A/'offsets.json')
    assert info['primary']==locked() and info['doc']==sha(A/'CALIBRATION.md') and info['script']==sha(A/'calibration.py')
    return {m:{k:v['offset'] for k,v in arms.items()} for m,arms in info['models'].items()}


def mixtures(model,th,study,conf,extra):
    tag=locked()
    grouped=collections.defaultdict(list)
    if extra:
        from controls_report import read_group
        opus=A/model/'control_opus'
        pin=read(opus/'complete.json')
        assert pin['job']['lock']==tag and pin['job']['model']==model
    for key,clips,enc,dec in study.trials(model,conf,tag):
        which=clips[0]['tag']
        times=['raw'] if which=='home' else ['seq','overlap']
        for j,t in enumerate(times):
            where=slice(j,None,len(times))
            check_inputs(clips[where],t)
            z=arms(enc[where],dec[where])
            r={k:z[k] for k in ('direct','rebind','matched','q4_early')}
            r.update({k+'_cal':adjust(z[k],th[v]) for k,v in MAP.items()})
            if extra and which=='familiar' and t=='seq':
                raw=read_group(opus,pin,key,clips[where])
                scores=np.stack([row['opus']['direct'] for row in raw])
                r['opus_cal']=independent(adjust(scores[None],th['full']))
            sample={}
            for k,v in r.items():
                row=summarize(v,z['rewrite'])
                sample[k]={field:row[field] for field in FIELDS+('yes',)}
            grouped[which+'_'+t].append(sample)
    summary={}
    for name,rows in grouped.items():
        draws=study.Draws(len(rows),conf['bootstrap'])
        data={a:{k:np.stack([r[a][k] for r in rows]) for k in x} for a,x in rows[0].items()}
        table={a:{k:draws.estimate(x) for k,x in v.items()} for a,v in data.items()}
        diffs={}
        for b,v in data.items():
            if b=='direct_cal':continue
            diffs['direct_cal-'+b]={k:draws.estimate(data['direct_cal'][k]-v[k]) for k in FIELDS}
        tests={k:study.decision(table,diffs,'direct_cal',k) for k in ('groups','crossed')}
        print(model,name,'calibrated paired',round(table['direct_cal']['redirect_pair']['mean'],2),tests['groups'])
        summary[name]=dict(n=len(rows),summary=table,contrasts=diffs,tests=tests)
    return summary


def human(model,th,conf):
    import crowd_report as cr
    from crowd_design import stamp
    meta=read(A/'crowd.json')
    tag=stamp()
    out,_=cr.observations(model,tag,meta,False)
    unique=[]
    allrows=meta['recordings']
    for c in allrows:
        key=c['key']
        f=A/model/'crowd_decode'/(key+'.json.gz')
        raw=json.loads(gzip.decompress(f.read_bytes()))['scores']
        if key in meta['swaps']:unique.append(c)
        for arm in ('direct','swap_direct'):
            if arm in raw:
                shifted=adjust(np.asarray(raw[arm])[None],th['direct'])
                out[key][arm]=cr.scoring(cr.invariant(shifted),c['bits'])
    primary=cr.subset(unique,out,'direct',conf['bootstrap'],meta['swaps'])
    all_eval=cr.subset(allrows,out,'direct',conf['bootstrap'],None,False)
    return dict(primary=primary,all=all_eval,meaning='direct and swap_direct are calibrated with the fixed q4 offsets')


def main():
    study=replay()
    conf=read(A/'lock.json')
    extra='--extra' in sys.argv
    for m,t in offsets().items():
        out=dict(offsets=sha(A/'offsets.json'),conditions=mixtures(m,t,study,conf,extra))
        if extra:out['crowd']=human(m,t,conf)
        save(A/m/('calibration_extra.json' if extra else 'calibration.json'),out)

if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    if '--prepare' in sys.argv:prepare()
    else:main()
