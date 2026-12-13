"""Single speech-question crossover on unmodified real recordings. CPU only."""
import csv
import gzip
import json

import numpy as np
from domestic_plan import GOLD,N,plan
from pairing import D,ORIGINAL,SEEDS,MODELS,ARMS,read,sha,save
from replay import summarize,tensor,per_seed,COLUMNS,TRIALS
from measures import avg,pred

LABEL=np.array(GOLD,dtype=bool)
OLD=LABEL[None,:,:2,None]
SPEECH=LABEL[None,:,2,None,None]

def measure(core):
    assert core.shape[1:]==(4,2,3,2,2)
    raw=pred(core)
    own=raw[:,:,np.arange(2),np.arange(2)]
    other=raw[:,:,:,2]
    pos=other[:,np.arange(4),[0,0,1,1]]
    neg=other[:,np.arange(4),[1,1,0,0]]
    f=pos&~neg
    r=~pos&neg
    good=other==SPEECH
    yes=avg(own==OLD)
    t=avg(pos)-avg(neg)
    np.testing.assert_allclose(t,2*avg(other==OLD)-1,atol=1e-12)
    return dict(T=t,F=avg(f),R=avg(r),speech=avg(good),match=yes,
            strict=avg(f.all(-1))-avg(r.all(-1)),
            speech_pair=avg(good[:,::2]&good[:,1::2]),
            speech_present=avg(good[:,::2]),speech_absent=avg(good[:,1::2]),
            T_present=avg(pos[:,::2])-avg(neg[:,::2]),
            T_absent=avg(pos[:,1::2])-avg(neg[:,1::2]))

def group(clips):
    full=np.array([c['full'] for c in clips])
    assert np.isfinite(full).all()
    data={'full':measure(np.repeat(full[None,:,None],2,axis=2))}
    for arm in ARMS:
        raw=tensor([c['policy'][arm] for c in clips],['core'],SEEDS)
        data[arm]=measure(raw['core'])
    assert not data['blind']['T'].any() and not data['full']['T'].any()
    raw=tensor([c['reference'] for c in clips],['shift','control','coord','core'],ORIGINAL)
    assert np.array_equal(abs(raw['control']),abs(raw['shift']))
    assert np.max(np.abs(raw['coord'][:,:,::-1]-raw['coord']-raw['shift']))<5e-4
    data['reference']=meas=measure(raw['core'][:,:,0])
    base,edit,sham=[pred(raw['core'][:,:,i,:,2]) for i in range(3)]
    for arm,z in [('edit',edit),('sham',sham)]:
        meas[arm]=avg((base==OLD)&(z!=OLD))
        meas[arm+'_flip']=avg(z!=base)
    meas['gain']=meas['edit']-meas['sham']
    for a,b in [('agree','oppose'),('agree','balanced'),('balanced','oppose'),
                ('matched','balanced'),('full','reference')]:
        data[a+'_minus_'+b]={k:v-data[b][k] for k,v in data[a].items()}
    return data

def collect(m):
    batches=read(D/'domestic_sources.json')['groups']
    folder=D/m/'domestic'
    done=read(folder/'complete.json')
    scope=read(D/'domestic_lock.json')
    assert scope==dict(study=sha(D/'score_design.json'),domestic=plan())
    assert done['design']==sha(D/'domestic_lock.json') and done['model']==m
    assert len(done['files'])==len(batches)==N
    data=[]
    for i,g in enumerate(batches):
        p=folder/f'{i:02d}.json.gz'
        assert done['files'][p.name]==sha(p)
        obj=json.loads(gzip.decompress(p.read_bytes()))
        assert (obj['design'],obj['model'],obj['group'])==(done['design'],m,i)
        assert [c['path'] for c in obj['clips']]==[c['path'] for c in g]
        data.append(group(obj['clips']))
    return {a:{k:np.stack([q[a][k] for q in data]) for k in data[0][a]} for a in data[0]}

def main():
    for model in MODELS:
        arms=collect(model)
        stats={k:summarize(v) for k,v in arms.items()}
        criteria=dict(competence=all(stats['full'][k][1]>.5 for k in ('speech','match')),
            sign=stats['agree']['T'][1]>0 and stats['oppose']['T'][2]<0,
            edit=stats['reference']['gain'][1]>0)
        save(D/model/'domestic_summary.json',dict(columns=COLUMNS,draws=TRIALS,N=N,
            model=model,design=sha(D/'domestic_lock.json'),est=stats,seeds=per_seed(arms),gates=criteria))
        with (D/model/'domestic_groups.csv').open('w',newline='') as f:
            wr=csv.writer(f)
            wr.writerow(['model','group','arm','measure','mean'])
            for arm,values in arms.items():
                for k,data in values.items():
                    for g,mean in enumerate(data.mean(axis=1)):
                        wr.writerow([model,g,arm,k,f'{mean:.10f}'])
        print(model,criteria)
        for k in ('agree','balanced','oppose','matched','reference','full'):
            print(k,*[f'{v}={100*stats[k][v][0]:.2f}' for v in ('T','speech','match','speech_pair')])
        print('Reference edit − sham',stats['reference']['gain'])

if __name__=='__main__':
    main()
