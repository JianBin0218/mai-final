"""CPU replay of the complete study. Requires only Python and NumPy."""
import csv
import gzip
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from pairing import ARMS,CROSS,D,MODELS,NUM,ORIGINAL,SEEDS,PLAN,check,schedule,read,save,sha
from read_plan import BRIDGE,read_lock,verify_fits
from measures import BITS,behavioral,pred,avg,assigned,original,full_audio

TIMINGS=('seq','overlap')
POLICIES=(*ARMS,'reference','full')
TRIALS=20000
DATA_SEED=2026121202
RUN_SEED=2026121203
COLUMNS=('mean','source_lower','source_upper','cross_lower','cross_upper')

def validate_design():
    fn=D/'fit_design.json'
    info=read(fn)
    assert info['protocol']==PLAN and sha(D/'BRIDGE.md')==BRIDGE
    for key,val in info['inputs'].items():
        if Path(key).parent==D:
            assert sha(Path(key))==val, key
    train=read(D/'training.json')
    plans=read(D/'schedules.json')
    for seed in SEEDS:
        seq=schedule(seed,train)
        assert seq==plans[str(seed)]['sequence']
        assert check(seq,train)==plans[str(seed)]['hist']
    assert (D/'read_design.json').exists()
    scope=read(D/'score_design.json')
    assert scope['read']==read_lock()
    for model in MODELS:
        assert verify_fits(model,sha(fn))==scope['fits'][model]
    return sha(D/'score_design.json')

def tensor(items,keys,seeds):
    assert all([v['seed'] for v in a]==list(seeds) for a in items)
    data={key:np.array([[v[key] for v in a] for a in items],dtype=np.float64).swapaxes(0,1)
          for key in keys}
    assert all(np.isfinite(x).all() for x in data.values())
    return data

def validate_edit(rows,coords):
    v=rows['shift']
    assert coords.shape[1:]==(4,4) and v.shape==coords.shape
    assert np.max(np.abs(v- (coords[:,:,[1,0,3,2]]-coords)))<5e-4
    assert np.array_equal(abs(v),abs(rows['control']))
    assert np.max(np.abs(v+v[:,:,[1,0,3,2]]))<1e-5

def interpret(clips):
    assert len(clips)==4
    results={}
    full=np.array([c['full'] for c in clips])
    assert np.isfinite(full).all()
    results['full']=full_audio(full)
    for arm in ARMS:
        rows=tensor([c['policy'][arm] for c in clips],
                    ('core','bridge','shift','control','coordinate'),SEEDS)
        validate_edit(rows,rows['coordinate'])
        v=assigned(rows)
        if arm=='blind':
            assert np.all(v['S']==0.) and np.all(v['edit_flip']==0.)
            assert np.all(v['coord_gap']==0.) and np.all(v['sham_flip']==0.)
            np.testing.assert_allclose(v['match_pair'],v['redirect_pair'])
        results[arm]=v
    rows=tensor([c['ref'] for c in clips],('coord','core','read','write','ridge','shift','control'),ORIGINAL)
    validate_edit(rows,rows['coord'][:,:,0])
    results['reference']=original(rows)
    for arm in POLICIES:
        for k,v in results[arm].items():
            assert v.ndim==1 and np.isfinite(v).all()
    return results

def collect(model,design):
    root=D/model/'test'
    complete=read(root/'complete.json')
    assert complete['design']==design and complete['model']==model
    assert len(complete['files'])==len(complete['states'])==sum(NUM.values())
    manifest=read(D/'mixtures.json')
    sets={}
    for tag,n in NUM.items():
        parts={t:[] for t in TIMINGS}
        for g in range(n):
            file=root/f'{tag}-{g:02d}.json.gz'
            assert sha(file)==complete['files'][file.name]
            batch=json.loads(gzip.decompress(file.read_bytes()))
            assert (batch['design'],batch['model'],batch['tag'],batch['group'])==(design,model,tag,g)
            assert batch['directions']==complete['directions']
            assert batch['cache_sha256']==complete['states'][f'{tag}-{g:02d}.npz']
            expected=manifest[tag][g]['clips']
            assert len(expected)==8
            assert [c['path'] for c in batch['clips']]==[c['path'] for c in expected]
            for t in TIMINGS:
                ids=[j for j,c in enumerate(expected) if c['timing']==t]
                assert [expected[i]['bits'] for i in ids]==BITS.astype(int).tolist()
                parts[t].append(interpret([batch['clips'][i] for i in ids]))
        sets[tag]={t:{a:{k:np.stack([v[a][k] for v in seq]) for k in seq[0][a]} for a in POLICIES}
                   for t,seq in parts.items()}
    return sets

@lru_cache(None)
def draws(n,s):
    # A paired bootstrap along the two independent indexing dimensions.
    g=np.random.default_rng(DATA_SEED).multinomial(n,[1/n]*n,TRIALS).astype(float)/n
    a=np.random.default_rng(RUN_SEED).multinomial(s,[1/s]*s,TRIALS).astype(float)/s
    return g,a

def summarize(columns):
    keys=list(columns)
    x=np.stack(list(columns.values()),axis=-1)
    n,s,_=x.shape
    assert np.isfinite(x).all() and n in (16,32,64) and s in (1,3,6)
    g,a=draws(n,s)
    means=x.mean(axis=1)
    point=x.mean(axis=(0,1))
    fixed=g@means
    crossed=np.zeros_like(fixed)
    for i in range(s):
        crossed+=a[:,i,None]*(g@x[:,i,:])
    estimates=np.stack([point,*np.quantile(fixed,[.025,.975],axis=0),
                        *np.quantile(crossed,[.025,.975],axis=0)])
    return {k:list(v) for k,v in zip(keys,estimates.T.round(10).tolist())}

def differences(arms):
    out={}
    for a,b in [('agree','oppose'),('agree','balanced'),('balanced','oppose'),
                ('balanced','matched'),('balanced','blind'),('matched','agree'),
                ('matched','blind')]:
        left,right=arms[a],arms[b]
        out[a+'_minus_'+b]={k:left[k]-right[k] for k in left}
    for arm in (*ARMS,'reference'):
        out['full_minus_'+arm]={k:arms['full'][k]-arms[arm][k] for k in
             ('both_correct','rank','match_pair','redirect','redirect_pair')}
    return out

def per_seed(which):
    out={}
    for arm,measures in which.items():
        count=next(iter(measures.values())).shape[1]
        ids={1:['audio'],3:ORIGINAL,6:SEEDS}[count]
        out[arm]={str(s):{k:round(float(np.mean(v[:,i])),10) for k,v in measures.items()}
                  for i,s in enumerate(ids)}
    return out

def gates(est,index=1):
    l=index
    h=index+1
    positive=lambda a,k:est[a][k][l]>0
    able=lambda key:est['full'][key][l]>.5
    return dict(
      reversal=positive('agree','S') and est['oppose']['S'][h]<0,
      ordering=positive('agree_minus_balanced','S') and positive('balanced_minus_oppose','S'),
      replication=positive('reference','gain_joint'),
      bridge=positive('agree','adjusted') and est['oppose']['adjusted'][h]<0,
      benefit=positive('balanced_minus_matched','redirect_pair') and
              est['balanced_minus_matched']['match_pair'][l]>=-.05,
      competence=able('canonical') and positive('full_minus_reference','both_correct'),
      polarity=able('present') and able('absent'),
      writing=able('present') and able('absent') and est['reference']['present_rank'][l]>.5,
      direct=able('direct'))

def tabulate(sets):
    work={}
    for tag,scenes in sets.items():
        data={}
        for timing,arms in scenes.items():
            allarms={**arms,**differences(arms)}
            est={k:summarize(v) for k,v in allarms.items()}
            data[timing]=dict(est=est,seeds=per_seed(allarms),gates=gates(est),cross_gates=gates(est,3))
        timingdiff={}
        for a in POLICIES:
            left=scenes['seq'][a]
            right=scenes['overlap'][a]
            timingdiff[a]=summarize({k:left[k]-right[k] for k in left})
        data['seq_minus_overlap']=timingdiff
        work[tag]=data
    return work

def training_report(model):
    # Raw training audit is ordered by quartet and all four source combinations.
    train=read(D/'training.json')
    seq=read(D/'schedules.json')
    assert [c['group'] for c in train]==list(np.repeat(np.arange(48),4))
    assert [[int(q['yes']) for q in c['questions']] for c in train]==BITS.astype(int).tolist()*48
    out={}
    for arm in ARMS:
        stats=[]
        for seed in SEEDS:
            folder=D/model/'fit'/str(seed)
            rec=read(folder/(arm+'.json'))
            raw=np.array(json.loads(gzip.decompress((folder/(arm+'-train.json.gz')).read_bytes())))
            assert raw.shape==(192,1 if arm=='blind' else 4,4,2,2) and np.isfinite(raw).all()
            orders=seq[str(seed)]['sequence']
            decisions=pred(raw)
            hits=[]
            for step in orders:
                i=step['i']
                for j,w in enumerate(step['writer'][arm]):
                    hits.append(decisions[i,w,j,step['orders'][j]]==train[i]['questions'][j]['yes'])
            if arm=='blind': raw=np.repeat(raw,4,axis=1)
            summary=behavioral(raw.reshape(48,4,4,4,2,2))
            stats.append(dict(seed=seed,last48_loss=float(np.mean(rec['losses'][-48:])),
                              final_assignment=float(np.mean(hits)),**{k:float(v.mean()) for k,v in summary.items()}))
        out[arm]=stats
    return out

def write_group_table(model,sets):
    cols=set()
    for arms in sets['FSD']['seq'].values():
        cols.update(arms)
    cols=sorted(cols)
    file=D/model/'groups.csv'
    with file.with_suffix('.part').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(['model','source','timing','group','arm','seed',*cols])
        for tag,scenes in sets.items():
            for t,arms in scenes.items():
                for arm,meas in arms.items():
                    n,s=next(iter(meas.values())).shape
                    for i,seed in enumerate({1:['audio'],3:ORIGINAL,6:SEEDS}[s]):
                        for g in range(n):
                            writer.writerow([model,tag,t,g,arm,seed,
                                *(f'{meas[k][g,i]:.10f}' if k in meas else '' for k in cols)])
    file.with_suffix('.part').replace(file)

def main():
    assert __debug__
    design=validate_design()
    checks=[]
    for model in MODELS:
        sets=collect(model,design)
        write_group_table(model,sets)
        result=tabulate(sets)
        save(D/model/'training_summary.json',training_report(model))
        save(D/model/'summary.json',dict(model=model,design=design,replicates=TRIALS,
            columns=COLUMNS,group_seed=DATA_SEED,seed_seed=RUN_SEED,datasets=result))
        checks.append(result['FSD']['seq'])
        for tag in NUM:
            for t in TIMINGS:
                study=result[tag][t]
                e=study['est']
                print(model,tag,t,study['gates'])
                for arm,key in [('agree','S'),('balanced','S'),('oppose','S'),
                                ('matched','S'),('reference','gain_joint')]:
                    print(arm,key,[round(x*100,2) for x in e[arm][key]])
    report={method:{k:all(q[method][k] for q in checks) for k in checks[0][method]}
            for method in ('gates','cross_gates')}
    save(D/'primary.json',report)
    print(report)

if __name__=='__main__':
    main()
