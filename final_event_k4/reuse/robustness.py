"""Descriptive checks. No weights, method decisions or thresholds are selected here."""
import os,sys
from collections import defaultdict
import numpy as np
from worker import A
from design import locked,read,sha,save,MODELS
from metrics import arms
from measures import BITS,pred,behavioral
from bounds import replay


def target_scores(logits):
    """For every target, hold the nuisance source fixed. Never duplicate a source swap."""
    # seed, mixture, initial, current, layout
    y=pred(logits)
    assert y.shape[1:]==(4,4,4,2)
    own=[]
    follow=[]
    for j in range(4):
        nuisance=(2,3) if j<2 else (0,1)
        # Each non-target slot has two possible source values and two question texts.
        pairs=[]
        for i in nuisance:
            p,=np.flatnonzero(BITS[:,i]&BITS[:,j])
            n,=np.flatnonzero(BITS[:,i]&~BITS[:,j])
            pairs.append(y[:,p,:,j]&~y[:,n,:,j])
        z=np.stack(pairs,axis=1)
        own.append(z[:,:,j])
        follow.append(z[:,:,nuisance])
    # [seed,target,unaffected source,(initial prompt),layout]
    a=np.stack(own,1)
    b=np.stack(follow,1)
    assert a.shape==(len(y),4,2,2) and b.shape==(len(y),4,2,2,2)
    summary=behavioral(logits)
    assert np.array_equal(a.mean((1,2,3)),summary['match_pair'])
    assert np.array_equal(b.mean((1,2,3,4)),summary['redirect_pair'])
    return a,b


def per_group(before,after):
    a,b=target_scores(before)
    x,z=target_scores(after)
    assert (x[:,:,:,None]==z).all()
    # Process each recording as it is, without assuming that a reader must
    # answer yes to two of the four questions.
    def four(v):
        p=pred(v)==BITS[None,:,None,:,None]
        return p.all(3).mean((1,2,3)),p.all((3,4)).mean((1,2))
    fields={}
    for label,observed in [('old',a),('old_new',b),('candidate',z)]:
        axes=tuple(range(2,observed.ndim))
        fields[label]=observed.mean(axes)
        fields[label+'_strict']=observed.all(-1).mean(axes[:-1])
        for order in range(2):
            fields[label+'_layout'+str(order)]=observed[...,order].mean(axes[:-1])
    for label,t in [('old',a),('new',b)]:
        wanted=x if label=='old' else z
        axes=tuple(range(2,t.ndim))
        fields[label+'_rescued']=(~t&wanted).mean(axes)
        fields[label+'_lost']=(t&~wanted).mean(axes)
        fields['delta_'+label]=fields[label+'_rescued']-fields[label+'_lost']
        prefix='old' if label=='old' else 'old_new'
        for k in ('_strict','_layout0','_layout1'):
            fields['delta_'+label+k]=fields['candidate'+k]-fields[prefix+k]
        assert np.array_equal(fields['delta_'+label],fields['candidate']-fields[prefix])
    complete={}
    for label,v in [('baseline',before),('current',after)]:
        complete[label],complete[label+'_strict']=four(v)
    for suffix in ('','_strict'):
        complete['delta'+suffix]=complete['current'+suffix]-complete['baseline'+suffix]
    return fields,complete


def aggregate(rows,names,draw):
    out={}
    values={k:np.stack([r[0][k] for r in rows]) for k in rows[0][0]}
    complete={k:np.stack([r[1][k] for r in rows]) for k in rows[0][1]}
    assert all(v.shape[0]==len(names) and v.shape[2]==4 for v in values.values())
    out['overall']={k:draw.estimate(v.mean(2)) for k,v in values.items()}
    out['all_four']={k:draw.estimate(v) for k,v in complete.items()}
    events={}
    event_names=np.array(names)
    for name in sorted(set(event_names.flat)):
        mask=event_names==name
        assert mask.sum()==mask.any(1).sum()
        table={k:float(100*v.mean(1)[mask].mean()) for k,v in values.items()}
        table['groups']=int(mask.sum())
        events[name]=table
    out['by_event']=events
    out['macro']={k:float(np.mean([b[k] for b in events.values()])) for k in values}
    for k in ('old','old_new','candidate','delta_old','delta_new'):
        assert np.isclose(sum(b[k]*b['groups'] for b in events.values())/event_names.size,out['overall'][k]['mean'])
    out['by_slot']={str(i+1):{k:draw.estimate(v[:,:,i*2:i*2+2].mean(2))
                  for k,v in values.items() if k in ('old','old_new','candidate','delta_new','delta_old')} for i in range(2)}
    out['drop_event']={}
    for k in ('delta_new','delta_old'):
        gaps=values[k].mean((1,2))*100
        out['drop_event'][k]={j:float(gaps[~(event_names==j).any(1)].mean()) for j in events}
        out[k+'_direction']=dict(groups_up=int((gaps>0).sum()),groups_down=int((gaps<0).sum()),
            groups_same=int((gaps==0).sum()),events_up=sum(b[k]>0 for b in events.values()),
            events_down=sum(b[k]<0 for b in events.values()),events_same=sum(b[k]==0 for b in events.values()))
    return out


def main(model,study,conf,tag):
    root=A/model
    recommendation=conf['choices'][model]['method']
    m=read(root/'results.json')
    assert m['lock']==tag and m['policy']==recommendation
    samples=defaultdict(list)
    names=defaultdict(list)
    src=read(A/'sources.json')
    for key,clips,enc,dec in study.trials(model,conf,tag):
        cohort=clips[0]['tag']
        if cohort=='home':continue
        source=src[cohort][clips[0]['group']]
        assert [r['stem'] for r in source]==clips[0]['stems']
        for start,suffix in enumerate(('seq','overlap')):
            condition=cohort+'_'+suffix
            grid=arms(enc[start::2],dec[start::2])
            fields=per_group(grid['matched'],grid[recommendation])
            samples[condition].append(fields)
            names[condition].append([r['target'] for r in source])
    results={}
    for k,sample in samples.items():
        draw=study.Draws(len(sample),conf['bootstrap'])
        out=aggregate(sample,names[k],draw)
        comparison=m['conditions'][k]['contrasts'][recommendation+'-matched']
        for col,t in [('delta_old','match_pair'),('delta_new','redirect_pair')]:
            for q in ('mean','groups','crossed','per_seed'):
                assert np.allclose(out['overall'][col][q],comparison[t][q])
        results[k]=out
        print(model,k,'equal-event change old and new',*[round(out['macro'][v],2) for v in ('delta_old','delta_new')],
              'all four from one write',*[round(out['all_four'][z]['mean'],2) for z in ('baseline','current')])
    save(root/'robustness.json',dict(model=model,lock=tag,policy=recommendation,
         primary_sha=sha(root/'results.json'),conditions=results,
         units='percent and percentage points. Event equality and deletion are descriptive.'))


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    conf=read(A/'lock.json')
    tag=locked()
    study=replay()
    for model in MODELS:main(model,study,conf,tag)
