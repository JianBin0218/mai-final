"""Retrospective aggregate-score bound for fixed readers. No strategy is fitted here."""
from pathlib import Path
import os
import sys
import numpy as np
from worker import A
from design import read,save,sha,MODELS
from measures import pred
from suffix_report import logits,request,verify
from aggregate_bound import BASE,FITS,UNIT,certify,pack,unpack,weights,tails,decision,witnesses

PARTS={'repeat':128,'novel':64}
METHODS=('frame','adaptive','half','selective')
STAGES=('reserve_write','reserve_read','short_prefix')


def counts(p):
    """Hard decisions, no manifest. Enumerate both truth assignments per slot.

    Axes are fit, file, first question, current question, option layout.
    The arrangement names two files per source with the same nuisance event.
    """
    assert p.dtype==bool and p.shape[1:]==(4,4,4,2) and len(p) in (1,FITS)
    result=np.zeros((2,2,len(p),3),np.int64)
    for s in (0,1):
        for d in (0,1):
            files=[2*f+d if s==0 else 2*d+f for f in (0,1)]
            for t in (0,1):
                target=2*s+t
                for h in (0,1):
                    truth=(t==h)
                    a,b=files
                    initial=p[:,a,target,target]==truth
                    other=p[:,b,target,target]!=truth
                    result[s,h,:,1]+=4*(initial&other).sum(1)
                    for w in (2-2*s,3-2*s):
                        y=p[:,a,w,target]==truth
                        z=p[:,b,w,target]!=truth
                        result[s,h,:,0]+=2*(y&z).sum(1)
                        result[s,h,:,2]+=y.sum(1)+z.sum(1)
    return np.broadcast_to(result,(2,2,FITS,3))


def arrays(m,part,plan):
    root=A/m
    jobs={k:read(root/k/'complete.json') for k in STAGES}
    assert all(len(v['files'])==sum(PARTS.values()) for v in jobs.values())
    data={k:[] for k in (BASE,*METHODS)}
    for i in range(PARTS[part]):
        key=f'{part}-{i:03d}'
        a,b,c=[logits(root/k,v,key) for k,v in jobs.items()]
        assert len(a)==len(b)==len(c)==4
        for q,r,t in zip(a,b,c):
            assert q['wave']==r['wave']==t['wave']
        def raw(seq,name):
            return np.stack([rec['answers'][name] for rec in seq],axis=1)
        base=raw(a,'matched')
        half=raw(c,'planes')
        action=request(half,plan['models'][m]['threshold'])
        full=raw(b,'adaptive')
        chosen=np.where(action[...,None],full,half)
        data[BASE].append(counts(pred(base)))
        for name,x in zip(METHODS,[raw(b,'frame'),full,half,chosen]):
            decisions=pred(x)
            extended=np.broadcast_to(decisions[:,:,None],(len(decisions),4,4,4,2))
            data[name].append(counts(extended))
    return {k:np.concatenate(v) for k,v in data.items()}


def actual(table,method,config,mode):
    """Audit from the key, used only after the standalone bound has been computed."""
    n=len(table[BASE])//2
    rows,cols=weights(n,config)
    if mode=='groups':cols=np.ones_like(cols)
    z=table[method][:,0].copy()
    z[...,:2]-=table[BASE][:,0,:,:2]
    entire=2*n*UNIT*FITS
    values=np.stack([((rows@z[...,i])*cols).sum(1) for i in range(3)],axis=1)
    exact=tails(values)
    return dict(lower=dict(zip(('new','old','single'),(100*exact/(40*entire)).tolist())),
                passed=bool(decision(exact,40*entire)))


def verify_report(root,part,method,mode,reference,floor):
    if method in ('frame','adaptive'):
        info=read(root/'followup_results.json')['conditions'][part]
        target=method
    else:
        info=read(root/'suffix_results.json')['conditions'][part]['task']
        target='selective' if method=='selective' else 'planes'
    s=info['summary']
    target_values=info['contrasts'][target+'-matched']
    expected={'old':target_values['match_pair'][mode][0],'new':target_values['redirect_pair'][mode][0],
              'single':s[target]['redirect'][mode][0]}
    assert int(s[BASE]['match_pair']['mean']+1.e-10)==floor
    assert all(np.isclose(reference['lower'][k],v,rtol=0,atol=1.e-9) for k,v in expected.items())
    assert reference['passed']==info['tests'][target][mode]['passed']


def report(m,part,verify_output=True):
    root=A/m
    plan=verify(False)
    cfg=plan['bootstrap']
    source=arrays(m,part,plan)
    packet=root/('aggregate_'+part+'.json')
    save(packet,pack(source,cfg))
    data=unpack(read(packet))
    # Here a hypothetical evaluator discloses the old score rounded down.
    # No item index, orientation or individual old success reaches certify().
    previous=source[BASE][:,0,:,1]
    denom=previous.size*UNIT
    floor=int(previous.sum()*100//denom)
    results={}
    for method in METHODS:
        results[method]={}
        for mode in ('groups','crossed'):
            r=certify(data,method,cfg,floor,mode,curve=True)
            ref=actual(source,method,cfg,mode)
            if verify_output:verify_report(root,part,method,mode,ref,floor)
            box=r['disclosed']
            for k,v in ref['lower'].items():
                assert box['lower'][k]<=v+1.e-10 and box['upper'][k]>=v-1.e-10
            if box['status']!='unresolved':assert (box['status']=='pass')==ref['passed']
            if box['status']=='unresolved':
                r['opposite_examples']=witnesses(data,method,cfg,floor,mode)
            results[method][mode]=dict(**r,full_key=ref)
            print(m,part,method,mode,'floor',floor,box['status'],'sufficient',r['sufficient_for_pass'],
                  r['sufficient_for_fail'],[round(v,2) for v in box['lower'].values()],flush=True)
    best=data[BASE][...,1].sum(2)
    allowance=int(best.max(1).sum()-(denom*floor+99)//100)
    return dict(file=sha(packet),n=PARTS[part],floor=floor,
        score=100*int(previous.sum())/denom,maximum=100*int(best.max(1).sum())/denom,
        forced_slots=int((np.abs(best[:,0]-best[:,1])>allowance).sum()),tests=results)


def pooling(results):
    """The independent checker sets the question, then the owner answers it."""
    from one_bit import project,CELLS
    proof=project(A,saved=results)
    if proof['status']!='conditional':return dict(proof=proof,answer=None)
    # Verify the pooling weights and actual integer counts from the full key.
    n=hits=0
    for m,k in CELLS:
        v=results[m][k]
        rec=proof['cells'][m+'/'+k]
        assert rec['total']==v['n']*2*UNIT*FITS
        old=v['score']*rec['total']/100
        assert abs(old-round(old))<1.e-8
        hits+=round(old)
        n+=rec['total']
    assert n==proof['denominator']
    yes=hits>=proof['needed_units']
    if yes:
        for m,k in CELLS:
            assert results[m][k]['score']>=proof['cells'][m+'/'+k]['implied']-1.e-9
    # Changing any one hidden slot simultaneously in both models costs
    # at most two full slot counts. This is a check on actual slack.
    worst=2*UNIT*FITS
    any_slot=hits-worst>=proof['needed_units']
    print('Pooled original',hits,n,round(100*hits/n,4),'threshold',proof['sufficient_percent'],
          'yes',yes,'any one slot can be reversed',any_slot,flush=True)
    return dict(proof=proof,answer=yes,numerator=hits,actual=100*hits/n,
                one_flip_possible=any_slot,lower_after_any_one_flip=100*(hits-worst)/n)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    records={}
    for m in MODELS:
        values=records[m]={k:report(m,k) for k in PARTS}
        save(A/m/'aggregate_bounds.json',dict(source=sha(A/m/'suffix_results.json'),model=m,
                checks={s:sha(A/m/s/'complete.json') for s in STAGES},conditions=values))
    save(A/'aggregate_check.json',pooling(records))
