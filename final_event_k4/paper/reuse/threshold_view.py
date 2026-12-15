"""Expose exact positive/negative margins, native decisions and attainable ceilings."""
from collections import defaultdict
import numpy as np
from worker import A
from ordering import old,pairs,hard,ROWS,COLS,NEG
from thresholds import sweep
from design import read,sha


def section(tag,names,x,refs,check,backgrounds=None):
    a,b=pairs(x)
    ids=np.array(names)[:,COLS]
    stems,ref=np.unique(ids,return_inverse=True)
    ref=ref.ravel()
    g,t,ns,nl=a.shape
    assert (t,ns,nl)==(8,6,2) and len(names)==g
    rows=[[j,int(k),int(ROWS[i]),int(NEG[i])] for j,gr in enumerate(ref.reshape(g,t)) for i,k in enumerate(gr)]
    ranked=refs is not None
    config=[]
    totals=defaultdict(int)
    for fit in range(6):
        for order in (0,1):
            p=a[:,:,fit,order].ravel()
            n=b[:,:,fit,order].ravel()
            base=sweep(n,p,not order)
            entries=[]
            for r,stem in enumerate(stems):
                idx=ref==r
                v=sweep(n[idx],p[idx],not order)
                one=dict(best=v['threshold'])
                if ranked:
                    one['bank']=float(refs[stem][fit][order])
                    one['references']=backgrounds[stem][:,fit,order].tolist()
                    assert len(one['references'])==31 and sorted(one['references'])[23]==one['bank']
                    totals['bank']+=int(((n[idx]<=one['bank'])&(p[idx]>one['bank'])).sum())
                entries.append(one)
                totals['specific']+=v['count']
            totals['global']+=base['count']
            totals['ordered']+=base['evidence']
            totals['native']+=int(((n<0)&(p>=0) if not order else (n<=0)&(p>0)).sum())
            config.append(dict(best=base['threshold'],count=base['count'],entries=entries,
                scores=np.stack((p,n),1).tolist()))
    assert totals['native']==int((hard(a)&~hard(b)).sum())<=totals['global']<=totals['specific']<=totals['ordered']
    rates={k:100*y/a.size for k,y in totals.items()}
    for k,want in check.items():assert np.isclose(rates[k],want,rtol=0.,atol=1.e-9),(tag,k,want)
    return dict(name=tag,groups=g,stems=stems.tolist(),rows=rows,config=config,bank=ranked,rates=rates)


def attach(payload,preview):
    folder=A/'qwen'
    _,names,v=old()
    base=read(folder/'ordering.json')
    assert base['primary']==sha(folder/'results.json')
    q=base['summary']['rebind']
    check=dict(native=q['paired'],ordered=q['ordered'],
               specific=q['ceilings']['question']['paired'],**{'global':q['ceilings']['global']['paired']})
    refs=bank=None
    if (folder/'background_development.json').is_file():
        from background import samples,cutoff
        entry=read(folder/'background_development.json')
        labels,z=samples('dev',False)
        cut=cutoff(z['frame'])
        refs={text:cut[:,i] for i,text in enumerate(labels)}
        bank={text:z['frame'][:,:,i,:] for i,text in enumerate(labels)}
        check['bank']=entry['all64']['summary']['frame_rank']['match_pair']['mean']
    sections=[section('earlier',names,v['rebind'],refs,check,bank)]
    if not preview and (A/'background_confirm.json').exists():
        from background_report import read_trials
        blocks,labels,r,h=read_trials()
        later=read(folder/'background_results.json')
        assert h==later['source']
        for k in ('repeat','novel'):
            a=later['conditions'][k]
            check=dict(native=a['summary']['frame']['match_pair']['mean'],
                bank=a['summary']['frame_rank']['match_pair']['mean'],
                ordered=a['summary']['frame']['ordered']['mean'])
            check['global']=a['global']['oracle']['mean']
            cut=later['cutoffs'][k]['frame']
            if k=='novel':
                q,answers=samples('novel',False)
                bank={text:answers['frame'][:,:,i,:] for i,text in enumerate(q)}
            sections.append(section(k,labels[k],np.stack([z['frame'] for z in blocks[k]]),cut,check,bank))
    payload['ranking']=sections
