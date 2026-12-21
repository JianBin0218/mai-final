"""Export stripped sufficient statistics for the standalone CPU selector."""
import os,sys
import numpy as np
from worker import A
from design import read,sha,save,MODELS,locked
from retention_report import development
from retention import CANDIDATES,blocks
from orientation import logits_free
from positions import candidates,SIZES
from position_report import batch
from measures import pred
from choose_record import choose


def strip(before,values,costs):
    names=list(costs)
    assert set(names)==set(values)
    n=before.size//len(before)//2
    numbers=np.stack([logits_free(before),*[logits_free(np.broadcast_to(values[k],before.shape)) for k in names]],axis=1)
    # The two columns have no privileged order. Canonicalize first within each
    # slot and then across slots. Keep the pairing across methods and nothing else.
    stripped=[]
    for slot in numbers.tolist():
        reverse=[p[::-1] for p in slot]
        stripped.append(min(slot,reverse))
    return dict(candidates=[dict(name=k,cost=costs[k]) for k in names],
                pairs_per_slot=n,slots=sorted(stripped))


def export(m,task,b,values,costs,reference,chosen):
    data=strip(b,values,costs)
    check=choose(data)
    assert check['selected']==chosen
    assert len(data['slots'])==64 and check['pairs']==3072
    for k,v in check['methods'].items():
        assert v['high_pp']==reference[k]['U']
        assert v['worst']==reference[k]['counts']['worst']
        assert v['low_pp']-1.e-9<=reference[k]['loss']<=v['high_pp']+1.e-9
    path=A/m/(task+'_counts.json')
    save(path,data)
    assert choose(read(path))==check
    print(m,task,chosen,'from',check['slots'],'unnamed slots')
    return dict(inputs=sha(path),**check)


def run(m):
    root=A/m
    size=8*read(root/'frame_pca.json')['width']
    first=read(A/'budget_lock.json')[m]
    b,values=development(m)
    costs={k:size//int(k.split('_')[1]) for k in CANDIDATES}
    storage=export(m,'storage',b,values,costs,first['table'],first['choices']['worst'])
    second=read(A/'position_lock.json')[m]
    job,p,_=batch(m,'dev')
    short={k:blocks(pred(y)) for k,y in p.items()}
    short['full']=values[job['policy']+'_1']
    t=SIZES[m]
    limits={k:t if k=='full' else int(k.split('_')[-1]) for k in candidates(t)}
    positions=export(m,'length',b,short,limits,second['table'],second['winner'])
    return dict(storage=storage,length=positions)


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    result={m:run(m) for m in MODELS}
    save(A/'selector_results.json',dict(lock=locked(),code=sha(A/'choose_record.py'),models=result))
