"""Score known synthetic counterfactuals without loading any real answers or models."""
import json
import os
import numpy as np
from metrics import BITS
from adaptive_report import values
from followup_design import keys,route,MODELS
from followup_report import group_scores,estimate,conditions,KINDS
from reserve_streams import validate,groups


def spec(m,k):
    return dict(method=k,features=list(keys(k)),initial=m=='qwen' and k=='adaptive')


def example(m,cfg,seed):
    rng=np.random.default_rng(seed)
    rows=[]
    clips=[dict(stems=list('abcd'),bits=b.tolist()) for b in BITS]
    for part in clips:
        arms={}
        for k in conditions(m,cfg):
            if k=='rewrite':continue
            n=6 if m=='qwen' or k in ('matched','initial') else 1
            shape=(n,4,4,2,2) if k in ('matched','initial') else (n,4,2,2)
            arms[k]=rng.integers(-2,3,shape)
        if 'initial' in arms:
            for j in range(4):arms['initial'][:,j,j]=arms['adaptive'][:,j]
        rows.append(arms)
    return rows,clips


def exact(m,mode):
    cfg=spec(m,'adaptive')
    rows,clips=example(m,cfg,1)
    for row,clip in zip(rows,clips):
        # In each layout the winning letter maps independently to yes or no.
        truth=(2*np.array(clip['bits'])-1)[:,None,None]*np.array([[1,-1],[-1,1]])
        other=truth[:,None] if mode!='rewrite' else truth[None]
        for k,z in row.items():
            if k in ('initial','matched'):
                z[:]=other
            elif k=='frame' and mode=='better':
                z[:]=-truth
            elif k=='uniform':
                z[:]=0
            else:
                z[:]=truth
    return score(m,cfg,rows,clips)


def score(m,cfg,rows,clips):
    measures,targets=group_scores(m,cfg,rows,clips)
    ref=values(m,rows,[*cfg['features'],'opus'])
    for k,d in ref.items():
        assert all(np.array_equal(measures[k][name],v) for name,v in d.items())
    n=5
    dev=dict(n=100,groups=14,seeds=20)
    result=estimate(cfg,[measures]*n,{t:[v]*n for t,v in targets.items()},dev)
    assert json.loads(json.dumps(result,allow_nan=False))==result
    for name,z in result['macro'].items():
        assert all(np.isclose(v,result['summary'][name][k]['mean']) for k,v in z.items())
    return result


def rejected(f):
    try:
        f()
    except AssertionError:
        return
    raise AssertionError('Unexpected acceptance')


def gates():
    from itertools import product
    for x,y,r in product((False,True),repeat=3):
        methods=dict(zip(MODELS,(x,y)))
        p={m:dict(codec='adaptive' if a else 'frame') for m,a in methods.items()}
        choice=route(p,dict(advance=r))
        assert choice['adaptive']==methods and choice['reference']==r
        b=choice['branch']
        assert (b in ('encoder','both'))==(x or y) and (b in ('reference','both'))==r
        assert (b=='stop')==(not (x or y or r))
        for m in MODELS:assert ('adaptive' in keys(p[m]['codec']))==methods[m]


def frozen_choices(streams):
    # Exercise both hash chains away from the real plan and every score.
    from itertools import product
    import tempfile
    from pathlib import Path
    from unittest.mock import patch
    import followup_design as fd
    import background_confirm as bc
    from sources import save
    parent=Path(os.environ.get('TMPDIR',str(fd.A/'build')))
    parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        base=Path(directory)
        for i,(q,d,r) in enumerate(product((False,True),repeat=3)):
            root=base/str(i)
            root.mkdir()
            keys=('LOCK','PILOT','CALIBRATION','ACTIVATION')
            config={k:root/getattr(fd,k).name for k in keys}
            other=dict(CHOICE=config['CALIBRATION'],OTHER=config['LOCK'],CONFIRM=root/bc.CONFIRM.name)
            with patch.multiple(fd,**config),patch.multiple(bc,**other),patch.object(fd,'validate',return_value=streams):
                picks=dict(qwen=q,dasheng=d)
                save(fd.PILOT,{m:dict(reader='rebind' if m=='qwen' else 'direct',
                         codec='adaptive' if flag else 'frame') for m,flag in picks.items()})
                save(fd.CALIBRATION,dict(advance=r))
                save(fd.ACTIVATION,fd.decision_record())
                if not (q or d or r):
                    try:fd.design()
                    except RuntimeError:continue
                    raise AssertionError('Both gates closed but new scoring allowed')
                save(fd.LOCK,fd.design())
                if r:save(bc.CONFIRM,bc.design())
                assert fd.stamp()
                if r:assert bc.lock()[0]['methods']==['frame','rewrite','opus']+(['adaptive'] if q else [])
                save(fd.CALIBRATION,dict(advance=not r))
                rejected(fd.check_gates)


def main():
    gates()
    frozen_choices(validate())
    source=list(groups())
    assert len(source)==192
    assert len(set(c['wave'] for _,v in source for c in v))==768
    for m in ('qwen','dasheng'):
        for k in ('frame','adaptive'):
            cfg=spec(m,k)
            for seed in range(3):
                rows,clips=example(m,cfg,seed)
                r=score(m,cfg,rows,clips)
                if k=='frame':assert not r['checks']['groups']['repair']
                if 'initial' in rows[0]:
                    rows[0]['initial'][0,2,2,0,0]+=1
                    rejected(lambda:group_scores(m,cfg,rows,clips))
        for mode in ('better','same','rewrite'):
            result=exact(m,mode)
            s=result['summary']
            assert s['adaptive']['match_pair']['mean']==s['matched']['match_pair']['mean']==100.
            assert s['matched']['redirect_pair']['mean']==(100. if mode=='rewrite' else 0.)
            assert s['uniform']['redirect_pair']['mean']==0.
            for ci in KINDS:
                d=result['checks'][ci]
                assert d['within_five_of_opus'] and not d['beats_opus']
                assert d['pass_policy']==d['pass_opus']==(mode!='rewrite')
                assert d['changes_failure']==d['repair']==(mode=='better')
                assert d['above_uniform']
    print('Follow-up. Agreement with independent counts and pilot scoring, exact controls, ties, both branches and both models passed.')


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    main()
