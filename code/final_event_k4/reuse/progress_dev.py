"""Development screen on 128 older recordings using their original feature hashes."""
from pathlib import Path
import os
import sys
import numpy as np
from worker import A,C
from design import MODELS,read,save,sha
from sources import digest
import adaptive as ad
import progressive as pc

FILE=A/'progress_dev.json'
PROGRAMS=('PROGRESSIVE.md','progressive.py','test_progressive.py','progress_dev.py','adaptive.py','adaptive_error.py')
SMALL=pc.DIVISORS[:-1]
WIDTHS={'qwen':4096,'dasheng':3584}


def plan(m):
    return dict(model=m,code={f:sha(A/f) for f in PROGRAMS},prior=sha(A/m/'adaptive_error_rows.json'))


def profile(v):
    gains=pc.objective(v)
    out={}
    for div,_,end in pc.stages(v):
        got=sum(int(gains[i,b]) for i,b in enumerate(end))
        if div==1:ceiling=got
        else:
            _,ceiling=pc.best(v,v.room(div),gains,(0,)*len(v.bits))
        assert 0<got<=ceiling
        out[str(div)]=dict(bits=list(end),units=got,ceiling=ceiling,gap=1.-got/ceiling)
    return out


def measure(m):
    from adaptive_error import qwen
    import torch
    space=None
    if m=='qwen':
        p=Path(os.environ.get('REUSE_QWEN_DIR',os.environ.get('MAI_MODEL_DIR','/tmp2/b12902071/m_final/model')))
        space=qwen(p)
    base=C/'features'/m/'dev'
    earlier=read(A/m/'adaptive_error_rows.json')['rows']
    meta=read(base/'complete.json')['records']
    results=[]
    for i,prior in enumerate(earlier):
        f=base/f'{i}.pt'
        assert i==prior['index'] and sha(f)==prior['feature']==meta[str(i)]['sha256']
        vec=torch.load(f,map_location='cpu',weights_only=True)
        assert vec.dtype==torch.bfloat16
        x=vec.float().numpy()
        d=x.shape[1]
        full=ad.encode(x,space)
        assert digest(full)==prior['adaptive']['sha'] and len(full)==8*d
        energy=float(np.sum(x*x,dtype=np.float64))
        def loss(z):
            y=torch.from_numpy(z).bfloat16().float().numpy()
            return float(np.sum((x-y)**2,dtype=np.float64)/energy)
        ref=ad.decode(full,space)
        assert loss(ref)==prior['adaptive']['relative']
        row=dict(index=i,feature=sha(f),wave=prior['source'],full=digest(full),loss=loss(ref))
        variants={}
        for name in pc.TAGS:
            stream=pc.permute(full,d,name)
            assert pc.original(stream,d)==full
            assert pc.decode(stream,space).tobytes()==ref.tobytes()
            head=pc.header(stream,d)
            budgets={}
            for j in SMALL:
                short=stream[:len(stream)//j]
                y=pc.decode(short,space)
                info=pc.describe(short,d)
                budgets[str(j)]=dict(sha=digest(short),rank=info['rank'],cost=len(short),error=loss(y),
                    spare=info['unused_bits'],widths=info['widths'])
            variants[name]=dict(sha=digest(stream),inverse=digest(pc.original(stream,d)),budgets=budgets)
            if name=='planes':row['schedule']=profile(head)
        direct={}
        for j in SMALL:
            fresh=ad.encode(x,space,divisor=j)
            assert len(fresh)==len(full)//j
            direct[str(j)]=dict(sha=digest(fresh),error=loss(ad.decode(fresh,space)),
                                rank=ad.layout(fresh,d)[0]['rank'],cost=len(fresh))
        results.append(dict(**row,formats=variants,fresh=direct))
        if (i+1)%32==0:print(m,i+1,'exact inversions',flush=True)
    save(A/m/'progress_errors.json',dict(plan=plan(m),rows=results))


def validate(m):
    f=A/m/'progress_errors.json'
    log=read(f)
    assert log['plan']==plan(m)
    prior=read(A/m/'adaptive_error_rows.json')['rows']
    rows=log['rows']
    d=WIDTHS[m]
    assert len(rows)==len(prior)==128
    means={}
    for j in SMALL:
        k=str(j)
        rates={name:[] for name in [*pc.TAGS,'fresh']}
        ranks={a:[] for a in rates}
        gaps=[]
        for i,(item,old) in enumerate(zip(rows,prior,strict=True)):
            assert i==item['index']==old['index'] and item['wave']==old['source']
            a=old['adaptive']
            assert item['feature']==old['feature'] and item['full']==a['sha'] and item['loss']==a['relative']
            for name in rates:
                if name=='fresh':v=item['fresh'][k]
                else:
                    z=item['formats'][name]
                    assert z['inverse']==item['full']
                    v=z['budgets'][k]
                    h=a['left'][0]-a['right'][0]
                    cost=sum(v['widths'])*(a['frames']+a['axes'])+v['rank']*h*a['frames']
                    assert cost+8*(6+3*a['rank'])+v['spare']==8*v['cost'] and v['spare']>=0
                    assert sum(b>0 for b in v['widths'])==v['rank']
                    assert all(0<=n<=b for n,b in zip(v['widths'],a['right'],strict=True))
                    if name=='whole':assert all(n in (0,b) for n,b in zip(v['widths'],a['right']))
                assert len(v['sha'])==64 and v['cost']*j==8*d and np.isfinite(v['error'])
                rates[name].append(v['error'])
                ranks[name].append(v['rank'])
            cell=item['schedule'][k]
            assert cell['bits']==item['formats']['planes']['budgets'][k]['widths']
            assert all(p<=q for p,q in zip(cell['bits'],item['schedule'][str(j//2)]['bits'],strict=True))
            assert item['schedule']['1']['bits']==a['right']
            assert 0<cell['units']<=cell['ceiling'] and cell['gap']==1.-cell['units']/cell['ceiling']
            gaps.append(cell['gap'])
        mean={name:float(np.mean(vals)) for name,vals in rates.items()}
        means[k]=dict(loss=mean,rank={name:float(np.mean(vals)) for name,vals in ranks.items()},
                      gap=float(np.mean(gaps)),optimal=sum(q==0. for q in gaps),maximum=max(gaps))
        print(m,d*8//j,'relative squared error (%)', {key:round(v*100,4) for key,v in mean.items()},
              'free optimum',means[k]['optimal'],'/128')
    check=means['2']['loss']
    return dict(source=sha(f),means=means,passed=check['planes']<check['whole'])


if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    out={}
    for m in MODELS:
        if '--measure' in sys.argv:measure(m)
        out[m]=validate(m)
    advance=all(row['passed'] for row in out.values())
    save(FILE,dict(models=out,advance=advance))
    print('Behavioral screen',advance)
