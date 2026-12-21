"""Paired secondary estimates from the registered rates and the Opus comparison."""
import sys,os,json,gzip
import numpy as np
from worker import A,K,D,C
from design import locked,MODELS,read,sha,save
# The existing assignment study also has a module named analyze. Load this one explicitly.
import importlib.util
spec=importlib.util.spec_from_file_location('reuse_analysis',str(A/'analyze.py'))
mainstudy=importlib.util.module_from_spec(spec)
spec.loader.exec_module(mainstudy)
from metrics import arms,independent,summarize,pred
from rates import DIVISORS,capacity
from measures import avg


def read_group(folder,info,key,clips):
    path=folder/(key+'.json.gz')
    assert sha(path)==info['files'][path.name]
    row=json.loads(gzip.decompress(path.read_bytes()))
    assert row['key']==key and row['job']==info['job']
    assert [r['source'] for r in row['clips']]==[c['wave'] for c in clips]
    return [r['answers'] for r in row['clips']]


def estimate(model,tag,conf):
    root=A/model
    width=read(root/'frame_pca.json')['width']
    src={'rates':root/'rates.json','opus':A/'streams.json'}
    info={}
    for name,file in src.items():
        meta=read(root/('control_'+name)/'complete.json')
        job=meta['job']
        assert job['lock']==tag and job['method']==name and job['model']==model and job['source']==sha(file)
        assert job['code']==sha(A/'controls.py') and job['reader']==sha(A/'reader.py')
        info[name]=meta
    assert sha(A/'rates.py')==read(src['rates'])['constructor']
    opus=read(src['opus'])
    assert sha(A/'streams.py')==opus['constructor']
    flow=conf['choices'][model]['method']
    rows=[]
    sizes=[]
    frames={}
    repeat=[]
    keys=[]
    for key,clips,enc,dec in mainstudy.trials(model,conf,tag):
        if clips[0]['tag']!='familiar':continue
        keys.append(key)
        srcs=clips[::2]
        base=arms(enc[::2],dec[::2])
        outcomes=dict(matched=base['matched'],q4_rebind=base['rebind'],q4_direct=base['direct'],
                      raw_rebind=base['rewrite'],raw_direct=base['full'])
        for name,meta in info.items():
            cols=read_group(root/('control_'+name),meta,key,srcs)
            for mode in cols[0]:
                frames.setdefault(mode,[]).extend(c[mode]['frames'] for c in cols)
                for method in ('rebind','direct'):
                    grid=np.stack([c[mode][method] for c in cols])
                    z=independent(grid.swapaxes(0,1) if method=='rebind' else grid[None])
                    outcomes[mode+'_'+method]=z
        repeated=pred(outcomes['pool4_direct'])[:,:,0]
        original=pred(base['pool4'])[:,:,0]
        repeat.append((int(np.sum(repeated!=original)),original.size))
        sizes.extend(r[model]['size'] for r in opus['manifest'][key].values())
        sample={}
        for k,v in outcomes.items():
            ref=outcomes['raw_direct' if k.endswith('direct') else 'raw_rebind']
            vals=summarize(v,ref)
            sample[k]={m:vals[m] for m in ('match_pair','redirect','redirect_pair','both_correct','agree_rewrite')}
        rows.append(sample)
    assert len(rows)==80 and len(sizes)==320 and max(sizes)<=8*width
    draw=mainstudy.Draws(len(rows),conf['bootstrap'])
    data={a:{k:np.stack([r[a][k] for r in rows]) for k in rows[0][a]} for a in rows[0]}
    table={a:{k:draw.estimate(arr) for k,arr in v.items()} for a,v in data.items()}
    differences={}
    for method in ('rebind','direct'):
        ref='q4_'+method
        for mode in ('raw','opus','pool4','div2','div4','div8'):
            other=mode+'_'+method
            for a,b in ((ref,other),(other,'matched')):
                differences[a+'-'+b]={k:draw.estimate(data[a][k]-data[b][k]) for k in
                                        ('match_pair','redirect_pair','redirect','both_correct')}
    match=read(root/'results.json')['conditions']['familiar_seq']
    for our,their in [('q4_rebind','rebind'),('q4_direct','direct'),('raw_rebind','rewrite'),('raw_direct','full')]:
        assert np.allclose(table[our]['redirect_pair']['groups'],match['summary'][their]['redirect_pair']['groups'])
    out=dict(policy=flow,model=model,lock=tag,n=len(rows),keys=keys,intervals='source groups and crossed',
        sizes=dict(q4=8*width,pool4=8*width,**{'div'+str(v):capacity(width,v) for v in DIVISORS},
                   opus=dict(min=min(sizes),mean=float(np.mean(sizes)),max=max(sizes),cap=8*width)),
        frames={k:sorted(set(z)) for k,z in frames.items()},summary=table,contrasts=differences,
        pooled_replication=dict(mismatches=sum(x for x,_ in repeat),total=sum(x for _,x in repeat)),
        fraction_fields='percent / percentage points',agreement='against the same read rule on full uncompressed features')
    save(root/'controls.json',out)
    print(model,flow,'pooled check',out['pooled_replication'])
    for m in ('raw','opus','q4','div2','div4','div8','pool4'):
        print(m,*[round(table[m+'_'+policy]['redirect_pair']['mean'],2) for policy in ('direct','rebind')])
    print('4bit minus Opus',differences[f'q4_{flow}-opus_{flow}']['redirect_pair'])
if __name__=='__main__':
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    tag=locked()
    for m in MODELS:estimate(m,tag,read(A/'lock.json'))
