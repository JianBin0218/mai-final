"""Development metrics. Quantify the loss from compressing before conditioning the memory."""
from potential import old,as_independent,behavioral,D,sha,read,save
import gzip,json,numpy as np
from pathlib import Path
import sys
A=Path('final_event_k4/reuse')

def report(model,name='pilot'):
    root=A/model/name
    info=read(root/'complete.json')
    groups=[]
    for i in range(len(info['files'])):
        f=root/f'{i:02d}.json.gz'
        assert sha(f)==info['files'][f.name]
        cells=json.loads(gzip.decompress(f.read_bytes()))['clips']
        baseline=old(model,i)
        scores={k:behavioral(z[:1]) for k,z in baseline.items()}
        if 'seed' in info and info['seed']==17:
            late_ref=baseline['late_full'][:1]
            target=(late_ref[...,1]>late_ref[...,0])
        for mode,row in cells[0].items():
            for method in ['late','direct']:
                if method not in row: continue
                x=as_independent(np.array([c[mode][method] for c in cells])[None])
                values=behavioral(x)
                if 'seed' in info and info['seed']==17:
                    values['agree_ref']=[np.mean((x[...,1]>x[...,0])==target)]
                scores[mode+'_'+method]=values
        groups.append(scores)
    print(model,name,len(groups),'development groups')
    print('Method                        Single    Pair   Delta  Both-correct  Agree')
    numbers={}
    for key in groups[0]:
        all_scores={k:float(np.mean([s[key][k] for s in groups])) for k in groups[0][key]}
        numbers[key]=all_scores
        base=numbers.get('late_full',all_scores)
        print(f'{key:<28}',*(f'{100*x:7.2f}' for x in [all_scores['redirect'],all_scores['redirect_pair'],
                    all_scores['redirect_pair']-base['redirect_pair'],all_scores['both_correct'],all_scores.get('agree_ref',float('nan'))]))
    save(A/model/(name+'_dev.json'),numbers)

if __name__=='__main__':
    report(*sys.argv[1:])
