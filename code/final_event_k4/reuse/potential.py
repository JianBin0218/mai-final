"""Use only previously disclosed logits. Quantify the target for late question binding."""
import gzip,json,hashlib,sys
from pathlib import Path
import numpy as np
D=Path('final_event_k4/coupling')
sys.path.insert(0,str(D))
from measures import behavioral,W
from pairing import MODELS,SEEDS,sha,read,save

def as_independent(score):
    # same record for every initial question. Shape is seed x mixture x question x layout x logit.
    return np.repeat(score[:,:,None],4,axis=2)

def old(model,group,tag='FSD',timing='seq'):
    root=D/model/'test'
    path=root/f'{tag}-{group:02}.json.gz'
    assert sha(path)==read(root/'complete.json')['files'][path.name]
    rows=json.loads(gzip.decompress(path.read_bytes()))
    assert rows['model']==model and rows['tag']==tag and rows['group']==group
    clips=rows['clips'][int(timing=='overlap')::2]
    assert len(clips)==4 and all(c['path'].endswith(timing+'.wav') for c in clips)
    result=dict(full=as_independent(np.array([c['full'][0] for c in clips])[None]))
    for arm in ('matched','balanced','blind'):
        assert all([s['seed'] for s in c['policy'][arm]]==list(SEEDS) for c in clips)
        result[arm]=np.array([[s['core'] for s in c['policy'][arm]] for c in clips]).swapaxes(0,1)
    result['late_full']=as_independent(result['matched'][:,:,W,W])
    assert np.array_equal(behavioral(result['late_full'])['match_pair'],behavioral(result['matched'])['match_pair'])
    return result

def main():
    out={}
    for model in MODELS:
        out[model]={}
        for timing in ('seq','overlap'):
            by_group=[{n:behavioral(x) for n,x in old(model,g,timing=timing).items()} for g in range(64)]
            table={n:{k:float(np.mean([v[n][k] for v in by_group])) for k in
                ('match','match_pair','redirect','redirect_pair','both_correct','S')} for n in by_group[0]}
            out[model][timing]=table
            for n,row in table.items(): print(model,timing,n,*[round(x*100,2) for x in row.values()])
    save(Path(__file__).with_name('potential.json'),out)

if __name__=='__main__':main()
