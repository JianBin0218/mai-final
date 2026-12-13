"""One order reversal per fresh STARSS23 parent, selected before language authoring."""
from collections import Counter
from hashlib import sha1,sha256
import itertools
import json
from pathlib import Path
import sys

import numpy as np

D=Path('final_event_k4/evidence_scope/order_control')
PRIOR=D.parent.parent/'context_transfer'
sys.path.insert(0,str(PRIOR.resolve()))
from source import NOUN, C, tree, seal

def order(key):
    return sha256(('AVSD-companion-2026/'+str(key)).encode()).hexdigest()


def main():
    old={r['parent'] for r in json.loads((PRIOR/'sources.json').read_text())['parents']}
    annotations={Path(v['path']).stem:v for split in ('train','valid','test') for v in tree('labels/'+split)}
    audios={Path(v['path']).stem:v for v in tree('original_audios')}
    counts=Counter();result=[];total=0
    for parent in sorted(set(annotations)-old,key=order):
        v=annotations[parent];p=C/'labels'/(parent+'.csv');raw=p.read_bytes()
        assert sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()==v['oid']
        labels=np.loadtxt(p,delimiter=',',ndmin=2)[:,:2].astype(int)
        active=np.zeros((labels[:,0].max()+1,13),bool)
        active[labels[:,0],labels[:,1]]=1
        windows=[active[i:i+120] for i in range(0,len(active)-119,20)]
        present=[set(np.flatnonzero(w.sum(0)>=5))&set(NOUN) for w in windows]
        onset=[{k:int(np.flatnonzero(w[:,k])[0]) for k in ks} for w,ks in zip(windows,present)]
        candidates=[]
        for i,j in itertools.combinations(range(len(windows)),2):
            if j-i<6:continue
            common=sorted(present[i]&present[j])
            for a,b in itertools.combinations(common,2):
                x,y=[(onset[n][a],onset[n][b]) for n in (i,j)]
                if min(*x,*y)<3 or max(*x,*y)>=110 or min(abs(x[0]-x[1]),abs(y[0]-y[1]))<5:continue
                if (x[0]-x[1])*(y[0]-y[1])>=0:continue
                for c in set(common)-{a,b}:
                    if any(s<={a,b,c} for s in ({0,1},{8,9},{3,11})):continue
                    candidates.append((i,j,a,b,c,x,y))
        total+=len(candidates)
        if not candidates:continue
        i,j,a,b,c,x,y=min(candidates,key=lambda row:(counts[row[2:4]], order((parent,*row))))
        counts[a,b]+=1
        result.append(dict(parent=parent,room=int(parent.split('_room')[1].split('_')[0]),
                           classes=[int(k) for k in (a,b,c)],terms=[NOUN[k] for k in (a,b,c)],
                           audio_path=audios[parent]['path'],source_sha256=audios[parent]['lfs']['oid'],
                           label_path=v['path'],label_git=v['oid'],clips=[
                              dict(start=2*n,onsets_100ms=times,a_before_b=times[0]<times[1]) for n,times in ((i,x),(j,y))]))
    assert not old.intersection(r['parent'] for r in result)
    assert all(len({z['a_before_b'] for z in r['clips']})==2 for r in result)
    seal(D/'pairs.json',result)
    print('Pairs:',len(result),'rooms:',len({r['room'] for r in result}),'event pair types:',len(counts),'eligible assignments:',total)


if __name__=='__main__':main()
