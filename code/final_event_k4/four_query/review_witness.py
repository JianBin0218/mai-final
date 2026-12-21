"""Find an illustrative pair in the already evaluated 80 discovery quartets.

Rank by the smaller count across readers, then the total. This post hoc
example has no role in defining a threshold or selecting a new test case.
"""
from review_cues import MODELS,SEEDS,HERE,OUT,grids,get_scores,freeze
from review_lock import Q,manifest
from measures import BITS,OTHER
import numpy as np


def witness():
    files=manifest("discovery")
    predictions={}
    scores={}
    for m in MODELS:
        data,record=get_scores(Q/f"{m}-fresh.npz")
        scores[m]=record["scores"]
        predictions[m]=grids(data["intervention"],"cued")
    blocks=[]
    for g in range(80):
        for t in range(4):
            for i in range(4):
                j=i^(2 if t<2 else 1)
                if not BITS[i,t]:
                    continue
                assert not BITS[j,t]
                counts=[]
                detail={}
                for m,p in predictions.items():
                    first=p[g,:,i,t]
                    second=p[g,:,j,t]
                    current=first[:,0]&~second[:,0]
                    locked=(first[:,1]==first[:,2])&(second[:,1]==second[:,2])&(first[:,1]==second[:,1])
                    counts.append(int((locked&current).sum()))
                    # Order is fit, layout, cue (current, earlier 1, earlier 2), recording.
                    detail[m]=np.stack((first,second),-1).transpose(0,2,1,3)
                blocks.append((min(counts),sum(counts),g,t,i,j,counts,detail))
    assert len(blocks)==640
    best=max(blocks,key=lambda r:r[:2])
    assert sum(b[:2]==best[:2] for b in blocks)==1
    _,_,g,t,i,j,counts,detail=best
    stems=files[g*4]["stems"]
    cues=[t,*map(int,OTHER[t])]
    assert g==10 and t==2 and (i,j)==(2,3)
    assert stems==["Can you hear someone breathing?","Can you hear someone laughing?",
                   "Can you hear knocking on a door?","Can you hear people clapping?"]
    assert np.array_equal(BITS[[i,j]][:,cues],[[1,0,1],[0,0,1]])
    # First seed, yes in position A. Check the two answer rows literally.
    assert SEEDS[0]==17 and counts==[8,10]
    assert np.array_equal(detail["qwen"][0,0],[[1,0],[0,0],[0,0]])
    assert np.array_equal(detail["dasheng"][0,0],[[1,0],[1,1],[1,1]])
    return dict(scores=scores,groups=80,candidates=len(blocks),group_index=g,clips=[i,j],target=t,
                stems=stems,truth=BITS[[i,j]].astype(int).tolist(),seeds=list(SEEDS),cues=cues,
                examples_per_reader=len(SEEDS)*2,counts=dict(zip(MODELS,counts)),
                decisions={m:v.astype(int).tolist() for m,v in detail.items()})


if __name__=="__main__":
    assert __debug__
    result=witness()
    freeze(OUT/"witness.json",result)
    print(result["group_index"],result["stems"],result["counts"])
