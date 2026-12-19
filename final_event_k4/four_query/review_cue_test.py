"""Independent grid checks. Requires only NumPy and the archived scores."""
from pathlib import Path
import itertools
import sys
import numpy as np
from review_cues import gain,grids,discovery,MODELS,SEEDS,HERE
from budget_design import read
from cohorts import get_scores


def direct(z):
    """Scalar enumeration, including both writing alternatives, using no stored rate."""
    counts=np.zeros(20,dtype=np.float64)
    for target in range(4):
        prior=[2,3] if target<2 else [0,1]
        def present(i,t):
            return t in ((0,2),(0,3),(1,2),(1,3))[i]
        for earlier in prior:
            i,j=[v for v in range(4) if present(v,earlier)]
            assert present(i,target)!=present(j,target)
            for layout in range(2):
                extreme=False
                flag_f=flag_r=repeat=opposite=single=0
                for clip in (i,j):
                    relation=[z[clip,t,w+1,layout]==present(clip,u)
                              for t in (target,target^1) for w,u in enumerate(prior)]
                    flag_f+=all(relation)
                    flag_r+=not any(relation)
                    for w,u in enumerate(prior):
                        decision=z[clip,target,w+1,layout]
                        repeat+=int(decision==z[clip,u,0,layout])
                        opposite+=int(decision==z[clip,u,0,1-layout])
                        single+=int(decision==present(clip,target))
                    extreme=extreme or len(set(relation))==1
                counts[15:]+=[flag_f,flag_r,repeat/2,opposite/2,single/2]
                invariant=all(z[c,target,1,layout]==z[c,target,2,layout] for c in (i,j))
                kind=0 if extreme else (1 if invariant else 2)
                assert not (extreme and invariant)
                def good(w):
                    return all(z[c,target,w,layout]==present(c,target) for c in (i,j))
                oracle=all(any(z[c,target,u,layout]==present(c,target) for u in (1,2)) for c in (i,j))
                for w in (1,2):
                    current=good(0)
                    old=good(w)
                    change=int(current)-int(old)
                    counts[:4]+=[current,old,change,change*int(not extreme)]
                    counts[4+kind]+=1
                    counts[7+kind]+=change
                    counts[10:15]+=[oracle,int(current)-int(oracle),int(oracle)-int(old),
                                  current and not oracle,oracle and not current]
    return counts/32


def check(z):
    result=gain(z[:,None])
    keys=("M","P","gain","outside","rate_E","rate_I","rate_B","gain_E","gain_I","gain_B",
          "oracle","vs_oracle","oracle_minus_P","won_oracle","lost_oracle",
          "F","R","repeat","repeat_reverse_layout","single")
    truth=np.stack([direct(row) for row in z])
    found=np.stack([result[k][:,0] for k in keys],1)
    assert np.array_equal(truth,found)


def exhaustive():
    # 2 clips x 2 current stems x 3 cues. Repeat/complement to cover both
    # layouts, both earlier sources and the two slot orders with the same code.
    table=np.array(list(itertools.product([False,True],repeat=12))).reshape(-1,2,2,3)
    z=np.zeros((4096,4,4,3,2),dtype=bool)
    z[:,0:2,2:,:,0]=table
    z[:,2:4,2:,:,0]=~table
    z[:,::2,0:2,:,0]=table
    z[:,1::2,0:2,:,0]=~table
    z[...,1]=~z[...,0]
    check(z)
    print("4096 binary cue configurations matched a scalar enumeration")
    # A counterexample with no detectable direction and a full one-unit cue loss.
    perfect=np.array([[True,False,True,False],[True,False,False,True],
                      [False,True,True,False],[False,True,False,True]])
    z=np.ones((1,1,4,4,3,2),bool)
    z[0,0,:,:,0,:]=perfect[:,:,None]
    r=gain(z)
    assert r["S"].item()==r["rate_E"].item()==0 and r["rate_I"].item()==r["gain_I"].item()==1
    # With exactly the same older answers, an incorrect diagonal makes the gain zero.
    original=z.copy()
    z[0,0,:,:,0,:]=~perfect[:,:,None]
    r=gain(z)
    assert r["S"].item()==r["rate_E"].item()==r["gain"].item()==0
    # With the same perfect diagonal and no direction, earlier decisions can
    # instead be perfect. These examples span the allowed [M - 1, M] interval.
    z=original
    z[:,:,:,:,1:,:]=z[:,:,:,:,:1,:]
    r=gain(z)
    assert not r["S"].item() and r["M"].item()==r["P"].item()==1
    z[0,0,:,:,0,:]=~perfect[:,:,None]
    r=gain(z)
    assert r["S"].item()==0 and r["rate_I"].item()==1 and r["gain_I"].item()==-1


def actual(m,data):
    for condition,raw in data.items():
        z=grids(raw,condition)
        check(z.reshape(-1,4,4,3,2))


if __name__=="__main__":
    assert __debug__
    exhaustive()
    discovery()
    for model in MODELS:
        stored,meta=get_scores(HERE/f"evidence/{model}-fresh.npz")
        actual(model,{"matched":stored["matched"],"fixed":stored["fixed"],"cued":stored["intervention"]})
        if "--complete" in sys.argv:
            from review_lock import check_scores
            for split in ("discovery","confirmation"):
                fields,_=check_scores(model,split)
                actual(model,fields)
    print("Independent cue counts and signed net gains verified.")
