"""Decompose the same two affirmative logits. This is an exploratory diagnostic."""
from pathlib import Path
import gzip
import json
import sys

import numpy as np
from design import MODELS, read, save, sha

D=Path(__file__).resolve().parent


def margin(logits,t):
    yes,no = logits[f"canonical/{t}/0"]
    rev_no,rev_yes = logits[f"canonical/{t}/1"]
    return ((yes-no)+(rev_yes-rev_no))/2


def stats(c,item,s):
    b=(s["w"] & 2) ^ 2
    positive=2*c["bits"][b]-1
    donor=1-2*c["bits"][s["w"]]
    common,contrast={},{}
    out={}
    for k,l in dict(full=item["full"],**s["logits"]).items():
        a,v=margin(l,b),margin(l,b+1)
        common[k]=(a+v)/2
        contrast[k]=(a-v)/2
        assert common[k]+contrast[k]==a and common[k]-contrast[k]==v
        out[k+"_rank"]=.5+.5*np.sign(positive*contrast[k])
        out[k+"_tie"]=float(contrast[k]==0)
        identity=[]
        for o in (0,1):
            first,second=l[f"identity/{b}/{o}"]
            identity.append(((second>first)==bool(o))==bool(c["bits"][b]))
        out[k+"_direct"]=sum(identity)/2
    for name,scores in (("common",common),("contrast",contrast)):
        for arm in ("edit","sham"):
            out[arm+"_"+name]=abs(scores[arm]-scores["original"])
    out["magnitude_gap"]=out["edit_common"]-out["edit_contrast"]
    out["toward_donor"]=donor*(common["edit"]-common["sham"])
    out["toward_target"]=positive*(contrast["edit"]-contrast["sham"])
    out["rank_gain"]=out["original_rank"]-out["original_direct"]
    out["rank_change"]=out["edit_rank"]-out["original_rank"]
    for arm in ("original","edit","sham","center"):
        out[arm+"_ridge_both"]=int(all((s["ridge"][str(t)][arm]>0)==bool(c["bits"][t])
                                         for t in (b,b+1))) if len(s["ridge"])==2 else np.nan
    return out


def summarize(model):
    assert sha(D/"MARGINS.md")=="fe956fa0e3b2568020dc87def6f044fd7e635f28b9fed84f39350db567c6d99f"
    info=read(D/"design.json")
    clips={c["path"]:c for c in info["clips"]}
    result={}
    for domain,n in (("ESC",32),("Urban",40)):
        groups=[]
        meta=read(D/model/"complete.json")
        assert meta["design"]==sha(D/"design.json")
        for g in range(n):
            f=D/model/f"{domain}-{g:02d}.json.gz"
            assert sha(f)==meta["groups"][f.name]
            items=json.loads(gzip.decompress(f.read_bytes()))["clips"]
            group=[stats(clips[c["path"]],c,s) for c in items for s in c["states"]]
            assert len(group)==48
            groups.append(group)
        keys=list(groups[0][0])
        arr=np.array([[[r[k] for k in keys] for r in rows] for rows in groups])
        rng=np.random.default_rng(20261212)
        size=32 if domain=="ESC" else 4
        w=np.hstack([rng.multinomial(size,[1/size]*size,10000) for _ in range(n//size)])
        est={}
        for j,k in enumerate(keys):
            val=arr[:,:,j]
            counts=np.isfinite(val).sum(axis=1)
            total=np.nansum(val,axis=1)
            if not counts.sum():
                est[k]=None
                continue
            denom=w@counts
            valid=denom>0
            assert valid.all()
            interval=np.quantile((w@total)/denom,[.025,.975])
            est[k]=[float(total.sum()/counts.sum()),*interval.tolist()]
        hist=read(D/model/"summary.json")[domain]["estimates"]
        for arm in ("full","original","edit","sham"):
            np.testing.assert_allclose(est[arm+"_direct"],hist[arm+"_identity"],atol=1e-11)
        result[domain]=dict(estimates=est,states=n*48,paired_probes=int(np.isfinite(arr[:,:,-1]).sum()))
        print(model,domain,result[domain]["paired_probes"])
        for k,v in est.items():
            print(k, [round(x,4) for x in v] if v else "out of vocabulary")
    save(D/model/"margins.json",result)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Checks require Python assertions enabled")
    for model in (sys.argv[1:] or MODELS):
        summarize(model)
