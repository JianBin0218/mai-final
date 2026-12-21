"""Decompose a paired cue substitution into signed, remaining and invariant cases.

CPU only. One result row per quartet and fit survives until resampling. No truth
from the current answer is used to assign an earlier response to a stratum.
"""
import numpy as np
from budget_design import SEEDS,HERE,OUT,PROTOCOL,read,sha,freeze
from measures import BITS,OTHER,behavioral
from rates import resampling,GROUP_SEED,FIT_SEED
from cohorts import get_scores
from review_scope import oracle_terms

MODELS=("qwen","dasheng")
CONDITIONS=("matched","equal","selected","cued","tuned")
B=20000
INDEPENDENT=2026122005


def grids(values,condition):
    """Select the diagonal and both valid earlier rows for each target and layout.

    Values leading dimensions are group, seed, mixture. Last two are layout, letter.
    Return group, seed, mixture, current stem, cue (current/earlier0/earlier1), layout.
    """
    assert np.isfinite(values).all() and values.shape[:2]==(len(values),len(SEEDS))
    if condition in ("cued","tuned"):
        assert values.shape[2:5] in ((4,4,3),(4,4,5)) and values.shape[5:]==(2,2)
        chosen=values[:,:,:,:,:3]
    elif condition=="fixed":
        assert values.shape[2:]==(4,4,2,2)
        chosen=np.repeat(values[:,:,:,:,None,...],3,axis=4)
    else:
        assert condition in CONDITIONS and values.shape[2:]==(4,4,4,2,2)
        chosen=np.stack([values[:,:,:,[t,*OTHER[t]],t] for t in range(4)],axis=3)
    assert chosen.shape[2:]==(4,4,3,2,2)
    return chosen.argmax(-1)==np.array([0,1])


def gain(z):
    """Use binary decisions. Class masks are shared over the two earlier cues."""
    assert z.shape[2:]==(4,4,3,2) and z.dtype==np.bool_
    fields={}
    def put(key,x):
        fields.setdefault(key,[]).append(x.astype(np.float64))
    shape=z.shape[:2]
    for start in (0,2):
        target=slice(start,start+2)
        previous=slice(2-start,4-start)
        # Each 2 x 2 grid has current targets on its first axis, earlier cues on its second.
        v=z[:,:,:,target,1:]
        row_label=BITS[:,previous][None,None,:,None,:,None]
        same=v==row_label
        F=same.all((3,4))
        R=(~same).all((3,4))
        put("F",F)
        put("R",R)
        put("S",F.astype(float)-R)
        own=z[:,:,:,previous,0]
        put("repeat",v==own[:,:,:,None,:,:])
        put("repeat_reverse_layout",v==own[:,:,:,None,:,::-1])
        put("single",v==BITS[:,target][None,None,:,:,None,None])
        for i in range(4):
            j=i^(2 if start==0 else 1)
            if i>j:
                continue
            assert np.array_equal(BITS[i,previous],BITS[j,previous])
            assert np.all(BITS[i,target]!=BITS[j,target])
            early_pattern=F[:,:,i]|R[:,:,i]|F[:,:,j]|R[:,:,j]
            for t in range(start,start+2):
                left=z[:,:,i,t]
                right=z[:,:,j,t]
                hit=(left==BITS[i,t])&(right==BITS[j,t])
                earlier=hit[:,:,1:].mean(2)
                now=hit[:,:,0].astype(float)
                change=now-earlier
                same_cue=(left[:,:,1]==left[:,:,2])&(right[:,:,1]==right[:,:,2])
                assert not np.any(early_pattern&same_cue)
                masks={"E":early_pattern,"I":same_cue,"B":~early_pattern&~same_cue}
                assert np.all(sum(q.astype(int) for q in masks.values())==1)
                for name,val in oracle_terms(now,earlier,left[:,:,1:]==BITS[i,t],right[:,:,1:]==BITS[j,t],same_cue).items():
                    put(name,val)
                put("P",earlier)
                put("M",now)
                put("gain",change)
                put("outside",change*(~early_pattern))
                for k,mask in masks.items():
                    put(f"rate_{k}",mask)
                    put(f"gain_{k}",change*mask)
                    put(f"won_{k}",now*(1.-earlier)*mask)
                    put(f"lost_{k}",(1.-now)*earlier*mask)
    result={k:np.concatenate([v.reshape(*shape,-1) for v in val],axis=-1).mean(-1)
            for k,val in fields.items()}
    assert np.array_equal(result["gain"],result["M"]-result["P"])
    assert np.array_equal(result["gain"],result["vs_oracle"]+result["oracle_minus_P"])
    assert np.array_equal(result["vs_oracle"],result["won_oracle"]-result["lost_oracle"])
    assert np.array_equal(result["gain"],result["gain_E"]+result["outside"])
    assert np.array_equal(result["outside"],result["gain_B"]+result["gain_I"])
    assert np.all(result["F"]+result["R"]<=result["rate_E"])
    for k in "EBI":
        assert np.array_equal(result[f"gain_{k}"],result[f"won_{k}"]-result[f"lost_{k}"])
    return result


class Quartets:
    def __init__(self,n,fits):
        self.n=n
        self.fits=fits
        self.rows=resampling(n,GROUP_SEED)
        self.left=resampling(fits,FIT_SEED)
        self.other=resampling(fits,INDEPENDENT)

    def interval(self,v,reference=None):
        assert v.shape==(self.n,self.fits) and np.isfinite(v).all()
        delta=v if reference is None else v-reference
        means=self.rows@delta
        scale=100/(self.n*self.fits)
        def bounds(x):
            return np.percentile(x*scale,[2.5,97.5]).tolist()
        one=means.sum(1)
        two=(means*self.left).sum(1)
        out=dict(mean=float(delta.mean()*100),by_seed=(delta.mean(0)*100).tolist(),
                 groups=bounds(one),crossed=bounds(two))
        if reference is not None:
            # Change only the fit resampling of the second method.
            three=two+((self.rows@reference)*(self.left-self.other)).sum(1)
            out["independent"]=bounds(three)
        return out


def per_model(data,seed_selection=slice(None)):
    choices=(*CONDITIONS,"fixed")
    assert set(data)==set(choices)
    masks={k:gain(grids(data[k],k)) for k in choices}
    for method in ("matched","equal","selected"):
        raw=data[method]
        ref=behavioral(raw.reshape(-1,*raw.shape[2:]))
        for a,b in (("S","S"),("M","match_pair"),("P","redirect_pair"),("single","redirect")):
            assert np.array_equal(masks[method][a].ravel(),ref[b])
    fixed=masks["fixed"]
    assert (fixed["gain"]==0).all() and (fixed["S"]==0).all() and (fixed["rate_I"]==1).all()
    n,f=next(iter(fixed.values()))[:,seed_selection].shape
    q=Quartets(n,f)
    def estimate(x,y=None):
        return q.interval(x[:,seed_selection],None if y is None else y[:,seed_selection])
    outcome={}
    for name,v in masks.items():
        summary={k:estimate(x) for k,x in v.items()}
        if name!="fixed":
            for field in ("M","P","S"):
                summary[f"fixed_minus_{field}"]=estimate(fixed[field],v[field])
        if name in ("selected","equal"):
            for field in ("M","P","S","repeat"):
                summary[f"change_{field}"]=estimate(v[field],masks["matched"][field])
        outcome[name]=summary
    return outcome


def discovery():
    for m in MODELS:
        p=HERE/f"evidence/{m}-fresh.npz"
        data,_=get_scores(p)
        base=read(HERE/"results.json")["models"][m]["fresh"]["all"]["crossed"]
        q=Quartets(80,6)
        for key,kind in (("matched","matched"),("intervention","cued"),("fixed","fixed")):
            r=gain(grids(data[key],kind))
            mapping=dict(matched={"M":"matched_M","P":"matched_P"},fixed={"P":"P","M":"M"},
                         cued={"M":"current_P","P":"earlier_P","gain":"cue_vs_earlier"})[kind]
            for a,b in mapping.items():
                t=q.interval(r[a])
                np.testing.assert_allclose([t["mean"],*t["crossed"]],base[b],rtol=0,atol=1.e-9)
            print(m,kind,{k:round(t.mean()*100.,3) for k,t in r.items() if k in
                          ("M","P","gain","S","rate_I","gain_I","gain_B","gain_E","outside")})


def decide(models):
    def claim(method,term):
        return all(models[m]["all"][method][term][mode][0]>0 for m in MODELS for mode in ("groups","crossed"))
    rules={}
    for method in CONDITIONS:
        d={k:claim(method,k) for k in ("gain","outside","gain_I")}
        d["outside_joint"]=d["gain"] and d["outside"]
        d["invariant_joint"]=d["gain"] and d["gain_I"]
        for mode in ("groups","crossed","independent"):
            d[mode+"_repair"]=all(
                models[m]["all"][method]["fixed_minus_P"][mode][0]>0 and
                models[m]["all"][method]["fixed_minus_M"][mode][0]>=-5 and
                models[m]["all"]["fixed"]["single"]["groups" if mode=="groups" else "crossed"][0]>50
                for m in MODELS)
        d["repair"]=d["groups_repair"] and d["crossed_repair"]
        rules[method]=d
    return rules


def report():
    from review_lock import check_scores,verify
    verify("controlled")
    out=dict(protocol=PROTOCOL,models=list(MODELS),draws=B,group_seed=GROUP_SEED,
             fit_seed=FIT_SEED,second_fit_seed=INDEPENDENT,splits={})
    for split in ("discovery","confirmation"):
        models={}
        for m in MODELS:
            data,stamp=check_scores(m,split)
            models[m]=dict(scores=stamp,groups=len(data["fixed"]),all=per_model(data),
                           nonpilot=per_model(data,slice(1,None)))
        out["splits"][split]=dict(models=models,decisions=decide(models))
    return out


if __name__=="__main__":
    import sys
    if len(sys.argv)==1 or sys.argv[1]=="discovery":
        discovery()
    else:
        result=report()
        freeze(OUT/"controlled.json",result)
        for split,v in result["splits"].items():
            for m,r in v["models"].items():
                for method,t in r["all"].items():
                    print(split,m,method,*(f"{t[k]['mean']:.3f}" for k in ("M","P","S","gain","outside","gain_I")))
            print(split,v["decisions"])
