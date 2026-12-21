"""Offline statistical analysis for mixed training and cue substitution.

Work with per-target paired decisions. One resampled row is a whole quartet.
A fit contributes its own decisions, never a vote in an ensemble.
"""
from functools import lru_cache
import sys

import numpy as np

from mix_design import ROOT, OUT, SEEDS, GRID, MODELS, arm, read, sha, freeze, get_scores
from mix_metrics import recount, labels, by_name, identification, inverse_frequency
from mix_lock import locked, results, LOCK
from mix_frontier import check as frontier
from rates import resampling, B, GROUP_SEED, FIT_SEED
from review_cues import INDEPENDENT

FIELDS=("M","P","original_single","single","S","repeat","gain","rate_E","rate_B","rate_I",
        "gain_E","gain_B","gain_I","outside","D","q","certificate","won_I","lost_I",
        "oracle","vs_oracle")
CUES=("gain","outside","gain_I","D","q","certificate")
ROLES=[(k,arm(k)) for k in GRID]
PAIRINGS=("groups","paired","independent")


def point(x):
    return round(float(100*x),10)


def ci(x):
    return np.round(100*np.percentile(x,[2.5,97.5]),10).tolist()


@lru_cache(maxsize=12)
def draws(n,seed):
    z=resampling(n,seed)
    z.flags.writeable=False
    return z


class Design:
    def __init__(self, names, fits, weight=False):
        self.names=names
        self.n=len(names)
        self.fits=fits
        self.w=inverse_frequency(names) if weight else np.ones((len(names),4))
        self.g=draws(len(names),GROUP_SEED)
        self.l=draws(fits,FIT_SEED)
        self.r=draws(fits,INDEPENDENT)
        self.mass=self.g@self.w.sum(1)
        assert (self.mass>0).all()

    def samples(self, x):
        assert x.shape==(self.n,4,self.fits) and np.isfinite(x).all()
        totals=(self.w[:,:,None]*x).sum(1)
        return totals.sum(0)/self.w.sum(),self.g@totals

    def contrast(self,x,y=None):
        p,a=self.samples(x)
        if y is not None:
            q,b=self.samples(y)
            p=p-q
            a=a-b
        size=self.mass*self.fits
        one=a.sum(1)
        two=(a*self.l).sum(1)
        delta=dict(mean=point(p.mean()),by_seed=np.round(p*100,10).tolist(),
                   groups=ci(one/size),paired=ci(two/size))
        if y is not None:
            independent=two+((self.l-self.r)*b).sum(1)
            delta["independent"]=ci(independent/size)
        return delta


def compare(draw, a, b, same):
    metrics={k:draw.contrast(a[k],b[k]) for k in ("M","P","single")}
    metrics["level"]=draw.contrast(a["single"])
    relevant="paired" if same else "independent"
    rules={}
    for kind in PAIRINGS:
        checks=dict(M=metrics["M"][kind][0]>=-5, P=metrics["P"][kind][0]>0,
                    single=metrics["level"]["paired" if kind=="independent" else kind][0]>50)
        rules[kind]=dict(**checks,pass_all=all(checks.values()))
    return dict(**metrics,fit_scheme=relevant,rules=rules,
                passed=rules["groups"]["pass_all"] and rules[relevant]["pass_all"])


def restrict(terms, group, fit):
    return {k:x[group][:,:,fit] for k,x in terms.items()}


def subset(all_data,names,choice,group=slice(None),fit=slice(1,None),weight=False,full=False):
    stats={r:restrict(x,group,fit) for r,x in all_data.items()}
    selected=arm(choice["selected"])
    second=arm(choice["compromise"])
    draw=Design(names[group],len(SEEDS[fit]),weight)
    keys=FIELDS if full else ("M","P","single","S","gain","gain_I")
    levels={r:{k:draw.contrast(z[k]) for k in keys} for r,z in stats.items()}
    comparison={}
    for alias,a,b in [("policy","selected","zero"),("alternative","second","zero"),
                      ("fixed_selected","fixed","selected"),("fixed_alt","fixed","second"),
                      ("fixed_zero","fixed","zero")]:
        lookup={"selected":selected,"second":second,"fixed":"fixed","zero":arm(0)}
        comparison[alias]=compare(draw,stats[lookup[a]],stats[lookup[b]],a!="fixed")
    decision={k:v["passed"] for k,v in comparison.items()}
    # The direction of the independent-draw comparison is Fixed minus policy.
    # Its upper limit <= 5 is equivalent to the reversed lower limit >= -5.
    decision["matches_fixed_P"]=all(comparison["fixed_selected"]["P"][key][1]<=5
                                     for key in ("groups","independent"))
    decision["retains_zero_M"]=all(comparison["policy"]["rules"][key]["M"]
                                    for key in ("groups","paired"))
    decision["match_and_retain"]=decision["matches_fixed_P"] and decision["retains_zero_M"]
    out=dict(quartets=len(names[group]),seeds=list(SEEDS[fit]),levels=levels,
             contrasts=comparison,decisions=decision)
    if full:
        zero = stats[arm(0)]
        out["against_zero"]={r:{metric:draw.contrast(stats[r][metric],zero[metric])
                                for metric in ("M","P")} for _,r in ROLES}
        for alias,r in (("policy",selected),("alternative",second)):
            for metric in ("M","P"):
                assert out["against_zero"][r][metric]==comparison[alias][metric]
        out["frontier"]=frontier(choice["model"],choice,stats,levels,ROLES,draw.contrast)
    return out


def cue_study(terms,names):
    def evaluation(x, balanced=False, fields=CUES):
        f=x["M"].shape[2]
        draw=Design(names,f,balanced)
        return {key:draw.contrast(x[key]) for key in fields}
    all_six=evaluation(terms,fields=FIELDS)
    passed={k:all(all_six[k][method][0]>0 for method in ("groups","paired"))
            for k in ("gain","outside","gain_I")}
    equal=evaluation(terms,True,fields=FIELDS)
    breakdown=by_name(names,terms)
    for field in FIELDS:
        assert abs(np.mean([r[field] for r in breakdown.values()])-equal[field]["mean"])<1e-8
    reduced={str(s):evaluation({k:np.delete(a,i,axis=2) for k,a in terms.items()})
             for i,s in enumerate(SEEDS)}
    return dict(all=all_six,by_target=breakdown,equal_name=equal,omit=reduced,
                bounds=identification(terms,names),pass_components=passed,
                primary=passed["gain"] and passed["outside"],stronger=passed["gain"] and passed["gain_I"])


def old_check():
    # Reproduce the previous confirmation from its original scores, including
    # the exploratory sensitivity to which five of six fits are retained.
    data=read(OUT/"controlled.json")["splits"]["confirmation"]["models"]
    names=labels(read(OUT/"parents.json")["groups"])
    out={}
    for m in MODELS:
        z,stamp=get_scores(OUT/f"{m}-confirmation.npz")
        old=data[m]
        assert stamp["scores"]==old["scores"]
        out[m]=cue_study(recount(z["cued"],"cued"),names)
        for new,key in [(out[m]["all"],"all"),(out[m]["omit"][str(SEEDS[0])],"nonpilot")]:
            row=old[key]["cued"]
            for field in set(new)&set(row):
                assert abs(new[field]["mean"]-row[field]["mean"])<1e-8
                for name,tag in (("paired","crossed"),("groups","groups")):
                    np.testing.assert_allclose(new[field][name],row[field][tag],rtol=0,atol=1.e-8)
        print(m,"40-group historical check",out[m]["bounds"],flush=True)
    return out


def analyze(m,data,choice,names):
    all_data={r:recount(z,r) for r,z in data.items()}
    assert set(all_data)=={r for _,r in ROLES}|{"cued","fixed"}
    rates=cue_study(all_data["cued"],names)
    early={r:x for r,x in all_data.items() if r!="cued"}
    primary=subset(early,names,choice,full=True)
    assert primary["frontier"]["development"]==read(LOCK)["penalties"][m]
    variants=dict(
        all_six=subset(early,names,choice,fit=slice(None)),
        first_block=subset(early,names,choice,group=slice(32)),
        equal_name=subset(early,names,choice,weight=True))
    # Explicitly retain the all-six Cued estimate within the first 32 groups.
    strict=restrict(all_data["cued"],slice(32),slice(None))
    draw=Design(names[:32],6)
    rates["first_block"]={k:draw.contrast(strict[k]) for k in CUES}
    classes={r:by_name(names,restrict(x,slice(None),slice(1,None))) for r,x in early.items()}
    for r,v in classes.items():
        for field in variants["equal_name"]["levels"][r]:
            center=np.mean([a[field] for a in v.values()])
            assert abs(center-variants["equal_name"]["levels"][r][field]["mean"])<1.e-8
    return dict(primary=primary,choice=choice,**variants,by_name=classes,cued=rates)


def compute():
    key=locked()
    names=labels(read(ROOT/"parents.json")["groups"])
    previous=old_check()
    models={}
    for m in MODELS:
        raw=results(m,"new",key)
        choice=read(ROOT/f"{m}-choice.json")
        models[m]=analyze(m,raw,choice,names)
        print(m,"new",models[m]["primary"]["decisions"],"cued",models[m]["cued"]["pass_components"],flush=True)
    decisions={k:all(v["primary"]["decisions"][k] for v in models.values())
               for k in models["qwen"]["primary"]["decisions"]}
    decisions.update(cued=all(v["cued"]["primary"] for v in models.values()),
                     invariant=all(v["cued"]["stronger"] for v in models.values()))
    return dict(lock=key,draws=B,random=[GROUP_SEED,FIT_SEED,INDEPENDENT],
                scores={m:sha(ROOT/f"{m}-new.npz") for m in MODELS},
                previous=previous,models=models,decisions=decisions)


if __name__=="__main__":
    mode,=sys.argv[1:]
    if mode=="old":
        old_check()
    else:
        assert mode in ("save","check")
        r=compute()
        dest=ROOT/"results.json"
        if mode=="save":
            freeze(dest,r)
        assert read(dest)==r
        print("verified",sha(dest),r["decisions"])
