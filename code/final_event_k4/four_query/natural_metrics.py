"""Paired natural-recording estimates. Reuse the precise Clotho estimand from the four-vector paper."""
from collections import Counter
import numpy as np
from natural_dev import shifted
from natural_fit import SEEDS, ARMS, margin
from natural_label import LABELLED
import sys
from cohorts import K
sys.path.insert(0,str((K/"reuse").resolve()))
from crowd_report import Clusters, scoring, invariant
from nat_report import verdict, pair_hits

BOOT = dict(n=20000,groups=2026121907,seeds=2026121908)
FIXED = ("text","native","quarter")
WRITERS = ("wide","simple",*ARMS,*LABELLED)
METHODS = (*FIXED,*WRITERS)
SWAPPED = ("native","quarter",*WRITERS)
FIELDS = ("match","redirect","match_pair","redirect_pair")


def exchange_indices(rows,pairs):
    keys = [r["key"] for r in rows]
    assert len(keys)==len(set(keys)) and set(keys)==set(pairs)
    swap = np.array([keys.index(pairs[k]) for k in keys])
    assert (swap!=np.arange(len(rows))).all() and (swap[swap]==np.arange(len(rows))).all()
    return swap


def prepare(rows,logits,calibration):
    """Input axes are recording, fit, [writing prompt,] current prompt, order and native A/B logit."""
    assert set(logits)=={*METHODS,"matched",*("swap_"+k for k in SWAPPED)}
    data = dict(logits)
    for tag,v in data.items():
        seed_count = 1 if tag.removeprefix("swap_") in FIXED else len(SEEDS)
        shape = (len(rows),seed_count)+((4,) if tag=="matched" else ())+ (4,2,2)
        assert v.shape==shape and np.isfinite(v).all(), (tag,v.shape,shape)
    for arm,bias in calibration.items():
        assert arm in ("wide","native","quarter")
        for p in ("","swap_"):
            data[p+"cal_"+arm] = shifted(logits[p+arm],bias)
    return data


def outcomes(rows,tag,values):
    y = np.stack([r["bits"] for r in rows]).astype(bool)
    assert y.shape==(len(rows),4) and np.all(y.sum(-1)==2)
    if tag=="matched":
        stats = [scoring(v,c["bits"]) for c,v in zip(rows,values,strict=True)]
        expected = {f:np.stack([item[f] for item in stats]) for f in FIELDS}
        for c,v in zip(rows,values,strict=True):
            pair_hits(v,c["bits"])
        return expected
    yes = values.argmax(-1)==[0,1]
    hits = (yes & y[:,None,:,None]).sum(2)
    false = (yes & ~y[:,None,:,None]).sum(2)
    pair = (hits*(2-false)).mean(-1)*.25
    single = (hits+2-false).mean(-1)*.25
    # Check the shortcut against the exact earlier-prompt enumeration.
    for i,c in enumerate(rows):
        actual = scoring(invariant(values[i]),c["bits"])
        assert np.array_equal(actual["match_pair"],pair[i])
        assert np.array_equal(actual["redirect_pair"],pair[i])
        assert np.array_equal(actual["match"],single[i]) and np.array_equal(actual["redirect"],single[i])
    return dict(match=single,redirect=single,match_pair=pair,redirect_pair=pair,
                hit=hits.mean(-1)*.5,false_positive=false.mean(-1)*.5)


def acoustic_error(data):
    """Separate teacher-margin error into a common and a recording-dependent component."""
    errors = {}
    a,b = (margin(data[p+"native"]) for p in ("","swap_"))
    for arm in ("text","quarter",*WRITERS):
        u = margin(data[arm])-a
        v = margin(data["text"] if arm=="text" else data["swap_"+arm])-b
        diff = (((u-v)*.5)**2).mean((2,3))
        mean = (((u+v)*.5)**2).mean((2,3))
        mse = ((u*u+v*v)*.5).mean((2,3))
        assert np.allclose(mse,diff+mean,rtol=1.e-10,atol=1.e-10)
        errors[arm] = dict(difference=diff,common=mean,overall=mse)
    return errors


def subset(rows,pairs,values,mask,choice,config):
    labels = [min(c["key"],pairs[c["key"]]) for c,keep in zip(rows,mask,strict=True) if keep]
    draw = Clusters(labels,config)
    def ci(v):
        return draw.ci(v[mask])
    summary = {}
    contrasts = {}
    for name,z in values.items():
        stats = {k:ci(t) for k,t in z.items() if name=="matched" or k not in ("match","match_pair")}
        if name!="matched":
            stats.update(match=stats["redirect"],match_pair=stats["redirect_pair"])
        summary[name] = stats
    for arm in ("wide","quarter","simple",*ARMS,*LABELLED,"cal_wide","cal_quarter"):
        controls = ["matched","text","swap_"+arm,"native","quarter","wide","simple",
                    "cal_native","cal_wide","cal_quarter"]
        if arm in ARMS or arm in LABELLED:
            controls.extend(ARMS)
        if arm in LABELLED:
            controls.extend(LABELLED)
        for ref in controls:
            if ref==arm:
                continue
            d = {f:ci(values[arm][f]-values[ref][f]) for f in
                 (FIELDS if ref=="matched" else ("redirect","redirect_pair"))}
            contrasts[arm+"-"+ref]=d
    checks = {}
    for mode in ("groups","crossed"):
        checks[mode] = {k:verdict(summary,contrasts,k,mode) for k in
                        ("wide","quarter","simple",*ARMS,*LABELLED,"cal_wide","cal_quarter")}
        def lower(key):
            return contrasts[choice+"-"+key]["redirect_pair"][mode][0]
        passes = checks[mode][choice]["passed"]
        gain = passes and lower("wide")>0 and lower("quarter")>0
        strong = gain and all(lower(k)>0 for k in ("simple","cal_wide","cal_quarter"))
        checks[mode]["primary"] = dict(task=passes,gain=gain,simple_controls=strong,
                                       within_five_of_raw=lower("native")>=-5.)
        # The secondary writers never enter the original selection or acceptance tests.
        for arm in LABELLED:
            bounds = {c:contrasts[arm+"-"+c]["redirect_pair"][mode][0]
                      for c in ("wide","quarter","simple","cal_wide","cal_quarter","native")}
            meets = checks[mode][arm]["passed"]
            improved = meets and bounds["wide"]>0 and bounds["quarter"]>0
            checks[mode]["secondary_"+arm] = dict(task=meets,gain=improved,within_five_of_raw=bounds["native"]>=-5.,
                    simple_controls=improved and all(bounds[c]>0 for c in ("simple","cal_wide","cal_quarter")))
    return dict(recordings=int(mask.sum()),clusters=len(set(labels)),sizes={str(k):v for k,v in Counter(Counter(labels).values()).items()},
                summary=summary,contrasts=contrasts,checks=checks)


def analyse(rows,pairs,logits,calibration,choice,config=BOOT):
    assert choice in ARMS and set(calibration)=={"wide","quarter","native"}
    data = prepare(rows,logits,calibration)
    swap = exchange_indices(rows,pairs)
    values = {a:outcomes(rows,a,v) for a,v in data.items()}
    full = np.ones(len(rows),dtype=bool)
    strict = np.array([not (c["fsd_author"] or c["older_author"]) for c in rows])
    masks = dict(full=full,restricted=strict,intact=strict & strict[swap])
    estimates = {k:subset(rows,pairs,values,mask,choice,config) for k,mask in masks.items()}
    draw = Clusters([min(c["key"],pairs[c["key"]]) for c in rows],config)
    errors = acoustic_error(data)
    def squared(d):
        # Clusters.ci multiplies by 100 for rates. Here the unit is a squared native logit margin.
        return {k:draw.ci(v/100.) for k,v in d.items()}
    err = {arm:squared(d) for arm,d in errors.items()}
    for left,right in (("difference","direct"),("direct","wide"),("difference","wide"),("labels_delta","labels")):
        err[left+"-"+right] = squared({k:x-errors[right][k] for k,x in errors[left].items()})
    return dict(evaluation=estimates,margin_error=err,objective=choice,calibration=calibration,bootstrap=config)


def decision(models,choice):
    """All checks are conjunctions across readers and both resampling schemes."""
    both = [(r["evaluation"]["full"],r["margin_error"],mode)
            for r in models.values() for mode in ("groups","crossed")]
    keys = ("task","gain","simple_controls","within_five_of_raw")
    primary = {key:all(x["checks"][mode]["primary"][key] for x,_,mode in both) for key in keys}
    extra = {arm:{k:all(x["checks"][mode]["secondary_"+arm][k] for x,_,mode in both) for k in keys}
             for arm in LABELLED}
    extra["delta_improves_accuracy"] = all(x["contrasts"]["labels_delta-labels"]["redirect_pair"][mode][0]>0
                                           for x,_,mode in both)
    extra["delta_reduces_error"] = all(err["labels_delta-labels"]["difference"][mode][1]<0
                                       for _,err,mode in both)
    return dict(selected=choice,**primary,supervised=extra,
                weighting_helps_accuracy=all(x["contrasts"]["difference-direct"]["redirect_pair"][mode][0]>0
                                            for x,_,mode in both),
                weighting_reduces_error=all(err["difference-direct"]["difference"][mode][1]<0
                                            for _,err,mode in both))
