"""Post hoc utility of one static record across a range of question-change rates.

This is a joint empirical resampling diagnostic. It is not a test of original
retention and does not claim a confidence bound on a population threshold.
"""
import sys

import numpy as np

from mix_stats import (ROOT, SEEDS, MODELS, GRID, B, arm, Design, labels, read, sha, freeze,
                       results, locked, recount, GROUP_SEED, FIT_SEED, INDEPENDENT)
from mix_report import table, p, fmt, ratio, MODELS as DISPLAY

MAIN=tuple(arm(k) for k in GRID)
UTILITY={"pair":("M","P"), "single":("original_single","single")}
VIEWS={"primary":"48 quartets","all_six":"Six fits","equal_name":"Equal names","first_block":"First 32"}
MINIMUM=19500
assert B==20000 and 40*MINIMUM==39*B
REPORT=ROOT.parents[1]/"mix_use.md"


def first(success,minimum):
    return next((s for s,v in enumerate(success) if v>=minimum),None)


def sweep(a,b,den):
    """Columns index comparisons, rows index draws. Keep scores as counts until division."""
    assert a.shape==b.shape==(len(den),len(MAIN)) and np.all(den>0)
    assert np.isfinite(a).all() and np.isfinite(b).all()
    # An affine function has its minimum on [x,1] at x or 1. Ties fail.
    # The very small tolerance resolves floating summation noise in the
    # inverse-frequency check. All uniform counts are exact binary fractions.
    eps=den*1.e-12
    at_end=b.min(axis=1)>eps
    out=[]
    local=[]
    for percent in range(101):
        level=(100-percent)*a+percent*b
        now=level.min(axis=1)>100*eps
        out.append(int((now&at_end).sum()))
        local.append(int(now.sum()))
    assert np.all(np.diff(out)>=0) and out[-1]==local[-1]
    return dict(range_count=out,point_count=local,first_percent=first(out,MINIMUM))


def direct(a,b,norm):
    d0=a/norm
    d1=b/norm
    val=((100-np.arange(101)[:,None])*d0+np.arange(101)[:,None]*d1)
    z=val.min(1)
    # Largest crossing in the original scale. Treat an empty strict range
    # distinctly from a zero boundary.
    threshold=None
    if d1.min()>1.e-12:
        threshold=max([0.]+[-100*u/(v-u) for u,v in zip(d0,d1) if u<=0])
    integer=first(np.minimum(z,z[-1])>1.e-10,1)
    if integer is not None:
        assert threshold is not None and threshold-1.e-9<=integer<=threshold+1+1.e-9
    return dict(gap=z.round(10).tolist(),best=val.argmin(1).tolist(),
                crossing=None if threshold is None else round(float(threshold),10),first_percent=integer)


def evaluate(draw,terms,endpoints):
    # Share the early fit draw across all seven fractions. The left fit
    # stream samples Fixed, the right stream samples the early writers.
    def totals(x,left):
        t=(draw.w[:,:,None]*x).sum(1)
        cnt=draw.g@t
        return (t.sum(),cnt.sum(1),(cnt*(draw.l if left else draw.r)).sum(1))
    fixed=terms["fixed"]
    assert np.array_equal(fixed[endpoints[0]],fixed[endpoints[1]])
    ref=totals(fixed[endpoints[0]],True)
    gaps=[]
    for key in endpoints:
        r=[totals(terms[name][key],False) for name in MAIN]
        gaps.append(tuple(np.stack([ref[i]-k[i] for k in r],axis=-1) for i in range(3)))
    (a,g,x),(b,h,y)=gaps
    result=dict(means=direct(a,b,draw.w.sum()*draw.fits),
                groups=sweep(g,h,draw.mass*draw.fits),
                crossed=sweep(x,y,draw.mass*draw.fits))
    # Independent reproduction of the seven marginal point estimates and
    # crossed 95% intervals before reducing them to one envelope.
    for i,r in enumerate(MAIN):
        for j,key in enumerate(endpoints):
            cell=draw.contrast(fixed[key],terms[r][key])
            delta=gaps[j]
            assert abs(100*delta[0][i]/(draw.w.sum()*draw.fits)-cell["mean"])<1.e-8
            for t,kind in ((1,"groups"),(2,"independent")):
                v=100*delta[t][:,i]/(draw.mass*draw.fits)
                np.testing.assert_allclose(np.percentile(v,[2.5,97.5]),cell[kind],rtol=0,atol=1.e-8)
    return result


def analysis(names,raw):
    values={r:recount(raw[r],r) for r in (*MAIN,"fixed")}
    out={}
    for view in VIEWS:
        n=32 if view=="first_block" else len(names)
        offset=0 if view=="all_six" else 1
        d=Design(names[:n],len(SEEDS)-offset,view=="equal_name")
        terms={r:{k:v[:n,:,offset:] for k,v in x.items()} for r,x in values.items()}
        out[view]={key:evaluate(d,terms,metrics) for key,metrics in UTILITY.items()}
    return out


def self_test():
    # Four representative situations, including an arm that catches up
    # with Fixed at the endpoint and a tie at an interior integer boundary.
    a=np.repeat(np.array([[1.,-1.,-2.,2.,1.,1.,1.]]),B,0)
    b=np.repeat(np.array([[3.,3.,2.,1.,1.,1.,1.]]),B,0)
    z=sweep(a,b,np.ones(B)*4)
    item=direct(a[0],b[0],4)
    assert item["crossing"]==50 and item["first_percent"]==z["first_percent"]==51
    b[:B-MINIMUM,0]=0
    assert sweep(a,b,np.ones(B)*4)["first_percent"]==51
    b[B-MINIMUM,0]=-1
    z=sweep(a,b,np.ones(B)*4)
    assert z["first_percent"] is None and z["point_count"][51]>MINIMUM
    assert direct(a[0],b[0],4)["crossing"] is None
    # Check every integer point, then take intersections across higher
    # shares by a direct Boolean suffix scan on the same rows.
    rng=np.random.default_rng(20261222)
    a=rng.integers(-10,11,size=a.shape)
    b=rng.integers(-1,11,size=b.shape)
    z=sweep(a,b,np.ones(B)*11)
    valid=np.ones(B,dtype=bool)
    for i in range(100,-1,-1):
        now=((100-i)*a+i*b>0).all(1)
        valid &= now
        assert valid.sum()==z["range_count"][i] and now.sum()==z["point_count"][i]


def compute():
    self_test()
    key=locked()
    names=labels(read(ROOT/"parents.json")["groups"])
    report=read(ROOT/"results.json")
    assert report["lock"]==key
    outputs={}
    for m in MODELS:
        assert report["scores"][m]==sha(ROOT/f"{m}-new.npz")
        outputs[m]=analysis(names,results(m,"new",key))
        for metric,row in outputs[m]["primary"].items():
            for i in (0,1):
                col=UTILITY[metric][i]
                level=report["models"][m]["primary"]["levels"]
                expected=level["fixed"][col]["mean"]-max(level[r][col]["mean"] for r in MAIN)
                assert abs(expected-row["means"]["gap"][100*i])<1.e-8
    return dict(lock=key,original=sha(ROOT/"results.json"),models=outputs,recipes=list(MAIN),
                draws=B,minimum=MINIMUM,seeds=[GROUP_SEED,FIT_SEED,INDEPENDENT])


def document(r):
    yield "# When does reusing a static record pay off?"
    yield ("**Post hoc sensitivity.** We added this calculation after inspecting Qwen's new results. "
           "It reweights existing predictions and changes no writer, selection or decision in the [primary test](mix_study.md). "
           "Consider a request that repeats the writing question with probability 1 − x and concerns the other sound with "
           "probability x. The trial distribution within each type stays fixed. We analyze two scoring units separately. "
           "A paired success requires correct answers on both recordings. A single success scores just one answer.")
    yield ("Write F for the score of Fixed, and Mₖ and Pₖ for original and follow-up success under early recipe k. "
           "For either scoring unit the gap is gₖ(x) = F − (1 − x)Mₖ − xPₖ. To beat every recipe throughout the range "
           "from x to 1, require gₖ(x) and gₖ(1) both strictly positive for all seven k. These two endpoint tests suffice "
           "because every gap is affine. This also covers any fixed lottery over the recipes. It excludes item-specific "
           "choices, switching after seeing the question type, other training fractions and the no-stem controls. "
           "It assigns no costs to latency, errors of different types or training.")
    yield ("Within each draw all seven comparisons share the sampled quartets. The crossed analysis draws fits jointly for "
           "the seven early recipes and independently for Fixed. In each column find the smallest *whole percentage* "
           "meeting the criterion for that share **and every higher share**. The first column uses observed means. "
           "The two resampling columns require at least 19,500 of 20,000 entire draws. A dash means no such percentage, "
           "even at 100%. The resample frequency is descriptive. It gives neither a population confidence level nor "
           "the probability of superiority on a new recording.")
    rows=[]
    def cell(s):
        return "—" if s is None else str(s)+"%"
    for view,title in VIEWS.items():
        for m,label in DISPLAY.items():
            for metric,title2 in (("pair","Pair"),("single","Single")):
                item=r["models"][m][view][metric]
                rows.append([label,title,title2,*[cell(item[key]["first_percent"]) for key in ("means","groups","crossed")],
                             str(item["crossed"]["range_count"][100])])
    yield table(["Reader","Sample","Unit","Observed","Quartets","Quartets + fits","Draws at 100%"],rows)
    yield ("The primary sample here has 48 quartets and five fits. Other rows vary one feature of the sample at a time. "
           "Equal-name weights use the original counts in every draw. The first 32 quartets exclude uploaders of the previous "
           "40-group test. These checks are separate for each reader.")
    rows=[]
    for m,label in DISPLAY.items():
        for metric in UTILITY:
            w=r["models"][m]["primary"][metric]
            for u in (0,5,10,25,50,100):
                i=w["means"]["best"][u]
                rows.append([label,metric.title(),f"{u}%",ratio(GRID[i]),fmt(w["means"]["gap"][u]),
                             w["crossed"]["point_count"][u],w["crossed"]["range_count"][u]])
    yield table(["Reader","Unit","Changed","Strongest observed early recipe","Fixed gain (pp)","Winning draws here","Here and higher"],rows)
    yield ("The strongest observed early recipe uses the test answers. It describes the upper envelope of the sample means. "
           "The two rightmost columns count draws that beat all seven recipes at the indicated rate or throughout the remaining "
           "range, respectively. The [record](evidence/mix/use.json) includes every integer rate. The original five-point "
           "retention rule still applies to the original endpoint alone.")


if __name__=="__main__":
    mode,=sys.argv[1:]
    assert mode in ("check","save","test")
    self_test()
    if mode!="test":
        r=compute()
        dest=ROOT/"use.json"
        doc="\n\n".join(document(r))+"\n"
        if mode=="save":
            freeze(dest,r)
            REPORT.write_text(doc)
        assert read(dest)==r and REPORT.read_text()==doc
        print("verified change-rate check",sha(dest))
    print("Affine endpoint criterion agrees with explicit intersections at every integer share")
