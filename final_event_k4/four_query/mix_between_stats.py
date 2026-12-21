"""Validate the additional files (if needed) and replay the selection sensitivity."""
import sys
import numpy as np

from mix_between import (ROOT, HERE, DEST, LOCAL, EXTRA, PILOT, SEEDS, marker, name, sha,
                         locked as expanded_lock, freeze, read, get_scores)
from mix_lock import (locked as primary_lock, results, arm, packet_info, packet_size, manifest,
                      archive as primary_archive)
from mix_report import fmt, effect, table, passed, ratio, p, MODELS

REPORT=HERE/"mix_between_results.md"


def tag(k,s):
    assert s in SEEDS
    return f"{name(k)}-{s}"


def receipt(m):
    return DEST/f"{m}-files.json"


def archive(m):
    return DEST/f"{m}-new.npz"


def record(m,k,s):
    return LOCAL/m/"files"/(tag(k,s)+".bin")


def file_stamp(m,k,locks):
    assert k in EXTRA and k==read(marker(m))["selected"]
    return dict(model=m,split="new",selected=k,primary=locks[0],supplement=locks[1],
                reference=sha(packet_info(m,"new")))


def extra_proof(m,k,locks,files=False):
    proof=read(receipt(m))
    source=read(packet_info(m,"new"))
    assert source["lock"]==locks[0]
    assert all(proof[key]==v for key,v in file_stamp(m,k,locks).items())
    assert proof["acoustic"]==source["acoustic"] and len(proof["acoustic"])==len(manifest("new"))==192
    assert set(proof["files"])=={tag(k,s) for s in SEEDS}
    for s in SEEDS:
        item=proof["files"][tag(k,s)]
        assert item["size"]==packet_size(m,"new",name(k))
        if files:
            path=record(m,k,s)
            assert path.stat().st_size==item["size"] and sha(path)==item["sha"]
    return proof


def score_input(m,k,s,locks):
    key=tag(k,s)
    return dict(**file_stamp(m,k,locks),ingestion=sha(receipt(m)),tag=key,
                sha=read(receipt(m))["files"][key]["sha"])


def extra_scores(m,k,locks):
    proof=extra_proof(m,k,locks)
    data,info=get_scores(archive(m))
    assert all(info[key]==v for key,v in file_stamp(m,k,locks).items())
    assert info["ingestion"]==sha(receipt(m)) and set(info["parts"])==set(proof["files"])
    for s in SEEDS:
        assert info["parts"][tag(k,s)]["input"]==score_input(m,k,s,locks)
    assert set(data)=={name(k)}
    z=data[name(k)]
    assert z.shape==(48,6,4,4,4,2,2) and np.isfinite(z).all()
    return z


def evaluate(draw,a,b,f):
    from mix_stats import compare, restrict, recount
    def test(x,role):
        return restrict(recount(x,role),slice(None),slice(1,None))
    selected=test(a,"selected")
    baseline=test(b,arm(0))
    fixed=test(f,"fixed")
    return dict(levels={key:draw.contrast(selected[key]) for key in ("M","P","single","S")},
                policy=compare(draw,selected,baseline,True),fixed_selected=compare(draw,fixed,selected,False))


def compute(files=False):
    from mix_stats import Design, labels
    locks=(primary_lock(),expanded_lock())
    names=labels(read(ROOT/"parents.json")["groups"])
    assert SEEDS[0]==PILOT and len(SEEDS[1:])==5 and len(names)==48
    draw=Design(names,5)
    original=read(ROOT/"results.json")
    assert original["lock"]==locks[0]
    models={}
    for m in MODELS:
        choice=read(marker(m))
        prev=original["models"][m]
        assert choice["primary"]==prev["choice"]["selected"]
        raw=results(m,"new",locks[0])
        assert sha(primary_archive(m,"new"))==original["scores"][m]
        k=choice["selected"]
        if k in EXTRA:
            if files:
                extra_proof(m,k,locks,files=True)
            chosen=extra_scores(m,k,locks)
            if files:
                for i,s in enumerate(SEEDS):
                    saved,part=get_scores(LOCAL/m/"read"/(tag(k,s)+".npz"))
                    assert part["input"]==score_input(m,k,s,locks)
                    assert np.array_equal(saved["logits"],chosen[:,i].reshape(saved["logits"].shape))
            source=archive(m)
        else:
            assert k==choice["primary"]
            assert not any(path.exists() for path in (receipt(m),archive(m),archive(m).with_suffix(".json")))
            chosen=raw[arm(k)]
            source=primary_archive(m,"new")
        estimate=evaluate(draw,chosen,raw[arm(0)],raw["fixed"])
        if k==choice["primary"]:
            for key in ("policy","fixed_selected"):
                assert estimate[key]==prev["primary"]["contrasts"][key]
            for key,level in estimate["levels"].items():
                assert level==prev["primary"]["levels"][arm(k)][key]
        models[m]=dict(choice=choice,threshold=prev["choice"]["grid"][0]["M"]-5,
                       scores=sha(source),**estimate)
    return dict(primary=locks[0],supplement=locks[1],original=sha(ROOT/"results.json"),
                seeds=list(SEEDS[1:]),quartets=len(names),models=models)


def sections(report):
    yield "# Does a finer training grid change the choice?"
    yield ("We added three fractions after seeing the first five Qwen development points. "
           "The [refinement plan](mix_between.md) keeps the [seven-recipe study](mix_study.md) intact. "
           "On 32 development quartets with fit 17, maximize follow-up paired accuracy P subject to original paired "
           "accuracy M within five points of Matched+. Resolve ties by higher M and then by lower cross-slot exposure.")
    rows=[]
    for m,label in MODELS.items():
        row=report["models"][m]
        for r in row["choice"]["extra"]:
            rows.append([label,ratio(r["k"]),p(r["M"]),p(row["threshold"]),p(r["P"]),p(r["single"]),fmt(r["S"]),
                         "Yes" if r["M"]>=row["threshold"] else "No"])
    yield table(["Reader","Fraction","M","M floor","P","Single","100S","Eligible"],rows)
    rows=[]
    effects=[]
    for m,label in MODELS.items():
        row=report["models"][m]
        c=row["choice"]
        levels=row["levels"]
        rows.append([label,ratio(c["primary"]),ratio(c["selected"]),*(p(levels[x]["mean"]) for x in ("M","P","single")),
                     fmt(levels["S"]["mean"])])
        for key,title in (("policy","Expanded − Matched+"),("fixed_selected","Fixed − expanded")):
            x=row[key]
            scheme=x["fit_scheme"]
            effects.append([label,title,effect(x["M"],scheme),effect(x["P"],scheme),effect(x["level"],"paired"),
                            passed(x["passed"])])
    yield table(["Reader","Seven choices","Ten choices","Test M","Test P","Single","100S"],rows)
    yield table(["Reader","Contrast","ΔM","ΔP","Single of first (%)","All criteria"],effects)
    same=[MODELS[m] for m,x in report["models"].items() if x["choice"]["primary"]==x["choice"]["selected"]]
    if same:
        yield ("The selected fraction stayed the same for "+" and ".join(same)+". "
               "All of the corresponding estimates and intervals reproduce the original comparisons exactly.")
    changed=[MODELS[m] for m in MODELS if MODELS[m] not in same]
    if changed:
        yield ("Only the new choice for "+" and ".join(changed)+" received five additional fits per reader and test evaluation. "
               "The feature hashes match the original test, with the same budget and one read per request.")
    yield ("Test comparisons reuse the same 48 quartets and the five fits excluding seed 17. Differences are in percentage points. "
           "Pointwise 95% intervals use 20,000 draws of quartets and fits, paired within the early writer family and independent "
           "between families. The last column requires ΔM ≥ −5, ΔP > 0 and single follow-up accuracy above 50% at the lower "
           "limits under both quartet-only and crossed resampling. This analysis checks how the development choice changes. "
           "It gives no independent test replication or bound for an untested fraction.")
    rows=[]
    for m,label in MODELS.items():
        fits=[read(path) for path in sorted((DEST/m).glob("early*.json"))]
        assert len(fits)==(8 if label in changed else 3)
        assert all(x["steps"]==448 and x["questions"]==10752 for x in fits)
        rows.append([label,len(fits),sum(x["questions"] for x in fits),sum(x["steps"] for x in fits),
                     p(sum(x["train_seconds"] for x in fits)/3600)])
    yield "## Additional training cost"
    yield table(["Reader","Fits","Read examples","Updates","Training hours"],rows)
    yield ("These counts are additional to the 36 new fits per reader in the main grid. "
           "Training hours exclude model loading, development and test evaluation.")
    yield ("The [numerical record](evidence/mix/between/results.json) includes per-fit levels and alternative fit coupling. "
           "The [lock](evidence/mix/between/lock.json) binds the choices and any additional weights to the primary experiment.")


if __name__=="__main__":
    mode,*options=sys.argv[1:]
    assert mode in ("save","check") and options in ([],["--files"])
    r=compute(files=bool(options))
    out=DEST/"results.json"
    doc="\n\n".join(sections(r))+"\n"
    if mode=="save":
        freeze(out,r)
        REPORT.write_text(doc)
    assert read(out)==r and REPORT.read_text()==doc
    print("verified selection sensitivity",sha(out),{m:x["choice"]["selected"] for m,x in r["models"].items()})
