"""Recheck no-stem files and reconstruct the two separate interventions on CPU."""
import sys
import numpy as np

import mix_blind as blind
import mix_lock as main
import mix_between as extra
from mix_blind import (ROOT, OUT, HERE, LOCAL, MODELS, SEEDS, ARMS, read, sha, freeze, get_scores)

REPORT=HERE/"mix_blind_results.md"


def tag(a,s):
    assert a in ARMS and s in SEEDS
    return f"{a}-{s}"


def receipt(m):
    return OUT/f"{m}-files.json"


def archive(m):
    return OUT/f"{m}-new.npz"


def packet(m,key):
    return LOCAL/m/"files"/(key+".bin")


def stamp(m,locks):
    return dict(model=m,split="new",primary=locks[0],refinement=locks[1],control=locks[2],
                reference=sha(main.packet_info(m,"new")),stem=None,timed=False)


def claim(m,key,locks):
    return dict(**stamp(m,locks),tag=key,ingestion=sha(receipt(m)),sha=read(receipt(m))["files"][key]["sha"])


def verify_files(m,locks,files):
    source=read(main.packet_info(m,"new"))
    row=read(receipt(m))
    assert source["lock"]==locks[0]
    assert all(row[k]==v for k,v in stamp(m,locks).items())
    assert row["acoustic"]==source["acoustic"] and len(row["acoustic"])==len(main.manifest("new"))==192
    assert set(row["files"])=={tag(a,s) for a in ARMS for s in SEEDS}
    for key,rec in row["files"].items():
        assert rec["size"]==192*8*main.WIDTH[m]
        if files:
            p=packet(m,key)
            assert p.stat().st_size==rec["size"] and sha(p)==rec["sha"]
    return row


def verify_scores(m,locks,files):
    proof=verify_files(m,locks,files)
    data,meta=get_scores(archive(m))
    assert all(meta[k]==v for k,v in stamp(m,locks).items())
    assert set(data)==set(ARMS) and set(meta["parts"])==set(proof["files"])
    assert meta["ingestion"]==sha(receipt(m))
    for a,x in data.items():
        assert x.shape==(48,6,4,4,2,2) and np.isfinite(x).all()
        for i,s in enumerate(SEEDS):
            key=tag(a,s)
            record=meta["parts"][key]
            assert record["input"]==claim(m,key,locks)
            if files:
                parts,ref=get_scores(LOCAL/m/"read"/(key+".npz"))
                assert ref==record
                assert np.array_equal(x[:,i].reshape(192,4,2,2),parts["logits"])
    return data


def recount_one(x):
    from mix_metrics import recount
    from measures import BITS
    # This is a storage shape. The writer is still the language model, not Fixed.
    terms=recount(x,"fixed")
    assert np.array_equal(terms["M"],terms["P"])
    assert np.array_equal(terms["single"],terms["original_single"])
    assert not terms["gain"].any() and not terms["S"].any()
    # Check the scores independently against the source labels on each file.
    hit=x.argmax(-1)==np.where(BITS[...,None],np.arange(2),1-np.arange(2))
    pairs=[]
    for j in range(4):
        # The changed source toggles the high bit for slot 0 and low bit for slot 1.
        rows=[(0,2),(1,3)] if j<2 else [(0,1),(2,3)]
        pairs.append(np.mean([hit[:,:,u,j]&hit[:,:,v,j] for u,v in rows],axis=(0,3)))
    assert np.array_equal(np.stack(pairs,axis=1),terms["P"])
    assert np.array_equal(hit.mean((2,4)).swapaxes(1,2),terms["single"])
    return terms


def analyze(names,terms,sub=slice(None),fits=slice(1,None),weight=False):
    from mix_stats import restrict,Design,compare
    draw=Design(names[sub],len(SEEDS[fits]),weight)
    a={r:restrict(v,sub,fits) for r,v in terms.items()}
    levels={r:{k:draw.contrast(v[k]) for k in ("M","P","single")} for r,v in a.items()}
    effects={role:compare(draw,a[role],a["zero"],True) for role in ARMS}
    effects["vs_choice"]=compare(draw,a["blind"],a["choice"],True)
    effects["vs_fixed"]=compare(draw,a["blind"],a["fixed"],False)
    training=draw.contrast(a["blind"]["P"],a["omit"]["P"])
    assert training==draw.contrast(a["blind"]["M"],a["omit"]["M"])
    retention=all(effects["blind"]["M"][q][0]>=-5 for q in ("groups","paired"))
    match=all(effects["vs_fixed"]["P"][q][0]>=-5 for q in ("groups","independent"))
    decisions=dict(drop=effects["omit"]["passed"],train=effects["blind"]["passed"],
                   training_gain=all(training[q][0]>0 for q in ("groups","paired")),
                   match=match,retain=retention,match_and_retain=match and retention)
    return dict(groups=len(names[sub]),seeds=list(SEEDS[fits]),levels=levels,
                contrasts=effects,training=training,decisions=decisions)


def compute(files):
    from mix_metrics import labels,recount
    locks=(main.locked(),extra.locked(),blind.locked())
    primary=read(ROOT/"results.json")
    assert primary["lock"]==locks[0]
    names=labels(read(ROOT/"parents.json")["groups"])
    summary={}
    for m in MODELS:
        original=main.results(m,"new",locks[0])
        assert sha(main.archive(m,"new"))==primary["scores"][m]
        k=primary["models"][m]["choice"]["selected"]
        fresh=verify_scores(m,locks,files)
        terms={a:recount_one(raw) for a,raw in fresh.items()}
        roles=dict(choice=main.arm(k),zero=main.arm(0),fixed="fixed")
        terms.update({key:recount(original[r],r) for key,r in roles.items()})
        views=dict(primary=analyze(names,terms),all_six=analyze(names,terms,fits=slice(None)),
                   first_block=analyze(names,terms,sub=slice(32)),equal_name=analyze(names,terms,weight=True))
        for view,est in views.items():
            old=primary["models"][m][view]["levels"]
            for key,r in roles.items():
                for metric,value in est["levels"][key].items():
                    assert old[r][metric]==value
        meta=[read(blind.params(m,s,"blind").with_suffix(".json")) for s in SEEDS]
        summary[m]=dict(choice=k,**views,scores=sha(archive(m)),training_hours=round(
                        sum(v["train_seconds"] for v in meta)/3600,6))
    dec={k:all(r["primary"]["decisions"][k] for r in summary.values())
         for k in summary["qwen"]["primary"]["decisions"]}
    return dict(primary=locks[0],control=locks[2],input=sha(ROOT/"results.json"),models=summary,joint=dec)


def sections(report):
    from mix_report import fmt,p,effect,passed,table,ratio,MODELS as names
    yield "# Does the writing question help the same language-model writer?"
    yield ("The [secondary plan](mix_blind.md) was set after the development sweep, before evaluating the new quartets. "
           "All three language-model conditions read four consecutive acoustic vectors. Omit removes the question at "
           "ingestion using the same Matched+ weights. Blind+ removes the question in training as well, matching "
           "the original 10,752 labels, initialization and order. Both write only once. Neither can have a gap between "
           "original and follow-up performance, since the question never enters the writer at inference. "
           "Fixed also writes once but has a different architecture and reader positions.")
    yield ("This check reuses the 48 controlled quartets and fits 23, 41, 53, 67 and 79, with no model selection. "
           "Rates are percentages. Contrasts give percentage points and pointwise 95% intervals from 20,000 draws. "
           "Resample quartets and fits, pairing the latter only within the language-model writer family. "
           "All decision rules also require the corresponding quartet-only intervals.")
    levels=[]
    for m,label in names.items():
        item=report["models"][m]
        for key,desc in [("zero","Matched+"),("choice","Selected "+ratio(item["choice"])),
                         ("omit","Omit"),("blind","Blind+"),("fixed","Fixed")]:
            z=item["primary"]["levels"][key]
            levels.append([label,desc,*[p(z[k]["mean"]) for k in ("M","P","single")],
                           ", ".join(p(r) for r in z["P"]["by_seed"])])
    yield table(["Reader","System","M","P","Single","P per fit"],levels)
    rows=[]
    for m,label in names.items():
        x=report["models"][m]["primary"]["contrasts"]
        for key,desc in (("omit","Omit − Matched+"),("blind","Blind+ − Matched+"),
                         ("vs_choice","Blind+ − selected"),("vs_fixed","Blind+ − Fixed")):
            d=x[key]
            rows.append([label,desc,effect(d["M"],d["fit_scheme"]),effect(d["P"],d["fit_scheme"]),
                         passed(d["passed"]) if key in ARMS else "—"])
    yield table(["Reader","Contrast","ΔM","ΔP","Repair vs Matched+"],rows)
    yield ("Repair versus Matched+ requires lower limits of at least −5 on ΔM, above zero on ΔP and above "
           "50% on single follow-up accuracy. Other rows are contrasts only. The training comparison below "
           "fixes the absence of a question at ingestion and measures what is gained by refitting. "
           "Matching Fixed requires the lower limit on Blind+ minus Fixed P to reach −5 and original retention "
           "against Matched+. See the [main study](mix_study.md) for Fixed's own retention.")
    rows=[]
    for m,label in names.items():
        for key,desc in (("primary","All 48"),("all_six","Six fits"),("first_block","First 32"),("equal_name","Equal names")):
            row=report["models"][m][key]
            d=row["decisions"]
            rows.append([label,desc,effect(row["training"],"paired"),passed(d["training_gain"]),
                         passed(d["train"]),passed(d["match_and_retain"])])
    yield table(["Reader","Sample","Blind+ − Omit","Positive","Repair","Match and retain"],rows)
    d=report["joint"]
    yield (f"Across both readers, dropping the question on its own **{passed(d['drop']).lower()}** the repair criteria. "
           f"Blind+ **{passed(d['train']).lower()}** them. Retraining **{passed(d['training_gain']).lower()}** the positive-gain criterion. "
           f"Blind+ **{passed(d['match_and_retain']).lower()}** the criterion for matching Fixed while retaining M. "
           "Omitting the question also shortens the writing sequence. These comparisons do not isolate a semantic "
           "effect at fixed internal positions or address the natural-recording task.")
    yield ("Blind+ adds six fits per reader, each using 448 updates. Total training hours exclude loading and evaluation. "
           +", ".join(label+" "+p(report["models"][m]["training_hours"]) for m,label in names.items())+
           ". Omit requires no fitting. The [test lock](evidence/mix/blind/lock.json) binds the two control conditions "
           "to the original seven-recipe test. The [numerical record](evidence/mix/blind/results.json) includes "
           "both sampling schemes and all training runs.")


if __name__=="__main__":
    mode,*options=sys.argv[1:]
    assert mode in ("save","check") and options in ([],["--files"])
    r=compute(bool(options))
    path=OUT/"results.json"
    text="\n\n".join(sections(r))+"\n"
    if mode=="save":
        freeze(path,r)
        REPORT.write_text(text)
    assert read(path)==r and REPORT.read_text()==text
    print("verified no-stem controls",sha(path),r["joint"])
