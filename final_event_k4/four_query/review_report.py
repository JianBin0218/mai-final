"""Rebuild the reader-facing follow-up tables after the numerical replays."""
from decimal import Decimal, ROUND_HALF_UP
from hashlib import sha256
from pathlib import Path
import json
import re
import sys

from review_region import interval

HERE=Path(__file__).resolve().parent
ROOT=HERE/"evidence/review"
REPORT=HERE/"review_study.md"
MODELS={"qwen":"Qwen2-Audio","dasheng":"MiDashengLM"}
WRITERS={"matched":"Matched","equal":"Matched+","selected":"Matched★",
         "cued":"Cued","tuned":"Cued★","fixed":"Fixed"}


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def fmt(value,digits=2,sign=True):
    x=Decimal(str(value)).quantize(Decimal(1).scaleb(-digits),rounding=ROUND_HALF_UP)
    if x==0:
        x=abs(x)
    return (("+" if x>0 and sign else "")+str(x)).replace("-","−")


def ci(limits,digits=2):
    return "["+", ".join(fmt(z,digits) for z in limits)+"]"


def effect(item,method="crossed"):
    return fmt(item["mean"])+" "+ci(item[method])


def passed(b):
    return "Met" if b else "Missed"


def table(title,rows):
    result="| "+" | ".join(title)+" |\n|---|"+"---:|"*(len(title)-1)
    for row in rows:
        assert len(title)==len(row)
        result+="\n| "+" | ".join(map(str,row))+" |"
    return result


def cue_evidence(c):
    """Maintain the distinction between a cue substitution and replacing the writer."""
    assert c["draws"]==20000
    discovery=c["splits"]["discovery"]
    confirm=c["splits"]["confirmation"]
    d=confirm["decisions"]["cued"]
    yield ("The [prespecified test](review_protocol.md) uses the two-epoch Cued selector on 40 fresh source quartets. "
           "It requires positive lower 95% limits in both readers, resampling quartets alone and then quartets and fits. "
           "Each endpoint must pass under both schemes. All intervals are pointwise.")
    outcomes=[]
    for key,name in [("gain","Change the cue, G"),("outside","Outside full grids, B + I"),("gain_I","Invariant contribution, I")]:
        cells=[]
        for m in MODELS:
            value=confirm["models"][m]["all"]["cued"][key]
            cells.append(effect(value))
        outcomes.append([name,*cells,passed(d[key])])
    yield table(["Test on 40 groups",*MODELS.values(),"Both schemes"],outcomes)
    yield (f"**Main claim, G and B + I together — {passed(d['outside_joint'])}.** "
           f"**Stronger claim, G and I together — {passed(d['invariant_joint'])}.** "
           "A missed criterion means at least one lower limit fell short. "
           "The displayed intervals use both quartet and fit variation. Differences are in percentage points.")
    yield "## What the earlier answers identify"
    yield ("Two earlier questions have opposite correct answers. With the target question and option order held fixed, "
           "success requires answering both recordings correctly. M uses the target as the writing cue and P averages the "
           "two earlier cues. G = M − P changes only the cue within a fit. The signed score 100S subtracts the percentage "
           "of fully inverted grids from that of fully following grids. A full grid covers two earlier and two target questions on one recording.")
    yield ("Assign E if either recording has a full grid. Assign I when the answer to this target is invariant to the two "
           "earlier cues on each recording. B contains the rest. Each contribution is wins minus losses divided by **all** "
           "trials, so E + B + I = G. An oracle may use the correct labels to pick a different earlier answer per recording. "
           "It cannot help in I. This is a bound on selecting from observed answers only.")
    yield ("With only M, P and S, the sharp lower bound for I in points is max(−P, M − 100), always nonpositive. "
           "This is why individual responses matter. The [exact enumeration](review_region.py) uses all 4,096 "
           "binary assignments and the nine vertices in Appendix B. The possible range below is algebraic. "
           "The other brackets describe sampling uncertainty.")
    rows=[]
    for tag,run in [("80 discovery",discovery),("40 test",confirm)]:
        for m,label in MODELS.items():
            a=run["models"][m]["all"]["cued"]
            lo,hi=interval(*(a[k]["mean"] for k in ("M","P","S")),100)
            assert lo<=0 and lo-1.e-8<=a["gain_I"]["mean"]<=hi+1.e-8
            rows.append([label+" · "+tag,fmt(a["S"]["mean"]),ci([lo,hi]),fmt(a["gain_I"]["mean"]),
                         effect(a["vs_oracle"]),fmt(a["won_oracle"]["mean"],sign=False),fmt(a["lost_oracle"]["mean"],sign=False)])
    yield table(["Cued","100S","Possible I","Measured I","Current − oracle","Wins (%)","Losses (%)"],rows)
    yield ("[Knocking or applause](evidence/review/witness.json) illustrates I. Under either earlier question about breathing "
           "or laughter, Qwen denies a knock on both recordings and MiDashengLM reports one on both (fit 17, yes in position A). "
           "With the knock question both models answer yes then no. We selected this example after inspecting the 80 discovery groups. "
           "The pattern of invariant failure and current success holds for 8/12 and 10/12 fit/order combinations.")
    yield "## Expanding the original writer"
    rows=[]
    for m,label in MODELS.items():
        for k in ("equal","selected"):
            r=confirm["models"][m]["all"][k]
            rows.append([label+" · "+WRITERS[k],*[effect(r["change_"+t]) for t in ("M","P","S","repeat")]])
    yield table(["Relative to Matched on 40 groups","Change in M","Change in P","Change in 100S","Change in repeat rate"],rows)
    yield ("Matched+ and Matched★ use the original writer architecture. The data, batch size and update count change "
           "together when moving from the 192-mixture fit. Each difference shares training seed indices. "
           "Repeat denotes agreement between the original prediction and the follow-up prediction.")
    yield "## Changing the whole writer"
    yield ("Matched uses 192 mixtures. Matched+, Cued and Fixed receive the same 1,344 mixtures, 10,752 question exposures, "
           "448 updates, batch size 24 and option-order rule. Fixed ignores the writing question. Each star denotes the "
           "writer's own best of eight development settings, including when this reuses the same weights. "
           "A fair exposure comparison need not cost equal time. See the [training ledger](evidence/review/budget.json).")
    rows=[]
    for m,label in MODELS.items():
        model=confirm["models"][m]
        assert model["groups"]==40
        for method,w in WRITERS.items():
            a=model["all"][method]
            pct=lambda key:fmt(a[key]["mean"],sign=False)
            v=[label+" · "+w,pct("M"),pct("P"),fmt(a["S"]["mean"]),pct("repeat")]
            if method=="fixed":
                rows.append([*v,"—","—","—"])
                continue
            rows.append([*v,effect(a["fixed_minus_M"]),effect(a["fixed_minus_P"]),effect(a["fixed_minus_M"],"independent")])
    yield table(["40 groups","M (%)","P (%)","100S","Repeat (%)","Fixed − M","Fixed − P","Fixed − M, independent fits"],rows)
    yield ("Repeat compares the first prediction and the follow-up under the same answer order. Relative to each writer require "
           "a strictly positive lower limit for the P change, a lower limit of at least −5 pp for the M change, and a lower "
           "limit above 50% for Fixed's individual accuracy, on both readers. The second scheme shares seed indices "
           "across methods. The third scheme resamples the two families independently.")
    yield table(["Reference","Quartets only","Quartets and paired fits","Joint decision","Independent fits"],
                [[WRITERS[k],*[passed(v[x]) for x in ("groups_repair","crossed_repair","repair","independent_repair")]]
                 for k,v in confirm["decisions"].items()])
    yield ("Source quartets each contain four mixtures. The 160 new parents and their uploaders are unique within the sample. "
           "The 18 event names are familiar. Earlier inventories outside the specified exclusions include other files "
           "from 141 of these uploaders. The test supports a claim about new sources with this design.")


def natural_evidence(h,scope):
    assert h["draws"]==scope["draws"]==100000
    yield "## Natural recordings and independent training runs"
    yield ("Here success means answering two opposite-label human questions about **one recording**. "
           "The older studies used 472 adaptation files, 80 development files and 100 balanced internal test files from the "
           "public train and validation splits. The primary teacher-only method failed the joint test. Lab, a separate "
           "control with 1,888 extra human labels, passed the five original criteria in the [original analysis](natural_study.md).")
    yield ("The first six fits used the same seed numbers in two different architectures. Below, all three columns concern the "
           "same Lab minus original-question Matched difference on the same 100 files. The complete bootstrap distribution "
           "integrates over training indices and 50 exchange pairs by polynomial convolution. "
           "Enumerating all 720 fit alignments measures sensitivity to pairing, with no probability interpretation for success.")
    legacy=json.loads((ROOT.parent/"natural/results.json").read_bytes())
    rows=[]
    for m,label in MODELS.items():
        law=read(m+"-six-law")
        old=legacy["models"][m]["evaluation"]["full"]["contrasts"]["labels-matched"]["match_pair"]
        assert abs(law["mean"]-old["mean"])<1.e-8 and law["alignment_count"]==720
        rows.append([label,effect(old),ci(law["paired"],3),ci(law["independent"],3),
                     ci(law["lower_range"],3),str(law["passing"])+"/720"])
    yield table(["Original six","Original 20k draws","Paired, full law","Independent, full law","Range of paired lower limits","Meet −5"],rows)
    yield ("For six draws there are 462 possible fit-count vectors. Give each its multinomial mass. Conditional on "
           "counts on the two sides, histogram the 50 possible single-exchange differences. Convolve this histogram "
           "with itself to obtain the sum over 50 draws. Mix over counts using either the specified alignment or "
           "independent multinomial weights. The [implementation](review_exact.py) uses floating-point FFTs and "
           "the inverse discrete CDF at 2.5% and 97.5%. These are properties of the empirical resampling law. "
           "They do not guarantee exact population coverage.")
    yield ("The replication uses **ten new fits per family** with no seed alignment across families. Each Lab model shares "
           "an index with its own Wide parent. All methods share the same resampled recording exchanges. The 16-fit summary "
           "adds the original six. The 20 other recordings are disjoint, with three questions of one sign and one of the other. "
           "Their ten swaps are analyzed separately. Only one additional balanced file was available.")
    rows=[]
    decision=[]
    for cohort,tag in [("ten","100 files · 10"),("sixteen","100 files · 16"),("stress","20 files · 10")]:
        for m,label in MODELS.items():
            r=h["models"][m][cohort]["standard"]
            d=r["contrasts"]
            assert r["n_files"]==(20 if cohort=="stress" else 100)
            rows.append([label+" · "+tag,fmt(r["summary"]["lab"]["P"]["mean"],sign=False),
                         *[effect(d[k],"independent") for k in ("original","new","adapt","raw")]])
        v=h["decisions"][cohort]
        decision.append([tag,*[passed(v[k]) for k in ("task","wide_gain","raw_retention")]])
    yield table(["Reader · files · fits","Lab (%)","Lab − M","Lab − P","Lab − Wide","Lab − Raw"],rows)
    yield ("Test the original three criteria against Matched plus strictly positive lower limits against text alone and "
           "exchanged recordings. Check improvement over Wide and retention within five points of Raw separately. "
           "Require both readers and both resampling schemes, keeping whole swaps together throughout.")
    yield table(["Recordings · fits","Five task criteria","Gain over Wide","Retain vs Raw"],decision)
    rows=[]
    for m,label in MODELS.items():
        fresh=h["models"][m]["ten"]
        for k,name in (("standard","Standard"),("both_layouts","Both option orders"),("novel_stems","No repeated stems"),
                       ("intact","Strict uploaders"),("unanimous","Unanimous labels")):
            v=fresh[k]
            d=v["contrasts"]["original"]
            rows.append([label+" · "+name,v["n_files"],v["pairs"],effect(d,"independent"),
                         *[passed(d["independent"][0]>=-mgn) for mgn in (3,5,10)]])
    yield table(["Lab − M, ten fits","Files","Pairs","Difference (pp)","−3","−5","−10"],rows)
    yield ("The prespecified tolerance is −5 pp. Other tolerances and scoring rules are sensitivity analyses. "
           "No repeated stems excludes literal support or development stems from the scored pair. Unanimous means all "
           "three votes agree on each question. These two restrictions weight eligible pairs equally. The strict uploader "
           "check uses intact swaps involving 48 recordings.")
    rows=[]
    for m,label in MODELS.items():
        ten=h["models"][m]["ten"]["standard"]
        u=ten["precision"]
        rows.append([label,ci(ten["contrasts"]["original"]["exchanges"]),ci(u["mc99_lower"],3),
                     ci(u["omit_one_lab_mean"]),ci(u["omit_one_reference_mean"])])
    yield table(["Ten fits","Recording-only interval","Simulation bracket for lower limit","Omit one Lab","Omit one Matched"],rows)
    yield ("The 99% binomial rank bracket quantifies simulation error in the estimated 2.5th percentile. "
           "The last two columns give the range of **mean differences** after dropping any one fit on the named side. "
           "More fits add no independent recordings.")
    stress_files=read("stress_audio")["recordings"]
    first=json.loads((ROOT.parent/"natural/sources.json").read_bytes())
    dev=json.loads((HERE.parent/"reuse/field.json").read_bytes())
    seen={s for r in first["support"]+dev["recordings"] for s in r["stems"]}
    past={s for r in first["recordings"] for s in r["stems"]}
    assert len(stress_files)==20 and all(r["split"]=="val" for r in stress_files)
    assert sum(sum(r["bits"]) for r in stress_files)==54
    assert sum(x in (1,2) for r in stress_files for x in r["yes"])==49
    assert sum(t in seen for r in stress_files for t in r["stems"])==17
    assert sum(t in (seen|past) for r in stress_files for t in r["stems"])==18
    assert sum(bool(r["older_author"] or r["fsd_author"]) for r in stress_files)==3
    yield ("The extra 20 files all come from validation. Their uploaders are distinct from those in all three Clotho "
           "sets, although three have other files in wider historical inventories. Of 80 prompts, 17 also occur in "
           "adaptation or development and one more occurs in the 100. On 49 questions the vote is split 2–1. "
           "There are 54 positive labels. An always-yes reader would get 67.5% of single "
           "questions right but no opposite-label pairs. Balanced single accuracy weights the two classes equally within "
           "each recording. The original five-criterion decision keeps its original single-question rule.")
    rows=[]
    for m,label in MODELS.items():
        stress=h["models"][m]["stress"]["standard"]
        r=stress["summary"]["lab"]
        d=stress["contrasts"]
        rows.append([label,*[fmt(r[k]["mean"],sign=False) for k in ("single","balanced","P")],
                     effect(d["text"],"independent"),effect(d["sound"],"independent")])
    yield table(["20 files · Lab","Single (%)","Balanced (%)","Paired (%)","Paired gain over text","Paired gain over swap"],rows)
    yield "## How much does the natural reference matter?"
    rows=[]
    for m,label in MODELS.items():
        for k,title in (("six","Original six"),("ten","New ten"),("equal","Matched+"),("selected","Matched★")):
            est=scope["models"][m][k]
            hmodel=h["models"][m]
            diff=(hmodel["expanded"]["original"][k]["Lab_minus_M"] if k in ("equal","selected")
                  else hmodel[k]["standard"]["contrasts"]["original"])
            rows.append([label+" · "+title,*[fmt(est[f]["mean"],sign=False) for f in ("M","P")],
                         *[effect(est[n],"independent") for n in ("gain","gain_I","vs_oracle")],effect(diff,"independent")])
    yield table(["100 files","M (%)","P (%)","Cue gain","I contribution","Current − oracle","Lab − M"],rows)
    yield ("Use one grid per positive-negative pair and layout here. Both target answers must remain unchanged under the "
           "two other questions to count as I. Each cue comparison shares fit indices. For the last column use independent "
           "fits, ten Lab fits against each expanded six-fit Matched reference and the corresponding Lab fits for each original "
           "reference. No expanded reference replaces a prespecified decision. The controlled sharp region is specific to changing "
           "one source across two files. The unbalanced set has no opposite-label earlier cues for this diagnostic.")


def make():
    study=read("controlled")
    human=read("human")
    scope=read("natural_cues")
    assert study["protocol"]==human["protocol"]==scope["protocol"]==sha256((HERE/"review_protocol.md").read_bytes()).hexdigest()
    pieces=["# What does changing the writing question recover?",
            "[Design](review_protocol.md) · [Additional references](review_reference.md) · [Cue oracle](review_scope.md) · "
            "[Controlled lock](evidence/review/lock-controlled.json) · [Natural lock](evidence/review/lock-natural.json)",
            *cue_evidence(study),*natural_evidence(human,scope),
            "## Replay",
            "Run from the project root after restoring the [score archive](README.md). All commands below use CPU only.",
            "~~~sh\nq=final_event_k4/four_query\n"
            "export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
            "for stage in review_budget review_cues review_human review_scope review_exact\ndo\n"
            '  taskset -c 0-3 python3 -B "$q/$stage.py" complete || exit 1\ndone\n'
            "for stage in review_cue_test review_region review_human_test\ndo\n"
            '  taskset -c 0-3 python3 -B "$q/$stage.py" --complete || exit 1\ndone\n'
            'taskset -c 0-3 python3 -B "$q/review_witness.py"\n'
            'taskset -c 0-3 python3 -B "$q/review_report.py" check\n~~~',
            "[Controlled estimates](evidence/review/controlled.json) · [Natural estimates](evidence/review/human.json) · "
            "[Cue changes on human questions](evidence/review/natural_cues.json)"]
    text="\n\n".join(pieces)+"\n"
    for path in re.findall(r"\]\(([^)]+)\)",text):
        assert (HERE/path).is_file(),path
    return text


if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in (["write"],["check"])
    record=make()
    if sys.argv[1]=="write":
        REPORT.write_text(record)
    assert REPORT.read_text()==record
    print(REPORT.name,"verified from the controlled and natural estimates")
