"""Regenerate a stand-alone account of the Qwen fit study from the frozen scores."""
from itertools import permutations
from pathlib import Path
import json
import re
import sys
from statistics import mean

from review_report import fmt, effect, table, passed, ci
from review_stability import (check, sha, ledger, STUDY, OUT, LAB_FITS, OLD_FITS, REF, SUP,
                              PROTOCOL, SPLITS, output)
from review_human import DRAWS, RNG
from stability_scores import summary

HERE=Path(__file__).resolve().parent
DOC=HERE/"stability_results.md"
TAGS={"thirty":"New 30","ten":"Earlier 10"}
COHORT={"original":"100 balanced","stress":"20 unbalanced"}


def number(x,n=2):
    return fmt(x,n,False)


def formatted(value):
    return effect(value,"independent")


def direct(runs,flags):
    """Re-evaluate the empirical policy over actual starts and backups."""
    return mean(runs[j if flags[i] else i] for i,j in permutations(range(len(runs)),2))


def verify(r,initial,ref,sup):
    n=len(ref)
    full=ledger(ref,sup)
    for side in ("reference","wide"):
        assert r["timing"][side]==summary(full[side])
        for row,stamp in zip(r["training"][side],full[side],strict=True):
            assert row["flag"]==(row["train"]<=50)
            assert all(row[k]==stamp[k] for k in row)
    for k in SPLITS:
        base=r[k]["standard"]
        assert base["fits"]==n
        assert base["groups"]==dict(original=50,stress=10)[k]
        if n==10:
            key="ten" if k=="original" else "stress"
            assert base==initial[key]["standard"]
            assert r[k]["scores"]==initial[k+"_hash"]
        else:
            assert n==30 and r[k]["scores"]==sha(output(k))
        retried={}
        for metric,values in r[k]["per_fit"].items():
            early=metric in ("M","P")
            side="reference" if early else "wide"
            assert len(values)==n and all(0<=v<=100 for v in values)
            assert abs(mean(values)-base["summary"]["matched" if early else metric][metric if early else "P"]["mean"])<1.e-8
            new=direct(values,[t["flag"] for t in r["training"][side]])
            retried[metric]=new
            cell=r[k]["retry_effects"][metric]
            assert abs(cell["retry"]["mean"]-new)<1.e-8
            assert abs(cell["shift"]["mean"]-(new-mean(values)))<1.e-8
        for name,right in (("original","M"),("new","P"),("adapt","wide")):
            cell=r[k]["contrasts"][name]
            assert base["contrasts"][name]==cell["first"]
            assert abs(retried["lab"]-retried[right]-cell["retry"]["mean"])<1.e-8
            assert abs(cell["retry"]["mean"]-cell["first"]["mean"]-cell["shift"]["mean"])<1.e-8


def checked():
    data=json.loads((STUDY/"results.json").read_bytes())
    assert data["design"]==PROTOCOL and data["draws"]==DRAWS and data["random"]==RNG
    assert data["lock"]==check()
    prior=json.loads((OUT/"human.json").read_bytes())["models"]["qwen"]
    samples=data["samples"]
    verify(samples["ten"],prior,OLD_FITS,LAB_FITS)
    verify(samples["thirty"],prior,REF,SUP)
    assert samples["ten"]["timing"]["wide"]["flags"]==[2015]
    return samples


def task(r):
    z=r["standard"]
    fail=[k for k in ("M","P","single","text","sound")
          if not all(v["criteria"][k] for v in z["decision"].values())]
    assert (not fail)==all(v["task"] for v in z["decision"].values())
    return "Missed "+", ".join(fail) if fail else "Met all five"


def flags(samples):
    rows=[]
    for tag,name in TAGS.items():
        for method,desc in (("reference","Matched"),("wide","Fixed → Wide → Lab")):
            t=samples[tag]["timing"][method]
            count=len(t["flags"])
            rows.append([name,desc,str(count)+"/"+str(t["n"]),", ".join(map(str,t["flags"])) or "None",
                         number(100*t["upper95"])+"%" if tag=="thirty" else "—",number(t["attempts"],3)])
    return table(["Runs","Training family","Flags","Seeds","Upper 95%","Mean attempts with one retry"],rows)


def rates(samples):
    rows=[]
    for tag,name in TAGS.items():
        for split,title in COHORT.items():
            a=samples[tag][split]
            z=a["standard"]["summary"]
            rows.append([name,title,*[number(z[k][q]["mean"]) for k,q in
                          (("matched","M"),("matched","P"),("wide","P"),("lab","P"),("native","P"))],task(a)])
    return table(["Fits","Files","Matched M","Matched P","Wide","Lab","Raw","Decision"],rows)


def uncertainty(samples):
    rows=[]
    for tag,name in TAGS.items():
        for split,title in COHORT.items():
            r=samples[tag][split]["standard"]
            c=r["contrasts"]
            for scheme,desc in (("exchanges","Swaps"),("independent","Swaps and fits")):
                rows.append([name+" · "+title,desc,ci(c["original"][scheme]),
                             *[fmt(c[k][scheme][0]) for k in ("new","text","sound")],
                             number(r["summary"]["lab"]["single"][scheme][0])])
    return table(["Fits and files","Resampling","Lab − M interval","Lab − P","Lab − text","Lab − swap","Lab single"],rows)


def changes(samples):
    rows=[]
    for tag,name in TAGS.items():
        for split,title in COHORT.items():
            r=samples[tag][split]["standard"]
            rows.append([name,title,*[formatted(r["contrasts"][k]) for k in ("original","new","adapt","raw")]])
    return table(["Fits","Files","Lab − M","Lab − P","Lab − Wide","Lab − Raw"],rows)


def retry_table(samples):
    rows=[]
    for tag,name in TAGS.items():
        for split,title in COHORT.items():
            r=samples[tag][split]
            for key,metric,answer in (("original","M","M"),("new","P","P")):
                delta=r["contrasts"][key]
                effects=r["retry_effects"]
                rows.append([name+" · "+title,answer,formatted(effects[metric]["shift"]),
                    formatted(effects["lab"]["shift"]),formatted(delta["shift"]),formatted(delta["retry"])])
    return table(["Fits and files","Reference","Shift in reference","Shift in Lab","Shift in gap","Gap with one retry"],rows)


def row_table(s):
    rows=[]
    train=s["training"]
    a,b=[s[k]["per_fit"] for k in SPLITS]
    for i,(m,f) in enumerate(zip(train["reference"],train["wide"],strict=True)):
        def label(item):
            return str(item["seed"])+("†" if item["flag"] else "")
        rows.append([label(m),number(m["train"]),number(a["M"][i],3),number(a["P"][i],3),
                     number(b["M"][i]),number(b["P"][i]),label(f),number(f["train"]),number(f["development"]),
                     number(a["wide"][i],3),number(a["lab"][i],3),number(b["wide"][i]),number(b["lab"][i])])
    return table(["Matched seed","Train","M 100","P 100","M 20","P 20","Fixed seed","Train","Dev",
                  "Wide 100","Lab 100","Wide 20","Lab 20"],rows)


def make(samples):
    new=samples["thirty"]
    ref=new["timing"]["reference"]
    wide=new["timing"]["wide"]
    old=samples["ten"]["original"]
    failures=sum(len(v["flags"]) for v in (ref,wide))
    parent=("The Fixed flag recurred." if wide["flags"] else
            "The Fixed flag did not recur. Even zero flags in 30 runs allow a rate as high as "+
            number(100*wide["upper95"])+"% at the one-sided 95% limit.")
    comment=("The estimated shifts below depend on the flagged runs. Always keep the unfiltered estimates above as the main result."
             if failures else
             "No first attempt in either new family triggered a second. A zero shift on this sample gives no new evidence "
             "about whether a retry helps when training fails. An empirical bootstrap cannot produce a failure it has never seen.")
    flagset=[(i,t) for i,t in enumerate(new["training"]["wide"]) if t["flag"]]
    (index,failed),=flagset
    assert failed["seed"]==4124 and not ref["flags"]
    assert all(task(new[k])=="Met all five" for k in SPLITS)
    main=new["original"]
    rate=main["per_fit"]
    other=[v for j,v in enumerate(rate["lab"]) if j!=index]
    missing=(1-wide["fraction"])**wide["n"]
    sections=[
        "# How often did the Qwen training failure recur?",
        "[Plan](stability.md) · [Training identity](evidence/review/stability/design.json) · "
        "[Weights and training flags locked before scoring](evidence/review/stability/lock.json) · "
        "[Estimates](evidence/review/stability/results.json) · [Earlier two-reader study](review_study.md)",
        "We saw one failed Qwen parent in the ten-fit replication. Seed 2015 had 48.64% single-question accuracy "
        "during its second epoch, 4.30% paired accuracy on development, and 3.625% on the 100 files after human supervision. "
        "The earlier estimate including this fit is "+formatted(old["contrasts"]["original"]["first"])+" pp. "
        "This motivated a separate sample of 30 new fits in each of two families. We never combine these samples.",
        "**"+parent+"** In the new sample, Lab minus Matched on original pairs is "+
        formatted(new["original"]["contrasts"]["original"]["first"])+" pp on the same 100 files. "
        "The new sample addresses variability across training runs on fixed data. It cannot add independent recordings "
        "or change the original two-model decision.",
        "The unfiltered Qwen sample passes all five criteria on each set. The 100-file lower limit passes −5 pp "
        "but misses −3 pp. Its 99% Monte Carlo rank bracket is "+ci(main["standard"]["precision"]["mc99_lower"],3)+
        " pp, so the −3 decision is close even at 100,000 draws. The bracket quantifies simulation error only. "
        "We compare with the 192-mixture Matched reference throughout. This sample does not retest Matched+ or MiDashengLM.",
        "## Detecting a problem during training",
        "A flag requires at most 50% online single-question accuracy across the entire second epoch of balanced mixture training. "
        "For Matched we count 768 responses. For Fixed we count 5,376. The flag precedes the conversion to Wide and the "
        "four epochs of Lab fitting on 1,888 human answers. No run was filtered. We kept the same epoch choices and "
        "trained every Lab descendant. At a 10% failure rate the chance of at least one recurrence in 30 attempts is 95.8%.",
        flags(samples),
        "Seed "+str(failed["seed"])+" reached "+number(failed["train"])+"% during the second epoch and "+
        number(failed["development"])+"% on development pairs. On 100 files the compiled Wide writer obtained "+
        number(rate["wide"][index],3)+"%, then Lab obtained "+number(rate["lab"][index],3)+
        "%. Every other Lab fit scored between "+number(min(other),3)+"% and "+number(max(other),3)+
        "%. Supervision left this run far below its peers.",
        "The upper limit inverts the binomial lower tail at 0.05, separately in each family, assuming independent draws "
        "from one training procedure with a common flag probability. The earlier ten suggested the rule. A flag is "
        "a training statistic and can miss other forms of poor performance.",
        "## All fits, including failures",
        "M allows separate question-aware writes. P uses an earlier question. Wide and Lab each use one record for all questions. "
        "Each pair requires both human questions answered correctly on a single recording. We give equal weight to recordings, "
        "opposite-label pairs within a recording, both orders of the answer options and both remaining writing cues. "
        "These public training and validation recordings do not include the official test split.",
        rates(samples),
        "Scores above are percentages. The next table gives differences in percentage points with pointwise 95% percentile "
        "intervals. Draw each whole exchange in common across methods. Resample Matched fits independently of the Wide and Lab "
        "lineages, sharing indices within a lineage. Each of 100,000 replicates uses 50 or 10 exchanges and the original "
        "number of fits per family. Wide improvement and raw-audio retention are separate checks.",
        changes(samples),
        "The five criteria must pass under both resampling schemes. The interval for Lab minus M must start at or above −5 pp. "
        "The last four columns give only lower endpoints. Lab must beat P, text alone and its exchanged-record control. "
        "Lab single-question accuracy must exceed 50%. The decision uses unrounded values.",
        uncertainty(samples),
        "All new fits, writing and reads used an RTX A6000. The 100- and 20-file subsets use the same projected features as "
        "the ten-fit run, checked byte for byte. A separate process reads one serialization and the current prompt. "
        "The text and full-audio controls are unchanged. The original ten used Blackwell for retrieval. "
        "The [same-record replay](evidence/review/retrieval.json) isolates this difference for the 100 balanced recordings.",
        "## A single retry as a training decision",
        "A trial takes one draw unless its training flag fires. It then accepts a second draw unconditionally. In each family "
        "average all ordered pairs of different positions in the sample. Reuse the chosen parent's Lab descendant. "
        "If k runs are flagged among n, y is a per-fit score, and ȳ is its mean, the change is "
        "(k ȳ − Σ flagged y) / (n − 1). We check this expression against explicit choices for every pair. "
        "The expected number of attempts is 1 + k/n. No extra read is allowed.",
        "We resample the n training runs before forming pairs within each bootstrap sample. The 870 ordered pairs from 30 runs "
        "are dependent. The shift in the gap is the change in Lab minus the change in the reference. "
        "All intervals are in points and include exchanges and fits. We apply this rule retrospectively to the earlier ten "
        "only to describe the motivation for the new test.",
        retry_table(samples),
        comment,
        "The new estimate of the Lab gain on 100 files is "+formatted(main["retry_effects"]["lab"]["shift"])+
        " pp. Its interval includes zero. With only one flagged run, a bootstrap sample of 30 runs omits it with "
        "probability (29/30)³⁰ = "+number(100*missing)+"%. When it is absent the estimated gain is exactly zero. "
        "A positive interval for Lab minus Matched after a retry addresses a different question from whether retrying improves Lab.",
        "## Per-fit audit",
        "All entries except seed identifiers are percentages. † marks a training flag. Dev is the parent's paired score on "
        "32 development quartets. Rows align the two lists for display only. Inference keeps the two families independent. "
        "The two columns marked Train refer to Matched and Fixed respectively. Wide and Lab share the Fixed seed.",
        "### New 30 runs per family",
        row_table(new),
        "### Earlier ten runs per family",
        row_table(samples["ten"]),
        "## CPU replay",
        "After restoring the [score archive](README.md), run the following from the repository root.",
        "~~~sh\nq=final_event_k4/four_query\n"
        "export CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\n"
        'taskset -c 0-3 python3 -B "$q/review_stability.py" check\n'
        'taskset -c 0-3 python3 -B "$q/stability_scores.py" complete\n'
        'taskset -c 0-3 python3 -B "$q/stability_scores.py" audit\n'
        'taskset -c 0-3 python3 -B "$q/stability_report.py" check\n~~~',
    ]
    return "\n\n".join(sections)+"\n"


if __name__=="__main__":
    assert __debug__ and sys.argv[1:] in (["write"],["check"])
    text=make(checked())
    for name in re.findall(r"\]\(([^)]+)\)",text):
        assert (HERE/name).is_file(),name
    if sys.argv[1]=="write":
        DOC.write_text(text)
    assert DOC.read_text()==text
    print("Checked all Qwen training flags, unfiltered estimates and exact per-pair retry averages.")
