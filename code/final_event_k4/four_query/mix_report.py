"""Recreate the mixed training report from the checked archives."""
from fractions import Fraction as F
from pathlib import Path
import json
import sys

from review_report import fmt, ci, effect, table, passed, MODELS

HERE=Path(__file__).resolve().parent
ROOT=HERE/"evidence/mix"
REPORT=HERE/"mix_study.md"
GRID=(0,1,2,4,8,12,16)
VIEWS={"primary":"48, five fits","all_six":"48, six fits","first_block":"First 32, five fits",
       "equal_name":"Equal names, five fits"}


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def arm(k):
    return f"early{k:02d}"


def ratio(k):
    return f"{100*k/16:g}%"


def p(x):
    return fmt(x,sign=False)


def level(row,key):
    return p(row[key]["mean"])


def describe(choices,k):
    roles=[label for key,label in (("selected","selected"),("compromise","compromise"))
           if choices[key]==k]
    return ", ".join(roles) or "—"


def summary(a):
    items=[]
    for m,reader in MODELS.items():
        row=a["models"][m]
        x=row["primary"]
        c=x["contrasts"]
        d=x["decisions"]
        items.append([reader,ratio(row["choice"]["selected"]),effect(c["policy"]["M"],"paired"),
                      effect(c["policy"]["P"],"paired"),passed(d["policy"]),
                      effect(c["fixed_selected"]["P"],"independent"),
                      passed(d["match_and_retain"])])
    return table(["Reader","Selected","ΔM vs zero","ΔP vs zero","Repair","Fixed − selected P","Match and retain"],items)


def development(a):
    rows=[]
    for r in a["choice"]["grid"]:
        k=r["k"]
        rows.append([ratio(k),int(k*672),p(r["M"]),p(r["P"]),p(r["single"]),fmt(r["S"]),
                     describe(a["choice"],k)])
    return table(["Cross-slot","Exposures changed","M","P","Single","100S","Role"],rows)


def grid(a):
    rows=[]
    x=a["primary"]
    for k in (*GRID,None):
        z=x["levels"][arm(k) if k is not None else "fixed"]
        name=ratio(k) if k is not None else "Fixed"
        rows.append([name,level(z,"M"),level(z,"P"),level(z,"single"),fmt(z["S"]["mean"]),
                     p(z["repeat"]["mean"]),fmt(z["gain"]["mean"]),fmt(z["gain_I"]["mean"]),
                     ", ".join(p(t) for t in z["P"]["by_seed"])])
    return table(["Cross-slot","M","P","Single","100S","Repeat","G","J","P for each of the five fits"],rows)


def diagnose(x):
    rows=[]
    for tag,label in [("policy","Selected − zero"),("fixed_selected","Fixed − selected"),
                      ("fixed_zero","Fixed − zero"),("alternative","Compromise − zero"),
                      ("fixed_alt","Fixed − compromise")]:
        a=x["contrasts"][tag]
        coupling=a["fit_scheme"]
        for method,desc in (("groups","Quartets"),(coupling,coupling.title()+" fits")):
            rules=a["rules"][method]
            failed=[k for k in ("M","P","single") if not rules[k]]
            rows.append([label,desc,effect(a["M"],method),effect(a["P"],method),
                         effect(a["level"],"paired" if method=="independent" else method),
                         ", ".join(failed) or "None"])
    return table(["Contrast","Draw","ΔM","ΔP","Single of first system","Missed criteria"],rows)


def sensitivity(a):
    rows=[]
    for key,desc in VIEWS.items():
        x=a[key]
        c=x["contrasts"]
        d=x["decisions"]
        rows.append([desc,effect(c["policy"]["M"],"paired"),effect(c["policy"]["P"],"paired"),
                     effect(c["fixed_selected"]["M"],"independent"),
                     effect(c["fixed_selected"]["P"],"independent"),
                     passed(d["policy"]),passed(d["fixed_selected"])])
    for k in ("policy","fixed_selected"):
        x=a["primary"]["contrasts"][k]
        alt="paired" if x["fit_scheme"]=="independent" else "independent"
        if k=="policy" and a["choice"]["selected"]==0:
            continue
        left=[effect(x[j],alt) for j in ("M","P")]
        decision=passed(x["rules"][alt]["pass_all"])
        if k=="policy":
            rows.append(["Selected − zero, independent fits",*left,"—","—",decision,"—"])
        else:
            rows.append(["Fixed − selected, paired fits","—","—",*left,"—",decision])
    return table(["Sensitivity","Selected ΔM","Selected ΔP","Fixed − selected M","Fixed − selected P",
                  "Repair","Replacement"],rows)


def frontier(a):
    f=a["primary"]["frontier"]
    d=f["development"]
    e=f["test_diagnostic"]
    rows=[[ratio(k),effect(f["by_arm"][arm(k)],"groups"),effect(f["by_arm"][arm(k)],"independent")]
          for k in GRID]
    if e["left"]==e["right"]:
        recipe=ratio(e["left"])
    else:
        recipe=f'{p(100*float(F(e["left_weight"])))}% weight on the {ratio(e["left"])} recipe and the rest on {ratio(e["right"])}'
    return [f'The development penalty is λ = {d["penalty"]}. Each row gives Fixed P minus the penalized early score Pₖ + λ(Mₖ − M₀ + 5), in points.',
            table(["Cross-slot","Quartets only","Quartets and fits"],rows),
            f'The smallest estimated gap is **{fmt(f["gap"])} pp**. The minimum lower limits are {fmt(f["lower"]["groups"])} and {fmt(f["lower"]["independent"])} pp. '
            f'Positive under both schemes — {passed(f["above_zero"])}. Above five points — {passed(f["above_five"])}.',
            f'The descriptive optimum under the retention constraint is P = {p(e["P"])}% ({recipe}). Fixed scores {p(f["fixed_P"])}%. '
            'This calculation uses the test outcomes, so it measures the tightness of the bound only.']


def cue_rows(a,law):
    main=[]
    sensitivity=[]
    omission=[]
    limits=[]
    margin=[]
    distribution=[]
    for n,rows in ((40,a["previous"]),(48,{m:x["cued"] for m,x in a["models"].items()})):
        for m,reader in MODELS.items():
            x=rows[m]
            data=x["all"]
            name=f"{reader}, {n}"
            main.append([name,level(data,"M"),level(data,"P"),fmt(data["S"]["mean"]),
                         *[effect(data[k],"paired") for k in ("gain","outside","gain_I")],
                         passed(x["primary"])])
            lower=[t["outside"]["paired"][0] for t in x["omit"].values()]
            sensitivity.append([name,effect(x["equal_name"]["outside"],"paired"),
                 effect(x["omit"]["17"]["outside"],"paired"),str(sum(q<=0 for q in lower))+"/6",
                 effect(x["first_block"]["outside"],"paired") if n==48 else "—"])
            exact=law["previous" if n==40 else "new"][m]
            distribution.append([name,ci(data["outside"]["paired"]),ci(exact["all"]["crossed"]),
                              *[fmt(exact["omit"][str(s)]["crossed"][0]) for s in (17,23,41,53,67,79)]])
            for seed,z in x["omit"].items():
                omission.append([name,seed,*[effect(z[k],"paired") for k in ("gain","outside","gain_I")]])
            limits.append([name,*[ci(x["bounds"][k]) for k in ("MPS","MPSD","MPSDq","by_target")],
                           fmt(x["bounds"]["observed"])])
            margin.append([name,level(data,"D"),level(data,"q"),level(data,"won_I"),level(data,"lost_I"),
                           effect(data["certificate"],"paired")])
    return [table(["Reader, quartets","M","P","100S","G","Outside E","J","Primary"],main),
            'Each interval resamples quartets and six frozen Cued fits. E marks a full following or reversing grid on either recording. I marks an unchanged answer to the target across both earlier questions on each recording. '
            'J is the contribution from I, wins minus losses per **all** trials. The rest outside E can still change with the earlier question. The primary test requires positive lower limits on G and the contribution outside E under both sampling schemes.',
            table(["Reader, quartets","Equal names","Omit fit 17","Omissions with lower ≤ 0","First 32"],sensitivity),
            'These sensitivities concern the contribution outside E. Each omission leaves five fits. A lower limit at or below zero means that the directional criterion was missed. The six omissions share data. They are not six independent experiments.',
            '<details><summary>Every leave-one-fit comparison</summary>',
            table(["Reader, quartets","Omit","G","Outside E","J"],omission),
            'We also integrate the full empirical bootstrap distribution by polynomial convolution, conditional on every set of fit counts. The six right columns give the lower endpoint outside E when omitting that fit. Discrete percentiles use the first value whose cumulative probability reaches the given level. This checks Monte Carlo precision. It leaves the original decision rules and limited number of fits unchanged.',
            table(["Reader, quartets","20,000 draws","Full distribution","17","23","41","53","67","79"],distribution),
            '</details>',
            '### What one more count buys',
            'Let d and q be the proportions of **all** trials where the two earlier prompts give invariant replies and the pair fails or succeeds, respectively. '
            'The sharp bounds given M, P, S and d are max(−P, M + d − 1) and min(d, M, 1 + M − 2P − d) in probability units. A positive J follows from these summaries exactly when M + d > 1.',
            table(["Reader, quartets","M P S","Add d","Also add q","Condition on target","Observed J"],limits),
            'Brackets here give compatible values in the observed sample, in points. The last interval averages the bounds given M, d and q within each target name at the observed frequencies. The directly observed J uses joint responses.',
            table(["Reader, quartets","d","q","Wins on I","Losses on I","M + d − 100, pp"],margin),
            'Only the final column in this second table gives a sampling interval. It uses the signed margin, before taking the maximum with −P. '
            'A positive empirical lower bound alone does not establish a population gain. See the [sharp construction and counterexample](mix_extension.md) and [exact enumeration](evidence/mix/theory.json).']


def transfer(a):
    rows=[]
    checks=[]
    for m,reader in MODELS.items():
        for split in ("original","stress"):
            x=a["models"][m][split]
            z=x["primary"]
            name=f'{reader}, {x["files"]}'
            checks.append([name,f'{x["changed_answers"]}/{x["calls"]}',
                           *[fmt(x["archived_zero_shift"][k]) for k in ("M","P")]])
            for label in ("baseline","selected","compromise"):
                curr=z[label]
                rate=curr if label=="baseline" else curr["level"]
                diffs=["—","—"] if label=="baseline" else [effect(curr["difference"][k],"paired") for k in ("M","P")]
                rows.append([name,label.title(),*[level(rate,k) for k in ("M","P","balanced_followup")],*diffs])
    return [table(["Reader, files","Early writer","M","P","Balanced single","ΔM vs zero","ΔP vs zero"],rows),
            'Each positive–negative pair shares a natural recording. M allows two writes. P reuses one record written for a third, distinct question. Balanced single averages the positive and negative decisions from those follow-up trials. '
            'These are five-fit transfer checks on previously scored files. We used no natural labels to train these writers. Whole exchange pairs and aligned fits are resampled 100,000 times. '
            'This task cannot test the two-recording cue decomposition.',
            '#### Repeating the zero endpoint',
            table(["Reader, files","Changed decisions","ΔM","ΔP"],checks),
            'Changes compare the new zero-endpoint run to the archived Matched+ predictions over all six fits and all prompts and layouts. All effects in the transfer table use the current run as reference.']


def resources():
    rows=[]
    for m,name in MODELS.items():
        values=[read(f"{m}/{arm(k)}-{seed}") for k in GRID if k for seed in (17,23,41,53,67,79)]
        assert len(values)==36 and all(r["questions"]==10752 and r["steps"]==448 for r in values)
        rows.append([name,len(values),sum(r["questions"] for r in values),sum(r["steps"] for r in values),
                     p(sum(r["train_seconds"] for r in values)/3600),max(r["peak_MiB"] for r in values)])
    cost=table(["Reader","New fits","Read examples","Updates","Fit hours","Peak allocated MiB"],rows)
    added=[read(f"{folder}/{m}/{tag}") for m in MODELS
           for folder,tags in (("between",[arm(k)+"-17" for k in (5,6,7)]),
                               ("blind",["blind-"+str(s) for s in (17,23,41,53,67,79)]))
           for tag in tags]
    assert len(added)==18 and all(v["questions"]==10752 and len(v["trace"])==448 for v in added)
    assert sum(r[1] for r in rows)==72
    combined=sum(read(f"{m}/{arm(k)}-{s}")["train_seconds"] for m in MODELS for k in GRID if k
                 for s in (17,23,41,53,67,79))+sum(v["train_seconds"] for v in added)
    cost+=("\n\nThe table covers only the main grid. Six further pilot fits for the finer grid and twelve for Blind+ "
           f"bring the total to 90 new fits, 967,680 labelled exposures, 40,320 updates and {p(combined/3600)} recorded training hours. "
           "The zero fraction, Fixed and Cued reuse archived weights. Omit has no fit of its own.")
    traces=[]
    for m,name in MODELS.items():
        for k in GRID:
            runs=[]
            for seed in (23,41,53,67,79):
                if not k:
                    pth=ROOT.parent/"review"/m/f"matched-varied-{seed}-ep2.json"
                    rate=json.loads(pth.read_bytes())["train_accuracy"]
                else:
                    fit=read(f"{m}/{arm(k)}-{seed}")
                    assert len(fit["trace"])==448
                    rate=sum(r[1] for r in fit["trace"][224:])*100/5376
                runs.append(rate)
            traces.append([name,ratio(k),*[p(r) for r in runs],p(sorted(runs)[2])])
    return "\n\n".join([cost,"### What happened during training?",
           "This descriptive check was added after inspecting the optimization traces. "
           "It counts correct single prompts as each batch was encountered in epoch two, excluding the pilot. "
           "These percentages describe the evolving model on the training data. They cannot replace an evaluation of the final checkpoint. "
           "The unstable runs remain in all primary estimates.",
           table(["Reader","Cross-slot","23","41","53","67","79","Median"],traces)])


def report(a,natural,lock,parents,cost,law):
    assert a["draws"]==20000 and natural["draws"]==100000 and a["lock"]==natural["lock"]
    cohort=lock["cohort"]
    assert cohort["groups"]==48
    n=sum(sorted(parents["labels"].values(),reverse=True)[:5])
    out=['# Can an early audio writer learn to handle a change of question?',
         '[Design](mix_protocol.md) · [Exposure lock](evidence/mix/design.json) · [Test lock](evidence/mix/lock.json) · [Controlled estimates](evidence/mix/results.json) · [Natural estimates](evidence/mix/natural.json)',
         'On each recording an early writer stores four vectors using a question stem. The reader then gets one record and one prompt. M requires both recordings correct when the writing question matches the prompt. P requires both correct when the writer saw a question about the other sound. '
         'Fixed uses one question-independent record, so M and P coincide. Percentages give levels. Differences are percentage points. Intervals are pointwise 95% percentile intervals.',
         '## The decision on 48 new quartets',summary(a),
         'Repair requires a positive lower limit on ΔP against the zero endpoint, a lower limit of at least −5 points on ΔM, and follow-up single accuracy above 50% at the lower limit. '
         'Matching Fixed while retaining M requires the lower limit on selected P minus Fixed P to reach −5 and retention against zero. '
         'A missed criterion can reflect uncertainty. The last column does not require a gain over zero.',
         'The two-reader decisions are **'+passed(a["decisions"]["policy"])+'** for repair, **'+passed(a["decisions"]["match_and_retain"])+'** for matching and retaining, and **'+passed(a["decisions"]["fixed_selected"])+'** for replacing the selected writer with Fixed under the same three repair criteria.',
         'To hold the writer architecture constant, see [omission versus retraining](mix_blind_results.md). '
         'A [post hoc change-rate check](mix_use.md) separately asks how often users would need to change questions for Fixed to lead all seven recipes.',
         '## What changed in training',
         'Only the stem supplied to the early writer changes. Cross-slot quartets cover all four truth combinations equally. Both backbones use the same index sequence. '
         'Within each backbone and seed, initial tensors, recordings, answer orders, reader prompts, targets, optimization and the number of updates are held fixed. Zero is the archived Matched+ fit. Fixed differs in architecture and optimization.',
         'The [finer development grid](mix_between_results.md) checks three intermediate fractions after the first five Qwen pilot results. Its selection, costs and outcomes are separate from this seven-recipe test.',
         'The development rule maximizes P on 32 quartets at seed 17 subject to M within five points of zero or better. The separate compromise maximizes min(M, P). Both choices break ties by M and then by smaller fraction. '
         'Primary results average fits 23, 41, 53, 67 and 79. No votes are combined at inference.',
         f'The test uses 192 new source IDs with 192 distinct uploaders and {cohort["names"]} names. The five most frequent names account for {n}/192 sources. '
         f'{cohort["earlier_40_overlap"]} uploaders contributed other recordings to the previous 40 quartets. The first 32 exclude those uploaders. Only {cohort["outside_history"]} uploaders are absent from the wider archive. '
         'The recordings are new. These tests do not establish transfer to new uploader populations.',
         'Whole quartets are sampled together across systems in 20,000 draws. Crossed intervals additionally sample training fits, paired across early recipes and independent for Fixed comparisons. '
         'Each decision requires both quartet-only and crossed limits. Equal-name sensitivity uses fixed inverse frequencies of the target names and renormalizes within every draw. '
         'The [linear bound](mix_frontier.md) covers every fixed mixture of the seven recipes that retains M in expectation. It does not cover routing on individual items. Check Fixed’s own retention separately.']
    for m,reader in MODELS.items():
        x=a["models"][m]
        assert x["choice"]==lock["choices"][m]
        out.extend([f"## {reader}","### Development choice",development(x),
                    "### Test estimates",grid(x),
                    'Single is follow-up single-question accuracy. Repeat is agreement with the reply to the earlier question. '
                    '100S measures the difference between the two full directional grid rates. G and J compare different writing questions within a fit.',
                    "### Decisions",diagnose(x["primary"]),
                    "### Sensitivity to the sample and fit coupling",sensitivity(x),
                    "### Could another fraction close the gap?",*frontier(x)])
    out.extend(['## Independent recordings for the Cued intervention',*cue_rows(a,law),
                '## Transfer to human questions',*transfer(natural),
                '## Computational cost',cost,
                'Each new fit uses 10,752 labelled read examples and 448 updates. The grid incurs extra search cost. Elapsed training hours exclude development scoring, feature preparation, loading, interruptions between checkpoints, and test inference. Peak allocation is cumulative within a training process.',
                '## Reproduction',
                'From the repository root use the Python and NumPy versions in the release. These steps read archived option scores and fit metadata. They require no GPU, recordings or model downloads.',
                '```sh\nq=final_event_k4/four_query\nexport PYTHONPATH="$q:final_event_k4/reuse:final_event_k4/coupling"\nexport OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1\npython3 "$q/mix_lock.py" complete\npython3 "$q/mix_theory.py" check\npython3 "$q/mix_stats.py" check\npython3 "$q/mix_natural.py" check\npython3 "$q/mix_law.py" check\npython3 "$q/mix_test.py" --complete\npython3 "$q/mix_report.py" check\npython3 "$q/mix_between.py" check\npython3 "$q/mix_between_stats.py" check\npython3 "$q/mix_blind.py" check\npython3 "$q/mix_blind_stats.py" check\npython3 "$q/mix_use.py" check\n```',
                'The [earlier study](review_study.md) documents the previous samples, selector and natural supervision controls. The two controlled sets remain separate.'])
    return "\n\n".join(out)+"\n"


if __name__=="__main__":
    mode,=sys.argv[1:]
    assert mode in ("save","check")
    contents=report(read("results"),read("natural"),read("lock"),read("parents"),resources(),read("law"))
    if mode=="save":
        REPORT.write_text(contents,encoding="utf-8")
    assert REPORT.read_text(encoding="utf-8")==contents
    print("checked",REPORT.name,len(contents.encode()),"bytes")
