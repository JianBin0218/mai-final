"""Separate acoustic, history and joint changes within individual 2x2 recording pairs."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys

from meaning import packets, reviewed, read, fixed, digest, HERE, ci, literal_bit, LABELS


def summary(values):
    lo,hi=ci({"pairs":values})
    return dict(n=len(values),mean=mean(values),ci=[float(lo),float(hi)])


def run(model):
    _,all_records=packets(model)
    grades=reviewed();records=all_records[model]
    report=read(HERE/f"meaning_{model}.json")
    pairs={p["id"]:p for p in read(HERE/"panel.json")["pairs"]}
    reference={r["id"]:r for r in read(HERE/"acoustic_check.json")["pairs"]}
    profiles={};results={}
    for arm in ("listen","fact","topic","frozen"):
        rows=[]
        for case in records:
            k=case["id"];field={(r["audio"],r["history"],r["arm"],r["seed"]):literal_bit(LABELS[grades[r["meaning_key"]]]) for r in case["rows"]}
            for seed in ((17,23,41) if arm=="frozen" else (17,)):
                values=[field[a,h,arm,seed] for a,h in ((0,0),(0,1),(1,0),(1,1))]
                x,y,z,w=values
                empty=[field[a,-1,"listen",17] for a in (0,1)]
                matched=(x==0 and w==1);swapped=(y==0 and z==1)
                if None in values:pattern="unclear"
                else:
                    sound=(x!=z or y!=w);prefix=(x!=y or z!=w)
                    pattern={(False,False):"constant",(True,False):"audio_only",(False,True):"prefix_only",
                             (True,True):"both"}[sound,prefix]
                rows.append(dict(pair=k,wording=pairs[k]["question"],seed=seed,pattern=pattern,cells=values,
                                 matched_both=matched,swapped_both=swapped,robust=matched and swapped,
                                 positive_ranked_higher=reference[k]["concordant"],
                                 pair_gain_with_prefix=((x==0 and z==1)+(y==0 and w==1))/2-int(empty==[0,1])))
        profiles[arm]=rows
        nseeds=3 if arm=="frozen" else 1
        count=Counter(r["pattern"] for r in rows)
        def count_pairs(test):return sum(bool(test(r)) for r in rows)/nseeds
        delta={r["pair"]:mean(v["pair_gain_with_prefix"] for v in rows if v["pair"]==r["pair"]) for r in rows}
        question={r["pair"]:r["wording"] for r in rows}
        omitted=[mean(v for k,v in delta.items() if question[k]!=term) for term in set(question.values())]
        results[arm]=dict(n_pairs=len(delta),patterns={k:v/nseeds for k,v in count.items()},
                          matched_both=count_pairs(lambda r:r["matched_both"]),swapped_both=count_pairs(lambda r:r["swapped_both"]),
                          correct_on_all_four=count_pairs(lambda r:r["robust"]),
                          follows_prefix_on_all_four=count_pairs(lambda r:r["matched_both"] and r["pattern"]=="prefix_only"),
                          both_correct_given_prefix_minus_empty_listen=summary(list(delta.values())),
                          leave_one_wording_out=[min(omitted),max(omitted)])
        target=next(r["metrics"] for r in report["rows"] if r["scope"]=="all" and r["history"]=="both" and r["arm"]==arm and
                    r["seed"]==("mean" if arm=="frozen" else 17))
        empty_score=mean(field_item["pair_gain_with_prefix"] for field_item in rows)
        empty_base=next(r["metrics"]["both_correct"]["mean"] for r in report["rows"] if r["scope"]=="all" and r["history"]=="empty")
        assert abs(empty_score+empty_base-target["both_correct"]["mean"])<1e-8 and len(delta)==len(pairs)
    fixed(HERE/f"pair_patterns_{model}.json",dict(inputs={p.name:digest(p) for p in
          (HERE/f"meaning_{model}.json",HERE/"acoustic_check.json",Path(__file__))},summary=results,pairs=profiles))
    print(model,results["listen"])


if __name__=="__main__":run(sys.argv[1])
