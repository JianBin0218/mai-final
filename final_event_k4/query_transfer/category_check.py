"""Descriptive DESED sensitivity to event mix and exact training stem overlap."""
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from analyze_transfer import ROOT, SEEDS, DRAWS, read

def main():
    train=json.loads((ROOT.parent/"clips.json").read_text())["train"]
    seen={q["stem"] for c in train for q in c["questions"]}
    items=json.loads((ROOT/"manifest.json").read_text())["DESED"]
    label_stems={n:s for c in items for n,s in zip(c["names"],c["stems"])}
    labels=sorted(label_stems)
    counts=np.zeros((32,len(labels)))
    scores=defaultdict(lambda:np.zeros_like(counts))
    for seed in SEEDS:
        for arm,mode in (("targeted","matched"),("targeted","redirect"),("followup","matched"),("followup","redirect"),("blind","base")):
            pairs=defaultdict(list)
            for r in read(ROOT/"results"/str(seed)/f"DESED-{arm}.csv"):
                if r["mode"]==mode: pairs[int(r["group"]),r["category"],r["layout"],r["other_truth"]].append(r)
            assert len(pairs)==256
            for (g,category,_,_), rs in pairs.items():
                assert len(rs)==2 and {r["truth"] for r in rs}=={"0","1"}
                j=labels.index(category)
                scores[arm+"_"+mode][g,j]+=int(all(r["pred_yes"]==r["truth"] for r in rs))/len(SEEDS)
                if seed==SEEDS[0] and arm=="blind": counts[g,j]+=1
    out=[]; comparisons={}
    for key,mask in [(n,np.array([s==n for s in labels])) for n in labels]+[
        ("same training stem",np.array([label_stems[l] in seen for l in labels])),
        ("different training stem",np.array([label_stems[l] not in seen for l in labels]))]:
        denom=counts[:,mask].sum(1); n=denom.sum()
        row=dict(event=key,groups=int((denom>0).sum()),paired_trials_per_seed=int(n))
        for method,v in scores.items(): row[method]=v[:,mask].sum()/n
        out.append(row)
        if key.endswith("training stem"):
            gap=(scores["targeted_matched"]-scores["targeted_redirect"])[:,mask].sum(1)
            num=gap[DRAWS].sum(1); den=denom[DRAWS].sum(1); valid=den>0
            comparisons[key]=dict(gap=float(gap.sum()/n),ci95=np.quantile(num[valid]/den[valid],[.025,.975]).tolist())
    macro={k:float(np.mean(v.sum(0)/counts.sum(0))) for k,v in scores.items()}
    (ROOT/"category_summary.json").write_text(json.dumps(dict(class_macro=macro,within_stem_strata=comparisons),indent=2))
    with (ROOT/"DESED_by_event.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
if __name__=="__main__":main()
