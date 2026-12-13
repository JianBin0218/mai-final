"""Pool readout trials by source quartet and average seeds before bootstrapping."""
import json
from collections import defaultdict
import numpy as np
from analyze_transfer import ROOT, SEEDS, DRAWS, read

def main():
    scores=defaultdict(lambda:defaultdict(list))
    reference=None
    for seed in SEEDS:
        rows=read(ROOT/"results"/str(seed)/"readout.csv")
        keys=[(r["dataset"],r["group"],r["target"],r["fixed_writer_truth"]) for r in rows]
        assert len(keys)==len(set(keys)) and (reference is None or keys==reference)
        reference=keys
        for r in rows:
            i=(r["dataset"],int(r["group"]),r["target"],int(r["fixed_writer_truth"]))
            scores[i]["probe"].append(float(r["correct"]))
            scores[i]["wrong"].append(float(r["wrong_direction_mean"]))
            scores[i]["reader"].append(float(r["reader_rank"]))
    result={}
    for domain in ("ESC","DESED"):
        tot=np.zeros((32,4)); targets=set()
        for (d,g,label,bit),v in scores.items():
            if domain!=d: continue
            targets.add(label)
            tot[g]+=np.array([1,*[np.mean(v[k]) for k in ("probe","wrong","reader")]])
        def metric(nums):
            den=tot[:,0]
            nums_boot=nums[DRAWS].sum(1);den_boot=den[DRAWS].sum(1);ok=den_boot>0
            return dict(estimate=float(nums.sum()/den.sum()),ci95=np.quantile(nums_boot[ok]/den_boot[ok],[.025,.975]).tolist())
        result[domain]=dict(pairs_per_seed=int(tot[:,0].sum()),groups_contributing=int((tot[:,0]>0).sum()),
            targets=sorted(targets),probe=metric(tot[:,1]),wrong_direction=metric(tot[:,2]),reader_margin=metric(tot[:,3]),
            probe_minus_wrong=metric(tot[:,1]-tot[:,2]),probe_minus_chance=metric(tot[:,1]-.5*tot[:,0]),
            per_seed=[np.mean([v["probe"][j] for (d,*_),v in scores.items() if d==domain]) for j in range(3)])
    (ROOT/"readout_summary.json").write_text(json.dumps(result,indent=2))
    for k,x in result.items():print(k,{a:b for a,b in x.items() if a!="targets"})
if __name__=="__main__":main()
