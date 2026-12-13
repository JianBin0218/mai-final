"""Compute paired event-presence and carry-forward scores by independent source quartet."""
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT=Path("final_event_k4/query_transfer")
SEEDS=(17,23,41)
DRAWS=np.random.default_rng(20261209).integers(32,size=(10000,32))
def interval(values):
    a=np.asarray(values,float)
    assert a.shape==(32,)
    return dict(estimate=float(a.mean()),ci95=np.quantile(a[DRAWS].mean(1),[.025,.975]).tolist())

def read(path):
    with path.open() as f: return list(csv.DictReader(f))

def metrics(rows, keymap, previous=None):
    bygroup=defaultdict(list); pairs=defaultdict(dict)
    assert len(rows)==len(keymap)==512
    seen=set()
    for r in rows:
        p,e,o=r["path"],int(r["target"]),int(r["layout"])
        key=p,e,o
        assert key not in seen; seen.add(key)
        g,t,other,category=keymap[key]
        assert (int(r["group"]),int(r["truth"]),int(r["other_truth"]),r["category"])==(g,t,other,category)
        y=int(r["pred_yes"])
        bygroup[g].append((y==t, t==other, y==previous[p,1-e,o] if previous is not None else False))
        pair=pairs[g,e,other,o]
        assert t not in pair
        pair[t]=y==t
    assert seen==set(keymap)
    out=defaultdict(list)
    for g in range(32):
        a=np.array(bygroup[g],bool)
        assert a.shape==(16,3) and a[:,1].sum()==8
        out["accuracy"].append(a[:,0].mean())
        out["accuracy_truth_agrees"].append(a[a[:,1],0].mean())
        out["accuracy_truth_conflicts"].append(a[~a[:,1],0].mean())
        if previous is not None: out["agrees_with_original_prediction"].append(a[:,2].mean())
        group_pairs=[pairs[g,e,t,o] for e in (0,1) for t in (0,1) for o in (0,1)]
        assert all(set(k)=={0,1} for k in group_pairs)
        out["paired"].append(np.mean([all(k.values()) for k in group_pairs]))
    return {k:np.array(v) for k,v in out.items()}

def collect(seed,domain,items):
    path=ROOT/"results"/str(seed)
    keymap={(c["path"],t,o):(c["group"],c["bits"][t],c["bits"][1-t],c["names"][t])
            for c in items for t in (0,1) for o in (0,1)}
    output={}
    for arm in ("targeted","followup","blind","pool4","full","text"):
        folder=ROOT/"results"/"17" if arm in ("pool4","full","text") else path
        rows=read(folder/f"{domain}-{arm}.csv")
        assert all(r["dataset"]==domain and r["arm"]==arm and int(r["seed"])==int(folder.name) for r in rows)
        assert all(np.isfinite(float(r["A"])) and np.isfinite(float(r["B"])) and
                   int(r["pred_yes"])==int((float(r["B"])>float(r["A"]))==bool(int(r["layout"]))) for r in rows)
        prev={(r["path"],int(r["target"]),int(r["layout"])):int(r["pred_yes"]) for r in rows if r["mode"]=="matched"}
        for mode in sorted(set(r["mode"] for r in rows)):
            matching=[r for r in rows if r["mode"]==mode]
            name=arm if mode=="base" else arm+"_"+mode
            output[name]=metrics(matching,keymap,prev if mode=="redirect" else None)
            if mode=="redirect":
                copied=[dict(r,pred_yes=prev[r["path"],1-int(r["target"]),int(r["layout"])]) for r in matching]
                output[arm+"_copy"]=metrics(copied,keymap)
        if prev:
            output[arm+"_half_matched"]={k:(output[arm+"_matched"][k]+output[arm+"_redirect"][k])/2
                                         for k in ("accuracy","paired")}
    return output

CONTRASTS=[("targeted_matched","blind"),("targeted_matched","targeted_redirect"),
           ("targeted_matched","targeted_paraphrase"),("targeted_redirect","blind"),
           ("targeted_redirect","targeted_copy"),("followup_redirect","targeted_redirect"),
           ("followup_matched","targeted_matched"),("followup_half_matched","targeted_half_matched"),
           ("followup_half_matched","blind"),("followup_redirect","blind"),("pool4","blind")]
def summarize(measures):
    return dict(metrics={name:{k:interval(v) for k,v in block.items()} for name,block in measures.items()},
                contrasts={a+" minus "+b:{k:interval(measures[a][k]-measures[b][k]) for k in ("accuracy","paired")}
                           for a,b in CONTRASTS})
def main():
    manifest=json.loads((ROOT/"manifest.json").read_text())
    for seed in SEEDS:
        record=json.loads((ROOT/"results"/str(seed)/"done.json").read_text())
        assert record["seed"]==seed
        for field,filename in (("protocol","protocol.txt"),("manifest","manifest.json")):
            assert record[field]==hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()
    report={}; table=[]
    for domain,items in manifest.items():
        seeds={s:collect(s,domain,items) for s in SEEDS}
        means={name:{k:np.mean([m[name][k] for m in seeds.values()],axis=0) for k in block}
               for name,block in seeds[17].items()}
        out=summarize(means)
        matched,redirect,blind=(means[name]["paired"].mean() for name in ("targeted_matched","targeted_redirect","blind"))
        out["crossover_match_fraction"]=(blind-redirect)/(matched-redirect) if redirect<blind<matched else None
        out["per_seed"]={str(s):summarize(m) for s,m in seeds.items()}
        report[domain]=out
        for seed,m in [*seeds.items(),("mean",means)]:
            for arm,block in m.items():
                for metric,values in block.items():
                    estimate=interval(values)
                    table.append(dict(dataset=domain,seed=seed,condition=arm,metric=metric,
                        estimate=estimate["estimate"],ci95_low=estimate["ci95"][0],ci95_high=estimate["ci95"][1]))
    (ROOT/"summary.json").write_text(json.dumps(report,indent=2))
    with (ROOT/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=table[0]);w.writeheader();w.writerows(table)
    for d,out in report.items():
        print(d,{k:round(v["paired"]["estimate"]*100,1) for k,v in out["metrics"].items()})
if __name__=="__main__":main()
