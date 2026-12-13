"""Learn event directions on ESC train only and rank positive versus negative held-out clips."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0,str(Path("final_event_k4").resolve()))
import run
from run import ROOT, Experiment, sha
OUT=ROOT/"query_transfer"

def unit(a):
    n=np.linalg.norm(a)
    return a/n if n else a

@torch.no_grad()
def main():
    torch.set_num_threads(4);torch.manual_seed(run.SEED)
    ref=ROOT if run.SEED==17 else ROOT/f"seed-{run.SEED}"
    assert sha(ref/"question.pt")==json.loads((ref/"run.json").read_text())["train"]["question"]["checkpoint_sha256"]
    x=Experiment()
    x.w.load_state_dict(torch.load(ref/"question.pt",weights_only=True))
    def states(c,qs):
        return x.write(c["path"],qs).detach().cpu().numpy().reshape(len(qs),-1)
    train=json.loads((ROOT/"clips.json").read_text())["train"]
    sums={}; counts=defaultdict(int)
    for g in range(48):
        clips=[c for c in train if c["group"]==g]
        z={tuple(c["slots"]):states(c,[q["stem"] for q in c["questions"]]) for c in clips}
        for t,q in enumerate(clips[0]["questions"]):
            name=q["stem"]
            for w in ((2,3) if t<2 else (0,1)):
                for fixed in ((2,3) if t<2 else (0,1)):
                    pos=(t,fixed) if t<2 else (fixed,t)
                    neg=(1-t,fixed) if t<2 else (fixed,5-t)
                    delta=unit(z[pos][w]-z[neg][w])
                    if name not in sums:sums[name]=np.zeros_like(delta)
                    sums[name]+=delta
                    counts[name]+=1
    labels=sorted(sums)
    directions=np.stack([unit(sums[k]) for k in labels])
    out=OUT/"results"/str(run.SEED)
    rows=[]
    for domain,items in json.loads((OUT/"manifest.json").read_text()).items():
        with (out/f"{domain}-targeted.csv").open() as f:
            margins={(r["path"],int(r["target"]),int(r["layout"])): (float(r["A"])-float(r["B"]))*(1-2*int(r["layout"]))
                     for r in csv.DictReader(f) if r["mode"]=="redirect"}
        for g in range(32):
            clips=[c for c in items if c["group"]==g]
            zs={tuple(c["bits"]):states(c,c["stems"]) for c in clips}
            paths={tuple(c["bits"]):c["path"] for c in clips}
            for t,name in enumerate(clips[0]["stems"]):
                if name not in sums: continue
                j=labels.index(name)
                for fixed in (0,1):
                    pos=(1,fixed) if t==0 else (fixed,1)
                    neg=(0,fixed) if t==0 else (fixed,0)
                    delta=unit(zs[pos][1-t]-zs[neg][1-t])
                    sims=directions@delta
                    hits=(sims>0).astype(float)+.5*(sims==0)
                    margin_diffs=[margins[paths[pos],t,o]-margins[paths[neg],t,o] for o in (0,1)]
                    reader=np.mean([float(d>0)+.5*(d==0) for d in margin_diffs])
                    rows.append((domain,g,clips[0]["names"][t],fixed,counts[name],float(sims[j]),hits[j],
                                 np.delete(hits,j).mean(),reader))
        print("readout scored",domain,flush=True)
    with (out/"readout.part").open("w",newline="") as f:
        w=csv.writer(f);w.writerow("dataset group target fixed_writer_truth training_pairs cosine correct wrong_direction_mean reader_rank".split());w.writerows(rows)
    (out/"readout.part").replace(out/"readout.csv")
if __name__=="__main__":main()
