"""Train the independent follow-up control and evaluate existing and new K=4 writers."""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path("final_event_k4").resolve()))
import run
from run import ROOT, Experiment, sha, SUFFIX

OUT=ROOT/"query_transfer"
def train_followup(x, data, directory, metadata):
    config=json.loads((ROOT/"run.json" if run.SEED==17 else ROOT/f"seed-{run.SEED}"/"run.json").read_text())
    schedule=run.make_schedule(data)
    import hashlib
    assert hashlib.sha256(json.dumps(schedule).encode()).hexdigest()==config["schedule_sha256"]
    visits=Counter()
    indices=[]
    for i,_ in schedule:
        # Fix a cross-slot pairing per group, alternate which pair is swapped across visits.
        j=(visits[i]+i)%2
        k=2+(j ^ (data[i]["group"]%2))
        idx=list(range(4)); idx[j],idx[k]=idx[k],idx[j]
        visits[i]+=1
        indices.append(idx)
    assert set(visits.values())=={2} and len(schedule)==384
    with torch.no_grad():
        probes=data[::12]
        h=torch.cat([x.write(c["path"],[None])[0] for c in probes])
        a=torch.cat([x.audio(c["path"]).float() for c in probes])
        x.w.scale.copy_(a.square().mean(0).sqrt()/h.square().mean(0).sqrt().clamp_min(1e-6))
    init={k:v.detach().clone() for k,v in x.w.state_dict().items()}
    summary=run.train(x,data,"question",schedule,init,writer_indices=indices,output_dir=directory)
    (directory/"training.json").write_text(json.dumps(dict(**metadata,**summary),indent=2))

@torch.no_grad()
def score(x, items, arm, dataset, directory):
    rows=[]
    for c in items:
        path=c["path"]; q=c["stems"]
        prompts=[s+SUFFIX[o] for o in (0,1) for s in q]
        if arm in ("targeted","followup"):
            para=["Is the sound of "+s.removeprefix("Can you hear ").removesuffix("?")+" audible in this recording?" for s in q]
            z=x.write(path,q+para)
            # Each matched and redirected read uses precisely the same two canonical latent tensors.
            arms={"matched":[z[0],z[1]],"redirect":[z[1],z[0]],"paraphrase":[z[2],z[3]]}
        else:
            if arm=="blind": z=x.write(path,[None])[0]
            elif arm=="pool4": z=F.adaptive_avg_pool1d(x.audio(path).float().T[None],4)[0].T
            elif arm=="full": z=x.audio(path)
            else: z=None
            arms={"base":[z,z]}
        for mode,values in arms.items():
            logits=x.read(values*2,prompts)
            assert torch.isfinite(logits).all()
            for j,(a,b) in enumerate(logits.tolist()):
                t=j%2; o=j//2
                rows.append((dataset,run.SEED,arm,mode,c["group"],path,t,c["names"][t],c["bits"][t],
                    c["bits"][1-t],o,int((b>a)==bool(o)),a,b))
    p=directory/f"{dataset}-{arm}.csv"
    with p.with_suffix(".part").open("w",newline="") as f:
        w=csv.writer(f);w.writerow("dataset seed arm mode group path target category truth other_truth layout pred_yes A B".split());w.writerows(rows)
    p.with_suffix(".part").replace(p)
    print("scored",dataset,arm,len(rows),flush=True)

def main():
    torch.set_num_threads(4)
    torch.manual_seed(run.SEED)
    directory=OUT/"results"/str(run.SEED);directory.mkdir(exist_ok=True,parents=True)
    data=json.loads((ROOT/"clips.json").read_text())["train"]
    items=json.loads((OUT/"manifest.json").read_text())
    ref=ROOT if run.SEED==17 else ROOT/f"seed-{run.SEED}"
    baseline=json.loads((ref/"run.json").read_text())
    meta=dict(seed=run.SEED, protocol=sha(OUT/"protocol.txt"), manifest=sha(OUT/"manifest.json"),
              model_revision=baseline["model_revision"], train_schedule=baseline["schedule_sha256"])
    assert baseline["clips_sha256"]==sha(ROOT/"clips.json")
    x=Experiment()
    if (directory/"training.json").exists():
        s=json.loads((directory/"training.json").read_text())
        assert all(s[k]==v for k,v in meta.items()) and sha(directory/"question.pt")==s["checkpoint_sha256"]
    else: train_followup(x,data,directory,meta)
    for arm,file in (("targeted",ref/"question.pt"),("followup",directory/"question.pt"),("blind",ref/"audio_only.pt"),
                     ("full",None),("text",None),("pool4",None)):
        if file:
            if arm!="followup":
                assert sha(file)==baseline["train"][file.stem]["checkpoint_sha256"]
            x.w.load_state_dict(torch.load(file,weights_only=True))
        elif run.SEED!=17: continue
        for dataset,clips in items.items():
            score(x,clips,arm,dataset,directory)
    (directory/"done.json").write_text(json.dumps(meta,indent=2))
if __name__=="__main__":main()
