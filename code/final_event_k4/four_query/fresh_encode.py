"""Ingest preselected recordings once. Store a temporary four-bit record and frozen baselines."""
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from worker import A, D, check_guard, load_model
from fixed import T, D as WIDTH
from cohorts import BUILD, quartets, questions, read, sha, digest, write_scores, get_scores
from selection import SEEDS, choice
from sources import save
from measures import W
from reader import checkpoints, prefix, write_states, all_pairs, direct
from memory import write_record, unpack
from position_decoder import unpack_coefficients, summarize, read as score
from acoustic import state

ROOT = BUILD/"fresh"


def encode(x,m,c,bank,matched,blind,rule):
    assert sha(Path(c["path"]))==c["wave"]
    a = x.audio(c["path"])
    assert a.shape==(T[m],WIDTH[m]) and a.dtype==torch.bfloat16 and torch.isfinite(a).all()
    # Finish the frame record before using any question, label or reader output.
    packet = write_record(a,bank)
    raw = packet.cpu().numpy().copy()
    assert raw.shape==(8*WIDTH[m],) and raw.dtype==np.uint8
    stems = c["stems"]
    original = direct(x,a,stems)[None]
    cache = prefix(x,a)
    states = write_states(x,cache,stems,matched)
    historical = all_pairs(x,states,stems)
    old_blind = all_pairs(x,write_states(x,cache,[None],blind),stems)[:,0]
    x.audio.cache_clear()
    del a, cache, states
    policy = rule["policy"]
    audio = unpack(packet,bank)
    if policy=="direct":
        full = direct(x,audio,stems)[None]
    else:
        cross = all_pairs(x,write_states(x,prefix(x,audio),stems,matched),stems)
        full = torch.stack([cross[:,j,j] for j in W],dim=1)
    outputs = dict(matched=historical,original=original,full=full,blind_original=old_blind)
    coords = unpack_coefficients(packet,bank)
    requested = ["optimal_time_4",rule["winner"]]
    for name,v,edges,timed in summarize(coords,bank,requested):
        key = "old4" if name==requested[0] else "short"
        outputs[key] = score(x,v,stems,matched,edges,timed,policy)
    assert np.array_equal(packet.cpu().numpy(),raw)
    return dict(q4=raw,**{k:v.cpu().numpy() for k,v in outputs.items()})


@torch.no_grad()
def run(m):
    data = quartets("fresh")
    assert len(data)>0 and len(questions("fresh"))==4*len(data)
    folder = ROOT/m
    folder.mkdir(exist_ok=True)
    x = load_model(m)
    bank = state(m,x.device)
    rule = read(A/"position_lock.json")[m]
    old = [checkpoints(m,SEEDS,key,x.device) for key in ("matched","blind")]
    job = dict(model=m,rule=rule["winner"],policy=rule["policy"],source=sha(ROOT/"waves.json"),
               choice=sha(BUILD/m/"choice.json"),training=sha(D/m/"fit/complete.json"),
               revision=read(D/"fit_design.json")["revisions"][m],bank=sha(A/m/"frame_pca.npz"))
    start = time.perf_counter()
    groups,manifest = [],[]
    for g in data:
        path = folder/"groups"/f'{g["index"]:02}.npz'
        identity = dict(index=g["index"],waves=[c["wave"] for c in g["clips"]],job=job)
        if not path.exists() or not path.with_suffix(".json").exists():
            rows = [encode(x,m,c,bank,*old,rule) for c in g["clips"]]
            arrays = {k:np.stack([r[k] for r in rows],axis=0 if k=="q4" else 1) for k in rows[0]}
            write_scores(path,arrays,dict(identity=identity,device=torch.cuda.get_device_name()))
        group,proof = get_scores(path)
        assert proof["identity"]==identity and group["matched"].shape==(6,4,4,4,2,2)
        groups.append(group)
        manifest.append(proof["scores"])
        if len(groups)==1 or len(groups)%8==0:
            print(m,"encoded",len(groups),"/",len(data),"seconds",round(time.perf_counter()-start,2),
                  "peak MiB",torch.cuda.max_memory_allocated()//2**20,flush=True)
    packets = np.concatenate([row["q4"] for row in groups])
    np.save(folder/"q4.npy",packets,allow_pickle=False)
    assert packets.dtype==np.uint8 and packets.shape==(4*len(data),8*WIDTH[m])
    values = {k:np.stack([row[k] for row in groups]) for k in groups[0] if k!="q4"}
    target = folder/"anchors.npz"
    meta = dict(job=job,files=manifest,q4=sha(folder/"q4.npy"),frames_sha=digest(packets),
                n=len(packets),seconds=time.perf_counter()-start,device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),peak_MiB=torch.cuda.max_memory_allocated()//2**20)
    saved = write_scores(target,values,meta)
    save(folder/"encoding.json",saved)
    print("completed",m,len(groups),"source quartets",saved["q4"],saved["scores"])


if __name__=="__main__":
    check_guard()
    run(sys.argv[1])
