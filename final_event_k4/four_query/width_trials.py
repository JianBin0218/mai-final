"""Ingest each waveform once and test the full-width follow-up in a separate reader process."""
from contextlib import ExitStack
import argparse
import hashlib
from pathlib import Path
import time
import numpy as np
import torch
# Resolve this study's rates and anchors before the legacy codec extends the import path.
from width_replay import K,A,OUT,SEEDS,COHORTS,SCORE_DIR,arms,clips,study_id,sha,read,baselines
from rates import metrics
from worker import check_guard,load_model
from sources import save
from memory import write_record
from codec import arrays
from full_width import FullWidthWriter,compile_width,combinations
from fixed import D,T,encode
from read_fixed import score
from four import Direct,encode_stems,no_reread
from cohorts import BUILD,get_scores,write_scores


def verify(root,info,identity):
    assert info["identity"]==identity
    network = identity["model"]
    assert set(info["files"])==set(identity["methods"])
    for kind,rows in info["files"].items():
        for seed,row in zip(SEEDS,rows,strict=True):
            path = root/f"{kind}-{seed}.bin"
            assert row["bytes"]==identity["n"]*8*D[network]==path.stat().st_size and sha(path)==row["sha"]


@torch.no_grad()
def write(x,m,split):
    items = clips(split)
    identity = study_id(m,split,items)
    root = BUILD/"width"/m/split
    root.mkdir(exist_ok=True,parents=True)
    proof = root/"written.json"
    transfer = split=="transfer"
    if proof.exists():
        if transfer:
            baselines(m,split,items)
        verify(root,read(proof),identity)
        print("verified",m,split,"stored records",flush=True)
        return
    weights = [arrays(OUT/"writers"/f"{m}-{s}.npz") for s in SEEDS]
    bank = arrays(A/m/"frame_pca.npz")
    device_bank = {key:v.to(x.device) for key,v in bank.items()}
    writers = [FullWidthWriter(m,compile_width(m,bank,v)) for v in weights]
    if transfer:
        from reader import checkpoints,prefix,all_pairs,write_states,direct
        matched = checkpoints(m,SEEDS,"matched",x.device)
        original,history = [],[]
    h = hashlib.sha256()
    start = time.perf_counter()
    with ExitStack() as stack:
        handles = {(kind,s):stack.enter_context((root/f"{kind}-{s}.part").open("wb"))
                   for kind in arms(split) for s in SEEDS}
        for i,c in enumerate(items):
            assert sha(Path(c["path"]))==c["wave"]
            raw = x.audio(c["path"])
            assert raw.shape==(T[m],D[m]) and raw.dtype==torch.bfloat16
            assert raw.isfinite().all()
            packet = write_record(raw,device_bank).cpu()
            h.update(packet.numpy().tobytes())
            features = raw.cpu()
            x.audio.cache_clear()
            for s,w,v in zip(SEEDS,weights,writers,strict=True):
                if "keys" in arms(split):
                    buffers = combinations(m,features,packet,bank,w,v,decompose=transfer)
                else:
                    buf = encode(m,packet[None],bank,w)[0].numpy().tobytes()
                    buffers = dict(frame=buf,full_width=v.ingest(features))
                assert set(buffers)==set(arms(split))
                for k,r in buffers.items():
                    assert len(r)==8*D[m]
                    handles[k,s].write(r)
            if transfer:
                # No question enters the computation of any record above.
                stems = c["stems"]
                original.append(direct(x,raw,stems).float().cpu().numpy())
                states = write_states(x,prefix(x,raw),stems,matched)
                history.append(all_pairs(x,states,stems).float().cpu().numpy())
                del states
            del raw
            if i==0 or (i+1)%64==0:
                print(m,split,"written",i+1,"/",len(items),round(time.perf_counter()-start,2),"s",flush=True)
    result = dict(identity=identity,packet_id=h.hexdigest(),device=torch.cuda.get_device_name(),
                  torch=str(torch.__version__),files={})
    for key in arms(split):
        rows = []
        for seed in SEEDS:
            dest = root/f"{key}-{seed}.bin"
            dest.with_suffix(".part").replace(dest)
            rows.append(dict(sha=sha(dest),bytes=dest.stat().st_size))
        result["files"][key] = rows
    verify(root,result,identity)
    if transfer:
        n = len(items)//4
        assert len({v["sha"] for v in result["files"]["quarter"]})==1
        base = dict(matched=np.stack(history).reshape(n,4,len(SEEDS),4,4,2,2).swapaxes(1,2),
                    original=np.stack(original).reshape(n,1,4,4,2,2))
        ref = dict(identity=identity,proposal=sha(OUT/"transfer/parents.json"),
                   training=sha(K/f"coupling/{m}/fit/complete.json"),packet_id=h.hexdigest(),
                   device=result["device"],torch=result["torch"])
        write_scores(OUT/"transfer"/f"{m}-reference.npz",base,ref)
        baselines(m,split,items)
    save(proof,result)


@torch.no_grad()
def ask(x,m,split):
    x.audio = x.prefix = no_reread
    items = clips(split)
    root = BUILD/"width"/m/split
    info = read(root/"written.json")
    verify(root,info,study_id(m,split,items))
    out = SCORE_DIR/f"{m}-{split}.npz"
    if out.is_file() and out.with_suffix(".json").exists():
        saved,meta = get_scores(out)
        assert meta["ingestion"]==info and set(saved)==set(arms(split))
        print("verified",m,split,"scores",flush=True)
        return
    stems = [c["stems"] for c in items]
    # Reuse the same right-padded prompt cache as the primary reader.
    from trials import index
    vocab = index(stems)
    reader = Direct(x,vocab,T[m],True)
    ids = encode_stems(vocab,stems,x.device)
    results = {}
    for key in arms(split):
        rows = []
        for seed,entry in zip(SEEDS,info["files"][key],strict=True):
            raw = np.fromfile(root/f"{key}-{seed}.bin",dtype="u1").reshape(len(items),8*D[m])
            assert hashlib.sha256(raw).hexdigest()==entry["sha"]
            path = root/f"{key}-{seed}.npz"
            job = dict(model=m,method=key,split=split,seed=seed,source=entry["sha"],
                       identity=sha(root/"written.json"))
            if path.is_file() and path.with_suffix(".json").exists():
                v,proof = get_scores(path)
                assert proof["job"]==job
                value = v["scores"]
            else:
                # Quarter is deterministic. Reuse a forward only for a byte-identical record set.
                if key=="quarter" and rows:
                    assert info["files"][key][0]==entry
                    value = rows[0].reshape(len(items),4,2,2)
                else:
                    value = score(reader,m,raw,ids)
                write_scores(path,dict(scores=value),dict(job=job,device=torch.cuda.get_device_name()))
            assert value.shape==(len(items),4,2,2)
            rows.append(value.reshape(-1,4,4,2,2))
        results[key] = np.stack(rows,axis=1)
        print(m,split,key,"P %.4f"%(100*metrics(results[key])["P"].mean()),flush=True)
    devices = {k:[read(root/f"{k}-{s}.json")["device"] for s in SEEDS] for k in arms(split)}
    write_scores(out,results,dict(ingestion=info,read_order=list(results),read_devices=devices,
                                  torch=str(torch.__version__),calls_per_request=1))


if __name__=="__main__":
    check_guard()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=D)
    parser.add_argument("action",choices=("write","read"))
    parser.add_argument("splits",nargs="+",choices=(*COHORTS,"human","merging"))
    args = parser.parse_args()
    model = load_model(args.model)
    for split in args.splits:
        if split=="merging":
            import merging
            for key in merging.SETS:
                (merging.write if args.action=="write" else merging.ask)(model,args.model,key)
        elif split=="human":
            from human import ingest,retrieve
            (ingest if args.action=="write" else retrieve)(model,args.model)
        else:
            (write if args.action=="write" else ask)(model,args.model,split)
