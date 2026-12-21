"""Serialize and independently read the test records, one fit at a time.

Use launch.py in a fresh process for each of the two actions. No labels or
previous predictions are passed to a writer or reader. No ensemble is used.
"""
from pathlib import Path
import sys
import time
import numpy as np
import torch

from worker import check_guard, load_model
from mix_lock import (ROOT, WORK, OUT, NAT, WIDTH, SPLITS, SEEDS, locked, roles, manifest,
                      params, packet_size, packet_info, archive, results)
from cohorts import sha, read, write_scores, get_scores, digest
from sources import freeze
from review_infer import pack, current_selector, early_scores, raw_original, store_bytes
from four import encode_stems, Direct, no_reread
from acoustic import state
from memory import write_record
from fixed import T, encode
from read_fixed import score
from codec import arrays
from reader import prefix, write_states


def base(m,split,lock):
    return dict(model=m, split=split, lock=lock)


def file(m,split,tag):
    return WORK/m/split/"files"/(tag+".bin")


def check_packets(m,split,lock):
    info = read(packet_info(m,split))
    assert all(info[k]==v for k,v in base(m,split,lock).items())
    assert len(info["parts"])==len(info["acoustic"])==len(manifest(split))
    assert set(info["files"])=={f"{r}-{s}" for r in roles(m,split) for s in SEEDS}
    for tag,stamp in info["files"].items():
        p = file(m,split,tag)
        assert p.stat().st_size==stamp["size"]==packet_size(m,split,tag.split("-")[0])
        assert sha(p)==stamp["sha"]
    return info


def config(m,role,device):
    out=[]
    for s in SEEDS:
        z=arrays(params(m,role,s))
        out.append({k:z[k].to(device) for k in ("tokens","scale","bias")})
    return out


def feature(x,m,split,i,row,old):
    if split=="original":
        h=raw_original(m,i,row,old)
    else:
        assert sha(Path(row["path"]))==row["wave"]
        h=x.audio(row["path"]).cpu().contiguous()
        x.audio.cache_clear()
    assert h.dtype==torch.bfloat16 and h.shape[1]==WIDTH[m] and torch.isfinite(h).all()
    if split=="new":
        assert h.shape[0]==T[m]
    return h


@torch.no_grad()
def ingest(x,m,split,lock):
    start=time.monotonic()
    info=packet_info(m,split)
    if info.exists():
        check_packets(m,split,lock)
        print("verified records",m,split,flush=True)
        return
    names=roles(m,split)
    rows=manifest(split)
    lang={r:config(m,r,x.device) for r in names if r.startswith("early")}
    controlled=split=="new"
    bank=state(m,x.device) if controlled else None
    old=read(NAT/f"{m}-test-ingest.json") if split=="original" else None
    proof=dict(**base(m,split,lock),parts=[],acoustic=[],devices=[],files={})
    folder=WORK/m/split/"ingest"
    folder.mkdir(exist_ok=True,parents=True)
    for i,row in enumerate(rows):
        path=folder/f"{i:04d}.npz"
        stamp=dict(index=i,**base(m,split,lock))
        if not path.with_suffix(".json").exists():
            frames=feature(x,m,split,i,row,old)
            features=digest(frames.contiguous().view(torch.uint8).numpy())
            if old is not None:
                assert features==old["features"][i]
            raw=frames.to(x.device)
            data={}
            if controlled:
                data["q4"]=write_record(raw,bank).cpu().numpy().copy()
            # Prefix attention is independent of the writer and question.
            stems=row["stems"]
            assert all(torch.equal(x.template(s)[0],x.template(None)[0]) for s in stems)
            cache=prefix(x,raw)
            chunk=6 if controlled else 2
            for role,weights in lang.items():
                hidden=torch.cat([write_states(x,cache,stems,weights[j:j+chunk])
                                  for j in range(0,len(SEEDS),chunk)])
                assert hidden.shape==(len(SEEDS),4,4,WIDTH[m])
                for s,v in zip(SEEDS,hidden,strict=True):
                    data[f"{role}-{s}"]=pack(v,WIDTH[m])
            del cache,raw,hidden
            x.template.cache_clear()
            write_scores(path,data,dict(input=stamp,features=features,frames=len(frames),
                         device=torch.cuda.get_device_name(),torch=str(torch.__version__)))
        _,meta=get_scores(path)
        assert meta["input"]==stamp
        proof["parts"].append(meta["scores"])
        proof["acoustic"].append(meta["features"])
        if meta["device"] not in proof["devices"]:
            proof["devices"].append(meta["device"])
        if i==0 or (i+1)%20==0:
            print(m,split,"wrote",i+1,len(rows),"in",round(time.monotonic()-start,1),"s",flush=True)

    # Offsets in a file address individual records. A reader never sees all
    # four writes together. Keep one sequential byte buffer per fit.
    assembled={f"{r}-{s}":bytearray() for r in lang for s in SEEDS}
    packets=[]
    for i in range(len(rows)):
        data,meta=get_scores(folder/f"{i:04d}.npz")
        assert meta["scores"]==proof["parts"][i]
        for tag,buf in assembled.items():
            buf.extend(data[tag].tobytes())
        if controlled:
            packets.append(data["q4"])
    def save(tag,buf):
        proof["files"][tag]=store_bytes(file(m,split,tag),buf)
    for tag,buf in assembled.items():
        save(tag,buf)
    if controlled:
        q4=np.stack(packets)
        assert q4.shape==(len(rows),8*WIDTH[m]) and q4.dtype==np.uint8
        proof["frame_file"]=digest(q4)
        q4=torch.from_numpy(q4)
        stems=[row["stems"] for row in rows]
        vocab=sorted(set(sum(stems,[])))
        cpu=state(m,"cpu")
        for s in SEEDS:
            fixed=arrays(params(m,"fixed",s))
            record=torch.cat([encode(m,b,cpu,fixed)[0] for b in q4.split(32)]).numpy()
            save(f"fixed-{s}",record.tobytes())
            cued=arrays(params(m,"cued",s))
            response=current_selector(x,m,cued,q4,vocab,stems,bank)
            save(f"cued-{s}",response.tobytes())
    freeze(info,proof)
    check_packets(m,split,lock)
    print("verified records",m,split,sha(info),flush=True)


@torch.no_grad()
def read_only(x,m,split,lock):
    x.audio=x.prefix=no_reread
    proof=check_packets(m,split,lock)
    target=archive(m,split)
    if target.with_suffix(".json").exists():
        results(m,split,lock)
        print("verified scores",m,split,flush=True)
        return
    origin=dict(**base(m,split,lock),ingestion=sha(packet_info(m,split)))
    stems=[r["stems"] for r in manifest(split)]
    n=len(stems)
    vocab=sorted(set(sum(stems,[])))
    ids=encode_stems(vocab,stems,x.device)
    readers={timed:Direct(x,vocab,T[m],timed) for timed in (False,True)}
    x.template.cache_clear()
    then=time.monotonic()
    parts={}
    data={}
    for role in roles(m,split):
        all_fits=[]
        for s in SEEDS:
            tag=f"{role}-{s}"
            p=WORK/m/split/"read"/(tag+".npz")
            claim=dict(**origin,tag=tag,sha=proof["files"][tag]["sha"])
            if not p.with_suffix(".json").exists():
                b=np.fromfile(file(m,split,tag),dtype=np.uint8)
                assert digest(b)==claim["sha"]
                reader=readers[role in ("fixed","cued")]
                if role=="fixed":
                    z=score(reader,m,b.reshape(n,8*WIDTH[m]),ids,batch=16)
                else:
                    z=early_scores(reader,m,b.reshape(n,4,8*WIDTH[m]),ids,role,
                                   batch=24 if split=="new" else 12)
                write_scores(p,dict(logits=z),dict(input=claim,device=torch.cuda.get_device_name(),
                                                    torch=str(torch.__version__)))
            row,meta=get_scores(p)
            assert meta["input"]==claim
            all_fits.append(row["logits"])
            parts[tag]=meta
            print(m,split,tag,"read",round(time.monotonic()-then,1),"s cumulative",flush=True)
        v=np.stack(all_fits,axis=1)
        data[role]=v.reshape(n//4,4,*v.shape[1:]).swapaxes(1,2) if split=="new" else v
    write_scores(target,data,dict(**origin,parts=parts))
    results(m,split,lock)
    print("verified scores",m,split,sha(target),flush=True)


if __name__=="__main__":
    check_guard()
    m,action,*use=sys.argv[1:]
    lock=locked()
    assert all(item in SPLITS for item in use)
    x=load_model(m)
    for split in (use or SPLITS):
        {"write":ingest,"read":read_only}[action](x,m,split,lock)
