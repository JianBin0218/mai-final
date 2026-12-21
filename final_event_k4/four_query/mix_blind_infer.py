"""Evaluate the locked primary and secondary systems on a single GPU.

One process writes the records. A different process reloads them. Inference
for the no-stem comparison is restricted to the new controlled recordings.
"""
from time import monotonic
import sys
import numpy as np
import torch

import mix_infer as main
import mix_between as extra
import mix_between_infer as refine
import mix_blind as blind
from mix_blind import SEEDS, ARMS, LOCAL, read, sha, freeze
from mix_blind_stats import (tag, packet, receipt, archive, stamp, verify_files,
                             claim, verify_scores)


def tags():
    return [(a,s) for a in ARMS for s in SEEDS]


@torch.no_grad()
def write_blind(x,m,locks):
    if receipt(m).exists():
        verify_files(m,locks,True)
        return
    origin=stamp(m,locks)
    source=read(main.packet_info(m,"new"))
    rows=main.manifest("new")
    params=[]
    for a,s in tags():
        z=main.arrays(blind.params(m,s,a))
        params.append({k:z[k].to(x.device) for k in ("tokens","scale","bias")})
    buffers={tag(a,s):bytearray() for a,s in tags()}
    acoustics=[]
    start=monotonic()
    for i,row in enumerate(rows):
        frames=main.feature(x,m,"new",i,row,None)
        h=main.digest(frames.contiguous().view(torch.uint8).numpy())
        assert h==source["acoustic"][i]
        acoustics.append(h)
        cache=main.prefix(x,frames.to(x.device))
        v=main.write_states(x,cache,[None],params)
        assert v.shape==(len(params),1,4,main.WIDTH[m])
        for (a,s),u in zip(tags(),v,strict=True):
            b=main.pack(u[0],main.WIDTH[m])
            assert b.shape==(1,8*main.WIDTH[m])
            buffers[tag(a,s)].extend(b.tobytes())
        x.template.cache_clear()
        del cache,v
        if (i+1)%48==0:
            print("omitted stem",m,i+1,len(rows),round(monotonic()-start,1),"s",flush=True)
    files={key:main.store_bytes(packet(m,key),data) for key,data in buffers.items()}
    freeze(receipt(m),dict(**origin,acoustic=acoustics,files=files,device=torch.cuda.get_device_name(),
                           torch=str(torch.__version__)))
    verify_files(m,locks,True)
    print("verified audio-only records",m,sha(receipt(m)),flush=True)


@torch.no_grad()
def read_blind(x,m,locks):
    x.audio=x.prefix=main.no_reread
    verify_files(m,locks,True)
    if archive(m).with_suffix(".json").exists():
        verify_scores(m,locks,True)
        return
    stems=[row["stems"] for row in main.manifest("new")]
    n=len(stems)
    vocab=sorted(set(sum(stems,[])))
    ids=main.encode_stems(vocab,stems,x.device)
    # Use the consecutive positions and unmodified attention of Matched+.
    reader=main.Direct(x,vocab,main.T[m],False)
    x.template.cache_clear()
    buffers={a:[] for a in ARMS}
    parts={}
    for a,s in tags():
        key=tag(a,s)
        identity=claim(m,key,locks)
        dest=LOCAL/m/"read"/(key+".npz")
        if not dest.with_suffix(".json").exists():
            data=np.fromfile(packet(m,key),dtype=np.uint8)
            assert main.digest(data)==identity["sha"]
            out=main.score(reader,m,data.reshape(n,8*main.WIDTH[m]),ids,batch=24)
            main.write_scores(dest,dict(logits=out),dict(input=identity,device=torch.cuda.get_device_name(),
                               torch=str(torch.__version__)))
        scores,item=main.get_scores(dest)
        assert item["input"]==identity
        parts[key]=item
        buffers[a].append(scores["logits"])
        print("read",m,key,flush=True)
    result={}
    for a,items in buffers.items():
        z=np.stack(items,axis=1)
        result[a]=z.reshape(n//4,4,*z.shape[1:]).swapaxes(1,2)
    main.write_scores(archive(m),result,dict(**stamp(m,locks),parts=parts,ingestion=sha(receipt(m))))
    verify_scores(m,locks,True)
    print("verified audio-only scores",m,sha(archive(m)),flush=True)


def run(m,action):
    main.check_guard()
    assert action in ("write","read")
    locks=(main.locked(),extra.locked(),blind.locked())
    k=read(extra.marker(m))["selected"]
    x=main.load_model(m)
    for split in main.SPLITS:
        {"write":main.ingest,"read":main.read_only}[action](x,m,split,locks[0])
        if split=="new":
            if k in extra.EXTRA:
                {"write":refine.ingest,"read":refine.read_only}[action](x,m,k,locks[:2])
            {"write":write_blind,"read":read_blind}[action](x,m,locks)


if __name__=="__main__":
    run(*sys.argv[1:])
