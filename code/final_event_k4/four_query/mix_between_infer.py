"""Optional evaluation of a newly selected intermediate recipe.

Run with launch.py in separate write and read processes. Use the unmodified
primary evaluator for every original condition. No secondary model is needed
unless the development choice changes.
"""
import sys
from time import monotonic

import numpy as np
import torch

import mix_infer as main
import mix_between as extra
from mix_between_stats import (file_stamp, extra_proof, extra_scores, receipt, archive,
                               record, tag, score_input)
from mix_between import SEEDS, LOCAL, read, sha, name


@torch.no_grad()
def ingest(x,m,k,locks):
    if receipt(m).exists():
        extra_proof(m,k,locks,files=True)
        return
    start=monotonic()
    source=read(main.packet_info(m,"new"))
    rows=main.manifest("new")
    parameters=[]
    for s in SEEDS:
        z=main.arrays(extra.file(m,s,k))
        parameters.append({key:z[key].to(x.device) for key in ("tokens","scale","bias")})
    buffers={s:bytearray() for s in SEEDS}
    acoustic=[]
    for i,row in enumerate(rows):
        frames=main.feature(x,m,"new",i,row,None)
        h=main.digest(frames.contiguous().view(torch.uint8).numpy())
        assert h==source["acoustic"][i]
        acoustic.append(h)
        stems=row["stems"]
        assert all(torch.equal(x.template(q)[0],x.template(None)[0]) for q in stems)
        cache=main.prefix(x,frames.to(x.device))
        v=main.write_states(x,cache,stems,parameters)
        assert v.shape==(len(SEEDS),4,4,main.WIDTH[m])
        for s,t in zip(SEEDS,v,strict=True):
            buffers[s].extend(main.pack(t,main.WIDTH[m]).tobytes())
        x.template.cache_clear()
        del cache,v
        if (i+1)%32==0:
            print(m,"refinement wrote",i+1,len(rows),round(monotonic()-start,1),"s",flush=True)
    stamps={tag(k,s):main.store_bytes(record(m,k,s),buf) for s,buf in buffers.items()}
    proof=dict(**file_stamp(m,k,locks),acoustic=acoustic,files=stamps,
               device=torch.cuda.get_device_name(),torch=str(torch.__version__))
    main.freeze(receipt(m),proof)
    extra_proof(m,k,locks,files=True)
    print("verified extra records",m,k,sha(receipt(m)),flush=True)


@torch.no_grad()
def read_only(x,m,k,locks):
    x.audio=x.prefix=main.no_reread
    extra_proof(m,k,locks,files=True)
    if archive(m).with_suffix(".json").exists():
        extra_scores(m,k,locks)
        return
    rows=main.manifest("new")
    n=len(rows)
    stems=[r["stems"] for r in rows]
    vocab=sorted(set(sum(stems,[])))
    ids=main.encode_stems(vocab,stems,x.device)
    reader=main.Direct(x,vocab,main.T[m],False)
    x.template.cache_clear()
    all_fits=[]
    parts={}
    for s in SEEDS:
        claim=score_input(m,k,s,locks)
        dest=LOCAL/m/"read"/(tag(k,s)+".npz")
        if not dest.with_suffix(".json").is_file():
            b=np.fromfile(record(m,k,s),dtype=np.uint8)
            assert main.digest(b)==claim["sha"]
            logits=main.early_scores(reader,m,b.reshape(n,4,8*main.WIDTH[m]),ids,name(k),batch=24)
            main.write_scores(dest,dict(logits=logits),dict(input=claim,device=torch.cuda.get_device_name(),
                                                            torch=str(torch.__version__)))
        data,meta=main.get_scores(dest)
        assert meta["input"]==claim
        parts[tag(k,s)]=meta
        all_fits.append(data["logits"])
        print("read refinement",m,k,s,flush=True)
    v=np.stack(all_fits,axis=1)
    data=v.reshape(n//4,4,*v.shape[1:]).swapaxes(1,2)
    main.write_scores(archive(m),{name(k):data},dict(**file_stamp(m,k,locks),
                      ingestion=sha(receipt(m)),parts=parts))
    extra_scores(m,k,locks)
    print("verified extra scores",m,k,sha(archive(m)),flush=True)


def run(m,action):
    main.check_guard()
    locks=(main.locked(),extra.locked())
    k=read(extra.marker(m))["selected"]
    x=main.load_model(m)
    for split in main.SPLITS:
        {"write":main.ingest,"read":main.read_only}[action](x,m,split,locks[0])
        if split=="new" and k in extra.EXTRA:
            {"write":ingest,"read":read_only}[action](x,m,k,locks)


if __name__=="__main__":
    run(*sys.argv[1:])
