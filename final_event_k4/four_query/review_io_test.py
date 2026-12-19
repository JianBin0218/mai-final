"""CPU-only interface checks. Requires PyTorch. No evaluation response is generated.

A synthetic reader echoes packet and prompt addresses. Optional --cache also
tests the two trained CPU selector paths on training file bytes.
"""
from functools import lru_cache
from types import SimpleNamespace
from pathlib import Path
import os
import sys
import tempfile
import torch
import numpy as np
import review_infer as worker
from review_lock import check_sources,manifest,HERE,WIDTH,SEEDS,role_path,read
from fixed import decode,encode,T
from full_width import FullWidthWriter
from codec import arrays


class Echo:
    x=SimpleNamespace(device="cpu")
    def __call__(self,z,i):
        assert z.dtype==torch.bfloat16
        assert torch.equal(z[:,0,0],z[:,-1,-1])
        return torch.stack((z[:,0,0].float(),i.float()),1)


def addresses(m):
    d=WIDTH[m]
    n=7
    raw=torch.arange(n*4).float().reshape(-1,1,1).expand(-1,4,d).contiguous()
    buf=worker.pack(raw,d).reshape(n,4,8*d)
    attested=decode(m,torch.from_numpy(buf)).reshape_as(raw)
    assert torch.equal(attested.float(),raw)
    ids=(torch.arange(4*n)*19+3)%31
    for family in ("equal","matched","reference","selected","cued","tuned"):
        out=worker.early_scores(Echo(),m,buf,ids,family,batch=11)
        shaped=family in ("cued","tuned")
        for i in range(n):
            for t in range(4):
                for j,w in enumerate(([t,2,3] if t<2 else [t,0,1]) if shaped else range(4)):
                    k=(i,t,j) if shaped else (i,w,t)
                    for order in (0,1):
                        assert out[k+(order,0)]==4*i+w
                        assert out[k+(order,1)]==2*int(ids[4*i+t])+order
    static=buf[:,0].copy()
    result=worker.score(Echo(),m,static,ids,batch=11)
    assert np.array_equal(result[...,0],np.broadcast_to(4*np.arange(n)[:,None,None],(n,4,2)))
    assert np.array_equal(result[...,1].ravel(),(2*ids[:,None]+torch.arange(2)).flatten())
    with tempfile.TemporaryDirectory() as root:
        path=Path(root)/"demo.bin"
        identity=worker.store_bytes(path,buf.tobytes())
        assert identity==worker.store_bytes(path,buf.tobytes())
        assert path.stat().st_size==8*d*n*4
        assert np.array_equal(buf,np.fromfile(path,dtype=np.uint8).reshape(buf.shape))
        try:
            worker.store_bytes(path,buf[:-1].tobytes())
        except AssertionError:
            pass
        else:
            raise AssertionError("existing evidence was overwritten")


@torch.no_grad()
def cached(m):
    from selection import identify,validate
    from budget_design import inputs,check_snapshot
    from review_fits import metadata
    from review_infer import examples
    bank=worker.state(m,"cpu")
    d=WIDTH[m]
    model=SimpleNamespace(device="cpu")
    stems=examples("train")[0][:2]
    vocab=sorted({q for qs in stems for q in qs})
    @lru_cache(None)
    def template(s):
        return torch.empty(0,d),torch.randn(2,d)
    model.template=template
    root=HERE/"build"/m
    raw=torch.from_numpy(np.load(root/"train.npy",allow_pickle=False)[:2])
    for seed in SEEDS:
        p,chosen=validate(m,seed,"current")
        folder,ep,tag=identify(m,seed,"current")
        ck=root/folder/tag/f"ep{ep:02}.pt"
        assert worker.sha(ck)==chosen["checkpoint"]
        assert ep==2 and 0.<=p<=1. and metadata(m,"cued",seed)["seed"]==seed
        old=torch.load(role_path(m,"matched",seed),map_location="cpu",weights_only=True)
        assert set(old)=={"tokens","scale","bias"} and old["tokens"].shape==(4,d)
        if seed!=17:
            continue
        params=torch.load(ck,map_location="cpu",weights_only=True)
        z=worker.current_selector(model,m,params,raw,vocab,stems,bank)
        reversed_stems=[s[::-1] for s in stems]
        rev=worker.current_selector(model,m,params,raw,vocab,reversed_stems,bank)
        assert z.shape==(8,8*d) and np.array_equal(z.reshape(2,4,-1)[:,::-1],rev.reshape(2,4,-1))
        assert not np.array_equal(z[0],z[1])
        static=arrays(role_path(m,"fixed",seed))
        y,_=encode(m,raw,bank,static)
        assert decode(m,y).shape==(2,4,d)
        writer=FullWidthWriter.from_fixed(m,seed)
        assert len(writer.ingest(torch.randn(T[m],d).bfloat16()))==8*d
    if (worker.OUT/m/"matched-wider-17-ep1.json").is_file():
        check_snapshot(m,"wider",17,1,inputs(m))


if __name__=="__main__":
    assert __debug__ and not os.getenv("CUDA_VISIBLE_DEVICES") and os.sched_getaffinity(0)<=set(range(4))
    torch.set_num_threads(1)
    torch.manual_seed(901)
    check_sources("controlled")
    for spec in ("discovery","confirmation","original","stress"):
        rows=manifest(spec)
        assert all(len(row["stems"])==4 for row in rows)
    for m in WIDTH:
        addresses(m)
        if "--cache" in sys.argv:
            cached(m)
        print(m,"record boundaries, prompt indices and both option orders verified.")
