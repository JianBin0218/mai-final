"""On CPU, compare the folded full-width writer against the explicit, unquantized projection."""
import os
from pathlib import Path
import sys
import numpy as np
import torch
from codec import arrays, slots
from fixed import T,D,R
from full_width import HERE,FullWidthWriter,compile_width,combinations,attention,serialize
from write_fixed import sha,read,records
from cohorts import BUILD,K


@torch.no_grad()
def verify(m):
    r,t = R[m],T[m]
    bank = arrays(HERE.parent/"reuse"/m/"frame_pca.npz")
    params = arrays(HERE/"evidence"/"writers"/f"{m}-17.npz")
    writer = FullWidthWriter(m,compile_width(m,bank,params))
    n = 12*D[m]
    assert sum(p.numel() for p in writer.params.values())==n
    root = K/"cache/reuse/features"/m/"dev"
    paths = read(root/"complete.json")["records"]
    packets = records(m,"dev")
    recorded = BUILD/m/"varied/blind/files02/dev-fixed.bin"
    assert sha(recorded)==read(recorded.with_name("dev.json"))["outputs"]["fixed"]["sha"]
    gold = recorded.read_bytes()
    basis,center,rms = bank["basis"][:,:r],bank["center"],bank["rms"][:r]
    orthogonal = basis.double().T @ basis.double() - torch.eye(r,dtype=torch.float64)
    assert float(orthogonal.abs().max())<1.e-6
    changes,total,dev,err = 0,0,0.,0.
    for i,packet in enumerate(packets):
        path = root/f"{i}.pt"
        assert sha(path)==paths[str(i)]["sha256"]
        a = torch.load(path,map_location="cpu",weights_only=True)
        row = combinations(m,a,torch.from_numpy(packet),bank,params,writer,decompose=True)
        assert row["frame"]==gold[i*8*D[m]:(i+1)*8*D[m]]
        for raw in row.values():
            assert slots(m,raw).shape==(4,D[m])
        # Same learned keys without the four-bit operation, in two coordinates.
        x = a.float()
        implicit = attention(x,writer.params)
        z = ((x-center) @ basis)/rms
        explicit = attention(z,params)
        dev = max(dev,float((explicit-implicit).abs().max()))
        old = slots(m,serialize(explicit @ x,params))
        got = slots(m,row["full_width"])
        total += got.numel()
        changes += int((old!=got).sum())
        if i<4:
            # Compare the residual intervention with an explicit per-frame projection.
            from fixed import encode,coords
            frames = torch.from_numpy(packet[None])
            a4 = encode(m,frames,bank,params)[1][0]
            rec = (coords(m,frames)[0]*rms) @ basis.T+center
            prev = a4 @ rec
            span = a4 @ ((z*rms) @ basis.T + center)
            delta = a4 @ x-span
            assert (delta @ basis).abs().max()<1.e-4
            rounded = lambda h: slots(m,serialize(h,params)).float()
            for name,ref in (("in_span",span),("outside",prev+delta)):
                test = slots(m,row[name]).float()
                assert (rounded(ref)-test).norm()/test.norm()<1.e-3
            # In double precision the two logits can differ only by one constant per slot.
            k = params["key"].double()
            p = (k/rms.double()) @ basis.double().T
            v = x.double() @ p.T
            w = (((x.double()-center.double()) @ basis.double())/rms.double()) @ k.T
            delta = (v-v[:1])-(w-w[:1])
            err = max(err,float(delta.abs().max()))
    print(m,"examples",len(packets),"parameters",n,"max centered logit error (FP64)",err,
          "max softmax error (FP32)",dev,"changed rounded values",changes,"/",total,flush=True)
    assert dev<2.e-4 and err<1.e-10


if __name__=="__main__":
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4)) and not os.environ.get("CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(1)
    for m in sys.argv[1:] or D:
        verify(m)
