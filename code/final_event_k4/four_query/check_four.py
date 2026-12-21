"""Numerical checks on CPU. Requires the two development packet sets."""
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path("final_event_k4")
sys.path.insert(0,str((ROOT/"reuse").resolve()))
from four import BUILD, Four, coefficients, examples, measures
from acoustic import state
from memory import unpack
from position_decoder import unpack_coefficients
from paired import summary
from measures import BITS, CHANGE_W, W


def reference(v):
    # Explicit enumeration without the earlier matrices or transpose conventions.
    total = right = pair = 0
    for i in range(4):
        for q in range(4):
            for order in (0,1):
                j = i ^ (2 if q<2 else 1)
                def correct(r):
                    choice = int(v[r,q,order,1] > v[r,q,order,0])
                    return (choice==order)==bool(BITS[r,q])
                right += correct(i)
                pair += correct(i) and correct(j)
                total += 1
    return right/total, pair/total


def scoring():
    v = np.random.default_rng(182).integers(-2,3,size=(101,4,4,2,2))
    summary0 = summary(v)
    for j,x in enumerate(v):
        s,p = reference(x)
        assert summary0["redirect_pair"][j]==p and summary0["redirect"][j]==s
    assert np.array_equal(measures(v)["redirect_pair"], summary0["match_pair"])
    for split in ("train", "dev"):
        qs, target = examples(split)
        assert np.array_equal(target.reshape(-1,4,4),np.tile(BITS,(len(qs)//4,1,1)))
    print("101 quartets including ties agree with direct enumeration")


def verify(model):
    bank = state(model,"cpu")
    dest = BUILD/model
    raw = torch.from_numpy(np.load(dest/"dev.npy",allow_pickle=False))
    z = coefficients(raw[:8],bank)
    width = len(bank["center"])
    for x,v in zip(raw, z, strict=False):
        assert np.array_equal(v.numpy(),unpack_coefficients(x,bank))
        same = v @ bank["basis"][:,:v.shape[1]].T + bank["center"]
        assert torch.equal(same.bfloat16(),unpack(x,bank))
    # A caller providing a different length cannot silently get a mixed-shape batch.
    changed = raw[:2].clone()
    changed[1,-2] ^= 1
    try:
        coefficients(changed,bank)
    except AssertionError:
        pass
    else:
        raise AssertionError("unvalidated lengths")
    text = torch.randn(49, width)
    samples = torch.cat([z[:1]]*4)
    loaded = []
    for blind, key in ((False,"current"),(True,"blind")):
        net = Four(bank, text, z.shape[1], blind=blind)
        path = dest/"frame"/key/"ep08.pt"
        if path.exists():
            params = torch.load(path, weights_only=True,map_location="cpu")
            with torch.no_grad():
                for name,p in net.named_parameters():
                    p.copy_(params[name])
            loaded.append(key)
        out, weights = net(samples,text[:4],True)
        assert out.shape == (4,4,width)
        assert torch.allclose(weights.sum(-1),torch.ones(4,4),atol=1e-6)
        assert weights.min() >= 0
        assert torch.allclose(out[0],out[1]) == blind
        # With constant frames, the stem has no way to change the result.
        flat = samples[:,:1].expand_as(samples).contiguous()
        same = net(flat,text[:4])
        assert torch.allclose(same[0],same[-1],rtol=2.e-4,atol=1.e-4)
        perm = [3,1,0,2]
        assert torch.equal(out[perm],net(samples[perm],text[perm]))
        assert not any(v.requires_grad for v in net.buffers())
    print(model, "unpack, frame-only conditioning, four outputs, constant control, permutation passed", loaded)


if __name__=="__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    scoring()
    for m in ("qwen","dasheng"):
        verify(m)
