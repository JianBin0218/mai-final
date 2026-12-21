"""CPU proof checks for the frozen four-vector writer and mixed-question scoring."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path("final_event_k4/reuse").resolve()))
from fixed import T, D, encode, decode
from four import BUILD, Four, coefficients
from acoustic import state
from mechanism import diagnostic, restore
from write_fixed import records, writer
from measures import BITS, OTHER


def test_metrics():
    raw = np.zeros((4,4,5,2,2),np.float32)
    for i in range(4):
        for j in range(4):
            for k,w in enumerate([j,*OTHER[j],j,j]):
                for o in range(2):
                    raw[i,j,k,o,o if BITS[i,w] else 1-o] = 1.
    values = diagnostic(raw)
    for k in ("current","neutral","fixed_weights"):
        assert values[k]["match_pair"][0]==values[k]["redirect_pair"][0]==1.
    assert values["earlier"]["redirect"][0]==.5 and values["earlier"]["redirect_pair"][0]==0.
    assert values["earlier"]["match_pair"][0]==1.


@torch.no_grad()
def verify(m,name,ep):
    bank = state(m,"cpu")
    text = torch.randn(49,D[m])
    net,stamp = restore(m,name,ep,bank,text,T[m],"blind")
    params,stamp2 = writer(m,name,ep,bank)
    assert stamp==stamp2
    record = torch.from_numpy(records(m,"dev"))
    reference, actual = [], []
    err = []
    for x in record.split(16):
        z = coefficients(x,bank)
        h1,alpha = net(z,text[:len(x)],True)
        h2 = net(z,torch.randn_like(text[:len(x)]))
        assert torch.equal(h1,h2)
        packed,beta = encode(m,x,bank,params)
        err.append(float((alpha-beta).abs().max()))
        reference.append(h1.bfloat16())
        actual.append(decode(m,packed))
    old = torch.cat(reference)
    new = torch.cat(actual)
    ratio = float((new.float()-old.float()).norm()/old.float().norm())
    changed = int((new!=old).sum())
    print(m,name,ep,"max attention error",max(err),"BF16 elements changed",changed,"of",old.numel(),
          "relative L2",ratio,flush=True)
    assert max(err)<1.e-3 and ratio<1.e-3
    damaged = record[:1].clone()
    damaged[0,-1] ^= 1
    try:
        encode(m,damaged,bank,params)
    except ValueError:
        pass
    else:
        raise AssertionError("length error went unnoticed")
    path = BUILD/m/name/"blind"/f"files{ep:02}"/"dev-fixed.bin"
    if path.exists():
        assert new.contiguous().view(torch.uint8).numpy().tobytes() == path.read_bytes()
        print("byte-identical to independent CPU writer",path.stat().st_size)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.manual_seed(20261215)
    test_metrics()
    for job in sys.argv[1:]:
        m,name,ep = job.split(":")
        verify(m,name,int(ep))
