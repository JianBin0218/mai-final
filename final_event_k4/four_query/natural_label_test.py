"""CPU-only checks for class balancing and the single supervised loss contrast."""
import numpy as np
import torch
from natural_supervised import loss
from natural_label import targets,project,read,LABELS,DELTA
from natural_score_test import artificial
from natural_metrics import analyse,BOOT,decision


def test():
    assert read(LABELS)==project()
    y,w=targets()
    assert np.isclose(w[y==1].sum(),944.) and np.isclose(w[y==0].sum(),944.)
    assert len(y)==len(w)==1888
    t=torch.randn(8,2,dtype=torch.float64)
    s=torch.randn_like(t,requires_grad=True)
    tags=torch.from_numpy(y[:8]).double()
    weights=torch.from_numpy(w[:8]).double()
    baseline,ce,d=loss(s,t,tags,weights,0.)
    manual=(weights*torch.nn.functional.softplus((1.-2.*tags)*s[:,0])).mean()
    torch.testing.assert_close(baseline,manual)
    grad=torch.autograd.grad(baseline,s)[0]
    assert (grad[:,1]==0).all()
    total,ce2,delta=loss(s,t,tags,weights,DELTA)
    torch.testing.assert_close(ce,ce2)
    torch.testing.assert_close(total,manual+DELTA*d)
    corrected=torch.autograd.grad(total,s)[0]
    # The difference term has opposite gradient on the two recordings.
    torch.testing.assert_close((corrected-grad).sum(1),torch.zeros(len(t),dtype=t.dtype))
    assert (corrected[:,1].abs()>0).any()
    offset=torch.randn(8,1,dtype=t.dtype)*4
    torch.testing.assert_close(total,loss(s,t+offset,tags,weights,DELTA)[0])
    torch.testing.assert_close(baseline,loss(s,t*10,tags,weights,0.)[0])
    torch.testing.assert_close(delta,loss(s+offset,t,tags,weights,DELTA)[2])

    # Both label arms must leave the original objective and primary decisions untouched.
    rows,pairs,logits=artificial()
    rates=dict(wide=.5,native=0.,quarter=1.)
    before=analyse(rows,pairs,logits,rates,"difference",dict(BOOT,n=199))
    for p in ("","swap_"):
        logits[p+"labels_delta"]=logits[p+"direct"].copy()
    after=analyse(rows,pairs,logits,rates,"difference",dict(BOOT,n=199))
    primary=lambda r:[r["evaluation"]["full"]["checks"][k]["primary"] for k in ("groups","crossed")]
    assert primary(before)==primary(after)
    proposal=decision({"qwen":after,"dasheng":after},"difference")
    assert not proposal["task"] and proposal["supervised"]["labels_delta"]["gain"]
    assert proposal["supervised"]["delta_improves_accuracy"]


if __name__=="__main__":
    assert __debug__ and not torch.cuda.is_available()
    torch.manual_seed(19)
    test()
    print("Verified balanced weights, gradients, teacher offset invariance and separate claims.")
