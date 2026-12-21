"""No GPU or audio files are needed for these exchange, loss, and writer checks."""
import numpy as np
import torch
from natural_train import (Update, CONFIG, D, T, FullWidthWriter, prior, losses, step,
                           order, teaching_targets, SEEDS, correct_rates)
from full_width import attention
from natural_fit import WIDTH,TIMING
from natural_sources import exchange, audit, read, OUT, support_only
from natural_teach import examples
from crowd_report import scoring,invariant


def indexing():
    rows,swap = examples()
    assert len(rows)==472 and len(set(swap))==472
    rng = np.random.default_rng(7)
    data = rng.normal(size=(472,2,4,2,2)).astype(np.float32)
    y = teaching_targets(data)
    for seed in SEEDS:
        previous = None
        for ep,questions,layouts in order(seed):
            assert questions.shape==(472*4//CONFIG["batch"], CONFIG["batch"])
            assert sorted(questions.ravel())==list(range(len(rows)*4))
            active = layouts.ravel()[np.argsort(questions.ravel())]
            if previous is not None:
                assert (active == 1-previous).all()
            previous = active
            for k,l in zip(questions[0],layouts[0],strict=True):
                for a in (0,1):
                    g = data[k//4,a,k%4,l]
                    assert y[k,l,a]==g[l]-g[1-l]
    # Direct distillation is a pointwise comparison on both recordings.
    t = torch.randn(9,2,dtype=torch.float64)
    s = torch.randn_like(t,requires_grad=True)
    total,change,common = losses(s,t,1.)
    direct = (s-t).square().mean()
    torch.testing.assert_close(total,direct,rtol=1.e-13,atol=1.e-13)
    a = torch.autograd.grad(total,s)[0]
    b = torch.autograd.grad(direct,s)[0]
    torch.testing.assert_close(a,b,rtol=1.e-13,atol=1.e-13)
    offset = torch.randn(9,1,dtype=t.dtype)
    torch.testing.assert_close(losses(s+offset,t,.25)[1],change)
    torch.testing.assert_close(losses(s+offset,t+offset,.25)[0],change+.25*common)
    assert losses(s+offset,t,.25)[2]!=common


def representation():
    assert T==TIMING and D==WIDTH
    for m in D:
        lengths = [4,5,7,15,16,17,53,72,118]
        base = FullWidthWriter.from_fixed(m,17)
        net = Update(base.params,.8)
        assert all(torch.equal(z,base.params[k]) for k,z in net.compiled().items())
        data = torch.randn(len(lengths),max(lengths),D[m]).bfloat16()
        mask = prior(lengths)
        for trained in [False,True]:
            if trained:
                with torch.no_grad():
                    for p in net.delta.values():
                        p.normal_(std=.1)
            weights = {k:v.detach() for k,v in net.compiled().items()}
            deployed = FullWidthWriter(m,weights)
            result = net(data.float(),mask)
            for i,n in enumerate(lengths):
                v = data[i,:n]
                ref = (attention(v.float(),weights)@v.float())*weights["gain"] + weights["offset"]
                torch.testing.assert_close(result[i],ref,rtol=2.e-5,atol=2.e-5)
                assert deployed.ingest(v)==ref.bfloat16().contiguous().view(torch.uint8).numpy().tobytes()
            loss = result.square().mean()
            loss.backward()
            for p in net.parameters():
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().sum()>0
            net.zero_grad(set_to_none=True)


def paired_batches():
    # Each reader call sees the correct current stem on two recordings.
    swap = np.array([3,2,1,0])
    ids = torch.arange(16).flip(0)
    data = torch.arange(4).view(4,1,1).expand(4,5,3).bfloat16()
    idx = np.array([5,15,7,1,9,0,13,14])
    layouts = np.array([1,0,1,0,0,1,1,1])
    values = torch.randn(16,2,2)
    support = None,swap,data,prior([5]*4),values,1.
    def net(a,b):
        return a[:,:4,:]
    def reader(h,prompts):
        assert torch.equal(prompts,(ids[idx]*2+torch.from_numpy(layouts)).repeat_interleave(2))
        x = h[:,0,0].view(len(idx),2)
        assert np.array_equal(x[:,0].numpy(),idx//4)
        assert np.array_equal(x[:,1].numpy(),swap[idx//4])
        return torch.stack((h[:,0,0]+prompts,prompts*0.),1)
    got = step(reader,ids,net,idx,layouts,support,.25)
    wanted = torch.tensor([[((2*ids[k]+l)+j)*(1-2*l) for j in (k//4,swap[k//4])]
                           for k,l in zip(idx,layouts,strict=True)],dtype=torch.float32)
    for a,b in zip(got,losses(wanted,values[idx,layouts],.25),strict=True):
        torch.testing.assert_close(a,b)


def sample():
    plan, meta = read(OUT/"sources.json"), read(OUT/"audio.json")
    audit(plan,meta)
    assert support_only(plan,meta)==read(OUT/"support.json")
    plan = read(OUT/"sources.json")
    # Verify the human paired outcome against an independent exhaustive
    # enumeration, including ties, by using artificial answers.
    rng = np.random.default_rng(37)
    rows = plan["recordings"]
    fake = rng.integers(0,3,(len(rows),4,2,2))
    actual = correct_rates(rows,fake)
    reference = [scoring(invariant(v[None]),r["bits"])["redirect_pair"][0]
                 for r,v in zip(rows,fake,strict=True)]
    assert actual["pair"]==np.mean(reference)*100
    # An exchange depends on durations and strata and never the traversal order.
    for name in ("support","recordings"):
        records = [dict(r,**meta["files"][r["key"]]) for r in plan[name]]
        rng.shuffle(records)
        assert exchange(records)==meta["swaps"][name]


if __name__=="__main__":
    assert __debug__ and not torch.cuda.is_available()
    torch.manual_seed(19)
    indexing()
    representation()
    paired_batches()
    sample()
    print("Verified the sampling, paired targets, labels, layouts, gradients, masking and byte interface.")
