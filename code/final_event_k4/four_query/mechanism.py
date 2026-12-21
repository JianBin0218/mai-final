"""Intervene on the cue to the four-vector selector, holding reader text and weights fixed."""
from pathlib import Path
import sys
import numpy as np
import torch
from worker import check_guard, load_model
from four import BUILD, Four, Direct, encode_stems, infer, sample, setup
from sources import read, save, sha
from measures import behavioral, OTHER, W


def restore(model, name, epoch, bank, text, length, arm="current"):
    root = BUILD / model / name / arm
    trace = read(root / "trace.json")
    meta = trace["settings"]
    assert meta["model"] == model and meta["name"] == name and not meta["dense"]
    row = trace["records"][epoch]
    path = root/f"ep{epoch:02d}.pt"
    assert row["epoch"] == epoch and sha(path) == row["checkpoint"]
    weights = torch.load(path,weights_only=True,map_location=text.device)
    net = Four(bank,text,length,blind=(arm=="blind"),locality=meta["locality"]).to(text.device)
    assert set(weights)==set(dict(net.named_parameters()))
    with torch.no_grad():
        for k,v in net.named_parameters():
            v.copy_(weights[k])
    return net.eval().requires_grad_(False), row["checkpoint"]


@torch.no_grad()
def intervene(net, reader, z, text, indices, batch=16):
    """The earlier cue comes from the other sound slot. It has no access to an earlier answer."""
    assert len(indices) == 4 * len(z) and len(z)%4 == 0
    other = torch.as_tensor(OTHER,device=z.device)
    rows = []
    for start in range(0,len(indices),batch):
        ids = indices[start:start+batch]
        j = torch.arange(start,start+len(ids),device=z.device)
        features = z[j//4]
        layout = 2*ids[:,None]+torch.arange(2,device=z.device)
        cues = indices.view(-1,4)[(j//4)[:,None],other[j%4]]
        assert not (ids[:,None] == cues).any()
        def scores(embedding):
            values = net(features,embedding)
            return reader(values.repeat_interleave(2,0),layout.flatten()).view(-1,2,2)
        logits = [scores(text[ids])]
        logits.extend(scores(text[c]) for c in cues.T)
        logits.append(scores(net.text_mean.expand(len(ids),-1)))
        # Same model, same correct downstream question, zero the frame-dependent attention scores.
        if hasattr(net, "prior"):
            weights = net.prior.softmax(-1)[None].expand(len(ids),-1,-1)
            pooled = torch.bmm(weights,features) @ net.basis + net.center
            adapted = pooled * (1 + net.gain) + net.offset * net.amplitude
            logits.append(reader(adapted.repeat_interleave(2,0),layout.flatten()).view(-1,2,2))
        rows.append(torch.stack(logits,1))
    raw = torch.cat(rows)
    assert raw.isfinite().all()
    return raw.view(len(z),4,-1,2,2).cpu().numpy()


def diagnostic(raw):
    """Average both possible earlier questions. The other axes are clip, current stem and layout."""
    assert raw.shape[0]%4==0 and raw.shape[1:]==(4,5,2,2)
    result = {}
    for name, k in [("current",0),("neutral",3),("fixed_weights",4)]:
        v = raw[:,:,k].reshape(-1,4,4,2,2)
        result[name] = behavioral(np.repeat(v[:,:,None],4,axis=2))
    # The only used off-diagonal cells are the two "other slot" cues per current stem.
    core = np.repeat(raw[:,:,0][:,None],4,axis=1)
    for i in range(4):
        for j,a in enumerate(OTHER[i]):
            core[:,a,i] = raw[:,i,1+j]
    result["earlier"] = behavioral(core.reshape(-1,4,4,4,2,2))
    assert np.array_equal(result["earlier"]["match_pair"],result["current"]["match_pair"])
    return result


@torch.no_grad()
def run(x, model, name, epoch, bank, vocab, text, dev):
    z, qs, _ = dev
    ids = encode_stems(vocab,qs,x.device)
    reader = Direct(x,vocab,z.size(1),True)
    net, stamp = restore(model,name,epoch,bank,text,z.size(1))
    raw = intervene(net,reader,z,text,ids)
    folder = BUILD/model/name/"current"
    old = folder/f"ep{epoch:02d}.npz"
    with np.load(old,allow_pickle=False) as orig:
        ref = orig["logits"]
    assert raw[:,:,0].shape==ref.shape
    flip = ((ref[...,1]>ref[...,0])!=(raw[:,:,0,:,1]>raw[:,:,0,:,0])).sum()
    out = folder/f"cue{epoch:02d}.npz"
    np.savez_compressed(out,logits=raw)
    report = dict(model=model,name=name,epoch=epoch,parameters=stamp,logits=sha(out),baseline=sha(old),
                  repeated_answers_changed=int(flip),max_error=float(np.abs(ref-raw[:,:,0]).max()),
                  device=torch.cuda.get_device_name())
    print(report,flush=True)
    for label,row in diagnostic(raw).items():
        print(label,round(float(row["redirect_pair"].mean()*100),3),flush=True)
    save(out.with_suffix(".json"),report)


if __name__ == "__main__":
    check_guard()
    model, *jobs = sys.argv[1:]
    x = load_model(model)
    bank, vocab, text = setup(x,model)
    dev = sample(model,"dev",bank)
    for job in jobs:
        name, epoch = job.split(":")
        run(x,model,name,int(epoch),bank,vocab,text,dev)
