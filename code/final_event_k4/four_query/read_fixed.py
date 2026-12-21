"""Read raw BF16 records with the frozen model. No learned writer or transform required."""
import sys
import numpy as np
import torch
from worker import check_guard, load_model
from fixed import D, T, decode
from four import BUILD, Direct, encode_stems, examples, no_reread, stats
from sources import read, save, sha


@torch.no_grad()
def one(x,m,record,stem,layout):
    """Answer a single question from an isolated record with no vocabulary or learned decoder."""
    from reader import prompts
    from position_decoder import direct_read
    from positions import uniform
    assert layout in (0,1)
    record = np.frombuffer(record,dtype=np.uint8)
    assert record.shape==(8*D[m],)
    slots = decode(m,torch.from_numpy(record.copy()).to(x.device))
    suffix = x.template(prompts([stem])[layout])[1]
    return direct_read(x,slots,[suffix],uniform(T[m],4),True)[0]


@torch.no_grad()
def score(reader, m, raw, ids, batch=16):
    assert raw.ndim==2 and raw.shape[1]==8*D[m] and len(raw)*4==len(ids)
    data = torch.from_numpy(raw)
    logits = []
    for start in range(0,len(ids),batch):
        questions = ids[start:start+batch]
        index = torch.arange(start,start+len(questions))//4
        v = decode(m, data[index].to(reader.x.device))
        layouts = 2*questions[:,None] + torch.arange(2,device=questions.device)
        logits.append(reader(v.repeat_interleave(2,0), layouts.flatten()))
    result = torch.cat(logits).view(len(raw),4,2,2)
    assert result.isfinite().all()
    return result.cpu().numpy()


@torch.no_grad()
def read_files(x,m,name,epoch,split,vocab,stems):
    folder = BUILD/m/name/"blind"/f"files{epoch:02}"
    meta = read(folder/f"{split}.json")
    assert meta["bytes"]==8*D[m] and meta["examples"]==len(stems)
    reader = Direct(x,vocab,T[m],True)
    ids = encode_stems(vocab,stems,x.device)
    output = {}
    for arm,info in meta["outputs"].items():
        path = folder/f"{split}-{arm}.bin"
        assert path.stat().st_size==len(stems)*8*D[m] and sha(path)==info["sha"]
        raw = np.fromfile(path,dtype=np.uint8).reshape(len(stems),8*D[m])
        output[arm] = score(reader,m,raw,ids)
    return output


def dev(x,m,name,epoch):
    vocab = sorted({q for row in examples("train")[0] for q in row})
    stems = examples("dev")[0]
    output = read_files(x,m,name,epoch,"dev",vocab,stems)
    folder = BUILD/m/name/"blind"/f"files{epoch:02}"
    target = folder/"read_dev.npz"
    np.savez_compressed(target,**output)
    for arm,v in output.items():
        print("standalone",m,name,epoch,arm,stats(v),flush=True)
    with np.load(folder.parent / f"ep{epoch:02}.npz",allow_pickle=False) as z:
        old = z["logits"]
    new = output["fixed"]
    changed = int(((old[...,1]>old[...,0])!=(new[...,1]>new[...,0])).sum())
    print("changed native choices",changed,"/",old.size//2,flush=True)
    save(folder/"read_dev.json",dict(sha=sha(target),device=torch.cuda.get_device_name(),changed=changed,
         trials=old.size//2,max_logit_error=float(np.max(np.abs(old-new)))))


if __name__=="__main__":
    check_guard()
    model,name,epoch=sys.argv[1:]
    x = load_model(model)
    x.audio = x.prefix = no_reread
    dev(x,model,name,int(epoch))
