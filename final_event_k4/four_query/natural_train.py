"""Fit four-vector writers to the frozen reader's responses, without support-set labels."""
import argparse
import hashlib
import time

import numpy as np
import torch
from torch import nn
from worker import check_guard, load_model
from cohorts import get_scores, write_scores
from fixed import D, T
from full_width import FullWidthWriter
from four import Direct, encode_stems, no_reread
from natural_fit import (DEV, CACHE, ARMS, PILOT, SEEDS, CONFIG, EPOCHS, teacher, identity,
                         correct_rates, order, pilot_dir, read, select, sha, teaching_targets, verify)
from natural_teach import make
from natural_pilot import frames, feature
from read_fixed import score
from sources import save,freeze


def prior(lengths):
    """Four quarter bonuses, omitting all padded positions from the softmax."""
    mask = torch.full((len(lengths),4,max(lengths)), -torch.inf, dtype=torch.float32)
    for i, n in enumerate(lengths):
        assert n >= 4
        mask[i,:,:n]=0.
        for j in range(4):
            mask[i,j,j*n//4:(j+1)*n//4]=4.
    return mask


class Update(nn.Module):
    """Train residuals and fold them into the existing full-width linear writer."""
    def __init__(self, params, amp):
        super().__init__()
        for k,v in params.items():
            self.register_buffer(k,v)
        self.delta = nn.ParameterDict({k:nn.Parameter(torch.zeros_like(v)) for k,v in params.items()})
        self.amp = amp

    def compiled(self):
        return dict(key=self.key+self.delta["key"]/(self.amp*self.key.size(1)**.5),
                    gain=self.gain+self.delta["gain"],offset=self.offset+self.amp*self.delta["offset"])

    def forward(self, sequence, bias):
        p = self.compiled()
        a = (sequence @ p["key"].T).transpose(1,2)
        h = torch.bmm((a+bias).softmax(-1),sequence)
        return h*p["gain"]+p["offset"]


def losses(student, target, weight):
    assert student.ndim == 2 and student.shape == target.shape and student.shape[1] == 2
    e = student-target
    difference = ((e[:,0]-e[:,1])*.5).square().mean()
    common = e.mean(1).square().mean()
    return difference + weight*common, difference, common


@torch.no_grad()
def load_support(m):
    rows, swap, data, proof = teacher(m,check_cache=True)
    lengths = proof["frames"]
    values = torch.zeros((len(rows),max(lengths),D[m]),dtype=torch.bfloat16)
    total = 0.
    for i,c in enumerate(rows):
        v = feature(CACHE/m/"support",c,m)
        assert v.size(0)==lengths[i] and v.isfinite().all()
        values[i,:len(v)].copy_(v)
        total += float(v.square().sum())
    amp = (total/(sum(lengths)*D[m]))**.5
    assert 0 < amp < 100
    return rows,swap,values,prior(lengths),torch.from_numpy(teaching_targets(data)),amp


@torch.no_grad()
def reader_for(x,m,rows):
    stems = [c["stems"] for c in rows]
    vocab = sorted({q for row in stems for q in row})
    ids = encode_stems(vocab,stems,x.device)
    reader = Direct(x,vocab,T[m],True)
    x.template.cache_clear()
    return reader,ids


@torch.no_grad()
def development(x,m):
    rows = read(DEV)["recordings"]
    assert [r["key"] for r in rows]==[f"f{i:03}" for i in range(80)]
    folder = CACHE/m/"field"
    frames(x,m,folder,rows)
    features = [feature(folder,c,m).bfloat16() for c in rows]
    return rows,features,*reader_for(x,m,rows)


@torch.no_grad()
def evaluate(m,dev,folder,tag):
    # Use the checkpoint and byte interface which will also be used at evaluation.
    rows,features,reader,ids = dev
    weights,proof = get_scores(folder/(tag+".npz"))
    writer = FullWidthWriter(m,{k:torch.from_numpy(a) for k,a in weights.items()})
    buf = bytearray()
    for a in features:
        buf.extend(writer.ingest(a))
    assert len(buf) == len(rows)*8*D[m]
    raw = np.frombuffer(buf,dtype="u1").reshape(len(rows),8*D[m])
    v = score(reader,m,raw,ids,batch=12)
    log = write_scores(folder/(tag+"-dev.npz"),dict(logits=v),
                       dict(source=sha(DEV),writer=proof["scores"],records=hashlib.sha256(buf).hexdigest()))
    return dict(development=correct_rates(rows,v),scores=log["scores"])


def step(reader,ids,net,indices,layouts,support,weight):
    _,swap,values,masks,targets,_ = support
    # Each adjacent pair in audio carries the same question and option order.
    owners = indices//4
    which = np.stack((owners,swap[owners]),axis=1).reshape(-1)
    selected = torch.from_numpy(which)
    device = ids.device
    values = values.index_select(0,selected).to(device).float()
    masks = masks.index_select(0,selected).to(device)
    target = targets[indices,layouts].to(device)
    prompts = 2*ids[torch.as_tensor(indices,device=device)]+torch.as_tensor(layouts,device=device)
    slots = net(values,masks)
    logits = reader(slots,prompts.repeat_interleave(2)).view(len(indices),2,2)
    signs = torch.as_tensor(1-2*layouts,device=device,dtype=logits.dtype)
    student = (logits[:,:,0]-logits[:,:,1])*signs[:,None]
    return losses(student,target,weight)


def fit(m,seed,arm,limit,support,train,dev):
    folder = pilot_dir(m,arm,seed)
    folder.mkdir(exist_ok=True,parents=True)
    file = folder / "fit.json"
    config = identity(m,arm,seed)
    if file.is_file():
        previous = read(file)
        assert previous["identity"]==config
        if previous["completed"]>=limit:
            verify(m,arm,seed,limit)
            print(m,arm,seed,"verified fit",limit,flush=True)
            return
        # Interrupted training restarts from the original writer and order.
        print(m,arm,seed,"restarting incomplete fit",flush=True)
    reader,ids = train
    torch.manual_seed(seed)
    amp = support[-1]
    net = Update(FullWidthWriter.from_fixed(m,seed).params,amp).to(ids.device)
    opt = torch.optim.AdamW([dict(params=[net.delta["gain"],net.delta["offset"]],lr=CONFIG["lr"]),
                             dict(params=[net.delta["key"]],lr=CONFIG["score_lr"])],
                             betas=(.9,CONFIG["beta2"]),weight_decay=CONFIG["decay"])
    # All stopping epochs share the same four-epoch schedule, also in replications.
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,CONFIG["epochs"]*len(ids)//CONFIG["batch"],
                                                         eta_min=CONFIG["lr"]*CONFIG["end"])
    history = []
    start = time.perf_counter()
    print(m,arm,seed,"start",limit,"epochs, amp",round(amp,6),"train tail",tuple(reader.tail.shape),flush=True)
    for ep,idx,layout in order(seed):
        running = torch.zeros(4,device=ids.device)
        net.train()
        for j,(indices,layouts) in enumerate(zip(idx,layout,strict=True)):
            opt.zero_grad(set_to_none=True)
            loss,difference,common = step(reader,ids,net,indices,layouts,support,ARMS[arm])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(),CONFIG["clip"],error_if_nonfinite=True)
            opt.step()
            schedule.step()
            running += torch.stack((loss.detach(),difference.detach(),common.detach(),norm))
            if (j==0 and ep==1) or (j+1)%100==0:
                print(m,arm,seed,"epoch",ep,"step",j+1,"loss",round(float(running[0])/(j+1),5),
                      "peak MiB",torch.cuda.max_memory_allocated()//2**20,
                      "elapsed",round(time.perf_counter()-start,1),flush=True)
            del loss,difference,common,norm
        epoch = dict(epoch=ep,steps=len(idx),objectives=(running/len(idx)).cpu().tolist())
        if ep in EPOCHS and (seed==PILOT or ep==limit):
            net.eval()
            tag = f"epoch{ep:02}"
            state = {k:v.detach().cpu().numpy() for k,v in net.compiled().items()}
            proof = write_scores(folder/(tag+".npz"),state,dict(identity=config,epoch=ep))
            epoch.update(checkpoint=proof["scores"],**evaluate(m,dev,folder,tag))
        history.append(epoch)
        print(m,arm,seed,ep,epoch.get("development"),"seconds",round(time.perf_counter()-start,1),flush=True)
        save(file,dict(identity=config,epochs=history,completed=ep,amplitude=amp,device=torch.cuda.get_device_name(),
                       torch=str(torch.__version__),seconds=round(time.perf_counter()-start,2),
                       peak_MiB=torch.cuda.max_memory_allocated()//2**20))
        if ep==limit:
            break
    verify(m,arm,seed,limit)


def run(x,m,stage):
    make(x,m)
    support = load_support(m)
    dev = development(x,m)
    x.audio = x.prefix = no_reread
    train = reader_for(x,m,support[0])
    decision = CACHE/m/"choice.json"
    if stage in ("pilot","all"):
        for arm in ARMS:
            fit(m,PILOT,arm,CONFIG["epochs"],support,train,dev)
        freeze(decision,select(m))
        print(m,"selected common epoch",read(decision)["epoch"],flush=True)
    if stage in ("replicate","all"):
        choice = select(m)
        assert choice==read(decision)
        for seed in SEEDS[1:]:
            for arm in ARMS:
                fit(m,seed,arm,choice["epoch"],support,train,dev)


if __name__=="__main__":
    check_guard()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=D)
    p.add_argument("stage",choices=("pilot","replicate","all"))
    args = p.parse_args()
    run(load_model(args.model),args.model,args.stage)
