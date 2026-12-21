"""Train at a fixed question budget. Model entry point through launch.py only.

The training arrays contain only ESC and the existing development inputs.
The only change to the Matched+ update is which stem the writer receives.
"""
import gc
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from worker import check_guard, load_model
from train import run, state_hash
from budget_audio import features, SHAPE
from budget_train import initialize, state, write, resume_checkpoint
from mix_design import (BATCH, COUNT, STEPS, N, K, ROOT, WORK, GRID, SEEDS, PILOT,
                        snapshot, initial, weights, archived, dev_summary, choose,
                        assignment, order, identity, verify, validate, read, sha, freeze)
from cohorts import get_scores, write_scores
from four import examples, Direct, encode_stems


def device():
    return dict(device=torch.cuda.get_device_name(), uuid=os.environ["REUSE_GPU_UUID"],
                torch=str(torch.__version__))


def restore(x, data):
    x.w.load_state_dict({k:torch.from_numpy(data[k]) for k in ("tokens","scale","bias")})


def cache_initial(x, m, audio, lock):
    """Pin the exact initial tensors used by all six earlier reference fits."""
    std = x.m.embed.weight.detach().float().std().item()
    train = read(K/"coupling/training.json")
    for s in SEEDS:
        dest = initial(m, s)
        spec = dict(design=lock, model=m, seed=s, initial=archived(m,s)["initial"])
        if not dest.with_suffix(".json").is_file():
            data, fingerprint = initialize(x, m, audio[:192], train, s, std)
            assert fingerprint == spec["initial"], "Regenerate initial tensors on the original A6000"
            write_scores(dest, {k:v.cpu().numpy() for k,v in data.items()}, dict(input=spec, **device()))
        data, info = get_scores(dest)
        assert info["input"] == spec
        restore(x, data)
        assert state_hash(x) == spec["initial"]
    print("verified", m, "all initial writer tensors", flush=True)


def update(x, optimizer, audio, batch, writer_index, stems, bits):
    optimizer.zero_grad(set_to_none=True)
    j, layout = batch.astype(np.int64).T
    w = writer_index[j]
    assert np.array_equal(w//4, j//4)
    target = torch.tensor(np.where(bits[j], layout, 1-layout), device=x.device)
    qs = [stems[i] for i in w]
    read_text = [stems[i]+run.SUFFIX[int(o)] for i,o in zip(j,layout)]
    z = write(x, audio[torch.from_numpy(j//4)].to(x.device), qs)
    logits = x.read(z, read_text)
    loss = F.cross_entropy(logits,target,reduction="sum")/BATCH
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(x.w.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return [loss.item(), int((logits.argmax(1)==target).sum()), float(norm)]


@torch.no_grad()
def development(x, dev):
    features, stems, reader, ids = dev
    out = []
    for i in range(0,128,6):
        block = features[i:i+6].to(x.device)
        end = i+len(block)
        h = write(x, block.repeat_interleave(4,0), sum(stems[i:end], []))
        # The test reader reloads a serialized BF16 record. Match that rounding.
        h = h.to(torch.bfloat16)
        words = ids[4*i:4*end].view(-1,4)
        layout = torch.arange(2, device=x.device)
        ask = (2*words[:,:,None] + layout).view(-1,1,8).expand(-1,4,8).reshape(-1)
        calls = h.repeat_interleave(8,0)
        logits = torch.cat([reader(z,q) for z,q in zip(calls.split(48),ask.split(48))])
        out.append(logits.view(-1,4,4,2,2).cpu().numpy())
    return np.concatenate(out)


def fit(x, m, s, k, lock, audio, stems, bits, dev):
    dest = snapshot(m, k, s)
    tag = f"{m} k={k}/16 seed={s}"
    if dest.with_suffix(".json").is_file():
        validate(m,s,k,lock)
        print("verified",tag,flush=True)
        return
    spec = identity(m,s,k,lock)
    then = time.monotonic()
    t0 = 0.
    devices, trace = [], []
    devices.append(dict(first=1, **device()))
    if not k:
        assert s == PILOT
        restore(x,get_scores(weights(m,k,s))[0])
        result = {}
    else:
        restore(x,get_scores(initial(m,s))[0])
        assert state_hash(x) == spec["initial"]
        torch.manual_seed(s)
        table = order(m,s)
        writer = assignment(s,k)
        opt = torch.optim.AdamW(x.w.parameters(),lr=.001,weight_decay=0.)
        cache = WORK/m/f"resume-{k}-{s}.pt"
        cache.parent.mkdir(parents=True,exist_ok=True)
        if cache.exists():
            obj = torch.load(cache, weights_only=True, map_location="cpu")
            assert obj["input"] == spec
            x.w.load_state_dict(obj["weights"])
            opt.load_state_dict(obj["optimizer"])
            trace, t0 = obj["trace"],obj["elapsed"]
            devices = obj["devices"]
            if len(trace)<N:
                devices.append(dict(first=len(trace)+1, **device()))
            torch.set_rng_state(obj["cpu"])
            torch.cuda.set_rng_state(obj["cuda"])
            print("resuming",tag,len(trace),flush=True)
        for i in range(len(trace),N):
            ep,b = divmod(i,STEPS)
            trace.append(update(x,opt,audio,table[ep,b],writer[ep],stems,bits))
            if len(trace) in (1,4,12) or len(trace)%32 == 0:
                print(tag,len(trace),"/",N,"CE",round(np.mean([r[0] for r in trace[-32:]]),5),
                      "seconds",round(t0+time.monotonic()-then,1),
                      "peak MiB",torch.cuda.max_memory_allocated()//2**20,flush=True)
            if len(trace)%16 == 0:
                resume_checkpoint(cache,dict(input=spec,weights=state(x),optimizer=opt.state_dict(),
                    trace=trace,devices=devices,elapsed=t0+time.monotonic()-then,
                    cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state()))
        result = {k:v.numpy() for k,v in state(x).items()}
    x.w.zero_grad(set_to_none=True)
    timing = t0 + time.monotonic() - then
    summary = {}
    if s==PILOT:
        result["dev"] = development(x,dev)
        summary = dev_summary(result["dev"])
    info = dict(input=spec,steps=len(trace),questions=BATCH*len(trace),trace=trace,
                dev=summary,devices=devices,train_seconds=timing,seconds=t0+time.monotonic()-then,
                peak_MiB=torch.cuda.max_memory_allocated()//2**20)
    write_scores(dest,result,info)
    line = validate(m,s,k,lock)
    print("archived",tag,line["scores"],"dev",summary,"elapsed",round(info["seconds"],1),flush=True)
    gc.collect()
    torch.cuda.empty_cache()


def main(m, stage):
    check_guard()
    assert stage in ("pilot","replicate")
    lock = verify()
    marker = ROOT/f"{m}-choice.json"
    if stage == "replicate":
        rule = choose(m, lock)
        assert rule == read(marker)
        grid = list(dict.fromkeys([rule["selected"],rule["compromise"],*GRID]))
        grid.remove(0)
    x = load_model(m)
    x.w.requires_grad_(True)
    assert set(dict(x.w.named_parameters()))=={"tokens","scale","bias"}
    assert sum(v.numel() for v in x.w.parameters())==6*SHAPE[m][1]
    audio = features(m,"varied")
    stems, truth = examples("train")
    stems = sum(stems,[])*7
    bits = np.tile(truth.astype(bool).ravel(),7)
    assert len(stems)==len(bits)==COUNT and len(audio)==1344
    cache_initial(x,m,audio,lock)
    if stage == "pilot":
        rows = examples("dev")[0]
        vocab = sorted(set(sum(rows,[])))
        with torch.no_grad():
            dev = (features(m,"dev"), rows, Direct(x,vocab,SHAPE[m][0],False),
                   encode_stems(vocab,rows,x.device))
        for k in GRID:
            fit(x,m,PILOT,k,lock,audio,stems,bits,dev)
        freeze(marker,choose(m,lock))
        print("frozen",m,read(marker),flush=True)
    else:
        for k in grid:
            for s in SEEDS[1:]:
                fit(x,m,s,k,lock,audio,stems,bits,None)


if __name__ == "__main__":
    main(*sys.argv[1:])
