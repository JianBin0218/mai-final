"""Fit independent controls without changing the pilot schedule or selecting another epoch."""
from argparse import Namespace
import gc
import sys
import numpy as np
import torch
from worker import check_guard, load_model
from four import BUILD, setup, sample
from selection import ARMS, SEEDS, choice, corpus, identify, validate, select
from screen import fit
from extra_packets import add_training
from sources import read, sha


def train_inputs(m, bank, varied):
    original = sample(m,"train",bank)
    data = "varied" if varied else "extra"
    assert sha(BUILD/m/(data+".npy"))==read(BUILD/m/(data+".json"))["packets"]
    full = add_training(m,bank,original,varied)
    z,stems,y = original
    repeat = z.repeat(7,1,1),stems*7,np.tile(y,(7,1))
    assert full[0].shape==repeat[0].shape and len(full[0])==1344
    assert full[1]==repeat[1] and np.array_equal(full[2],repeat[2])
    assert torch.equal(full[0][:len(z)],z) and not torch.equal(full[0][len(z):],repeat[0][len(z):])
    return full,repeat


def main(m,arms):
    assert choice(m)==select(m)
    varied = choice(m)["training"]=="varied"
    pending = []
    for arm in arms:
        for seed in SEEDS:
            name,epoch,tag = identify(m,seed,arm)
            path = BUILD/m/name/tag/"trace.json"
            if path.exists() and len(read(path)["records"])>epoch:
                p,_ = validate(m,seed,arm)
                print("verified",m,name,tag,seed,epoch,p,flush=True)
                continue
            # Incomplete replications start from scratch. Never replace either pilot.
            assert name not in ("wider","varied")
            pending.append((arm,seed,name,epoch,tag))
    if not pending:
        return
    x = load_model(m)
    bank,vocab,text = setup(x,m)
    dev = sample(m,"dev",bank)
    full,repeat = train_inputs(m,bank,varied)
    variants = {choice(m)["training"]:full,"repeat":repeat}
    if any(job[0]=="alternate" for job in pending):
        alternate,_ = train_inputs(m,bank,not varied)
        variants[corpus(m,"alternate")] = alternate
    for arm,seed,name,ep,tag in pending:
        source = corpus(m,arm)
        args = Namespace(model=m,name=name,seed=seed,epochs=6,stop_epoch=ep,batch=24,eval_batch=16,
                         lr=.0004,bias_lr=.004,locality=4.,dense=False,
                         extra=arm!="repeat",varied=source=="varied",prior_only=arm=="prior",
                         comparison=arm)
        fit(args,x,bank,vocab,text,variants[source],dev,tag=="blind")
        p,info = validate(m,seed,arm)
        print("finished",m,name,arm,seed,ep,p,info["checkpoint"],flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__=="__main__":
    check_guard()
    m,*arms = sys.argv[1:]
    main(m,arms or ARMS)
