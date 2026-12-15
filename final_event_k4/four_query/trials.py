"""Blind retrieval from fixed records, or the question-conditioned control from its own frames."""
import argparse
import time
import numpy as np
import torch
from worker import check_guard, load_model
from cohorts import SPLITS, questions, digest, score_path, get_scores, write_scores
from selection import ARMS, SEEDS, identify
from sources import read, sha
from four import (BUILD, Direct, coefficients, encode_stems, examples, no_reread,
                  question_embeddings, setup, stats)
from fixed import T, D
from read_fixed import read_files, score, one


def index(stems):
    # This is a batch tokenizer cache. Only one right-padded suffix enters each scoring sequence.
    vocab = sorted({q for qs in examples("train")[0] for q in qs})
    return vocab+sorted({q for qs in stems for q in qs}-set(vocab))


@torch.no_grad()
def isolated(x,m,raw,stems):
    results = []
    for r,row in zip(raw,stems,strict=True):
        buf = r.tobytes()
        results.extend(one(x,m,buf,q,j) for q in row for j in (0,1))
    return torch.stack(results).view(len(raw),4,2,2).cpu().numpy()


def differences(old,new):
    return dict(changed=int(((old[...,1]>old[...,0])!=(new[...,1]>new[...,0])).sum()),
                n=old.size//2,max_error=float(np.abs(old-new).max()))


def static(x,m,arm,seed,split,stems):
    name,ep,tag = identify(m,seed,arm)
    assert tag=="blind" and arm!="current"
    folder = BUILD/m/name/tag/f"files{ep:02}"
    info = read(folder/f"{split}.json")
    assert info["model"]==m and info["run"]==name and info["epoch"]==ep and info["split"]==split
    vocab = index(stems)
    data = read_files(x,m,name,ep,split,vocab,stems)
    proof = dict(files=info)
    if arm=="fixed" and seed==SEEDS[0] and split in ("dev","fresh"):
        raw = np.fromfile(folder/f"{split}-fixed.bin",dtype=np.uint8).reshape(len(stems),8*D[m])
        if split=="dev":
            # Remove rotary and attention-mass adjustments without modifying the file or its training.
            data["dense"] = score(Direct(x,vocab,T[m],False),m,raw,encode_stems(vocab,stems,x.device))
        data["isolated"] = isolated(x,m,raw,stems)
        proof["isolated"] = differences(data["fixed"],data["isolated"])
        print("isolated calls",m,split,proof["isolated"],flush=True)
    return data,proof


def conditioned(x,m,seed,split,stems,context):
    from mechanism import restore,intervene
    name,ep,tag = identify(m,seed,"current")
    assert tag=="current"
    bank,train_vocab,text,z,source = context
    net,stamp = restore(m,name,ep,bank,text,T[m])
    vocab = index(stems)
    assert vocab[:len(train_vocab)]==train_vocab
    if len(vocab)>len(train_vocab):
        # Retain the original training mean. Unseen strings supply only their own frozen embeddings.
        text = torch.cat([text,question_embeddings(x,vocab[len(train_vocab):])])
    reader = Direct(x,vocab,T[m],True)
    ids = encode_stems(vocab,stems,x.device)
    cue = intervene(net,reader,z,text,ids)
    return dict(fixed=cue[:,:,0],intervention=cue),dict(checkpoint=stamp,source=source)


@torch.no_grad()
def run(x,m,arms,splits):
    x.audio = x.prefix = no_reread
    assert all((arm=="current")==("current" in arms) for arm in arms)
    for split in splits:
        stems = questions(split)
        context = None
        if "current" in arms:
            from write_fixed import records
            bank,vocab,text = setup(x,m)
            raw = records(m,split)
            z = torch.cat([coefficients(b,bank) for b in torch.from_numpy(raw).split(16)])
            context = bank,vocab,text,z,digest(raw)
            assert z.shape[:2]==(len(stems),T[m])
        for arm in arms:
            for seed in SEEDS:
                path = score_path(m,split,arm,seed)
                name,ep,tag = identify(m,seed,arm)
                job = dict(model=m,arm=arm,seed=seed,split=split,name=name,epoch=ep)
                if path.is_file() and path.with_suffix(".json").is_file():
                    _,proof = get_scores(path)
                    assert proof["job"]==job
                    if arm=="current":
                        assert proof["source"]==context[-1]
                        assert proof["checkpoint"]==sha(BUILD/m/name/tag/f"ep{ep:02}.pt")
                    else:
                        assert proof["files"]==read(BUILD/m/name/tag/f"files{ep:02}"/f"{split}.json")
                    print("verified",job,flush=True)
                    continue
                start = time.perf_counter()
                if arm=="current":
                    data,proof = conditioned(x,m,seed,split,stems,context)
                else:
                    data,proof = static(x,m,arm,seed,split,stems)
                assert data["fixed"].shape==(len(stems),4,2,2)
                proof.update(job=job,device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                             seconds=time.perf_counter()-start,peak_MiB=torch.cuda.max_memory_allocated()//2**20)
                write_scores(path,data,proof)
                print(m,split,arm,seed,stats(data["fixed"]),"seconds",round(proof["seconds"],2),flush=True)


if __name__=="__main__":
    check_guard()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    p.add_argument("splits",nargs="+",choices=SPLITS)
    p.add_argument("--arms",nargs="+",choices=ARMS,default=["fixed","repeat","prior","alternate"])
    args = p.parse_args()
    run(load_model(args.model),args.model,args.arms,args.splits)
