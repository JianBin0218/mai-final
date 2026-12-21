"""Prepare all raw per-record files on CPU. Never pass questions to the writer."""
import argparse
import os
import torch
from selection import MODELS, SEEDS, identify, validate
from cohorts import SPLITS
from write_fixed import write

STATIC = ("fixed","repeat","prior","alternate")


def run(m, arms, splits, seeds=SEEDS):
    for arm in arms:
        assert arm in STATIC
        for seed in seeds:
            _,row = validate(m,seed,arm)
            name,ep,_ = identify(m,seed,arm)
            for split in splits:
                ablate = split=="dev" and seed==17 and arm=="fixed"
                modes = ("fixed","uniform","identity","prior") if ablate else ("fixed",)
                info = write(m,name,ep,split,modes)
                assert info["checkpoint"]==row["checkpoint"]


if __name__=="__main__":
    assert os.sched_getaffinity(0)<=set(range(4)) and __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=MODELS)
    p.add_argument("splits",nargs="+",choices=SPLITS)
    p.add_argument("--arms",nargs="+",choices=STATIC,default=STATIC)
    args = p.parse_args()
    run(args.model,args.arms,args.splits)
