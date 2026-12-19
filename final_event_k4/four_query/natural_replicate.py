"""Run the two registered training programs while keeping a single frozen reader in memory."""
import argparse

from worker import check_guard, load_model
from natural_train import run as primary
from natural_fit import MODELS


def run(m):
    reader = load_model(m)
    primary(reader,m,"replicate")
    assert not any(p.requires_grad or p.grad is not None for p in reader.m.lm.parameters())
    print(m,"primary fits complete, starting the separate supervised comparison",flush=True)
    # The first program has disabled audio access. Both programs operate on the
    # same cached frames, teacher responses and earlier development recordings.
    from natural_supervised import run as secondary
    secondary(reader,m,"all")
    assert not any(p.requires_grad or p.grad is not None for p in reader.m.lm.parameters())
    print(m,"all development fits complete",flush=True)


if __name__=="__main__":
    check_guard()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=MODELS)
    run(parser.parse_args().model)
