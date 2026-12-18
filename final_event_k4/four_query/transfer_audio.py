"""Verify and render the second prospective cohort without access to any model."""
import argparse
import os
from transfer_sources import HERE,PLAN,OUT,PROPOSAL,read,sha,freeze,validate
from new_audio import history,download,create,BUILD

ROOT = BUILD/"transfer"


def run(args):
    assert sha(PLAN)==PROPOSAL
    design = read(PLAN)
    validate(design)
    groups = design["groups"]
    if args.download:
        download(groups,ROOT)
    if args.render:
        prior = history()
        first = read(HERE/"evidence/mixtures.json")["groups"]
        prior.update(r["pcm"] for g in first for r in g["sources"])
        assert len(prior)==6300
        create(groups,prior,ROOT,PROPOSAL)
        freeze(OUT/"mixtures.json",read(ROOT/"waves.json"))
        assert sha(ROOT/"waves.json")==sha(OUT/"mixtures.json")


if __name__=="__main__":
    assert __debug__ and os.sched_getaffinity(0)<=set(range(4))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--render",action="store_true")
    run(parser.parse_args())
