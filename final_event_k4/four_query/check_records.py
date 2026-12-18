"""Recreate the archived Fixed files, one recording per call. Needs the private Frame cache."""
import argparse
import hashlib
import os
import torch
from codec import Writer, slots, decision, D, HERE
from write_fixed import records, read, sha
from cohorts import SPLITS, digest
from selection import SEEDS


def verify(m,splits):
    root = HERE/"evidence"
    writers = {s:Writer(m,s) for s in SEEDS}
    assert decision([0.,0.],0) and not decision([0.,0.],1)
    for split in splits:
        info = read(root/f"{m}-{split}.json")
        data = records(m,split)
        assert info["model"]==m and info["packet_id"]==digest(data)
        assert len(data)==4*info["groups"] and info["bytes"]==8*D[m]
        checks = {j["job"]["seed"]:j["files"] for j in info["jobs"] if j["job"]["arm"]=="fixed"}
        assert set(checks)==set(writers)
        for seed,writer in writers.items():
            receipt = checks[seed]
            assert receipt["shared"]==sha(root/"writers"/f"{m}-{seed}.npz")
            assert receipt["source"]==info["packet_id"]
            h = hashlib.sha256()
            for record in data:
                buf = writer.from_packet(record.tobytes())
                z = slots(m,buf)
                assert len(buf)==8*D[m] and z.shape==(4,D[m]) and z.dtype==torch.bfloat16
                h.update(buf)
            assert h.hexdigest()==receipt["outputs"]["fixed"]["sha"],(m,split,seed)
        print(m,split,len(data)*len(writers),"individual conversions match the scored bytes",flush=True)


if __name__=="__main__":
    assert __debug__ and not os.environ.get("CUDA_VISIBLE_DEVICES")
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",choices=D)
    parser.add_argument("splits",nargs="+",choices=SPLITS)
    args = parser.parse_args()
    verify(args.model,args.splits)
