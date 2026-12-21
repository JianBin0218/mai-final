"""Create small development inputs from the original feature cache. No language model."""
from worker import A, C, D, K, check_guard
import gzip
import hashlib
import json
import numpy as np
import sys
import torch
from acoustic import state
from memory import write_record
from sources import read, sha, save

HERE = K / "four_query"
BUILD = HERE / "build"


@torch.no_grad()
def pack(m):
    check_guard()
    assert torch.cuda.device_count() == 1
    bank = state(m, "cuda")
    dest = BUILD / m
    dest.mkdir(exist_ok=True)
    sources = {"train": read(D / "training.json"),
               "dev": [c for g in read(D / "mixtures.json")["FSD"][:32] for c in g["clips"][::2]]}
    summary = {}
    for split, rows in sources.items():
        root = C / "features" / m / split
        index = read(root / "complete.json")["records"]
        assert len(rows) == len(index)
        packets = []
        for j, clip in enumerate(rows):
            key = str(j)
            path = root / (key + ".pt")
            assert index[key]["path"] == clip["path"] and sha(path) == index[key]["sha256"]
            value = torch.load(path, map_location="cuda", weights_only=True)
            packet = write_record(value, bank).cpu().numpy()
            assert packet.shape == (8 * value.shape[-1],) and packet.dtype == np.uint8
            packets.append(packet)
        if split == "dev":
            root2 = A / m / "positions_dev"
            ref = read(root2 / "complete.json")["files"]
            recorded = []
            for j in range(32):
                path = root2 / f"{j:02d}.json.gz"
                assert sha(path) == ref[path.name]
                recorded.extend(c["packet"] for c in json.loads(gzip.decompress(path.read_bytes()))["items"])
            differences = sum(hashlib.sha256(r.tobytes()).hexdigest() != k
                              for r, k in zip(packets, recorded, strict=True))
            print(m, "byte differences from historical recordings (packet count)", differences)
        file = dest / (split + ".npy")
        np.save(file, np.stack(packets), allow_pickle=False)
        summary[split] = dict(sha256=sha(file), features=sha(root / "complete.json"),
                              n=len(packets), bytes=len(packet), device=torch.cuda.get_device_name(),
                              differences=differences if split == "dev" else None)
        print(m, split, summary[split])
    save(dest / "packets.json", summary)


if __name__ == "__main__":
    pack(sys.argv[1])
