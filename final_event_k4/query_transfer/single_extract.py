"""Cache frozen writer states for readouts fitted without evaluation data."""

import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path("final_event_k4").resolve()))
from run import ROOT, Experiment, SEED, sha

OUT = ROOT / "query_transfer"


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    ref = ROOT if SEED == 17 else ROOT / f"seed-{SEED}"
    checkpoint = ref / "question.pt"
    assert (
        sha(checkpoint)
        == json.loads((ref / "run.json").read_text())["train"]["question"][
            "checkpoint_sha256"
        ]
    )
    x = Experiment()
    x.w.load_state_dict(torch.load(checkpoint, weights_only=True))
    sets = json.loads((OUT / "manifest.json").read_text())
    train = json.loads((ROOT / "clips.json").read_text())["train"]
    sets = {
        "train": [
            dict(path=c["path"], stems=[q["stem"] for q in c["questions"]])
            for c in train
        ],
        **sets,
    }
    directory = OUT / "single_clip" / str(SEED)
    directory.mkdir(exist_ok=True, parents=True)
    for split, items in sets.items():
        states = []
        pools = []
        for c in items:
            states.append(x.write(c["path"], c["stems"]).float().cpu().numpy())
            if SEED == 17:
                pool = F.adaptive_avg_pool1d(x.audio(c["path"]).T.float()[None], 4)[0].T
                pools.append(pool.cpu().numpy())
        dest = directory / f"{split}.npz"
        content = dict(
            latent=np.stack(states),
            paths=np.array([c["path"] for c in items]),
            stems=np.array([c["stems"] for c in items]),
            checkpoint=np.array(sha(checkpoint)),
        )
        if pools:
            content["pool"] = np.stack(pools)
        with dest.with_suffix(".part").open("wb") as f:
            np.savez(f, **content)
        dest.with_suffix(".part").replace(dest)
        print("cached", split, len(items), flush=True)


if __name__ == "__main__":
    main()
