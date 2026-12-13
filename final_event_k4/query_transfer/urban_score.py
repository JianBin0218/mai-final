"""Score the locked external test. This process has no training or calibration step."""

import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path("final_event_k4").resolve()))
from run import ROOT, SEED, Experiment, SUFFIX, sha
from single_clip.decoder import score_one

OUT = ROOT / "query_transfer" / "urban"


@torch.no_grad()
def main(out=OUT):
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    ref = ROOT if SEED == 17 else ROOT / f"seed-{SEED}"
    x = Experiment()
    params = np.load(
        ROOT / "query_transfer" / "single_clip" / str(SEED) / "decoder.npz",
        allow_pickle=False,
    )
    bank = {name: params[name] for name in params.files}
    items = json.loads((out / "manifest.json").read_text())
    run = json.loads((ref / "run.json").read_text())
    rows = []
    for arm in ("targeted", "blind", "full", "text"):
        if arm in ("full", "text") and SEED != 17:
            continue
        if arm in ("targeted", "blind"):
            name = "question" if arm == "targeted" else "audio_only"
            assert sha(ref / f"{name}.pt") == run["train"][name]["checkpoint_sha256"]
            x.w.load_state_dict(torch.load(ref / f"{name}.pt", weights_only=True))
        for c in items:
            q = c["stems"]
            prompts = [s + SUFFIX[o] for o in (0, 1) for s in q]
            if arm == "targeted":
                v = list(x.write(c["path"], q).unbind())
                arms = {"matched": v, "redirect": v[::-1]}
            elif arm == "blind":
                arms = {"base": [x.write(c["path"], [None])[0]] * 2}
            elif arm == "full":
                arms = {"base": [x.audio(c["path"])] * 2}
            else:
                arms = {"base": [None] * 2}
            for mode, values in arms.items():
                logits = x.read(values * 2, prompts).cpu().numpy()
                assert np.isfinite(logits).all()
                for j, (a, b) in enumerate(logits):
                    e = j % 2
                    o = j // 2
                    ridge = mid = pool_score = ""
                    if mode == "redirect" and q[e] in bank["labels"]:
                        z = values[e].cpu().numpy()
                        ridge = score_one(bank, "ridge", q[e], z)
                        mid = score_one(bank, "midpoint", q[e], z)
                        pooled = (
                            F.adaptive_avg_pool1d(
                                x.audio(c["path"]).T.float()[None], 4
                            )[0]
                            .T.cpu()
                            .numpy()
                        )
                        pool_score = score_one(bank, "pool", q[e], pooled)
                    rows.append(
                        dict(
                            seed=SEED,
                            arm=arm,
                            mode=mode,
                            group=c["group"],
                            fold=c["fold"],
                            db=c["db"],
                            path=c["path"],
                            target=e,
                            category=c["names"][e],
                            truth=c["bits"][e],
                            other=c["bits"][1 - e],
                            layout=o,
                            yes=int((b > a) == bool(o)),
                            A=float(a),
                            B=float(b),
                            ridge=ridge,
                            midpoint=mid,
                            pool=pool_score,
                        )
                    )
        print("scored", arm, len(items), flush=True)
    path = out / f"scores-{SEED}.csv"
    with path.with_suffix(".part").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    path.with_suffix(".part").replace(path)


if __name__ == "__main__":
    main()
