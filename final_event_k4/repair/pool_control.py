"""Exploratory deterministic controls after the prospective repair tests."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from experiment import OUT, configure, load_model, run
from fresh_stats import analyze_pool, summarize_gate
from relation import save


@torch.no_grad()
def score(name):
    configure()
    assert run.SEED == 17
    dest = OUT / name
    gate = summarize_gate(dest / "gate.csv")
    mani = json.loads((OUT / "fresh.json").read_text())
    x, _, _ = load_model(name)
    rows = []
    for task, meta in gate.items():
        if not meta["passed"]:
            continue
        for c in mani[task]["test"]:
            assert run.sha(Path(c["path"])) == c["sha256"]
            audio = x.audio(c["path"])
            qa = [
                ("followup", i, s, v)
                for i, (s, v) in enumerate(zip(c["queries"], c["truth"]))
            ] + [("matched", 0, c["writer"], c["writer_truth"])]
            trials = [(k, i, s, y, o) for k, i, s, y in qa for o in (0, 1)]
            prompts = [s + run.SUFFIX[o] for _, _, s, _, o in trials]
            for n in (4, 16):
                assert len(audio) >= n
                z = F.adaptive_avg_pool1d(audio.float().T[None], n)[0].T
                out = x.read([z] * len(prompts), prompts)
                assert torch.isfinite(out).all()
                for (kind, i, s, y, o), (a, b) in zip(trials, out.tolist()):
                    rows.append(
                        dict(
                            task=task,
                            seed=17,
                            arm=f"pool{n}",
                            group=c["group"],
                            path=c["path"],
                            writer_truth=c["writer_truth"],
                            kind=kind,
                            index=i,
                            layout=o,
                            truth=y,
                            A=a,
                            B=b,
                            hash=run.tensor_id(z),
                        )
                    )
    if rows:
        save(rows, dest / "fresh_pool.csv")


if __name__ == "__main__":
    score(sys.argv[1])
    analyze_pool(sys.argv[1])
