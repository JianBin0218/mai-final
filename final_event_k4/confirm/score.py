"""Evaluate predeclared equal-budget interventions with a single native reader."""

import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from stats import OUT, gate

sys.path.insert(0, str((OUT.parent / "repair").resolve()))
from experiment import configure, load_model, run
from relation import save


@torch.no_grad()
def main(name, stage):
    assert stage in ("gate", "test")
    configure()
    split = json.loads((OUT / "manifest.json").read_text())
    folder = OUT / name
    folder.mkdir(exist_ok=True)
    if stage == "test":
        decision = gate(folder, split["dev"])
        assert decision == json.loads((folder / "gate.json").read_text())
        if not decision["passed"]:
            raise RuntimeError("Test not eligible")
    items = split["dev" if stage == "gate" else "test"]
    x, _, expected = load_model(name)
    rows = []
    for group in sorted({c["group"] for c in items}):
        clips = [c for c in items if c["group"] == group]
        pool = {}
        ids = {}
        for c in clips:
            assert run.sha(Path(c["path"])) == c["sha256"]
            a = x.audio(c["path"])
            k = (c["old"], c["new"])
            pool[k] = F.adaptive_avg_pool1d(a.float().T[None], 4)[0].T.contiguous()
            ids[k] = c["id"]
        assert len(pool) == 4
        for c in clips:
            full = x.audio(c["path"])
            k = (c["old"], c["new"])
            other = (c["old"], 1 - c["new"])
            if stage == "gate":
                arms = {"full": full, "text": None}
            else:
                z = x.write(c["path"], [c["writer"]])[0]
                assert pool[k].shape == z.shape
                arms = {
                    "writer": z,
                    "hybrid": (z + pool[k]) * 0.5,
                    "swap": (z + pool[other]) * 0.5,
                }
                if run.SEED == 17:
                    arms.update(pool=pool[k], full=full)
            prompts = [
                c[q] + run.SUFFIX[o] for q in ("writer", "followup") for o in (0, 1)
            ]
            for arm, memory in arms.items():
                h = run.tensor_id(memory) if memory is not None else ""
                values = x.read([memory] * 4, prompts)
                assert torch.isfinite(values).all()
                for i, (a, b) in enumerate(values.tolist()):
                    rows.append(
                        dict(
                            group=group,
                            id=c["id"],
                            old=c["old"],
                            new=c["new"],
                            question=("matched", "followup")[i // 2],
                            layout=i % 2,
                            seed=run.SEED,
                            arm=arm,
                            A=a,
                            B=b,
                            hash=h,
                            donor=ids[other] if arm == "swap" else "",
                        )
                    )
    p = folder / ("gate.csv" if stage == "gate" else f"{run.SEED}.csv")
    save(rows, p)
    if stage == "gate":
        decision = gate(folder, split["dev"])
        (folder / "gate.json").write_text(json.dumps(decision, indent=2) + "\n")
        print(name, stage, decision["passed"], flush=True)
    else:
        info = dict(
            seed=run.SEED,
            source=expected,
            protocol=run.sha(OUT / "protocol.txt"),
            manifest=run.sha(OUT / "manifest.json"),
            scores=run.sha(p),
        )
        (folder / f"{run.SEED}.json").write_text(json.dumps(info, indent=2) + "\n")
        print(name, run.SEED, len(rows), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
