"""Expand stored K=4 memories without consulting the waveform at read time."""
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

from report_length import OUT, gate_decision

sys.path.insert(0, str((OUT.parent / "repair").resolve()))
from experiment import configure, load_model, run
from relation import save


def expand(memory):
    assert memory.ndim == 2 and len(memory) == 4
    return memory.repeat_interleave(16, dim=0)


def acoustic_controls(full):
    pool = F.adaptive_avg_pool1d(full.float().T[None], 4)[0].T.contiguous()
    mean = pool.mean(0, keepdim=True)
    return {
        "full": (full, full),
        "pool4": (pool, pool),
        "repeat64": (pool, expand(pool)),
        "tile64": (pool, pool.repeat(16, 1)),
        "mean4": (mean, mean.repeat(4, 1)),
        "mean64": (mean, mean.repeat(64, 1)),
    }


@torch.no_grad()
def main(name, stage):
    assert stage in ("dev", "test")
    seed = run.SEED
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    if stage == "test":
        eligible = gate_decision(name)
        assert eligible == json.loads((dest / "gate.json").read_text()) and eligible["passed"]
    else:
        assert seed == 17
    configure()
    model, _, source = load_model(name)
    rows = []
    for c in json.loads((OUT / "manifest.json").read_text())[stage]:
        assert run.sha(Path(c["path"])) == c["sha256"]
        if stage == "dev":
            full = model.audio(c["path"])
            arms = {"full": (full, full), "text": (None, None)}
        else:
            z = model.write(c["path"], [c["writer"]])[0]
            arms = {"writer4": (z, z), "writer64": (z, expand(z))}
            if seed == 17:
                arms.update(acoustic_controls(model.audio(c["path"])))
        prompts = [c[key] + run.SUFFIX[o] for key in ("writer","followup") for o in (0,1)]
        for arm, (stored, exposed) in arms.items():
            scores = model.read([exposed] * 4, prompts)
            assert torch.isfinite(scores).all()
            fingerprint = run.tensor_id(exposed) if exposed is not None else ""
            stored_hash = run.tensor_id(stored) if stored is not None else ""
            for i, (a, b) in enumerate(scores.tolist()):
                rows.append(dict(seed=seed, group=c["group"], id=c["id"], old=c["old"], new=c["new"], arm=arm,
                                 question=("matched","followup")[i//2], layout=i%2, A=a, B=b,
                                 hash=fingerprint, stored_hash=stored_hash,
                                 stored_length=len(stored) if stored is not None else 0,
                                 read_length=len(exposed) if exposed is not None else 0))
    destpath = dest / ("gate.csv" if stage == "dev" else f"{seed}.csv")
    save(rows, destpath)
    info = dict(source=source, seed=seed, manifest=run.sha(OUT / "manifest.json"),
                protocol=run.sha(OUT / "protocol.txt"), scores=run.sha(destpath))
    destpath.with_suffix(".audit.json").write_text(json.dumps(info, indent=2) + "\n")
    if stage == "dev":
        (dest / "gate.json").write_text(json.dumps(gate_decision(name), indent=2) + "\n")
    print(name, stage, seed, len(rows), flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
