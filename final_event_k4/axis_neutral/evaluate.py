"""Center one old-answer coordinate at its training midpoint."""
import json
import sys
from pathlib import Path

import torch

BASE = Path("final_event_k4")
OUT = BASE / "axis_neutral"
sys.path.insert(0, str((BASE / "repair").resolve()))
from experiment import configure, load_model, run
from relation import save


@torch.no_grad()
def main(name):
    configure()
    model, _, source = load_model(name)
    seed = run.SEED
    axis_root = BASE / "decision_axis" / name / str(seed)
    audit = json.loads((axis_root / "audit.json").read_text())
    assert source == audit["source"] and audit["axis_sha256"] == run.sha(axis_root / "axis.pt")
    params = torch.load(axis_root / "axis.pt", weights_only=True)
    manifest = BASE / "confirm/manifest.json"
    assert json.loads((BASE / "confirm" / name / "gate.json").read_text())["passed"]
    rows = []
    for clip in json.loads(manifest.read_text())["test"]:
        assert run.sha(Path(clip["path"])) == clip["sha256"]
        z = model.write(clip["path"], [clip["writer"]])[0]
        direction, sham, midpoint = (params[k].to(z) for k in ("axis", "sham", "threshold"))
        offset = z.flatten().dot(direction) - midpoint
        centered = z - (offset * direction).reshape_as(z)
        control = z - (offset * sham).reshape_as(z)
        assert (centered.flatten().dot(direction) - midpoint).abs() < 1e-4
        assert torch.isclose((centered - z).norm(), (control - z).norm(), rtol=5e-4, atol=5e-5)
        arms = {"writer": z, "centered": centered, "sham": control}
        prompts = [clip[q] + run.SUFFIX[o] for q in ("writer", "followup") for o in (0, 1)]
        scores = model.read([v for v in arms.values() for _ in prompts], prompts * len(arms))
        assert torch.isfinite(scores).all()
        for i, (arm, memory) in enumerate(arms.items()):
            fingerprint = run.tensor_id(memory)
            for j, (a, b) in enumerate(scores[4*i:4*i+4].tolist()):
                rows.append(dict(id=clip["id"], group=clip["group"], old=clip["old"], new=clip["new"],
                                 question=("matched", "followup")[j//2], layout=j%2, arm=arm, seed=seed,
                                 A=a, B=b, hash=fingerprint))
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    path = dest / f"{seed}.csv"
    save(rows, path)
    meta = dict(axis=audit["axis_sha256"], source=source, protocol=run.sha(OUT / "protocol.txt"),
                scores=run.sha(path), manifest=run.sha(manifest), seed=seed)
    (dest / f"{seed}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(name, seed, len(rows), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
