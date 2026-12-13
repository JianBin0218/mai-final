"""Competency gates and prospective follow-ups on previously unused videos."""

import csv
import json
import sys
from pathlib import Path
import torch

from experiment import configure, initialize_arm, load_model, OUT, read, run, write
from fresh_stats import summarize_gate


def save(rows, p):
    tmp = p.with_suffix(".part")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    tmp.replace(p)


@torch.no_grad()
def main(name, stage):
    configure()
    assert stage in ("gate", "test")
    mani = json.loads((OUT / "fresh.json").read_text())
    dest = OUT / name
    dest.mkdir(exist_ok=True)
    tasks = list(mani)
    if stage == "test":
        gate = summarize_gate(dest / "gate.csv")
        assert gate == json.loads((dest / "gate.json").read_text())
        tasks = [k for k in tasks if gate[k]["passed"]]
        if not tasks:
            return
    x, _, source = load_model(name)
    repair = {}
    if stage == "test":
        for arm in ("reader", "writer"):
            r = initialize_arm(x, run.SEED)
            d = dest / str(run.SEED)
            meta = json.loads((d / f"{arm}.json").read_text())
            assert meta["source"] == source and meta["checkpoint"] == run.sha(
                d / f"{arm}.pt"
            )
            r.load_state_dict(torch.load(d / f"{arm}.pt", weights_only=True))
            repair[arm] = r
    rows = []
    for task in tasks:
        for c in mani[task]["dev" if stage == "gate" else "test"]:
            path = c["path"]
            assert run.sha(Path(path)) == c["sha256"]
            queries = [
                ("followup", i, s, y)
                for i, (s, y) in enumerate(zip(c["queries"], c["truth"]))
            ]
            if stage == "test":
                queries += [("matched", 0, c["writer"], c["writer_truth"])]
            records = [(kind, i, s, y, o) for kind, i, s, y in queries for o in (0, 1)]
            prompts = [s + run.SUFFIX[o] for _, _, s, _, o in records]
            if stage == "gate":
                arms = ["full", "text"]
            else:
                arms = ["original", "writer", "reader"] + (
                    ["full"] if run.SEED == 17 else []
                )
                old = x.write(path, [c["writer"]])[0]
            for a in arms:
                if a == "text":
                    z = None
                elif a == "full":
                    z = x.audio(path)
                elif a == "writer":
                    z = write(x, repair[a], a, path, [c["writer"]])[0]
                else:
                    z = old
                h = run.tensor_id(z) if a in ("original", "writer", "reader") else ""
                zs = [z] * len(prompts)
                logits = (
                    read(x, repair[a], a, zs, prompts)
                    if a == "reader"
                    else x.read(zs, prompts)
                )
                assert torch.isfinite(logits).all()
                for (kind, i, s, y, o), (aa, bb) in zip(records, logits.tolist()):
                    rows.append(
                        dict(
                            task=task,
                            seed=run.SEED,
                            arm=a,
                            group=c["group"],
                            path=path,
                            writer_truth=c["writer_truth"],
                            kind=kind,
                            index=i,
                            layout=o,
                            truth=y,
                            A=aa,
                            B=bb,
                            hash=h,
                        )
                    )
    if stage == "gate":
        p = dest / "gate.csv"
        save(rows, p)
        decision = summarize_gate(p)
        (dest / "gate.json").write_text(json.dumps(decision, indent=2) + "\n")
        print(name, "gates", {t: v["passed"] for t, v in decision.items()})
    else:
        save(rows, dest / str(run.SEED) / "fresh.csv")


if __name__ == "__main__":
    main(*sys.argv[1:])
