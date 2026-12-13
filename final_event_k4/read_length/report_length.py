"""Audit stored and expanded representations and test the paired endpoints."""
import json
import sys
from pathlib import Path

import pandas as pd

BASE = Path("final_event_k4")
OUT = BASE / "read_length"
sys.path.insert(0, str((BASE / "confirm").resolve()))
from stats import SEEDS, audit, ci, digest, gate, units


def load(name, seed, stage):
    folder = OUT / name
    p = folder / ("gate.csv" if stage == "dev" else f"{seed}.csv")
    ckpt = BASE / "third_model" / str(seed) if name == "dasheng" else (BASE if seed == 17 else BASE / f"seed-{seed}")
    assert json.loads(p.with_suffix(".audit.json").read_text()) == dict(
        source=digest(ckpt / "question.pt"), seed=seed, manifest=digest(OUT / "manifest.json"),
        protocol=digest(OUT / "protocol.txt"), scores=digest(p))
    raw = pd.read_csv(p, dtype={"id":"string"})
    shapes = {"full":None,"text":(0,0)} if stage=="dev" else {"writer4":(4,4),"writer64":(4,64)}
    if stage == "test" and seed == 17:
        shapes.update(full=None,pool4=(4,4),repeat64=(4,64),tile64=(4,64),mean4=(1,4),mean64=(1,64))
    clips = json.loads((OUT / "manifest.json").read_text())[stage]
    audit(raw, clips, shapes, seed)
    for arm, g in raw.groupby("arm"):
        assert g.groupby("id").stored_hash.nunique().eq(int(arm != "text")).all()
        if shapes[arm] is None:
            assert g.stored_length.equals(g.read_length) and g.read_length.min() > 4
        else:
            s, r = shapes[arm]
            assert g.stored_length.eq(s).all() and g.read_length.eq(r).all()
    v = raw[(raw.layout==0) & (raw.question=="matched")].pivot(index="id",columns="arm",values="stored_hash")
    for arms in (["pool4","repeat64","tile64"],["mean4","mean64"],["writer4","writer64"]):
        if arms[0] in v:
            assert v[arms].nunique(axis=1).eq(1).all()
    native = raw[raw.arm.isin(["full","pool4","writer4"])]
    assert native.hash.equals(native.stored_hash)
    return raw


def gate_decision(name):
    load(name,17,"dev")
    return gate(OUT / name, json.loads((OUT / "manifest.json").read_text())["dev"])


def main():
    result, flat = {}, []
    for name in ("qwen","dasheng"):
        g = gate_decision(name)
        assert g == json.loads((OUT / name / "gate.json").read_text())
        result[name] = {"gate":g}
        if not g["passed"]:
            continue
        data = pd.concat([load(name,seed,"test") for seed in SEEDS])
        scores = {a:units(v) for a,v in data.groupby("arm")}
        means = {a:v.groupby("group").mean() for a,v in scores.items()}
        for a,b in [("repeat64","pool4"),("repeat64","tile64"),("repeat64","mean64"),("repeat64","writer4"),
                    ("writer64","writer4"),("mean64","mean4"),("tile64","pool4")]:
            means[f"{a}_minus_{b}"] = means[a]-means[b]
        est = {a:ci(v) for a,v in means.items()}
        follow = "correct_followup"
        result[name].update(estimates=est,
            repeat_helps=bool(est["repeat64"][follow][1] > .5 and est["repeat64_minus_pool4"][follow][1] > 0),
            order_effect=bool(all(est[f"repeat64_minus_{k}"][follow][1] > 0 for k in ("tile64","mean64"))),
            replacement=bool(est["repeat64_minus_writer4"][follow][1]>0 and est["repeat64_minus_writer4"]["correct_matched"][1] > -.05))
        for a,frame in scores.items():
            for seed,v in frame.groupby("seed").mean().iterrows():
                flat.append(dict(model=name,arm=a,seed=seed,**v))
    (OUT / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    if flat:
        pd.DataFrame(flat).to_csv(OUT / "by_seed.csv", index=False)


if __name__ == "__main__":
    main()
