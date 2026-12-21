"""Quartet-level accuracy and contrasts, averaged over fixed writer seeds."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("final_event_k4/confirm")
SEEDS = (17, 23, 41)


def units(d):
    d = d.copy()
    assert np.isfinite(d[["A", "B"]]).all().all()
    assert not d.duplicated(["seed", "group", "id", "question", "layout"]).any()
    d["yes"] = (d.B > d.A) == d.layout.astype(bool)
    d["truth"] = np.where(d.question == "matched", d.old, d.new)
    d["other"] = np.where(d.question == "matched", d.new, d.old)
    d["correct"] = d.yes == d.truth
    assert d.groupby(["seed", "group"]).size().eq(16).all()
    keys = ["seed", "group", "question", "other", "layout"]
    assert d.groupby(keys).truth.nunique().eq(2).all()
    d["paired"] = d.groupby(keys).correct.transform("all")
    g = (
        d.groupby(["seed", "group", "question"])[["correct", "paired"]]
        .mean()
        .unstack("question")
    )
    g.columns = ["_".join(c) for c in g.columns]
    p = d.pivot(
        index=["seed", "group", "id", "layout", "old", "new"],
        columns="question",
        values="yes",
    ).reset_index()
    p["repeat"] = p.matched == p.followup
    g["repeat"] = p.groupby(["seed", "group"]).repeat.mean()
    g["repeat_conflict"] = p[p.old != p.new].groupby(["seed", "group"]).repeat.mean()
    g["mixed"] = (g.correct_matched + g.correct_followup) / 2
    return g


def ci(frame):
    frame = frame.groupby("group").mean().sort_index()
    assert np.isfinite(frame).all().all()
    values = frame.to_numpy()
    ix = np.random.default_rng(20261211).integers(len(frame), size=(10000, len(frame)))
    lo, hi = np.quantile(values[ix].mean(1), [0.025, 0.975], axis=0)
    return {
        k: [float(a), float(b), float(c)]
        for k, a, b, c in zip(frame.columns, values.mean(0), lo, hi)
    }


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_scores(folder, seed):
    base = OUT.parent
    if folder.name == "dasheng":
        source = base / "third_model" / str(seed)
    else:
        source = base if seed == 17 else base / f"seed-{seed}"
    assert json.loads((folder / f"{seed}.json").read_text()) == {
        "seed": seed,
        "source": digest(source / "question.pt"),
        "protocol": digest(OUT / "protocol.txt"),
        "manifest": digest(OUT / "manifest.json"),
        "scores": digest(folder / f"{seed}.csv"),
    }


def audit(raw, items, arms, seed):
    expected = {
        (str(c["id"]), c["group"], c["old"], c["new"], q, o)
        for c in items
        for q in ("matched", "followup")
        for o in (0, 1)
    }
    assert set(raw.arm) == set(arms) and raw.seed.eq(seed).all()
    for arm, d in raw.groupby("arm"):
        k = d[["id", "group", "old", "new", "question", "layout"]].copy()
        k.id = k.id.astype(str)
        assert (
            len(d) == len(expected)
            and set(k.itertuples(index=False, name=None)) == expected
        )
        if arm != "text":
            assert d.hash.str.fullmatch(r"[a-f0-9]{64}").all()
            assert d.groupby(["id"]).hash.nunique().eq(1).all()


def gate(folder, dev):
    raw = pd.read_csv(folder / "gate.csv")
    audit(raw, dev, ["full", "text"], 17)
    full = units(raw[raw.arm == "full"])
    text = units(raw[raw.arm == "text"])
    delta = ci(full - text)
    return dict(
        full=ci(full),
        text=ci(text),
        delta=delta,
        passed=bool(
            delta["paired_followup"][0] >= 0.15 and delta["correct_followup"][1] > 0
        ),
    )


def main():
    split = json.loads((OUT / "manifest.json").read_text())
    result = {}
    flat = []
    pool_advantage = {}
    for model in ("dasheng", "qwen"):
        folder = OUT / model
        g = gate(folder, split["dev"])
        assert g == json.loads((folder / "gate.json").read_text())
        b = {"gate": g}
        result[model] = b
        if not g["passed"]:
            continue
        frames = []
        for seed in SEEDS:
            verify_scores(folder, seed)
            raw = pd.read_csv(folder / f"{seed}.csv", dtype={"donor": "string", "id": "string"})
            arms = ["writer", "hybrid", "swap"] + (
                ["pool", "full"] if seed == 17 else []
            )
            audit(raw, split["test"], arms, seed)
            for group, d in raw[raw.arm == "swap"].groupby("group"):
                donors = {
                    str(c["id"]): (c["old"], c["new"])
                    for c in split["test"]
                    if c["group"] == group
                }
                assert all(
                    donors[str(r.donor)] == (r.old, 1 - r.new) for r in d.itertuples()
                )
            frames.append(raw)
        data = pd.concat(frames)
        scores = {a: units(d) for a, d in data.groupby("arm")}
        mean = {a: v.groupby("group").mean() for a, v in scores.items()}
        for a, v in scores.items():
            for seed, row in v.groupby("seed").mean().iterrows():
                flat.append(dict(model=model, arm=a, seed=seed, **row.to_dict()))
        contrasts = {
            f"{a}_minus_{c}": mean[a] - mean[c]
            for a, c in [
                ("pool", "writer"),
                ("hybrid", "writer"),
                ("hybrid", "pool"),
                ("hybrid", "swap"),
            ]
        }
        pool_advantage[model] = contrasts["pool_minus_writer"]
        contrasts["hybrid_minus_random"] = (
            mean["hybrid"] - (mean["pool"] + mean["writer"]) / 2
        )
        b["estimates"] = {a: ci(v) for a, v in {**mean, **contrasts}.items()}
        b["replicates_pool_advantage"] = bool(
            b["estimates"]["pool_minus_writer"]["correct_followup"][1] > 0
        )
        b["hybrid_beats_both"] = all(
            b["estimates"][f"hybrid_minus_{a}"]["mixed"][1] > 0
            for a in ("pool", "writer")
        )
    (OUT / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    if set(pool_advantage) == {"dasheng", "qwen"}:
        assert pool_advantage["dasheng"].index.equals(pool_advantage["qwen"].index)
        interaction = ci(pool_advantage["dasheng"] - pool_advantage["qwen"])
        (OUT / "cross_model.json").write_text(json.dumps(interaction, indent=2) + "\n")
    pd.DataFrame(flat).to_csv(OUT / "by_seed.csv", index=False)


if __name__ == "__main__":
    main()
