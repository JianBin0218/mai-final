"""Outcome and fixed-seed intervals for prospective, natural follow-ups."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path("final_event_k4/repair")


def groups(df, task):
    d = df.copy()
    assert np.isfinite(d[["A", "B"]]).all().all()
    d["correct"] = ((d.B > d.A) == d.layout.astype(bool)) == d.truth
    new = d[d.kind == "followup"]
    keys = ["seed", "group", "layout"]
    if task == "identity":
        keys += ["writer_truth"]
    p = new.groupby(keys).correct
    assert p.size().eq(2).all() and new.groupby(keys).truth.nunique().eq(2).all()
    a = new.groupby(["seed", "group"]).correct.mean().rename("followup")
    pair = p.all().groupby(["seed", "group"]).mean().rename("pair")
    g = pd.concat([a, pair], axis=1)
    old = d[d.kind == "matched"]
    if len(old):
        g["matched"] = old.groupby(["seed", "group"]).correct.mean()
    return g


def intervals(g):
    g = g.groupby("group").mean().sort_index()
    assert np.isfinite(g).all().all()
    rng = np.random.default_rng(20261210)
    draws = rng.integers(0, len(g), (10000, len(g)))
    return {
        k: [
            float(g[k].mean()),
            *map(float, np.quantile(g[k].to_numpy()[draws].mean(1), [0.025, 0.975])),
        ]
        for k in g
    }


def summarize_gate(p):
    df = pd.read_csv(p)
    result = {}
    for task, d in df.groupby("task"):
        s = {arm: groups(g, task) for arm, g in d.groupby("arm")}
        diff = intervals(s["full"] - s["text"])
        result[task] = dict(
            groups=len(s["full"]),
            full=intervals(s["full"]),
            text=intervals(s["text"]),
            gain=diff,
            passed=bool(diff["pair"][0] >= 0.15 and diff["followup"][1] > 0),
        )
    return result


def main():
    mani = json.loads((OUT / "fresh.json").read_text())
    result = {}
    for name in ("qwen", "dasheng"):
        gate = summarize_gate(OUT / name / "gate.csv")
        assert gate == json.loads((OUT / name / "gate.json").read_text())
        block = {"gate": gate, "test": {}}
        for task, v in gate.items():
            if not v["passed"]:
                continue
            dfs = []
            for seed in (17, 23, 41):
                frame = pd.read_csv(OUT / name / str(seed) / "fresh.csv")
                assert frame.seed.eq(seed).all()
                assert set(frame.task) == {k for k, z in gate.items() if z["passed"]}
                d = frame[frame.task == task].copy()
                expected = {
                    (c["path"], c["group"], kind, i, o, y)
                    for c in mani[task]["test"]
                    for kind, ys in [
                        ("followup", c["truth"]),
                        ("matched", [c["writer_truth"]]),
                    ]
                    for i, y in enumerate(ys)
                    for o in (0, 1)
                }
                key = ["path", "group", "kind", "index", "layout", "truth"]
                for arm, f in d.groupby("arm"):
                    assert (
                        len(f) == len(expected)
                        and set(f[key].itertuples(index=False, name=None)) == expected
                    )
                h = d[d.arm != "full"].pivot(index=key, columns="arm", values="hash")
                assert h.original.eq(h.reader).all()
                assert (
                    d[d.arm != "full"]
                    .groupby(["path", "arm"])["hash"]
                    .nunique()
                    .eq(1)
                    .all()
                )
                dfs.append(d)
            d = pd.concat(dfs, ignore_index=True)
            s = {a: groups(f, task) for a, f in d.groupby("arm")}
            b = {a: intervals(g) for a, g in s.items()}
            for a in ("reader", "writer"):
                b[a + "_minus_original"] = intervals(s[a] - s["original"])
            b["by_seed"] = {
                a: g.groupby("seed").mean().to_dict("index") for a, g in s.items()
            }
            b["videos"] = len(mani[task]["test"])
            block["test"][task] = b
        result[name] = block
    (OUT / "fresh_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def analyze_pool(name):
    dest = OUT / name
    raw = pd.read_csv(dest / "fresh_pool.csv")
    base = pd.concat(
        [pd.read_csv(dest / str(s) / "fresh.csv") for s in (17, 23, 41)],
        ignore_index=True,
    )
    keys = ["task", "group", "path", "writer_truth", "kind", "index", "layout", "truth"]
    summary = {}
    for t, d in raw.groupby("task"):
        ref = base[base.task == t]
        target = ref[ref.arm == "full"]
        old = groups(ref[ref.arm == "original"], t).groupby("group").mean()
        block = {}
        for arm, v in d.groupby("arm"):
            j = v.merge(target, on=keys, validate="one_to_one")
            assert len(j) == len(target) == len(v)
            g = groups(v, t).groupby("group").mean()
            block[arm] = intervals(g)
            block[arm + "_minus_original"] = intervals(g - old)
        summary[t] = block
    (dest / "pool_control.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        {
            t: {a: round(100 * b[a]["followup"][0], 1) for a in ("pool4", "pool16")}
            for t, b in summary.items()
        }
    )


if __name__ == "__main__":
    main()
    for model in ("qwen", "dasheng"):
        if (OUT / model / "fresh_pool.csv").exists():
            analyze_pool(model)
