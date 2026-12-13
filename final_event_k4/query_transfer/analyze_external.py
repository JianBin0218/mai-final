"""Aggregate complete source quartets, sharing every bootstrap draw across methods and seeds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("final_event_k4/query_transfer")
SEEDS = [17, 23, 41]


def estimate(frame, metric, strata=False):
    # Average repeated fits/layouts within trial before clustering. All metrics here
    # are defined on complete, equally repeated sets of trials within their domain.
    g = frame.groupby("group")[metric].agg(["sum", "count"])
    rng = np.random.default_rng(20261209)
    blocks = [np.arange(len(g))]
    if strata:
        folds = frame.groupby("group").fold.first().loc[g.index].to_numpy()
        blocks = [np.flatnonzero(folds == f) for f in sorted(set(folds))]
    draws = np.column_stack([rng.choice(b, size=(10000, len(b))) for b in blocks])
    samples = g["sum"].to_numpy()[draws].sum(1) / g["count"].to_numpy()[draws].sum(1)
    return [
        float(frame[metric].mean()),
        *map(float, np.quantile(samples, [0.025, 0.975])),
    ]


def single(frame, urban):
    assert not frame.duplicated(["seed", "group", "clip", "target"]).any()
    assert set(frame.seed) == set(SEEDS)
    assert frame.groupby(["clip", "target"]).seed.nunique().eq(3).all()
    assert frame.groupby(["seed", "group", "target"]).truth.mean().eq(0.5).all()
    for m in ("ridge", "midpoint", "pool"):
        assert np.isfinite(frame[m]).all()
        frame[m] = ((frame[m] > 0) == frame.truth).astype(float)
    frame["native"] = np.where(
        frame.truth == 1, frame.native_yes_fraction, 1 - frame.native_yes_fraction
    )
    frame["prior"] = (frame.truth == 1).astype(float)
    metrics = ["ridge", "midpoint", "pool", "native", "prior"]
    for m in ("pool", "native", "midpoint"):
        frame["ridge_minus_" + m] = frame.ridge - frame[m]
    return dict(
        trials_per_seed=len(frame) // 3,
        groups=frame.group.nunique(),
        classes=frame.target.nunique(),
        clips=frame["clip"].nunique(),
        estimates={
            m: estimate(frame, m, urban)
            for m in metrics
            + ["ridge_minus_" + m for m in ("native", "pool", "midpoint")]
        },
        by_seed=frame.groupby("seed")[metrics].mean().to_dict("index"),
        macro=frame.groupby("target")[metrics].mean().mean().to_dict(),
        by_event=frame.groupby("target")[metrics].mean().to_dict("index"),
        sensitivity_specificity=frame.groupby("truth")[metrics].mean().to_dict("index"),
    )


def analyze_urban():
    raw = pd.concat([pd.read_csv(ROOT / "urban" / f"scores-{s}.csv") for s in SEEDS])
    keys = ["seed", "db", "group", "path", "target", "layout"]
    assert not raw.duplicated(keys + ["arm", "mode"]).any()
    assert raw.groupby(["seed", "db", "arm", "mode"]).size().eq(640).all()
    out = {}
    for level, d in raw.groupby("db"):
        targeted = d[d.arm == "targeted"]
        t = targeted.pivot(index=keys, columns="mode", values="yes")
        # Writer A's matched prediction is stored with target A; B's redirect
        # uses precisely A's latent. Align on the same recording and layout.
        matched = targeted[targeted["mode"] == "matched"][keys + ["yes"]].copy()
        matched.target = 1 - matched.target
        t = t.join(matched.set_index(keys).yes.rename("previous")).reset_index()
        assert len(t) == 1920 and t.notna().all().all()
        t["repeat"] = (t.redirect == t.previous).astype(float)
        t["fold"] = t.group // 4 + 1
        assert d.fold.eq(d.group // 4 + 1).all()
        pairkeys = ["seed", "group", "fold", "target", "other", "layout"]
        d = d.copy()
        d["correct"] = d.yes.eq(d.truth)
        p = d.groupby(pairkeys + ["arm", "mode"]).correct.agg(["size", "min"])
        assert p["size"].eq(2).all()
        p = p["min"].unstack(["arm", "mode"]).astype(float)
        p.columns = ["_".join(c) for c in p.columns]
        p["cost"] = p.targeted_matched - p.targeted_redirect
        p = p.reset_index()
        single_rows = targeted[
            (targeted["mode"] == "redirect") & targeted.ridge.notna()
        ].copy()
        key = ["seed", "group", "fold", "path", "category", "truth"]
        assert (
            single_rows.groupby(key)[["ridge", "pool", "midpoint"]]
            .nunique()
            .eq(1)
            .all()
            .all()
        )
        q = (
            single_rows.groupby(key)
            .agg(
                ridge=("ridge", "first"),
                pool=("pool", "first"),
                midpoint=("midpoint", "first"),
                native_yes_fraction=("yes", "mean"),
            )
            .reset_index()
            .rename(columns={"path": "clip", "category": "target"})
        )
        metrics = [
            "targeted_matched",
            "targeted_redirect",
            "cost",
            "blind_base",
            "full_base",
            "text_base",
        ]
        out[str(level)] = dict(
            pairs_per_seed=len(p) // 3,
            behavior={m: estimate(p.dropna(subset=[m]), m, True) for m in metrics},
            by_seed=json.loads(
                p.groupby("seed")[metrics].mean().to_json(orient="index")
            ),
            repeat=estimate(t, "repeat", True),
            single=single(q, True),
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=["single_clip", "urban"])
    mode = parser.parse_args().dataset
    if mode == "urban":
        result = analyze_urban()
    else:
        data = pd.concat(
            [
                pd.read_csv(ROOT / mode / str(s) / "single_predictions.csv")
                for s in SEEDS
            ]
        )
        result = {name: single(d.copy(), False) for name, d in data.groupby("domain")}
    (ROOT / mode / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
