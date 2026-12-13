"""Audit the shared stimuli and compute matched source-group uncertainty for both backbones."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path("final_event_k4")
BASE = ROOT / "query_transfer"
OUT = ROOT / "cross_model"
SEEDS = [17, 23, 41]
MODELS = ["Qwen2-Audio", "Phi-4-multimodal"]
DOMAINS = ["ESC", "DESED", "Urban0", "Urban6", "DogEngine"]
KEY = ["path", "target", "layout"]
METRICS = [
    "repeat",
    "repeat_conflict",
    "repeat_reversed_layout",
    "independent_recording_repeat",
    "repeat_minus_independent",
    "matched_layout_consistency",
    "matched_pair",
    "redirect_pair",
    "matched_accuracy",
    "redirect_accuracy",
    "matched_yes",
    "redirect_yes",
]


def manifest(domain):
    if domain in ("ESC", "DESED"):
        return json.loads((BASE / "manifest.json").read_text())[domain]
    if domain == "DogEngine":
        return json.loads((BASE / "replication/manifest.json").read_text())
    return [
        c
        for c in json.loads((BASE / "urban/manifest.json").read_text())
        if c["db"] == int(domain[-1])
    ]


def scores(model, seed, domain, full):
    if model == MODELS[1]:
        path = OUT / str(seed) / ("full.csv" if full else "writer.csv")
        d = pd.read_csv(path)
        return d[d.dataset == domain]
    if domain in ("ESC", "DESED"):
        arm = "full" if full else "targeted"
        return pd.read_csv(BASE / "results" / str(seed) / f"{domain}-{arm}.csv")
    path = (
        BASE
        / ("replication" if domain == "DogEngine" else "urban")
        / f"scores-{seed}.csv"
    )
    d = pd.read_csv(path).rename(columns={"other": "other_truth", "yes": "pred_yes"})
    level = 0 if domain == "DogEngine" else int(domain[-1])
    return d[(d.db == level) & (d.arm == ("full" if full else "targeted"))]


def group_scores(model, seed, domain, full, raw=None):
    clips = manifest(domain)
    expected = {
        (c["path"], t, o): (c["group"], c["names"][t], c["bits"][t], c["bits"][1 - t])
        for c in clips
        for t in (0, 1)
        for o in (0, 1)
    }
    supplied = raw is not None
    if not supplied:
        raw = scores(model, seed, domain, full)
    assert raw.seed.eq(seed).all()
    mode = "base" if full else "matched"
    old = raw[raw["mode"] == mode].copy()
    new = old.copy() if full else raw[raw["mode"] == "redirect"].copy()
    for d in (old, new):
        assert not d.duplicated(KEY).any() and len(d) == len(expected)
        assert d.pred_yes.eq((d.B > d.A) == d.layout.astype(bool)).all()
        assert np.isfinite(d[["A", "B"]]).all().all()
        got = {
            (r.path, r.target, r.layout): (r.group, r.category, r.truth, r.other_truth)
            for r in d.itertuples()
        }
        assert got == expected
    if not full and (model == MODELS[1] or supplied):
        assert old.writer.eq(old.target).all() and new.writer.eq(1 - new.target).all()
        all_z = pd.concat([old, new])
        valid = all_z.groupby(["path", "writer"]).latent_hash.agg(["nunique", "count"])
        assert valid.nunique(axis=0).eq(1).all() and valid.iloc[0].tolist() == [1, 4]
        assert all_z.latent_hash.str.fullmatch("[0-9a-f]{64}").all()
    d = old[KEY + ["group", "truth", "other_truth", "pred_yes"]].rename(
        columns={"pred_yes": "matched_yes"}
    )
    d = d.merge(
        new[KEY + ["pred_yes"]].rename(columns={"pred_yes": "redirect_yes"}),
        on=KEY,
        validate="one_to_one",
    )
    remembered = old[KEY + ["pred_yes"]].copy()
    remembered.target = 1 - remembered.target
    d = d.merge(
        remembered.rename(columns={"pred_yes": "remembered"}),
        on=KEY,
        validate="one_to_one",
    )
    remembered.layout = 1 - remembered.layout
    d = d.merge(
        remembered.rename(columns={"pred_yes": "reversed"}),
        on=KEY,
        validate="one_to_one",
    )
    d["repeat"] = d.redirect_yes.eq(d.remembered)
    d["repeat_conflict"] = d["repeat"].where(d.truth != d.other_truth)
    d["repeat_reversed_layout"] = d.redirect_yes.eq(d.reversed)
    # Independent draws from the four clips preserve prompt- and layout-specific
    # response rates; their expected agreement includes all sixteen combinations.
    groups = d.groupby(["group", "target", "layout"])
    assert groups.size().eq(4).all()
    p = groups.remembered.transform("mean")
    q = groups.redirect_yes.transform("mean")
    d["independent_recording_repeat"] = p * q + (1 - p) * (1 - q)
    d["repeat_minus_independent"] = (
        d["repeat"].astype(float) - d.independent_recording_repeat
    )
    alt = old[KEY + ["pred_yes"]].copy()
    alt.layout = 1 - alt.layout
    d = d.merge(
        alt.rename(columns={"pred_yes": "alt_layout"}), on=KEY, validate="one_to_one"
    )
    d["matched_layout_consistency"] = d.matched_yes.eq(d.alt_layout)
    for branch in ("matched", "redirect"):
        acc = branch + "_accuracy"
        d[acc] = d[branch + "_yes"].eq(d.truth)
        pairs = d.groupby(["group", "target", "other_truth", "layout"])[acc]
        assert pairs.size().eq(2).all()
        assert (
            d.groupby(["group", "target", "other_truth", "layout"])
            .truth.nunique()
            .eq(2)
            .all()
        )
        d[branch + "_pair"] = pairs.transform("all")
    assert d.groupby("group").size().eq(16).all()
    assert d.groupby("group").repeat_conflict.count().eq(8).all()
    return d.groupby("group")[METRICS].mean().astype(float)


def ci(group_means, domain):
    vals = group_means.sort_index()
    folds = {c["group"]: c.get("fold", 0) for c in manifest(domain)}
    strata = np.array([folds[k] for k in vals.index])
    rng = np.random.default_rng(20261209)
    draws = np.column_stack(
        [
            rng.choice(ix, size=(10000, len(ix)))
            for f in np.unique(strata)
            for ix in [np.flatnonzero(strata == f)]
        ]
    )
    intervals = np.quantile(vals.to_numpy()[draws].mean(axis=1), [0.025, 0.975], axis=0)
    return {
        k: dict(
            estimate=float(vals[k].mean()),
            low=float(intervals[0, i]),
            high=float(intervals[1, i]),
        )
        for i, k in enumerate(vals.columns)
    }


def summarize_formats():
    raw = pd.read_csv(OUT / "format_scores.csv")
    assert np.isfinite(raw[["first_logsum", "second_logsum"]]).all().all()
    result = {}
    for domain in DOMAINS:
        result[domain] = {}
        native = group_scores(MODELS[1], 17, domain, True)
        for mode, orders in (("letters", (0, 1)), ("direct", (0,))):
            d = raw[(raw.domain == domain) & (raw["mode"] == mode)].copy()
            expected = {
                (c["path"], t, o, c["group"], c["bits"][t], c["bits"][1 - t])
                for c in manifest(domain)
                for t in (0, 1)
                for o in orders
            }
            keys = KEY + ["group", "truth", "other"]
            assert (
                len(d) == len(expected)
                and set(d[keys].itertuples(index=False, name=None)) == expected
            )
            predicted = (
                (d.second_logsum > d.first_logsum) == d.layout.astype(bool)
                if mode == "letters"
                else d.first_logsum > d.second_logsum
            )
            assert d.yes.eq(predicted).all()
            d["accuracy"] = d.yes.eq(d.truth)
            pairs = d.groupby(["group", "target", "other", "layout"]).accuracy
            assert pairs.size().eq(2).all()
            d["pair"] = pairs.transform("all")
            g = d.groupby("group")[["accuracy", "pair", "yes"]].mean()
            g["pair_minus_bare"] = g.pair - native.matched_pair
            result[domain][mode] = ci(g, domain)
    (OUT / "format_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


def main():
    report = {}
    summarize_formats()
    flat = []
    for seed in SEEDS:
        path = OUT / str(seed)
        run = json.loads((path / "run.json").read_text())
        assert run["seed"] == seed and run["k"] == 4 and run["training"]["steps"] == 384
        assert (
            run["training"]["checkpoint_sha256"]
            == hashlib.sha256((path / "question.pt").read_bytes()).hexdigest()
        )
        assert (
            run["protocol_sha256"]
            == hashlib.sha256((OUT / "protocol.txt").read_bytes()).hexdigest()
        )
    for domain in DOMAINS:
        block = {}
        models = {}
        for model in MODELS:
            seeds = {s: group_scores(model, s, domain, False) for s in SEEDS}
            means = sum(seeds.values()) / len(SEEDS)
            models[model] = means
            controls = group_scores(model, 17, domain, True)
            block[model] = dict(
                groups=len(means),
                recordings=len(manifest(domain)),
                writer=ci(means, domain),
                full_audio=ci(controls, domain),
                writer_minus_full=ci(means - controls, domain),
                by_seed={s: m.mean().to_dict() for s, m in seeds.items()},
            )
            block[model]["matched_minus_redirect_pair"] = ci(
                (means.matched_pair - means.redirect_pair).to_frame("gap"), domain
            )["gap"]
            for s, g in [*seeds.items(), ("mean", means), ("full_audio", controls)]:
                flat.append(
                    dict(domain=domain, model=model, seed=s, **g.mean().to_dict())
                )
        block["Phi_minus_Qwen"] = ci(models[MODELS[1]] - models[MODELS[0]], domain)
        report[domain] = block
    (OUT / "results.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    with (OUT / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=flat[0])
        w.writeheader()
        w.writerows(flat)


if __name__ == "__main__":
    main()
