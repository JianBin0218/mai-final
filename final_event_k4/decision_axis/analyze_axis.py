"""Verify each donor, then estimate paired causal shifts within the same source groups."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path("final_event_k4")
OUT = BASE / "decision_axis"
sys.path.insert(0, str((BASE / "confirm").resolve()))
from stats import ci, digest


def verify(model, seed, output=OUT, panel=False):
    p = output / model / str(seed)
    meta = json.loads((p / "audit.json").read_text())
    assert (
        meta["seed"] == seed
        and meta["training_groups"] == 48
        and meta["protocol"] == digest(OUT / "protocol.txt")
    )
    assert meta["axis_sha256"] == digest(p / "axis.pt") and meta["scores"] == digest(
        p / "scores.csv"
    )
    df = pd.read_csv(p / "scores.csv")
    checkpoint = BASE / "third_model" / str(seed) if model == "dasheng" else (
        BASE if seed == 17 else BASE / f"seed-{seed}"
    )
    if panel:
        checkpoint = BASE / "cross_model" / str(seed) if model == "phi" else BASE / "model_panel" / model / str(seed)
    assert meta["source"] == digest(checkpoint / "question.pt")
    assert df.seed.eq(seed).all()
    mani = json.loads((BASE / "query_transfer/manifest.json").read_text())
    expected = {
        (dom, c["group"], c["path"], w, c["bits"][w], c["bits"][1 - w])
        for dom, clips in mani.items()
        for c in clips
        for w in (0, 1)
    }
    if not panel and json.loads((BASE / "confirm" / model / "gate.json").read_text())["passed"]:
        expected.update(
            ("FSD50K", c["group"], c["path"], 0, c["old"], c["new"])
            for c in json.loads((BASE / "confirm/manifest.json").read_text())["test"]
        )
    keys = ["domain", "group", "path", "writer", "old", "new"]
    assert (
        len(df) == len(expected) * 16
        and np.isfinite(df[["A", "B", "coordinate", "shift", "relative_edit"]])
        .all()
        .all()
    )
    assert set(df[keys].itertuples(index=False, name=None)) == expected
    assert (
        set(df.arm) == {"original", "donor", "transplant", "sham"}
        and set(df.question) == {"matched", "followup"}
        and set(df.layout) == {0, 1}
    )
    assert not df.duplicated(keys + ["arm", "question", "layout"]).any()
    assert df.groupby(keys + ["arm"])["hash"].nunique().eq(1).all()
    x = df[(df.layout == 0) & (df.question == "matched")]
    ix = ["domain", "group", "path", "writer"]
    original = x[x.arm == "original"].set_index(ix)
    donor = x[x.arm == "donor"].set_index(ix)
    donors = original[["hash","old","new","coordinate"]].rename_axis(index={"path": "donor"}).reset_index()
    j = donor.reset_index().merge(
        donors[
            ["domain", "group", "donor", "writer", "hash", "old", "new", "coordinate"]
        ].rename(columns={"donor": "donor_path"}),
        left_on=["domain", "group", "donor", "writer"],
        right_on=["domain", "group", "donor_path", "writer"],
        validate="one_to_one",
        suffixes=("", "_recipient_of_other"),
    )
    assert len(j) == len(donor) and j["hash"].eq(j.hash_recipient_of_other).all()
    assert (
        j.old.eq(1 - j.old_recipient_of_other).all()
        and j.new.eq(j.new_recipient_of_other).all()
    )
    assert np.allclose(
        j.coordinate + j["shift"], j.coordinate_recipient_of_other, atol=2e-4, rtol=1e-4
    )
    assert df.relative_edit.between(0, 1.0001).all()
    return df, meta["split_half_cosine"]


def main(models=("qwen", "dasheng"), output=OUT, panel=False):
    summary = {}
    flat = []
    for model in models:
        halves = {}
        parts = []
        for seed in (17, 23, 41):
            f, halves[seed] = verify(model, seed, output, panel)
            parts.append(f)
        raw = pd.concat(parts, ignore_index=True)
        summary[model] = {"half_cosines": halves, "domains": {}}
        for domain, d in raw.groupby("domain"):
            d = d.copy()
            d["yes"] = (d.B > d.A) == d.layout.astype(bool)
            d["toward"] = d.yes.eq(1 - d.old).astype(float)
            d["donor_margin"] = (
                (d.A - d.B)
                * np.where(d.layout == 0, 1, -1)
                * np.where(d.old == 0, 1, -1)
            )
            d["conflict_toward"] = d.toward.where(d.old != d.new)
            d["coordinate_accuracy"] = ((d.coordinate > 0) == d.old).astype(float)
            g = (
                d[d.arm == "original"]
                .groupby(["seed", "group"])[["coordinate_accuracy", "relative_edit"]]
                .mean()
            )
            for (q, a), f in d.groupby(["question", "arm"]):
                vals = f.groupby(["seed", "group"])[
                    ["toward", "donor_margin", "conflict_toward"]
                ].mean()
                for col in vals:
                    g[f"{q}_{a}_{col}"] = vals[col]
            for q in ("matched", "followup"):
                for a in ("sham", "original", "donor"):
                    for col in ("toward", "donor_margin", "conflict_toward"):
                        g[f"{q}_transplant_minus_{a}_{col}"] = (
                            g[f"{q}_transplant_{col}"] - g[f"{q}_{a}_{col}"]
                        )
            estimates = ci(g)
            passed = estimates["coordinate_accuracy"][1] > 0.5 and all(
                estimates[f"followup_transplant_minus_{arm}_toward"][1] > 0
                for arm in ("original", "sham")
            )
            summary[model]["domains"][domain] = dict(
                estimates=estimates, meets_endpoint=bool(passed)
            )
            for seed, row in g.groupby("seed").mean().iterrows():
                flat.append(dict(model=model, domain=domain, seed=seed, **row))
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    pd.DataFrame(flat).to_csv(output / "by_seed.csv", index=False)
    print(
        "Donor joins, question/label alignment, unchanged tensor reuse, checkpoint and score fingerprints verified."
    )


if __name__ == "__main__":
    main()
